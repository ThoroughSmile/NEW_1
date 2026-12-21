#include "inference/model/dequantize.hpp"

#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace inference {
namespace {

std::uint8_t q6_u8(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return std::to_integer<std::uint8_t>(bytes[offset]);
}

std::uint16_t q6_u16(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return static_cast<std::uint16_t>(q6_u8(bytes, offset))
        | static_cast<std::uint16_t>(static_cast<std::uint16_t>(q6_u8(bytes, offset + 1)) << 8U);
}

float q6_half_to_float(std::uint16_t half) noexcept {
    // Runtime dispatch ensures F16C is available before this quantized kernel
    // is called; one instruction replaces the branch-heavy software half decode.
    const __m128i packed = _mm_cvtsi32_si128(static_cast<int>(half));
    return _mm_cvtss_f32(_mm_cvtph_ps(packed));
}

void validate_q6k_matvec(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    if (rows == 0 || columns == 0 || columns % 256U != 0U
        || input.size() != columns || output.size() != rows
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q6_K matrix-vector dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(14, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q6_K matrix-vector payload size does not match its dimensions.");
    }
    for (const float value : input) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Q6_K matrix-vector input contains a non-finite activation.");
        }
    }
}

// Q8_K activations are quantized once per 256 input values and reused by
// every output row. The signed scale convention and 16-value block sums match
// GGML's reference Q8_K quantizer.
struct QuantizedQ8KBlock {
    float scale{0.0F};
    std::array<std::int8_t, 256> values{};
    std::array<std::int16_t, 16> sums{};
};

std::vector<QuantizedQ8KBlock> quantize_q8k(std::span<const float> input) {
    if (input.empty() || input.size() % 256U != 0U) {
        throw std::invalid_argument("Q8_K activation input must contain complete 256-value blocks.");
    }

    std::vector<QuantizedQ8KBlock> blocks(input.size() / 256U);
    for (std::size_t block_index = 0; block_index < blocks.size(); ++block_index) {
        auto& block = blocks[block_index];
        const auto source = input.subspan(block_index * 256U, 256U);

        float signed_max = 0.0F;
        float absolute_max = 0.0F;
        for (const float value : source) {
            const float absolute = std::abs(value);
            if (absolute > absolute_max) {
                absolute_max = absolute;
                signed_max = value;
            }
        }
        if (absolute_max == 0.0F) {
            block.scale = 0.0F;
            continue;
        }

        const float inverse_scale = -127.0F / signed_max;
        for (std::size_t i = 0; i < 256U; ++i) {
            const auto rounded = static_cast<int>(std::nearbyint(inverse_scale * source[i]));
            const int quantized = std::clamp(rounded, -127, 127);
            block.values[i] = static_cast<std::int8_t>(quantized);
            block.sums[i / 16U] = static_cast<std::int16_t>(
                static_cast<int>(block.sums[i / 16U]) + quantized);
        }
        block.scale = 1.0F / inverse_scale;
    }
    return blocks;
}

// Adapted from the AVX2 Q6_K x Q8_K dot-product formulation in
// ggml-org/llama.cpp (MIT license). Each shuffled scale pair is expanded to
// sixteen 16-bit lanes, matching the two 16-value Q6_K scale groups.
inline __m128i q6_scale_shuffle(const __m128i scales, int pair_index) noexcept {
    // Match llama.cpp's Q6_K AVX2 scale selection: use precomputed byte-shuffle
    // masks rather than rebuilding a mask for each scale pair and row.
    static constexpr std::uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15
    };
    const auto offset = static_cast<std::size_t>(pair_index) * 16U;
    const __m128i mask = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(k_shuffle + offset));
    return _mm_shuffle_epi8(scales, mask);
}

float horizontal_sum_8(__m256 values) noexcept {
    __m128 sum = _mm_add_ps(
        _mm256_castps256_ps128(values),
        _mm256_extractf128_ps(values, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
    return _mm_cvtss_f32(sum);
}

void q6k_rows_q8k(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8KBlock> activations,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t block_bytes = 210U;
    const auto row_bytes = *ggml_storage_size_bytes(14, columns);
    const __m256i low_two_bits = _mm256_set1_epi8(0x03);
    const __m256i low_nibble = _mm256_set1_epi8(0x0f);
    const __m256i bits_2_3 = _mm256_set1_epi8(0x0c);
    const __m256i bits_4_5 = _mm256_set1_epi8(0x30);
    const __m256i bits_6_7 = _mm256_set1_epi8(static_cast<char>(0xc0));

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * row_bytes, row_bytes);
        __m256 accumulator = _mm256_setzero_ps();

        for (std::size_t block_index = 0; block_index < columns / block_elements; ++block_index) {
            const auto packed = row_data.subspan(block_index * block_bytes, block_bytes);
            const auto& activation = activations[block_index];
            if (activation.scale == 0.0F) continue;

            const __m128i scales = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(packed.data() + 192U));
            const __m256i activation_sums = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(activation.sums.data()));
            const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
            const __m256i offset_correction = _mm256_slli_epi32(
                _mm256_madd_epi16(activation_sums, scales_16), 5);

            __m256i integer_sum = _mm256_setzero_si256();
            int scale_pair = 0;
            for (std::size_t half = 0; half < 2U; ++half) {
                const auto* ql_half = reinterpret_cast<const __m256i*>(
                    packed.data() + half * 64U);
                const auto* qh_half = reinterpret_cast<const __m256i*>(
                    packed.data() + 128U + half * 32U);
                const auto* q8_half = reinterpret_cast<const __m256i*>(
                    activation.values.data() + half * 128U);

                const __m256i ql1 = _mm256_loadu_si256(ql_half);
                const __m256i ql2 = _mm256_loadu_si256(ql_half + 1);
                const __m256i qh_bits = _mm256_loadu_si256(qh_half);

                const __m256i qh0 = _mm256_slli_epi16(
                    _mm256_and_si256(qh_bits, low_two_bits), 4);
                const __m256i qh1 = _mm256_slli_epi16(
                    _mm256_and_si256(qh_bits, bits_2_3), 2);
                const __m256i qh2 = _mm256_and_si256(qh_bits, bits_4_5);
                const __m256i qh3 = _mm256_srli_epi16(
                    _mm256_and_si256(qh_bits, bits_6_7), 2);

                const __m256i q0 = _mm256_or_si256(
                    _mm256_and_si256(ql1, low_nibble), qh0);
                const __m256i q1 = _mm256_or_si256(
                    _mm256_and_si256(ql2, low_nibble), qh1);
                const __m256i q2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), low_nibble), qh2);
                const __m256i q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql2, 4), low_nibble), qh3);

                const __m256i x0 = _mm256_loadu_si256(q8_half);
                const __m256i x1 = _mm256_loadu_si256(q8_half + 1);
                const __m256i x2 = _mm256_loadu_si256(q8_half + 2);
                const __m256i x3 = _mm256_loadu_si256(q8_half + 3);

                __m256i dot0 = _mm256_maddubs_epi16(q0, x0);
                __m256i dot1 = _mm256_maddubs_epi16(q1, x1);
                __m256i dot2 = _mm256_maddubs_epi16(q2, x2);
                __m256i dot3 = _mm256_maddubs_epi16(q3, x3);

                const __m128i scale0 = q6_scale_shuffle(scales, scale_pair++);
                const __m128i scale1 = q6_scale_shuffle(scales, scale_pair++);
                const __m128i scale2 = q6_scale_shuffle(scales, scale_pair++);
                const __m128i scale3 = q6_scale_shuffle(scales, scale_pair++);

                dot0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale0), dot0);
                dot1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale1), dot1);
                dot2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale2), dot2);
                dot3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale3), dot3);

                integer_sum = _mm256_add_epi32(integer_sum, dot0);
                integer_sum = _mm256_add_epi32(integer_sum, dot1);
                integer_sum = _mm256_add_epi32(integer_sum, dot2);
                integer_sum = _mm256_add_epi32(integer_sum, dot3);
            }

            integer_sum = _mm256_sub_epi32(integer_sum, offset_correction);
            const float combined_scale = activation.scale
                * q6_half_to_float(q6_u16(packed, 208U));
            accumulator = _mm256_fmadd_ps(
                _mm256_set1_ps(combined_scale),
                _mm256_cvtepi32_ps(integer_sum), accumulator);
        }

        output[row] = horizontal_sum_8(accumulator);
    }
}


void q6k_rows_q8k_batched(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8KBlock> activations,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t block_bytes = 210U;
    const auto weight_row_bytes = *ggml_storage_size_bytes(14, columns);
    const auto blocks_per_row = columns / block_elements;
    const __m256i low_two_bits = _mm256_set1_epi8(0x03);
    const __m256i low_nibble = _mm256_set1_epi8(0x0f);
    const __m256i bits_2_3 = _mm256_set1_epi8(0x0c);
    const __m256i bits_4_5 = _mm256_set1_epi8(0x30);
    const __m256i bits_6_7 = _mm256_set1_epi8(static_cast<char>(0xc0));

    std::vector<std::array<float, 8>> accumulators(batch_size);
    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * weight_row_bytes, weight_row_bytes);
        for (auto& accumulator : accumulators) accumulator.fill(0.0F);

        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const auto packed = row_data.subspan(block_index * block_bytes, block_bytes);
            const __m128i scales = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(packed.data() + 192U));

            // First 128-value half of the Q6_K super-block.
            const __m256i ql0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed.data()));
            const __m256i ql1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed.data() + 32U));
            const __m256i qh0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed.data() + 128U));

            const __m256i qh00 = _mm256_slli_epi16(_mm256_and_si256(qh0, low_two_bits), 4);
            const __m256i qh01 = _mm256_slli_epi16(_mm256_and_si256(qh0, bits_2_3), 2);
            const __m256i qh02 = _mm256_and_si256(qh0, bits_4_5);
            const __m256i qh03 = _mm256_srli_epi16(_mm256_and_si256(qh0, bits_6_7), 2);

            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, low_nibble), qh00);
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, low_nibble), qh01);
            const __m256i q2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), low_nibble), qh02);
            const __m256i q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), low_nibble), qh03);

            // Second 128-value half of the Q6_K super-block.
            const __m256i ql2 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed.data() + 64U));
            const __m256i ql3 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed.data() + 96U));
            const __m256i qh1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed.data() + 160U));

            const __m256i qh10 = _mm256_slli_epi16(_mm256_and_si256(qh1, low_two_bits), 4);
            const __m256i qh11 = _mm256_slli_epi16(_mm256_and_si256(qh1, bits_2_3), 2);
            const __m256i qh12 = _mm256_and_si256(qh1, bits_4_5);
            const __m256i qh13 = _mm256_srli_epi16(_mm256_and_si256(qh1, bits_6_7), 2);

            const __m256i q4 = _mm256_or_si256(_mm256_and_si256(ql2, low_nibble), qh10);
            const __m256i q5 = _mm256_or_si256(_mm256_and_si256(ql3, low_nibble), qh11);
            const __m256i q6 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql2, 4), low_nibble), qh12);
            const __m256i q7 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql3, 4), low_nibble), qh13);

            const __m256i q_values[8] = {q0, q1, q2, q3, q4, q5, q6, q7};
            const __m256i scale_values[8] = {
                _mm256_cvtepi8_epi16(q6_scale_shuffle(scales, 0)),
                _mm256_cvtepi8_epi16(q6_scale_shuffle(scales, 1)),
                _mm256_cvtepi8_epi16(q6_scale_shuffle(scales, 2)),
                _mm256_cvtepi8_epi16(q6_scale_shuffle(scales, 3)),
                _mm256_cvtepi8_epi16(q6_scale_shuffle(scales, 4)),
                _mm256_cvtepi8_epi16(q6_scale_shuffle(scales, 5)),
                _mm256_cvtepi8_epi16(q6_scale_shuffle(scales, 6)),
                _mm256_cvtepi8_epi16(q6_scale_shuffle(scales, 7))
            };
            const float weight_scale = q6_half_to_float(q6_u16(packed, 208U));

            for (std::size_t token = 0; token < batch_size; ++token) {
                const auto& activation = activations[block_index * batch_size + token];
                if (activation.scale == 0.0F) continue;

                __m256i integer_sum = _mm256_setzero_si256();
                for (std::size_t piece = 0; piece < 8U; ++piece) {
                    const auto* q8 = activation.values.data() + piece * 32U;
                    const __m256i x = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(q8));
                    const __m256i dot = _mm256_maddubs_epi16(q_values[piece], x);
                    const __m256i scaled = _mm256_madd_epi16(scale_values[piece], dot);
                    integer_sum = _mm256_add_epi32(integer_sum, scaled);
                }

                const __m256i activation_sums = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(activation.sums.data()));
                const __m256i correction_scales = _mm256_cvtepi8_epi16(scales);
                const __m256i correction = _mm256_slli_epi32(
                    _mm256_madd_epi16(activation_sums, correction_scales), 5);
                integer_sum = _mm256_sub_epi32(integer_sum, correction);

                __m256 accum = _mm256_loadu_ps(accumulators[token].data());
                const float combined_scale = activation.scale * weight_scale;
                accum = _mm256_fmadd_ps(
                    _mm256_set1_ps(combined_scale),
                    _mm256_cvtepi32_ps(integer_sum), accum);
                _mm256_storeu_ps(accumulators[token].data(), accum);
            }
        }

        for (std::size_t token = 0; token < batch_size; ++token) {
            output[row * batch_size + token] = horizontal_sum_8(
                _mm256_loadu_ps(accumulators[token].data()));
        }
    }
}

} // namespace

void ggml_q6_k_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    validate_q6k_matvec(encoded, rows, columns, input, output);
    const auto activations = quantize_q8k(input);

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    if (operations >= 750'000U && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q6k_rows_q8k(encoded, columns, activations, output, begin, end);
        });
        return;
    }

    q6k_rows_q8k(encoded, columns, activations, output, 0, rows);
}


void ggml_q6_k_matmul_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    if (batch_size == 0 || columns == 0 || columns % 256U != 0U
        || rows == 0 || columns > std::numeric_limits<std::size_t>::max() / batch_size
        || rows > std::numeric_limits<std::size_t>::max() / batch_size
        || input.size() != columns * batch_size
        || output.size() != rows * batch_size) {
        throw std::invalid_argument("Q6_K batched matrix dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(14, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q6_K batched matrix payload size does not match its dimensions.");
    }

    const auto blocks_per_row = columns / 256U;
    if (batch_size > std::numeric_limits<std::size_t>::max() / blocks_per_row) {
        throw std::invalid_argument("Q6_K activation batch size overflows size_t.");
    }
    std::vector<QuantizedQ8KBlock> activations(batch_size * blocks_per_row);
    std::vector<float> activation_column(columns);
    for (std::size_t token = 0; token < batch_size; ++token) {
        for (std::size_t feature = 0; feature < columns; ++feature) {
            const float value = input[feature * batch_size + token];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Q6_K batched input contains a non-finite activation.");
            }
            activation_column[feature] = value;
        }
        const auto packed = quantize_q8k(activation_column);
        // The batched Q6_K kernel walks weight blocks first, then prompt
        // tokens. Store activations in that same order for contiguous reads
        // across tokens inside each weight block.
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            activations[block * batch_size + token] = packed[block];
        }
    }

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    if (operations >= 750'000U && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q6k_rows_q8k_batched(encoded, columns, activations, batch_size, output, begin, end);
        });
        return;
    }

    q6k_rows_q8k_batched(encoded, columns, activations, batch_size, output, 0, rows);
}


} // namespace inference
