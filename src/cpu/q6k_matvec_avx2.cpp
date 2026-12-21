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
    const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000U) << 16U;
    const std::uint32_t exponent = (half >> 10U) & 0x1fU;
    std::uint32_t mantissa = half & 0x03ffU;
    std::uint32_t bits = sign;
    if (exponent == 0U) {
        if (mantissa == 0U) return std::bit_cast<float>(bits);
        int unbiased_exponent = -14;
        while ((mantissa & 0x0400U) == 0U) {
            mantissa <<= 1U;
            --unbiased_exponent;
        }
        mantissa &= 0x03ffU;
        bits |= (static_cast<std::uint32_t>(unbiased_exponent + 127) << 23U)
            | (mantissa << 13U);
    } else if (exponent == 0x1fU) {
        bits |= 0x7f800000U | (mantissa << 13U);
    } else {
        bits |= ((exponent + 112U) << 23U) | (mantissa << 13U);
    }
    return std::bit_cast<float>(bits);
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
    const auto first = static_cast<char>(pair_index * 2);
    const auto second = static_cast<char>(pair_index * 2 + 1);
    const __m128i mask = _mm_setr_epi8(
        first, first, first, first, first, first, first, first,
        second, second, second, second, second, second, second, second);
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

            const auto* ql = reinterpret_cast<const __m256i*>(packed.data());
            const auto* qh = reinterpret_cast<const __m256i*>(packed.data() + 128U);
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
            const __m256 scaled_sum = _mm256_mul_ps(
                _mm256_cvtepi32_ps(integer_sum), _mm256_set1_ps(combined_scale));
            accumulator = _mm256_add_ps(accumulator, scaled_sum);
        }

        output[row] = horizontal_sum_8(accumulator);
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
    if (operations >= 2'500'000U && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q6k_rows_q8k(encoded, columns, activations, output, begin, end);
        });
        return;
    }

    q6k_rows_q8k(encoded, columns, activations, output, 0, rows);
}

} // namespace inference
