#include "inference/model/dequantize.hpp"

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

std::uint8_t q8_u8(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return std::to_integer<std::uint8_t>(bytes[offset]);
}

std::uint16_t q8_u16(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return static_cast<std::uint16_t>(q8_u8(bytes, offset))
        | static_cast<std::uint16_t>(static_cast<std::uint16_t>(q8_u8(bytes, offset + 1)) << 8U);
}

float q8_half_to_float(std::uint16_t half) noexcept {
    // Runtime dispatch ensures F16C is available before this quantized kernel
    // is called; one instruction replaces the branch-heavy software half decode.
    const __m128i packed = _mm_cvtsi32_si128(static_cast<int>(half));
    return _mm_cvtss_f32(_mm_cvtph_ps(packed));
}

void validate_q8_matvec(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    if (rows == 0 || columns == 0 || columns % 32U != 0U
        || input.size() != columns || output.size() != rows
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q8_0 matrix-vector dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(8, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q8_0 matrix-vector payload size does not match its dimensions.");
    }
    for (const float value : input) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Q8_0 matrix-vector input contains a non-finite activation.");
        }
    }
}

struct QuantizedQ8ActivationBlock {
    float scale{0.0F};
    std::array<std::int8_t, 32> values{};
};

QuantizedQ8ActivationBlock quantize_q8_activation_block(
    std::span<const float> source) {
    constexpr std::size_t block_elements = 32U;
    if (source.size() != block_elements) {
        throw std::invalid_argument("Q8_0 activation block must contain exactly 32 values.");
    }
    QuantizedQ8ActivationBlock block;
    float maximum = 0.0F;
    for (const float value : source) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Q8_0 activation contains a non-finite value.");
        }
        maximum = std::max(maximum, std::abs(value));
    }
    if (maximum == 0.0F) return block;

    const float inverse_scale = 127.0F / maximum;
    block.scale = 1.0F / inverse_scale;
    for (std::size_t i = 0; i < block_elements; ++i) {
        const int quantized = std::clamp(
            static_cast<int>(std::nearbyint(source[i] * inverse_scale)), -127, 127);
        block.values[i] = static_cast<std::int8_t>(quantized);
    }
    return block;
}

std::vector<QuantizedQ8ActivationBlock> quantize_q8_activations(
    std::span<const float> input) {
    constexpr std::size_t block_elements = 32U;
    if (input.empty() || input.size() % block_elements != 0U) {
        throw std::invalid_argument("Q8_0 activation input must contain complete 32-value blocks.");
    }
    std::vector<QuantizedQ8ActivationBlock> blocks(input.size() / block_elements);
    for (std::size_t block_index = 0; block_index < blocks.size(); ++block_index) {
        auto& block = blocks[block_index];
        const auto source = input.subspan(block_index * block_elements, block_elements);
        block = quantize_q8_activation_block(source);
    }
    return blocks;
}

inline float horizontal_sum_8(__m256 values) noexcept {
    __m128 sum = _mm_add_ps(
        _mm256_castps256_ps128(values),
        _mm256_extractf128_ps(values, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
    return _mm_cvtss_f32(sum);
}

__m256i q8_integer_dot_lanes_32(
    __m256i weight,
    const QuantizedQ8ActivationBlock& activation) noexcept {
    const __m256i input = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(activation.values.data()));

    // AVX2 VPMADDUBSW performs 32 signed-byte products in one instruction.
    // Q8_0 weights may contain -128, so take the absolute weight as an
    // unsigned byte (0..128) and apply each weight's sign to its activation.
    // Q8 activations are clamped to [-127, 127], keeping every two-product
    // signed 16-bit subtotal inside [-32512, 32512] without saturation.
    const __m256i absolute_weight = _mm256_sign_epi8(weight, weight);
    const __m256i signed_input = _mm256_sign_epi8(input, weight);
    const __m256i pair_products =
        _mm256_maddubs_epi16(absolute_weight, signed_input);
    return _mm256_madd_epi16(pair_products, _mm256_set1_epi16(1));
}

__m256i q8_integer_dot_lanes_32(
    std::span<const std::byte> weight_quantized,
    const QuantizedQ8ActivationBlock& activation) noexcept {
    const __m256i weight = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(weight_quantized.data()));
    return q8_integer_dot_lanes_32(weight, activation);
}

void q8_rows(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8ActivationBlock> activations,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 32U;
    constexpr std::size_t block_bytes = 34U;
    const auto row_bytes = *ggml_storage_size_bytes(8, columns);

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * row_bytes, row_bytes);
        __m256 accumulated_lanes = _mm256_setzero_ps();
        for (std::size_t block = 0; block < columns / block_elements; ++block) {
            const auto packed = row_data.subspan(block * block_bytes, block_bytes);
            const auto& activation = activations[block];
            if (activation.scale == 0.0F) continue;
            const float weight_scale = q8_half_to_float(q8_u16(packed, 0));
            const __m256i dot_lanes =
                q8_integer_dot_lanes_32(packed.subspan(2U, 32U), activation);
            accumulated_lanes = _mm256_fmadd_ps(
                _mm256_set1_ps(weight_scale * activation.scale),
                _mm256_cvtepi32_ps(dot_lanes), accumulated_lanes);
        }
        output[row] = horizontal_sum_8(accumulated_lanes);
    }
}


QuantizedQ8ActivationBlock quantize_q8_activation_block_avx2(
    std::span<const float> source) {
    constexpr std::size_t block_elements = 32U;
    if (source.size() != block_elements) {
        throw std::invalid_argument("Q8_0 activation block must contain exactly 32 values.");
    }

    QuantizedQ8ActivationBlock block;
    const __m256 sign_mask = _mm256_set1_ps(-0.0F);
    const __m256 finite_limit = _mm256_set1_ps(std::numeric_limits<float>::max());
    __m256 maximum_lanes = _mm256_setzero_ps();

    for (std::size_t i = 0; i < block_elements; i += 8U) {
        const __m256 values = _mm256_loadu_ps(source.data() + i);
        const __m256 absolute_values = _mm256_andnot_ps(sign_mask, values);
        const __m256 finite = _mm256_cmp_ps(
            absolute_values, finite_limit, _CMP_LE_OQ);
        if (_mm256_movemask_ps(finite) != 0xff) {
            throw std::invalid_argument(
                "Q8_0 activation contains a non-finite value.");
        }
        maximum_lanes = _mm256_max_ps(maximum_lanes, absolute_values);
    }

    alignas(32) float lane_maxima[8];
    _mm256_store_ps(lane_maxima, maximum_lanes);
    const float maximum = *std::max_element(
        std::begin(lane_maxima), std::end(lane_maxima));
    if (maximum == 0.0F) return block;

    const float inverse_scale = 127.0F / maximum;
    block.scale = 1.0F / inverse_scale;
    const __m256 inverse_scale_lanes = _mm256_set1_ps(inverse_scale);
    const __m256i minimum_quant = _mm256_set1_epi32(-127);
    const __m256i maximum_quant = _mm256_set1_epi32(127);
    const __m128i zero = _mm_setzero_si128();

    for (std::size_t i = 0; i < block_elements; i += 16U) {
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(
            _mm256_loadu_ps(source.data() + i), inverse_scale_lanes));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(
            _mm256_loadu_ps(source.data() + i + 8U), inverse_scale_lanes));
        q0 = _mm256_min_epi32(_mm256_max_epi32(q0, minimum_quant), maximum_quant);
        q1 = _mm256_min_epi32(_mm256_max_epi32(q1, minimum_quant), maximum_quant);

        const __m128i q16_0 = _mm_packs_epi32(
            _mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        const __m128i q16_1 = _mm_packs_epi32(
            _mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
        const __m128i q8_0 = _mm_packs_epi16(q16_0, zero);
        const __m128i q8_1 = _mm_packs_epi16(q16_1, zero);
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(block.values.data() + i),
            _mm_unpacklo_epi64(q8_0, q8_1));
    }
    return block;
}

void transpose_feature_major_x4_q8_0(
    std::span<const float> input,
    std::size_t batch_size,
    std::size_t token_start,
    std::size_t feature_start,
    float* token_major) noexcept {
    // Transpose four adjacent tokens from feature-major [feature, token]
    // storage into four contiguous 32-value Q8_0 rows.
    for (std::size_t feature = 0; feature < 32U; feature += 4U) {
        __m128 row0 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 0U) * batch_size + token_start);
        __m128 row1 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 1U) * batch_size + token_start);
        __m128 row2 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 2U) * batch_size + token_start);
        __m128 row3 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 3U) * batch_size + token_start);
        _MM_TRANSPOSE4_PS(row0, row1, row2, row3);
        _mm_storeu_ps(token_major + 0U * 32U + feature, row0);
        _mm_storeu_ps(token_major + 1U * 32U + feature, row1);
        _mm_storeu_ps(token_major + 2U * 32U + feature, row2);
        _mm_storeu_ps(token_major + 3U * 32U + feature, row3);
    }
}

std::vector<QuantizedQ8ActivationBlock> quantize_q8_activations_batched(
    std::span<const float> input,
    std::size_t columns,
    std::size_t batch_size) {
    if (columns == 0 || columns % 32U != 0U || batch_size == 0
        || columns > std::numeric_limits<std::size_t>::max() / batch_size
        || input.size() != columns * batch_size) {
        throw std::invalid_argument("Q8_0 batched activation dimensions are invalid.");
    }
    const auto blocks_per_token = columns / 32U;
    if (batch_size > std::numeric_limits<std::size_t>::max() / blocks_per_token) {
        throw std::invalid_argument("Q8_0 activation block count overflows size_t.");
    }

    std::vector<QuantizedQ8ActivationBlock> activations(
        batch_size * blocks_per_token);
    alignas(32) std::array<float, 4U * 32U> token_major{};

    // Gather four tokens at a time with an AVX/SSE transpose, then quantize
    // each 32-value block using vector max, rounding, clamping, and packing.
    // This avoids scalar feature-stride gathers and scalar quantization loops
    // across every activation block in long prefill batches.
    for (std::size_t token_start = 0; token_start < batch_size; token_start += 4U) {
        const std::size_t actual_tokens =
            std::min<std::size_t>(4U, batch_size - token_start);
        for (std::size_t block = 0; block < blocks_per_token; ++block) {
            const std::size_t feature_start = block * 32U;
            if (actual_tokens == 4U) {
                transpose_feature_major_x4_q8_0(
                    input, batch_size, token_start, feature_start,
                    token_major.data());
            } else {
                for (std::size_t token = 0; token < actual_tokens; ++token) {
                    float* row = token_major.data() + token * 32U;
                    for (std::size_t feature = 0; feature < 32U; ++feature) {
                        row[feature] =
                            input[(feature_start + feature) * batch_size
                                + token_start + token];
                    }
                }
            }

            for (std::size_t token = 0; token < actual_tokens; ++token) {
                activations[(token_start + token) * blocks_per_token + block] =
                    quantize_q8_activation_block_avx2(
                        std::span<const float>(
                            token_major.data() + token * 32U, 32U));
            }
        }
    }
    return activations;
}
void q8_rows_batched(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8ActivationBlock> activations,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 32U;
    constexpr std::size_t block_bytes = 34U;
    constexpr std::size_t token_tile = 4U;
    const auto weight_row_bytes = *ggml_storage_size_bytes(8, columns);
    const auto blocks_per_token = columns / block_elements;

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * weight_row_bytes, weight_row_bytes);

        // Keep four independent token accumulators in registers while streaming
        // the row's Q8_0 blocks. The former token-wide scratch array performed
        // one 32-byte load and store per token for every K block; for long
        // prompts that created gigabytes of avoidable accumulator traffic.
        // Four tokens match the activation packer's transpose tile and fit
        // comfortably in the AVX2 register file alongside the dot temporaries.
        for (std::size_t token_start = 0; token_start < batch_size;
             token_start += token_tile) {
            const std::size_t actual_tokens =
                std::min(token_tile, batch_size - token_start);
            __m256 accumulated0 = _mm256_setzero_ps();
            __m256 accumulated1 = _mm256_setzero_ps();
            __m256 accumulated2 = _mm256_setzero_ps();
            __m256 accumulated3 = _mm256_setzero_ps();

            for (std::size_t block = 0; block < blocks_per_token; ++block) {
                const auto packed = row_data.subspan(block * block_bytes, block_bytes);
                const float weight_scale = q8_half_to_float(q8_u16(packed, 0U));
                const auto weight_values = packed.subspan(2U, block_elements);
                const __m256i weight_vector = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(weight_values.data()));
                const std::size_t activation_base =
                    token_start * blocks_per_token + block;

                if (actual_tokens > 0U) {
                    const auto& activation = activations[activation_base];
                    if (activation.scale != 0.0F) {
                        const __m256i dot_lanes =
                            q8_integer_dot_lanes_32(weight_vector, activation);
                        accumulated0 = _mm256_fmadd_ps(
                            _mm256_set1_ps(weight_scale * activation.scale),
                            _mm256_cvtepi32_ps(dot_lanes), accumulated0);
                    }
                }
                if (actual_tokens > 1U) {
                    const auto& activation =
                        activations[activation_base + blocks_per_token];
                    if (activation.scale != 0.0F) {
                        const __m256i dot_lanes =
                            q8_integer_dot_lanes_32(weight_vector, activation);
                        accumulated1 = _mm256_fmadd_ps(
                            _mm256_set1_ps(weight_scale * activation.scale),
                            _mm256_cvtepi32_ps(dot_lanes), accumulated1);
                    }
                }
                if (actual_tokens > 2U) {
                    const auto& activation =
                        activations[activation_base + 2U * blocks_per_token];
                    if (activation.scale != 0.0F) {
                        const __m256i dot_lanes =
                            q8_integer_dot_lanes_32(weight_vector, activation);
                        accumulated2 = _mm256_fmadd_ps(
                            _mm256_set1_ps(weight_scale * activation.scale),
                            _mm256_cvtepi32_ps(dot_lanes), accumulated2);
                    }
                }
                if (actual_tokens > 3U) {
                    const auto& activation =
                        activations[activation_base + 3U * blocks_per_token];
                    if (activation.scale != 0.0F) {
                        const __m256i dot_lanes =
                            q8_integer_dot_lanes_32(weight_vector, activation);
                        accumulated3 = _mm256_fmadd_ps(
                            _mm256_set1_ps(weight_scale * activation.scale),
                            _mm256_cvtepi32_ps(dot_lanes), accumulated3);
                    }
                }
            }

            output[row * batch_size + token_start] =
                horizontal_sum_8(accumulated0);
            if (actual_tokens > 1U) {
                output[row * batch_size + token_start + 1U] =
                    horizontal_sum_8(accumulated1);
            }
            if (actual_tokens > 2U) {
                output[row * batch_size + token_start + 2U] =
                    horizontal_sum_8(accumulated2);
            }
            if (actual_tokens > 3U) {
                output[row * batch_size + token_start + 3U] =
                    horizontal_sum_8(accumulated3);
            }
        }
    }
}
} // namespace

void ggml_q8_0_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    validate_q8_matvec(encoded, rows, columns, input, output);
    const auto activations = quantize_q8_activations(input);

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    if (operations >= 750'000U && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q8_rows(encoded, columns, activations, output, begin, end);
        });
        return;
    }

    q8_rows(encoded, columns, activations, output, 0, rows);
}


void ggml_q8_0_matmul_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    if (rows == 0 || columns == 0 || columns % 32U != 0U || batch_size == 0
        || rows > std::numeric_limits<std::size_t>::max() / columns
        || columns > std::numeric_limits<std::size_t>::max() / batch_size
        || rows > std::numeric_limits<std::size_t>::max() / batch_size
        || input.size() != columns * batch_size
        || output.size() != rows * batch_size) {
        throw std::invalid_argument("Q8_0 batched matrix dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(8, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q8_0 batched matrix payload size does not match its dimensions.");
    }
    const auto activations = quantize_q8_activations_batched(input, columns, batch_size);

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    // SSM output projections are often just under 2.5M weights. Running
    // these through the four persistent workers avoids a serial bottleneck.
    constexpr std::size_t parallel_threshold = 750'000U;
    if (operations >= parallel_threshold && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q8_rows_batched(encoded, columns, activations, batch_size, output, begin, end);
        });
        return;
    }

    q8_rows_batched(encoded, columns, activations, batch_size, output, 0, rows);
}


namespace {
constexpr std::size_t q4_0_block_elements = 32U;
constexpr std::size_t q4_0_block_bytes = 18U;

__m256i q4_0_unpack_weight_vector(const std::byte* packed_quants) noexcept {
    alignas(32) std::array<std::int8_t, q4_0_block_elements> unpacked{};
    for (std::size_t i = 0; i < 16U; ++i) {
        const auto packed = std::to_integer<std::uint8_t>(packed_quants[i]);
        unpacked[i] = static_cast<std::int8_t>(static_cast<int>(packed & 0x0fU) - 8);
        unpacked[i + 16U] = static_cast<std::int8_t>(static_cast<int>(packed >> 4U) - 8);
    }
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(unpacked.data()));
}

void q4_0_rows(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8ActivationBlock> activations,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    const auto row_bytes = *ggml_storage_size_bytes(2U, columns);
    const auto blocks_per_row = columns / q4_0_block_elements;
    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * row_bytes, row_bytes);
        __m256 accumulated = _mm256_setzero_ps();
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            const auto packed = row_data.subspan(block * q4_0_block_bytes, q4_0_block_bytes);
            const auto& activation = activations[block];
            if (activation.scale == 0.0F) continue;
            const float weight_scale = q8_half_to_float(q8_u16(packed, 0U));
            if (weight_scale == 0.0F) continue;
            const __m256i weight = q4_0_unpack_weight_vector(packed.data() + 2U);
            const __m256i dot = q8_integer_dot_lanes_32(weight, activation);
            accumulated = _mm256_fmadd_ps(
                _mm256_set1_ps(weight_scale * activation.scale),
                _mm256_cvtepi32_ps(dot), accumulated);
        }
        output[row] = horizontal_sum_8(accumulated);
    }
}

void q4_0_rows_batched(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8ActivationBlock> activations,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t token_tile = 4U;
    const auto row_bytes = *ggml_storage_size_bytes(2U, columns);
    const auto blocks_per_token = columns / q4_0_block_elements;
    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * row_bytes, row_bytes);
        for (std::size_t token_start = 0; token_start < batch_size;
             token_start += token_tile) {
            const auto actual_tokens = std::min(token_tile, batch_size - token_start);
            __m256 accumulated0 = _mm256_setzero_ps();
            __m256 accumulated1 = _mm256_setzero_ps();
            __m256 accumulated2 = _mm256_setzero_ps();
            __m256 accumulated3 = _mm256_setzero_ps();

            for (std::size_t block = 0; block < blocks_per_token; ++block) {
                const auto packed = row_data.subspan(block * q4_0_block_bytes, q4_0_block_bytes);
                const float weight_scale = q8_half_to_float(q8_u16(packed, 0U));
                if (weight_scale == 0.0F) continue;
                const __m256i weight = q4_0_unpack_weight_vector(packed.data() + 2U);
                const std::size_t activation_base =
                    token_start * blocks_per_token + block;

                if (actual_tokens > 0U) {
                    const auto& activation = activations[activation_base];
                    if (activation.scale != 0.0F) {
                        const __m256i dot = q8_integer_dot_lanes_32(weight, activation);
                        accumulated0 = _mm256_fmadd_ps(
                            _mm256_set1_ps(weight_scale * activation.scale),
                            _mm256_cvtepi32_ps(dot), accumulated0);
                    }
                }
                if (actual_tokens > 1U) {
                    const auto& activation = activations[activation_base + blocks_per_token];
                    if (activation.scale != 0.0F) {
                        const __m256i dot = q8_integer_dot_lanes_32(weight, activation);
                        accumulated1 = _mm256_fmadd_ps(
                            _mm256_set1_ps(weight_scale * activation.scale),
                            _mm256_cvtepi32_ps(dot), accumulated1);
                    }
                }
                if (actual_tokens > 2U) {
                    const auto& activation = activations[activation_base + 2U * blocks_per_token];
                    if (activation.scale != 0.0F) {
                        const __m256i dot = q8_integer_dot_lanes_32(weight, activation);
                        accumulated2 = _mm256_fmadd_ps(
                            _mm256_set1_ps(weight_scale * activation.scale),
                            _mm256_cvtepi32_ps(dot), accumulated2);
                    }
                }
                if (actual_tokens > 3U) {
                    const auto& activation = activations[activation_base + 3U * blocks_per_token];
                    if (activation.scale != 0.0F) {
                        const __m256i dot = q8_integer_dot_lanes_32(weight, activation);
                        accumulated3 = _mm256_fmadd_ps(
                            _mm256_set1_ps(weight_scale * activation.scale),
                            _mm256_cvtepi32_ps(dot), accumulated3);
                    }
                }
            }

            output[row * batch_size + token_start] = horizontal_sum_8(accumulated0);
            if (actual_tokens > 1U) {
                output[row * batch_size + token_start + 1U] = horizontal_sum_8(accumulated1);
            }
            if (actual_tokens > 2U) {
                output[row * batch_size + token_start + 2U] = horizontal_sum_8(accumulated2);
            }
            if (actual_tokens > 3U) {
                output[row * batch_size + token_start + 3U] = horizontal_sum_8(accumulated3);
            }
        }
    }
}

void validate_q4_0_matrix(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::size_t batch_size,
    std::span<const float> input,
    std::span<float> output) {
    if (rows == 0U || columns == 0U || columns % q4_0_block_elements != 0U
        || batch_size == 0U
        || rows > std::numeric_limits<std::size_t>::max() / columns
        || columns > std::numeric_limits<std::size_t>::max() / batch_size
        || rows > std::numeric_limits<std::size_t>::max() / batch_size
        || input.size() != columns * batch_size
        || output.size() != rows * batch_size) {
        throw std::invalid_argument("Q4_0 matrix dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(2U, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q4_0 matrix payload size does not match its dimensions.");
    }
}
} // namespace

void ggml_q4_0_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    validate_q4_0_matrix(encoded, rows, columns, 1U, input, output);
    const auto activations = quantize_q8_activations(input);
    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    if (operations >= 750'000U && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q4_0_rows(encoded, columns, activations, output, begin, end);
        });
        return;
    }
    q4_0_rows(encoded, columns, activations, output, 0U, rows);
}

void ggml_q4_0_matmul_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    validate_q4_0_matrix(encoded, rows, columns, batch_size, input, output);
    const auto activations = quantize_q8_activations_batched(input, columns, batch_size);
    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    constexpr std::size_t parallel_threshold = 750'000U;
    if (operations >= parallel_threshold && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q4_0_rows_batched(encoded, columns, activations, batch_size, output, begin, end);
        });
        return;
    }
    q4_0_rows_batched(encoded, columns, activations, batch_size, output, 0U, rows);
}


} // namespace inference
