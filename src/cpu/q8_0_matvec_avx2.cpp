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
    std::span<const std::byte> weight_quantized,
    const QuantizedQ8ActivationBlock& activation) noexcept {
    const __m256i weight = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(weight_quantized.data()));
    const __m256i input = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(activation.values.data()));

    const __m128i weight_low_bytes = _mm256_castsi256_si128(weight);
    const __m128i weight_high_bytes = _mm256_extracti128_si256(weight, 1);
    const __m128i input_low_bytes = _mm256_castsi256_si128(input);
    const __m128i input_high_bytes = _mm256_extracti128_si256(input, 1);

    const __m256i weight_low = _mm256_cvtepi8_epi16(weight_low_bytes);
    const __m256i weight_high = _mm256_cvtepi8_epi16(weight_high_bytes);
    const __m256i input_low = _mm256_cvtepi8_epi16(input_low_bytes);
    const __m256i input_high = _mm256_cvtepi8_epi16(input_high_bytes);

    const __m256i dot_low = _mm256_madd_epi16(weight_low, input_low);
    const __m256i dot_high = _mm256_madd_epi16(weight_high, input_high);
    return _mm256_add_epi32(dot_low, dot_high);
}

float q8_integer_dot_32(
    std::span<const std::byte> weight_quantized,
    const QuantizedQ8ActivationBlock& activation) noexcept {
    return horizontal_sum_8(_mm256_cvtepi32_ps(
        q8_integer_dot_lanes_32(weight_quantized, activation)));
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
            const __m256 scaled_dot = _mm256_mul_ps(
                _mm256_cvtepi32_ps(dot_lanes),
                _mm256_set1_ps(weight_scale * activation.scale));
            accumulated_lanes = _mm256_add_ps(accumulated_lanes, scaled_dot);
        }
        output[row] = horizontal_sum_8(accumulated_lanes);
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
    std::vector<QuantizedQ8ActivationBlock> activations(batch_size * blocks_per_token);
    std::array<float, 32> activation_block{};
    for (std::size_t token = 0; token < batch_size; ++token) {
        for (std::size_t block = 0; block < blocks_per_token; ++block) {
            const auto feature_offset = block * 32U;
            for (std::size_t i = 0; i < 32U; ++i) {
                const float value = input[(feature_offset + i) * batch_size + token];
                if (!std::isfinite(value)) {
                    throw std::invalid_argument("Q8_0 batched activation contains a non-finite value.");
                }
                activation_block[i] = value;
            }
            activations[token * blocks_per_token + block] =
                quantize_q8_activation_block(activation_block);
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
    const auto weight_row_bytes = *ggml_storage_size_bytes(8, columns);
    const auto blocks_per_token = columns / block_elements;
    std::vector<std::array<float, 8>> dot_accumulators(batch_size);

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * weight_row_bytes, weight_row_bytes);
        for (auto& lanes : dot_accumulators) lanes.fill(0.0F);

        // Read each compressed weight block once, then reuse it across all
        // prompt tokens rather than decoding the same Q8_0 block per token.
        for (std::size_t block = 0; block < blocks_per_token; ++block) {
            const auto packed = row_data.subspan(block * block_bytes, block_bytes);
            const float weight_scale = q8_half_to_float(q8_u16(packed, 0U));
            const auto weight_values = packed.subspan(2U, 32U);
            for (std::size_t token = 0; token < batch_size; ++token) {
                const auto& activation = activations[token * blocks_per_token + block];
                if (activation.scale == 0.0F) continue;
                const __m256i dot_lanes =
                    q8_integer_dot_lanes_32(weight_values, activation);
                const __m256 scaled_dot = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(dot_lanes),
                    _mm256_set1_ps(weight_scale * activation.scale));
                __m256 accumulated = _mm256_loadu_ps(dot_accumulators[token].data());
                accumulated = _mm256_add_ps(accumulated, scaled_dot);
                _mm256_storeu_ps(dot_accumulators[token].data(), accumulated);
            }
        }

        for (std::size_t token = 0; token < batch_size; ++token) {
            output[row * batch_size + token] =
                horizontal_sum_8(_mm256_loadu_ps(dot_accumulators[token].data()));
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


} // namespace inference
