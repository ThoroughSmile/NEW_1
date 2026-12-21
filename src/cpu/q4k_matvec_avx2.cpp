#include "inference/model/dequantize.hpp"

#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <bit>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace inference {
namespace {

std::uint8_t q4_u8(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return std::to_integer<std::uint8_t>(bytes[offset]);
}

std::uint16_t q4_u16(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return static_cast<std::uint16_t>(q4_u8(bytes, offset))
        | static_cast<std::uint16_t>(static_cast<std::uint16_t>(q4_u8(bytes, offset + 1)) << 8U);
}

float q4_half_to_float(std::uint16_t half) noexcept {
    // Runtime dispatch ensures F16C is available before this quantized kernel
    // is called; one instruction replaces the branch-heavy software half decode.
    const __m128i packed = _mm_cvtsi32_si128(static_cast<int>(half));
    return _mm_cvtss_f32(_mm_cvtph_ps(packed));
}

inline std::pair<float, float> q4_half_pair_to_float(
    std::span<const std::byte> bytes) noexcept {
    const std::uint32_t packed =
        static_cast<std::uint32_t>(q4_u16(bytes, 0U))
        | (static_cast<std::uint32_t>(q4_u16(bytes, 2U)) << 16U);
    const __m128 converted = _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(packed)));
    const __m128 second = _mm_shuffle_ps(converted, converted, _MM_SHUFFLE(1, 1, 1, 1));
    return {_mm_cvtss_f32(converted), _mm_cvtss_f32(second)};
}

void q4_get_scale_min(
    int index, std::span<const std::byte> q,
    std::uint8_t& scale, std::uint8_t& minimum) noexcept {
    if (index < 4) {
        scale = static_cast<std::uint8_t>(q4_u8(q, static_cast<std::size_t>(index)) & 63U);
        minimum = static_cast<std::uint8_t>(q4_u8(q, static_cast<std::size_t>(index + 4)) & 63U);
    } else {
        scale = static_cast<std::uint8_t>(
            (q4_u8(q, static_cast<std::size_t>(index + 4)) & 0x0fU)
            | ((q4_u8(q, static_cast<std::size_t>(index - 4)) >> 6U) << 4U));
        minimum = static_cast<std::uint8_t>(
            (q4_u8(q, static_cast<std::size_t>(index + 4)) >> 4U)
            | ((q4_u8(q, static_cast<std::size_t>(index)) >> 6U) << 4U));
    }
}

void validate_q4k_matvec(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    if (rows == 0 || columns == 0 || columns % 256U != 0U
        || input.size() != columns || output.size() != rows
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q4_K matrix-vector dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(12, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q4_K matrix-vector payload size does not match its dimensions.");
    }
}

void q4k_rows(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256;
    constexpr std::size_t block_bytes = 144;
    const auto row_bytes = *ggml_storage_size_bytes(12, columns);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * row_bytes, row_bytes);
        __m256 sum_low_even = _mm256_setzero_ps();
        __m256 sum_low_odd = _mm256_setzero_ps();
        __m256 sum_high_even = _mm256_setzero_ps();
        __m256 sum_high_odd = _mm256_setzero_ps();

        for (std::size_t block = 0; block < columns / block_elements; ++block) {
            const auto packed = row_data.subspan(block * block_bytes, block_bytes);
            const float d = q4_half_to_float(q4_u16(packed, 0));
            const float dmin = q4_half_to_float(q4_u16(packed, 2));
            const auto scales = packed.subspan(4, 12);
            const auto quants = packed.subspan(16, 128);
            const auto activation_base = block * block_elements;

            int scale_index = 0;
            std::size_t output_offset = 0;
            for (std::size_t chunk = 0; chunk < block_elements; chunk += 64) {
                const bool odd_chunk = ((chunk / 64U) & 1U) != 0U;
                __m256& active_low = odd_chunk ? sum_low_odd : sum_low_even;
                __m256& active_high = odd_chunk ? sum_high_odd : sum_high_even;
                std::uint8_t scale = 0, minimum = 0;
                q4_get_scale_min(scale_index, scales, scale, minimum);
                const __m256 d1 = _mm256_set1_ps(d * static_cast<float>(scale));
                const __m256 m1 = _mm256_set1_ps(dmin * static_cast<float>(minimum));
                q4_get_scale_min(scale_index + 1, scales, scale, minimum);
                const __m256 d2 = _mm256_set1_ps(d * static_cast<float>(scale));
                const __m256 m2 = _mm256_set1_ps(dmin * static_cast<float>(minimum));

                const auto quant_offset = chunk / 2;
                __m256 low_dot = _mm256_setzero_ps();
                __m256 low_activation_sum = _mm256_setzero_ps();
                __m256 high_dot = _mm256_setzero_ps();
                __m256 high_activation_sum = _mm256_setzero_ps();
                for (std::size_t i = 0; i < 32; i += 8) {
                    const auto* qptr = reinterpret_cast<const __m128i*>(
                        quants.data() + quant_offset + i);
                    const __m128i qbytes = _mm_loadl_epi64(qptr);
                    const __m128i qlow = _mm_and_si128(qbytes, nibble_mask);
                    const __m128i qhigh = _mm_and_si128(_mm_srli_epi16(qbytes, 4), nibble_mask);
                    const __m256 qlow_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qlow));
                    const __m256 qhigh_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qhigh));
                    const __m256 xlow = _mm256_loadu_ps(
                        input.data() + activation_base + output_offset + i);
                    const __m256 xhigh = _mm256_loadu_ps(
                        input.data() + activation_base + output_offset + 32 + i);
                    low_dot = _mm256_fmadd_ps(qlow_f, xlow, low_dot);
                    low_activation_sum = _mm256_add_ps(low_activation_sum, xlow);
                    high_dot = _mm256_fmadd_ps(qhigh_f, xhigh, high_dot);
                    high_activation_sum = _mm256_add_ps(high_activation_sum, xhigh);
                }
                active_low = _mm256_fnmadd_ps(
                    low_activation_sum, m1,
                    _mm256_fmadd_ps(low_dot, d1, active_low));
                active_high = _mm256_fnmadd_ps(
                    high_activation_sum, m2,
                    _mm256_fmadd_ps(high_dot, d2, active_high));
                output_offset += 64;
                scale_index += 2;
            }
        }

        const __m256 sum_low = _mm256_add_ps(sum_low_even, sum_low_odd);
        const __m256 sum_high = _mm256_add_ps(sum_high_even, sum_high_odd);
        alignas(32) float low_lanes[8];
        alignas(32) float high_lanes[8];
        _mm256_store_ps(low_lanes, sum_low);
        _mm256_store_ps(high_lanes, sum_high);
        float total = 0.0F;
        for (std::size_t lane = 0; lane < 8; ++lane) {
            total += low_lanes[lane] + high_lanes[lane];
        }
        output[row] = total;
    }
}


struct QuantizedQ8KActivationBlock {
    float scale{0.0F};
    std::array<std::int8_t, 256> values{};
    std::array<std::int16_t, 16> sums{};
};

QuantizedQ8KActivationBlock quantize_q8k_activation_block(
    std::span<const float> source) {
    constexpr std::size_t block_elements = 256U;
    if (source.size() != block_elements) {
        throw std::invalid_argument("Q4_K Q8_K activation block must contain 256 values.");
    }
    QuantizedQ8KActivationBlock block;
    float signed_max = 0.0F;
    float absolute_max = 0.0F;
    for (const float value : source) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Q4_K activation contains a non-finite value.");
        }
        const float absolute = std::abs(value);
        if (absolute > absolute_max) {
            absolute_max = absolute;
            signed_max = value;
        }
    }
    if (absolute_max == 0.0F) return block;

    const float inverse_scale = -127.0F / signed_max;
    block.scale = 1.0F / inverse_scale;
    for (std::size_t i = 0; i < block_elements; ++i) {
        const int quantized = std::clamp(
            static_cast<int>(std::nearbyint(inverse_scale * source[i])), -127, 127);
        block.values[i] = static_cast<std::int8_t>(quantized);
        block.sums[i / 16U] = static_cast<std::int16_t>(
            static_cast<int>(block.sums[i / 16U]) + quantized);
    }
    return block;
}

std::vector<QuantizedQ8KActivationBlock> quantize_q8k_activations(
    std::span<const float> input) {
    constexpr std::size_t block_elements = 256U;
    if (input.empty() || input.size() % block_elements != 0U) {
        throw std::invalid_argument("Q4_K Q8_K activation input must contain complete 256-value blocks.");
    }
    std::vector<QuantizedQ8KActivationBlock> blocks(input.size() / block_elements);
    for (std::size_t block_index = 0; block_index < blocks.size(); ++block_index) {
        blocks[block_index] = quantize_q8k_activation_block(
            input.subspan(block_index * block_elements, block_elements));
    }
    return blocks;
}

inline int horizontal_sum_i32_8(__m256i values) noexcept {
    __m128i sum = _mm_add_epi32(
        _mm256_castsi256_si128(values), _mm256_extracti128_si256(values, 1));
    sum = _mm_hadd_epi32(sum, sum);
    sum = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(sum);
}

void q4k_unpack_pair_32(
    std::span<const std::byte> packed_quants,
    __m256i& low_nibble,
    __m256i& high_nibble) noexcept {
    const __m256i packed = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(packed_quants.data()));
    const __m256i mask = _mm256_set1_epi8(0x0f);
    low_nibble = _mm256_and_si256(packed, mask);
    high_nibble = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
}

void q4k_prepare_groups(
    std::span<const std::byte> quants,
    std::span<const std::byte> scales,
    std::array<__m256i, 8>& quantized_groups,
    std::array<int, 8>& group_scales,
    std::array<int, 8>& group_minimums) noexcept {
    for (std::size_t pair = 0; pair < 4U; ++pair) {
        q4k_unpack_pair_32(
            quants.subspan(pair * 32U, 32U),
            quantized_groups[pair * 2U],
            quantized_groups[pair * 2U + 1U]);
    }
    for (int group = 0; group < 8; ++group) {
        std::uint8_t scale = 0;
        std::uint8_t minimum = 0;
        q4_get_scale_min(group, scales, scale, minimum);
        const auto index = static_cast<std::size_t>(group);
        group_scales[index] = static_cast<int>(scale);
        group_minimums[index] = static_cast<int>(minimum);
    }
}

__m256i q4k_q8k_scaled_dot_lanes_32(
    __m256i quantized,
    const QuantizedQ8KActivationBlock& activation,
    std::size_t activation_offset,
    int group_scale) noexcept {
    const __m256i input = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(activation.values.data() + activation_offset));
    const __m256i paired_products = _mm256_maddubs_epi16(quantized, input);
    return _mm256_madd_epi16(
        paired_products, _mm256_set1_epi16(static_cast<short>(group_scale)));
}

inline float horizontal_sum_8(__m256 values) noexcept {
    __m128 sum = _mm_add_ps(
        _mm256_castps256_ps128(values), _mm256_extractf128_ps(values, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
    return _mm_cvtss_f32(sum);
}

void q4k_rows_q8k_batched(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8KActivationBlock> activations,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t block_bytes = 144U;
    const auto weight_row_bytes = *ggml_storage_size_bytes(12, columns);
    const auto blocks_per_row = columns / block_elements;
    std::vector<std::array<float, 8>> dot_accumulators(batch_size);
    std::vector<float> minimum_accumulators(batch_size);

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * weight_row_bytes, weight_row_bytes);
        for (auto& lanes : dot_accumulators) lanes.fill(0.0F);
        std::fill(minimum_accumulators.begin(), minimum_accumulators.end(), 0.0F);

        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const auto packed = row_data.subspan(block_index * block_bytes, block_bytes);
            const auto [d, dmin] = q4_half_pair_to_float(packed);
            const auto scales = packed.subspan(4U, 12U);
            const auto quants = packed.subspan(16U, 128U);

            // Reconstruct each Q4 group once per row/block. For each prompt
            // token, keep eight integer partial sums live across all groups
            // and perform one horizontal reduction for the full 256 weights.
            std::array<__m256i, 8> quantized_groups{};
            std::array<int, 8> group_scales{};
            std::array<int, 8> group_minimums{};
            q4k_prepare_groups(
                quants, scales, quantized_groups, group_scales, group_minimums);

            for (std::size_t token = 0; token < batch_size; ++token) {
                const auto& activation =
                    activations[token * blocks_per_row + block_index];
                if (activation.scale == 0.0F) continue;

                __m256i scaled_dot_lanes = _mm256_setzero_si256();
                std::int32_t minimum_correction = 0;
                for (int group = 0; group < 8; ++group) {
                    const auto group_index = static_cast<std::size_t>(group);
                    const std::size_t activation_offset = group_index * 32U;
                    const std::size_t sum_offset = group_index * 2U;
                    const __m256i dot_lanes = q4k_q8k_scaled_dot_lanes_32(
                        quantized_groups[group_index], activation, activation_offset,
                        group_scales[group_index]);
                    scaled_dot_lanes = _mm256_add_epi32(scaled_dot_lanes, dot_lanes);
                    const int activation_sum =
                        static_cast<int>(activation.sums[sum_offset])
                        + static_cast<int>(activation.sums[sum_offset + 1U]);
                    minimum_correction +=
                        group_minimums[group_index] * activation_sum;
                }

                __m256 accumulated = _mm256_loadu_ps(dot_accumulators[token].data());
                accumulated = _mm256_fmadd_ps(
                    _mm256_set1_ps(activation.scale * d),
                    _mm256_cvtepi32_ps(scaled_dot_lanes), accumulated);
                _mm256_storeu_ps(dot_accumulators[token].data(), accumulated);
                minimum_accumulators[token] +=
                    activation.scale * dmin * static_cast<float>(minimum_correction);
            }
        }

        for (std::size_t token = 0; token < batch_size; ++token) {
            const __m256 lanes = _mm256_loadu_ps(dot_accumulators[token].data());
            output[row * batch_size + token] =
                horizontal_sum_8(lanes) - minimum_accumulators[token];
        }
    }
}

void q4k_rows_q8k_single(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8KActivationBlock> activations,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t block_bytes = 144U;
    const auto weight_row_bytes = *ggml_storage_size_bytes(12, columns);
    const auto blocks_per_row = columns / block_elements;

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * weight_row_bytes, weight_row_bytes);
        __m256 accumulated_lanes = _mm256_setzero_ps();
        float minimum_total = 0.0F;
        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const auto& activation = activations[block_index];
            if (activation.scale == 0.0F) continue;
            const auto packed = row_data.subspan(block_index * block_bytes, block_bytes);
            const auto [d, dmin] = q4_half_pair_to_float(packed);
            const auto scales = packed.subspan(4U, 12U);
            const auto quants = packed.subspan(16U, 128U);

            // Unpack each low/high nibble pair and consume both groups
            // immediately, avoiding an eight-vector stack scratch array.
            __m256i scaled_dot_lanes = _mm256_setzero_si256();
            std::int32_t minimum_correction = 0;
            for (std::size_t pair = 0; pair < 4U; ++pair) {
                __m256i low_group;
                __m256i high_group;
                q4k_unpack_pair_32(
                    quants.subspan(pair * 32U, 32U), low_group, high_group);
                const std::size_t low_index = pair * 2U;
                const std::size_t high_index = low_index + 1U;
                std::uint8_t low_scale = 0, low_minimum = 0;
                std::uint8_t high_scale = 0, high_minimum = 0;
                q4_get_scale_min(static_cast<int>(low_index), scales, low_scale, low_minimum);
                q4_get_scale_min(static_cast<int>(high_index), scales, high_scale, high_minimum);

                const auto low_dot = q4k_q8k_scaled_dot_lanes_32(
                    low_group, activation, low_index * 32U, static_cast<int>(low_scale));
                const auto high_dot = q4k_q8k_scaled_dot_lanes_32(
                    high_group, activation, high_index * 32U, static_cast<int>(high_scale));
                scaled_dot_lanes = _mm256_add_epi32(
                    scaled_dot_lanes, _mm256_add_epi32(low_dot, high_dot));

                const std::size_t low_sum_offset = low_index * 2U;
                const std::size_t high_sum_offset = high_index * 2U;
                const int low_sum =
                    static_cast<int>(activation.sums[low_sum_offset])
                    + static_cast<int>(activation.sums[low_sum_offset + 1U]);
                const int high_sum =
                    static_cast<int>(activation.sums[high_sum_offset])
                    + static_cast<int>(activation.sums[high_sum_offset + 1U]);
                minimum_correction +=
                    static_cast<int>(low_minimum) * low_sum
                    + static_cast<int>(high_minimum) * high_sum;
            }

            accumulated_lanes = _mm256_fmadd_ps(
                _mm256_set1_ps(activation.scale * d),
                _mm256_cvtepi32_ps(scaled_dot_lanes), accumulated_lanes);
            minimum_total +=
                activation.scale * dmin * static_cast<float>(minimum_correction);
        }
        output[row] = horizontal_sum_8(accumulated_lanes) - minimum_total;
    }
}
  __m256 sum_low_odd = _mm256_setzero_ps();
        __m256 sum_high_even = _mm256_setzero_ps();
        __m256 sum_high_odd = _mm256_setzero_ps();

        for (std::size_t block = 0; block < columns / block_elements; ++block) {
            const auto packed = row_data.subspan(block * block_bytes, block_bytes);
            const float d = q4_half_to_float(q4_u16(packed, 0));
            const float dmin = q4_half_to_float(q4_u16(packed, 2));
            const auto scales = packed.subspan(4, 12);
            const auto quants = packed.subspan(16, 128);
            const auto activation_base = block * block_elements;

            int scale_index = 0;
            std::size_t output_offset = 0;
            for (std::size_t chunk = 0; chunk < block_elements; chunk += 64) {
                const bool odd_chunk = ((chunk / 64U) & 1U) != 0U;
                __m256& active_low = odd_chunk ? sum_low_odd : sum_low_even;
                __m256& active_high = odd_chunk ? sum_high_odd : sum_high_even;
                std::uint8_t scale = 0, minimum = 0;
                q4_get_scale_min(scale_index, scales, scale, minimum);
                const __m256 d1 = _mm256_set1_ps(d * static_cast<float>(scale));
                const __m256 m1 = _mm256_set1_ps(dmin * static_cast<float>(minimum));
                q4_get_scale_min(scale_index + 1, scales, scale, minimum);
                const __m256 d2 = _mm256_set1_ps(d * static_cast<float>(scale));
                const __m256 m2 = _mm256_set1_ps(dmin * static_cast<float>(minimum));

                const auto quant_offset = chunk / 2;
                __m256 low_dot = _mm256_setzero_ps();
                __m256 low_activation_sum = _mm256_setzero_ps();
                __m256 high_dot = _mm256_setzero_ps();
                __m256 high_activation_sum = _mm256_setzero_ps();
                for (std::size_t i = 0; i < 32; i += 8) {
                    const auto* qptr = reinterpret_cast<const __m128i*>(
                        quants.data() + quant_offset + i);
                    const __m128i qbytes = _mm_loadl_epi64(qptr);
                    const __m128i qlow = _mm_and_si128(qbytes, nibble_mask);
                    const __m128i qhigh = _mm_and_si128(_mm_srli_epi16(qbytes, 4), nibble_mask);
                    const __m256 qlow_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qlow));
                    const __m256 qhigh_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qhigh));
                    const __m256 xlow = _mm256_loadu_ps(
                        input.data() + activation_base + output_offset + i);
                    const __m256 xhigh = _mm256_loadu_ps(
                        input.data() + activation_base + output_offset + 32 + i);
                    low_dot = _mm256_fmadd_ps(qlow_f, xlow, low_dot);
                    low_activation_sum = _mm256_add_ps(low_activation_sum, xlow);
                    high_dot = _mm256_fmadd_ps(qhigh_f, xhigh, high_dot);
                    high_activation_sum = _mm256_add_ps(high_activation_sum, xhigh);
                }
                active_low = _mm256_fnmadd_ps(
                    low_activation_sum, m1,
                    _mm256_fmadd_ps(low_dot, d1, active_low));
                active_high = _mm256_fnmadd_ps(
                    high_activation_sum, m2,
                    _mm256_fmadd_ps(high_dot, d2, active_high));
                output_offset += 64;
                scale_index += 2;
            }
        }

        const __m256 sum_low = _mm256_add_ps(sum_low_even, sum_low_odd);
        const __m256 sum_high = _mm256_add_ps(sum_high_even, sum_high_odd);
        alignas(32) float low_lanes[8];
        alignas(32) float high_lanes[8];
        _mm256_store_ps(low_lanes, sum_low);
        _mm256_store_ps(high_lanes, sum_high);
        float total = 0.0F;
        for (std::size_t lane = 0; lane < 8; ++lane) {
            total += low_lanes[lane] + high_lanes[lane];
        }
        output[row] = total;
    }
}


struct QuantizedQ8KActivationBlock {
    float scale{0.0F};
    std::array<std::int8_t, 256> values{};
    std::array<std::int16_t, 16> sums{};
};

QuantizedQ8KActivationBlock quantize_q8k_activation_block(
    std::span<const float> source) {
    constexpr std::size_t block_elements = 256U;
    if (source.size() != block_elements) {
        throw std::invalid_argument("Q4_K Q8_K activation block must contain 256 values.");
    }
    QuantizedQ8KActivationBlock block;
    float signed_max = 0.0F;
    float absolute_max = 0.0F;
    for (const float value : source) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Q4_K activation contains a non-finite value.");
        }
        const float absolute = std::abs(value);
        if (absolute > absolute_max) {
            absolute_max = absolute;
            signed_max = value;
        }
    }
    if (absolute_max == 0.0F) return block;

    const float inverse_scale = -127.0F / signed_max;
    block.scale = 1.0F / inverse_scale;
    for (std::size_t i = 0; i < block_elements; ++i) {
        const int quantized = std::clamp(
            static_cast<int>(std::nearbyint(inverse_scale * source[i])), -127, 127);
        block.values[i] = static_cast<std::int8_t>(quantized);
        block.sums[i / 16U] = static_cast<std::int16_t>(
            static_cast<int>(block.sums[i / 16U]) + quantized);
    }
    return block;
}

std::vector<QuantizedQ8KActivationBlock> quantize_q8k_activations(
    std::span<const float> input) {
    constexpr std::size_t block_elements = 256U;
    if (input.empty() || input.size() % block_elements != 0U) {
        throw std::invalid_argument("Q4_K Q8_K activation input must contain complete 256-value blocks.");
    }
    std::vector<QuantizedQ8KActivationBlock> blocks(input.size() / block_elements);
    for (std::size_t block_index = 0; block_index < blocks.size(); ++block_index) {
        blocks[block_index] = quantize_q8k_activation_block(
            input.subspan(block_index * block_elements, block_elements));
    }
    return blocks;
}

inline int horizontal_sum_i32_8(__m256i values) noexcept {
    __m128i sum = _mm_add_epi32(
        _mm256_castsi256_si128(values), _mm256_extracti128_si256(values, 1));
    sum = _mm_hadd_epi32(sum, sum);
    sum = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(sum);
}

void q4k_unpack_pair_32(
    std::span<const std::byte> packed_quants,
    __m256i& low_nibble,
    __m256i& high_nibble) noexcept {
    const __m256i packed = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(packed_quants.data()));
    const __m256i mask = _mm256_set1_epi8(0x0f);
    low_nibble = _mm256_and_si256(packed, mask);
    high_nibble = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
}

void q4k_prepare_groups(
    std::span<const std::byte> quants,
    std::span<const std::byte> scales,
    std::array<__m256i, 8>& quantized_groups,
    std::array<int, 8>& group_scales,
    std::array<int, 8>& group_minimums) noexcept {
    for (std::size_t pair = 0; pair < 4U; ++pair) {
        q4k_unpack_pair_32(
            quants.subspan(pair * 32U, 32U),
            quantized_groups[pair * 2U],
            quantized_groups[pair * 2U + 1U]);
    }
    for (int group = 0; group < 8; ++group) {
        std::uint8_t scale = 0;
        std::uint8_t minimum = 0;
        q4_get_scale_min(group, scales, scale, minimum);
        const auto index = static_cast<std::size_t>(group);
        group_scales[index] = static_cast<int>(scale);
        group_minimums[index] = static_cast<int>(minimum);
    }
}

__m256i q4k_q8k_scaled_dot_lanes_32(
    __m256i quantized,
    const QuantizedQ8KActivationBlock& activation,
    std::size_t activation_offset,
    int group_scale) noexcept {
    const __m256i input = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(activation.values.data() + activation_offset));
    const __m256i paired_products = _mm256_maddubs_epi16(quantized, input);
    return _mm256_madd_epi16(
        paired_products, _mm256_set1_epi16(static_cast<short>(group_scale)));
}

inline float horizontal_sum_8(__m256 values) noexcept {
    __m128 sum = _mm_add_ps(
        _mm256_castps256_ps128(values), _mm256_extractf128_ps(values, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
    return _mm_cvtss_f32(sum);
}

void q4k_rows_q8k_batched(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8KActivationBlock> activations,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t block_bytes = 144U;
    const auto weight_row_bytes = *ggml_storage_size_bytes(12, columns);
    const auto blocks_per_row = columns / block_elements;
    std::vector<std::array<float, 8>> dot_accumulators(batch_size);
    std::vector<float> minimum_accumulators(batch_size);

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * weight_row_bytes, weight_row_bytes);
        for (auto& lanes : dot_accumulators) lanes.fill(0.0F);
        std::fill(minimum_accumulators.begin(), minimum_accumulators.end(), 0.0F);

        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const auto packed = row_data.subspan(block_index * block_bytes, block_bytes);
            const float d = q4_half_to_float(q4_u16(packed, 0U));
            const float dmin = q4_half_to_float(q4_u16(packed, 2U));
            const auto scales = packed.subspan(4U, 12U);
            const auto quants = packed.subspan(16U, 128U);

            // Reconstruct each Q4 group once per row/block. For each prompt
            // token, keep eight integer partial sums live across all groups
            // and perform one horizontal reduction for the full 256 weights.
            std::array<__m256i, 8> quantized_groups{};
            std::array<int, 8> group_scales{};
            std::array<int, 8> group_minimums{};
            q4k_prepare_groups(
                quants, scales, quantized_groups, group_scales, group_minimums);

            for (std::size_t token = 0; token < batch_size; ++token) {
                const auto& activation =
                    activations[token * blocks_per_row + block_index];
                if (activation.scale == 0.0F) continue;

                __m256i scaled_dot_lanes = _mm256_setzero_si256();
                std::int32_t minimum_correction = 0;
                for (int group = 0; group < 8; ++group) {
                    const auto group_index = static_cast<std::size_t>(group);
                    const std::size_t activation_offset = group_index * 32U;
                    const std::size_t sum_offset = group_index * 2U;
                    const __m256i dot_lanes = q4k_q8k_scaled_dot_lanes_32(
                        quantized_groups[group_index], activation, activation_offset,
                        group_scales[group_index]);
                    scaled_dot_lanes = _mm256_add_epi32(scaled_dot_lanes, dot_lanes);
                    const int activation_sum =
                        static_cast<int>(activation.sums[sum_offset])
                        + static_cast<int>(activation.sums[sum_offset + 1U]);
                    minimum_correction +=
                        group_minimums[group_index] * activation_sum;
                }

                __m256 accumulated = _mm256_loadu_ps(dot_accumulators[token].data());
                accumulated = _mm256_fmadd_ps(
                    _mm256_set1_ps(activation.scale * d),
                    _mm256_cvtepi32_ps(scaled_dot_lanes), accumulated);
                _mm256_storeu_ps(dot_accumulators[token].data(), accumulated);
                minimum_accumulators[token] +=
                    activation.scale * dmin * static_cast<float>(minimum_correction);
            }
        }

        for (std::size_t token = 0; token < batch_size; ++token) {
            const __m256 lanes = _mm256_loadu_ps(dot_accumulators[token].data());
            output[row * batch_size + token] =
                horizontal_sum_8(lanes) - minimum_accumulators[token];
        }
    }
}

void q4k_rows_q8k_single(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8KActivationBlock> activations,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t block_bytes = 144U;
    const auto weight_row_bytes = *ggml_storage_size_bytes(12, columns);
    const auto blocks_per_row = columns / block_elements;

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * weight_row_bytes, weight_row_bytes);
        float total = 0.0F;
        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const auto& activation = activations[block_index];
            if (activation.scale == 0.0F) continue;
            const auto packed = row_data.subspan(block_index * block_bytes, block_bytes);
            const float d = q4_half_to_float(q4_u16(packed, 0U));
            const float dmin = q4_half_to_float(q4_u16(packed, 2U));
            const auto scales = packed.subspan(4U, 12U);
            const auto quants = packed.subspan(16U, 128U);

            // Unpack each low/high nibble pair and consume both groups
            // immediately, avoiding an eight-vector stack scratch array.
            __m256i scaled_dot_lanes = _mm256_setzero_si256();
            std::int32_t minimum_correction = 0;
            for (std::size_t pair = 0; pair < 4U; ++pair) {
                __m256i low_group;
                __m256i high_group;
                q4k_unpack_pair_32(
                    quants.subspan(pair * 32U, 32U), low_group, high_group);
                const std::size_t low_index = pair * 2U;
                const std::size_t high_index = low_index + 1U;
                std::uint8_t low_scale = 0, low_minimum = 0;
                std::uint8_t high_scale = 0, high_minimum = 0;
                q4_get_scale_min(static_cast<int>(low_index), scales, low_scale, low_minimum);
                q4_get_scale_min(static_cast<int>(high_index), scales, high_scale, high_minimum);

                const auto low_dot = q4k_q8k_scaled_dot_lanes_32(
                    low_group, activation, low_index * 32U, static_cast<int>(low_scale));
                const auto high_dot = q4k_q8k_scaled_dot_lanes_32(
                    high_group, activation, high_index * 32U, static_cast<int>(high_scale));
                scaled_dot_lanes = _mm256_add_epi32(
                    scaled_dot_lanes, _mm256_add_epi32(low_dot, high_dot));

                const std::size_t low_sum_offset = low_index * 2U;
                const std::size_t high_sum_offset = high_index * 2U;
                const int low_sum =
                    static_cast<int>(activation.sums[low_sum_offset])
                    + static_cast<int>(activation.sums[low_sum_offset + 1U]);
                const int high_sum =
                    static_cast<int>(activation.sums[high_sum_offset])
                    + static_cast<int>(activation.sums[high_sum_offset + 1U]);
                minimum_correction +=
                    static_cast<int>(low_minimum) * low_sum
                    + static_cast<int>(high_minimum) * high_sum;
            }

            const int scaled_dot = horizontal_sum_i32_8(scaled_dot_lanes);
            const float block_result =
                d * static_cast<float>(scaled_dot)
                - dmin * static_cast<float>(minimum_correction);
            total += activation.scale * block_result;
        }
        output[row] = total;
    }
}



} // namespace

void ggml_q4_k_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    validate_q4k_matvec(encoded, rows, columns, input, output);

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    if (operations >= 750'000U && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q4k_rows(encoded, columns, input, output, begin, end);
        });
        return;
    }

    q4k_rows(encoded, columns, input, output, 0, rows);
}


void ggml_q4_k_matmul_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    if (rows == 0 || columns == 0 || columns % 256U != 0U || batch_size == 0
        || columns > std::numeric_limits<std::size_t>::max() / batch_size
        || rows > std::numeric_limits<std::size_t>::max() / batch_size
        || input.size() != columns * batch_size
        || output.size() != rows * batch_size) {
        throw std::invalid_argument("Q4_K batched matrix dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(12, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q4_K batched matrix payload size does not match its dimensions.");
    }

    const auto blocks_per_row = columns / 256U;
    if (batch_size > std::numeric_limits<std::size_t>::max() / blocks_per_row) {
        throw std::invalid_argument("Q4_K activation batch size overflows size_t.");
    }
    std::vector<QuantizedQ8KActivationBlock> activations(batch_size * blocks_per_row);
    if (batch_size == 1U) {
        // Decode uses a contiguous activation vector, so quantize directly
        // into the final block array without temporary column/packed vectors.
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            activations[block] = quantize_q8k_activation_block(
                input.subspan(block * 256U, 256U));
        }
        auto& pool = CpuThreadPool::instance();
        const auto available_threads = pool.concurrency();
        const auto operations = rows * columns;
        if (operations >= 750'000U && rows >= available_threads * 2U) {
            const auto grain = std::max<std::size_t>(
                8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
            pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
                q4k_rows_q8k_single(encoded, columns, activations, output, begin, end);
            });
            return;
        }
        q4k_rows_q8k_single(encoded, columns, activations, output, 0, rows);
        return;
    }

    std::vector<float> activation_column(columns);
    for (std::size_t token = 0; token < batch_size; ++token) {
        for (std::size_t feature = 0; feature < columns; ++feature) {
            const float value = input[feature * batch_size + token];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Q4_K batched input contains a non-finite activation.");
            }
            activation_column[feature] = value;
        }
        const auto packed = quantize_q8k_activations(activation_column);
        std::copy(packed.begin(), packed.end(),
                  activations.begin() + static_cast<std::ptrdiff_t>(token * blocks_per_row));
    }

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    if (operations >= 750'000U && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q4k_rows_q8k_batched(encoded, columns, activations, batch_size, output, begin, end);
        });
        return;
    }

    q4k_rows_q8k_batched(encoded, columns, activations, batch_size, output, 0, rows);
}


} // namespace inference
