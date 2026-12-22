#include "inference/model/dequantize.hpp"

#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <bit>
#include <cstdint>
#include <cstring>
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
    // Q8_K-style 16-value sums: Q4_K minima cover two consecutive sums.
    std::array<std::int16_t, 16> subblock_sums{};
};

// Eight-token activation tile. Q8 values are packed as 4 features per token,
// allowing one AVX2 byte-dot operation to produce eight independent token sums.
struct alignas(32) Q4KActivationTile {
    std::array<float, 8> scales{};
    std::array<std::int8_t, 2048> values{};
    // [Q4 group][token][two 16-value sums].
    std::array<std::int16_t, 128> paired_sums{};
};

QuantizedQ8KActivationBlock quantize_q8k_activation_block(
    std::span<const float> source) {
    constexpr std::size_t block_elements = 256U;
    if (source.size() != block_elements) {
        throw std::invalid_argument("Q4_K Q8_K activation block must contain 256 values.");
    }

    QuantizedQ8KActivationBlock block;
    const __m256 sign_mask = _mm256_set1_ps(-0.0F);
    const __m256 finite_limit = _mm256_set1_ps(std::numeric_limits<float>::max());
    __m256 maximum_lanes = _mm256_setzero_ps();

    // Find the block maximum eight values at a time. This replaces the
    // scalar validation/absolute-maximum pass used for every Q4_K projection.
    for (std::size_t i = 0; i < block_elements; i += 8U) {
        const __m256 values = _mm256_loadu_ps(source.data() + i);
        const __m256 absolute_values = _mm256_andnot_ps(sign_mask, values);
        const __m256 finite = _mm256_cmp_ps(absolute_values, finite_limit, _CMP_LE_OQ);
        if (_mm256_movemask_ps(finite) != 0xff) {
            throw std::invalid_argument("Q4_K activation contains a non-finite value.");
        }
        maximum_lanes = _mm256_max_ps(maximum_lanes, absolute_values);
    }

    alignas(32) float lane_maxima[8];
    _mm256_store_ps(lane_maxima, maximum_lanes);
    const float absolute_max = *std::max_element(
        std::begin(lane_maxima), std::end(lane_maxima));
    if (absolute_max == 0.0F) return block;

    // Preserve the existing Q8_K convention: the sign of the first value
    // with maximum magnitude determines the sign of the block scale.
    float signed_max = 0.0F;
    for (const float value : source) {
        if (std::abs(value) == absolute_max) {
            signed_max = value;
            break;
        }
    }
    const float inverse_scale = -127.0F / signed_max;
    block.scale = 1.0F / inverse_scale;

    const __m256 inverse_scale_lanes = _mm256_set1_ps(inverse_scale);
    const __m256i minimum_quant = _mm256_set1_epi32(-127);
    const __m256i maximum_quant = _mm256_set1_epi32(127);
    alignas(32) std::int32_t quantized_lanes[8];

    // CVTPS2DQ uses the current MXCSR rounding mode, matching nearbyint,
    // while converting eight activations per iteration.
    for (std::size_t i = 0; i < block_elements; i += 8U) {
        const __m256 values = _mm256_loadu_ps(source.data() + i);
        const __m256 scaled = _mm256_mul_ps(values, inverse_scale_lanes);
        __m256i quantized = _mm256_cvtps_epi32(scaled);
        quantized = _mm256_min_epi32(quantized, maximum_quant);
        quantized = _mm256_max_epi32(quantized, minimum_quant);
        _mm256_store_si256(
            reinterpret_cast<__m256i*>(quantized_lanes), quantized);

        for (std::size_t lane = 0; lane < 8U; ++lane) {
            const auto value = static_cast<int>(quantized_lanes[lane]);
            block.values[i + lane] = static_cast<std::int8_t>(value);
            const auto subblock_index = (i + lane) / 16U;
            block.subblock_sums[subblock_index] = static_cast<std::int16_t>(
                static_cast<int>(block.subblock_sums[subblock_index]) + value);
        }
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

void q4k_unpack_scale_min(
    std::span<const std::byte> packed,
    std::array<int, 8>& group_scales,
    std::array<int, 8>& group_minimums) noexcept {
    constexpr std::uint32_t mask_6 = 0x3f3f3f3fU;
    constexpr std::uint32_t mask_4 = 0x0f0f0f0fU;
    constexpr std::uint32_t mask_2 = 0x03030303U;
    std::uint32_t words[4]{};
    std::memcpy(words, packed.data(), 12U);
    words[3] = ((words[2] >> 4U) & mask_4)
        | (((words[1] >> 6U) & mask_2) << 4U);
    const std::uint32_t aux = words[1] & mask_6;
    words[1] = (words[2] & mask_4)
        | (((words[0] >> 6U) & mask_2) << 4U);
    words[2] = aux;
    words[0] &= mask_6;

    const __m128i packed_values = _mm_set_epi32(
        static_cast<int>(words[3]), static_cast<int>(words[2]),
        static_cast<int>(words[1]), static_cast<int>(words[0]));
    const __m256i unpacked = _mm256_cvtepu8_epi16(packed_values);
    alignas(32) std::uint16_t values[16]{};
    _mm256_store_si256(reinterpret_cast<__m256i*>(values), unpacked);
    for (std::size_t i = 0; i < 8U; ++i) {
        group_scales[i] = static_cast<int>(values[i]);
        group_minimums[i] = static_cast<int>(values[i + 8U]);
    }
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
    q4k_unpack_scale_min(scales, group_scales, group_minimums);
}

__m256i q4k_pack_minimum_pairs(
    const std::array<int, 8>& group_minimums) noexcept {
    alignas(32) std::int16_t paired_minimums[16];
    for (std::size_t group = 0; group < 8U; ++group) {
        const auto minimum = static_cast<std::int16_t>(group_minimums[group]);
        paired_minimums[group * 2U] = minimum;
        paired_minimums[group * 2U + 1U] = minimum;
    }
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(paired_minimums));
}

int q4k_minimum_correction(
    __m256i paired_minimums,
    __m256i activation_subblock_sums) noexcept {
    const __m256i products =
        _mm256_madd_epi16(paired_minimums, activation_subblock_sums);
    return horizontal_sum_i32_8(products);
}

int q4k_minimum_correction(
    __m256i paired_minimums,
    const std::array<std::int16_t, 16>& activation_subblock_sums) noexcept {
    // Each Q4_K minimum covers 32 values, i.e. two consecutive Q8_K-style
    // 16-value sums. PMADDWD combines each pair and multiplies once by the
    // duplicated minimum, matching llama.cpp's AVX2 correction strategy.
    const __m256i sums = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(activation_subblock_sums.data()));
    const __m256i products = _mm256_madd_epi16(paired_minimums, sums);
    return horizontal_sum_i32_8(products);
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
            const __m256i paired_minimums =
                q4k_pack_minimum_pairs(group_minimums);

            for (std::size_t token = 0; token < batch_size; ++token) {
                const auto& activation =
                    activations[block_index * batch_size + token];
                if (activation.scale == 0.0F) continue;

                __m256i scaled_dot_lanes = _mm256_setzero_si256();
                const std::int32_t minimum_correction =
                    q4k_minimum_correction(paired_minimums, activation.subblock_sums);
                for (int group = 0; group < 8; ++group) {
                    const auto group_index = static_cast<std::size_t>(group);
                    const std::size_t activation_offset = group_index * 32U;
                    const __m256i dot_lanes = q4k_q8k_scaled_dot_lanes_32(
                        quantized_groups[group_index], activation, activation_offset,
                        group_scales[group_index]);
                    scaled_dot_lanes = _mm256_add_epi32(scaled_dot_lanes, dot_lanes);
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

std::vector<Q4KActivationTile> q4k_make_activation_tiles(
    std::span<const QuantizedQ8KActivationBlock> activations,
    std::size_t batch_size,
    std::size_t blocks_per_row) {
    constexpr std::size_t tokens_per_tile = 8U;
    if (batch_size > std::numeric_limits<std::size_t>::max() - (tokens_per_tile - 1U)) {
        throw std::invalid_argument("Q4_K activation tile count overflows size_t.");
    }
    const std::size_t tile_count =
        (batch_size + tokens_per_tile - 1U) / tokens_per_tile;
    if (tile_count == 0
        || blocks_per_row > std::numeric_limits<std::size_t>::max() / tile_count
        || activations.size() != batch_size * blocks_per_row) {
        throw std::invalid_argument("Q4_K activation tile dimensions are invalid.");
    }

    std::vector<Q4KActivationTile> tiles(blocks_per_row * tile_count);
    for (std::size_t block = 0; block < blocks_per_row; ++block) {
        for (std::size_t tile_index = 0; tile_index < tile_count; ++tile_index) {
            auto& tile = tiles[block * tile_count + tile_index];
            for (std::size_t lane = 0; lane < tokens_per_tile; ++lane) {
                const std::size_t token = tile_index * tokens_per_tile + lane;
                if (token >= batch_size) continue;
                const auto& activation = activations[block * batch_size + token];
                tile.scales[lane] = activation.scale;

                for (std::size_t group = 0; group < 8U; ++group) {
                    tile.paired_sums[group * 16U + lane * 2U] =
                        activation.subblock_sums[group * 2U];
                    tile.paired_sums[group * 16U + lane * 2U + 1U] =
                        activation.subblock_sums[group * 2U + 1U];
                }
                for (std::size_t feature = 0; feature < 256U; ++feature) {
                    const std::size_t chunk = feature / 4U;
                    const std::size_t within_chunk = feature % 4U;
                    tile.values[chunk * 32U + lane * 4U + within_chunk] =
                        activation.values[feature];
                }
            }
        }
    }
    return tiles;
}

void q4k_rows_q8k_batched_token_tiles(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const Q4KActivationTile> activations,
    std::size_t token_tiles,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t block_bytes = 144U;
    const auto weight_row_bytes = *ggml_storage_size_bytes(12, columns);
    const auto blocks_per_row = columns / block_elements;
    if (token_tiles == 0
        || blocks_per_row > std::numeric_limits<std::size_t>::max() / token_tiles
        || activations.size() != blocks_per_row * token_tiles
        || batch_size > token_tiles * 8U) {
        throw std::invalid_argument("Q4_K tiled activation dimensions are invalid.");
    }

    std::vector<std::array<float, 8>> dot_accumulators(token_tiles);
    std::vector<std::array<float, 8>> minimum_accumulators(token_tiles);

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * weight_row_bytes, weight_row_bytes);
        for (auto& lanes : dot_accumulators) lanes.fill(0.0F);
        for (auto& lanes : minimum_accumulators) lanes.fill(0.0F);

        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const auto packed = row_data.subspan(block_index * block_bytes, block_bytes);
            const auto [d, dmin] = q4_half_pair_to_float(packed);
            const auto scales = packed.subspan(4U, 12U);
            const auto quants = packed.subspan(16U, 128U);

            std::array<__m256i, 8> quantized_groups{};
            std::array<int, 8> group_scales{};
            std::array<int, 8> group_minimums{};
            q4k_prepare_groups(
                quants, scales, quantized_groups, group_scales, group_minimums);

            // Decode each packed Q4 group once. The packed four-value patterns
            // are broadcast once per pair of activation tiles and reused by
            // both eight-token groups.
            alignas(32) std::array<std::array<std::uint8_t, 32>, 8> q4_bytes{};
            std::array<std::array<std::uint32_t, 8>, 8> q4_patterns{};
            for (std::size_t group = 0; group < 8U; ++group) {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(q4_bytes[group].data()),
                    quantized_groups[group]);
                for (std::size_t chunk = 0; chunk < 8U; ++chunk) {
                    std::memcpy(
                        &q4_patterns[group][chunk],
                        q4_bytes[group].data() + chunk * 4U,
                        sizeof(std::uint32_t));
                }
            }

            // Process two eight-token tiles together so group scales, minima,
            // and Q4 broadcasts are shared across sixteen prompt tokens.
            for (std::size_t tile_index = 0; tile_index < token_tiles; tile_index += 2U) {
                const auto& activation0 =
                    activations[block_index * token_tiles + tile_index];
                const bool has_second_tile = tile_index + 1U < token_tiles;
                const Q4KActivationTile* activation1 = has_second_tile
                    ? &activations[block_index * token_tiles + tile_index + 1U]
                    : nullptr;

                __m256i scaled_dot0 = _mm256_setzero_si256();
                __m256i minimum_correction0 = _mm256_setzero_si256();
                __m256i scaled_dot1 = _mm256_setzero_si256();
                __m256i minimum_correction1 = _mm256_setzero_si256();

                for (std::size_t group = 0; group < 8U; ++group) {
                    const __m256i group_scale =
                        _mm256_set1_epi16(static_cast<short>(group_scales[group]));
                    const __m256i group_minimum =
                        _mm256_set1_epi16(static_cast<short>(group_minimums[group]));

                    for (std::size_t chunk = 0; chunk < 8U; ++chunk) {
                        const __m256i q4_values = _mm256_set1_epi32(
                            static_cast<int>(q4_patterns[group][chunk]));
                        const auto activation_offset = (group * 8U + chunk) * 32U;
                        const __m256i q8_values0 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(
                                activation0.values.data() + activation_offset));
                        const __m256i paired_products0 =
                            _mm256_maddubs_epi16(q4_values, q8_values0);
                        const __m256i dot0 = _mm256_madd_epi16(
                            paired_products0, group_scale);
                        scaled_dot0 = _mm256_add_epi32(scaled_dot0, dot0);

                        if (has_second_tile) {
                            const __m256i q8_values1 = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(
                                    activation1->values.data() + activation_offset));
                            const __m256i paired_products1 =
                                _mm256_maddubs_epi16(q4_values, q8_values1);
                            const __m256i dot1 = _mm256_madd_epi16(
                                paired_products1, group_scale);
                            scaled_dot1 = _mm256_add_epi32(scaled_dot1, dot1);
                        }
                    }

                    const __m256i paired_sums0 = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(
                            activation0.paired_sums.data() + group * 16U));
                    const __m256i minimum_dot0 =
                        _mm256_madd_epi16(group_minimum, paired_sums0);
                    minimum_correction0 = _mm256_add_epi32(
                        minimum_correction0, minimum_dot0);

                    if (has_second_tile) {
                        const __m256i paired_sums1 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(
                                activation1->paired_sums.data() + group * 16U));
                        const __m256i minimum_dot1 =
                            _mm256_madd_epi16(group_minimum, paired_sums1);
                        minimum_correction1 = _mm256_add_epi32(
                            minimum_correction1, minimum_dot1);
                    }
                }

                const __m256 activation_scales0 =
                    _mm256_loadu_ps(activation0.scales.data());
                const __m256 dot_scale0 = _mm256_mul_ps(
                    activation_scales0, _mm256_set1_ps(d));
                const __m256 minimum_scale0 = _mm256_mul_ps(
                    activation_scales0, _mm256_set1_ps(dmin));
                __m256 accumulated0 = _mm256_loadu_ps(
                    dot_accumulators[tile_index].data());
                accumulated0 = _mm256_fmadd_ps(
                    dot_scale0, _mm256_cvtepi32_ps(scaled_dot0), accumulated0);
                _mm256_storeu_ps(
                    dot_accumulators[tile_index].data(), accumulated0);
                __m256 minimum_accumulated0 = _mm256_loadu_ps(
                    minimum_accumulators[tile_index].data());
                minimum_accumulated0 = _mm256_fmadd_ps(
                    minimum_scale0,
                    _mm256_cvtepi32_ps(minimum_correction0),
                    minimum_accumulated0);
                _mm256_storeu_ps(
                    minimum_accumulators[tile_index].data(), minimum_accumulated0);

                if (has_second_tile) {
                    const __m256 activation_scales1 =
                        _mm256_loadu_ps(activation1->scales.data());
                    const __m256 dot_scale1 = _mm256_mul_ps(
                        activation_scales1, _mm256_set1_ps(d));
                    const __m256 minimum_scale1 = _mm256_mul_ps(
                        activation_scales1, _mm256_set1_ps(dmin));
                    __m256 accumulated1 = _mm256_loadu_ps(
                        dot_accumulators[tile_index + 1U].data());
                    accumulated1 = _mm256_fmadd_ps(
                        dot_scale1, _mm256_cvtepi32_ps(scaled_dot1), accumulated1);
                    _mm256_storeu_ps(
                        dot_accumulators[tile_index + 1U].data(), accumulated1);
                    __m256 minimum_accumulated1 = _mm256_loadu_ps(
                        minimum_accumulators[tile_index + 1U].data());
                    minimum_accumulated1 = _mm256_fmadd_ps(
                        minimum_scale1,
                        _mm256_cvtepi32_ps(minimum_correction1),
                        minimum_accumulated1);
                    _mm256_storeu_ps(
                        minimum_accumulators[tile_index + 1U].data(),
                        minimum_accumulated1);
                }
            }
        }

        for (std::size_t tile_index = 0; tile_index < token_tiles; ++tile_index) {
            const __m256 dot = _mm256_loadu_ps(
                dot_accumulators[tile_index].data());
            const __m256 minimum = _mm256_loadu_ps(
                minimum_accumulators[tile_index].data());
            alignas(32) float result[8];
            _mm256_store_ps(result, _mm256_sub_ps(dot, minimum));
            for (std::size_t lane = 0; lane < 8U; ++lane) {
                const std::size_t token = tile_index * 8U + lane;
                if (token < batch_size) {
                    output[row * batch_size + token] = result[lane];
                }
            }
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
    constexpr std::size_t rows_per_group = 2U;
    const auto weight_row_bytes = *ggml_storage_size_bytes(12, columns);
    const auto blocks_per_row = columns / block_elements;

    for (std::size_t row_base = row_begin; row_base < row_end;
         row_base += rows_per_group) {
        const std::size_t active_rows =
            std::min(rows_per_group, row_end - row_base);
        const auto row0 =
            encoded.subspan(row_base * weight_row_bytes, weight_row_bytes);
        const auto row1 = active_rows == 2U
            ? encoded.subspan((row_base + 1U) * weight_row_bytes, weight_row_bytes)
            : std::span<const std::byte>{};
        __m256 accumulated0 = _mm256_setzero_ps();
        __m256 accumulated1 = _mm256_setzero_ps();
        float minimum_total0 = 0.0F;
        float minimum_total1 = 0.0F;

        // Load the eight Q8 activation chunks once per row pair, then reuse
        // each chunk for both Q4_K weight rows.
        for (std::size_t block_index = 0; block_index < blocks_per_row;
             ++block_index) {
            const auto& activation = activations[block_index];
            if (activation.scale == 0.0F) continue;

            const __m256i activation_sums = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(activation.subblock_sums.data()));
            const auto packed0 =
                row0.subspan(block_index * block_bytes, block_bytes);
            const auto [d0, dmin0] = q4_half_pair_to_float(packed0);
            const auto scales0 = packed0.subspan(4U, 12U);
            std::array<int, 8> group_scales0{};
            std::array<int, 8> group_minimums0{};
            q4k_unpack_scale_min(scales0, group_scales0, group_minimums0);
            const __m256i paired_minimums0 =
                q4k_pack_minimum_pairs(group_minimums0);
            const auto quants0 = packed0.subspan(16U, 128U);

            std::span<const std::byte> packed1;
            std::array<int, 8> group_scales1{};
            std::array<int, 8> group_minimums1{};
            __m256i paired_minimums1 = _mm256_setzero_si256();
            std::span<const std::byte> quants1;
            float d1 = 0.0F;
            float dmin1 = 0.0F;
            if (active_rows == 2U) {
                packed1 = row1.subspan(block_index * block_bytes, block_bytes);
                const auto half_pair1 = q4_half_pair_to_float(packed1);
                d1 = half_pair1.first;
                dmin1 = half_pair1.second;
                q4k_unpack_scale_min(
                    packed1.subspan(4U, 12U), group_scales1, group_minimums1);
                paired_minimums1 = q4k_pack_minimum_pairs(group_minimums1);
                quants1 = packed1.subspan(16U, 128U);
            }

            __m256i scaled_dot0 = _mm256_setzero_si256();
            __m256i scaled_dot1 = _mm256_setzero_si256();
            for (std::size_t pair = 0; pair < 4U; ++pair) {
                const std::size_t low_index = pair * 2U;
                const std::size_t high_index = low_index + 1U;
                const __m256i q8_low = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(
                        activation.values.data() + low_index * 32U));
                const __m256i q8_high = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(
                        activation.values.data() + high_index * 32U));

                __m256i low_group0;
                __m256i high_group0;
                q4k_unpack_pair_32(
                    quants0.subspan(pair * 32U, 32U),
                    low_group0, high_group0);
                const __m256i low_products0 =
                    _mm256_maddubs_epi16(low_group0, q8_low);
                const __m256i high_products0 =
                    _mm256_maddubs_epi16(high_group0, q8_high);
                const __m256i low_scaled0 = _mm256_madd_epi16(
                    low_products0,
                    _mm256_set1_epi16(static_cast<short>(group_scales0[low_index])));
                const __m256i high_scaled0 = _mm256_madd_epi16(
                    high_products0,
                    _mm256_set1_epi16(static_cast<short>(group_scales0[high_index])));
                scaled_dot0 = _mm256_add_epi32(
                    scaled_dot0, _mm256_add_epi32(low_scaled0, high_scaled0));

                if (active_rows == 2U) {
                    __m256i low_group1;
                    __m256i high_group1;
                    q4k_unpack_pair_32(
                        quants1.subspan(pair * 32U, 32U),
                        low_group1, high_group1);
                    const __m256i low_products1 =
                        _mm256_maddubs_epi16(low_group1, q8_low);
                    const __m256i high_products1 =
                        _mm256_maddubs_epi16(high_group1, q8_high);
                    const __m256i low_scaled1 = _mm256_madd_epi16(
                        low_products1,
                        _mm256_set1_epi16(static_cast<short>(group_scales1[low_index])));
                    const __m256i high_scaled1 = _mm256_madd_epi16(
                        high_products1,
                        _mm256_set1_epi16(static_cast<short>(group_scales1[high_index])));
                    scaled_dot1 = _mm256_add_epi32(
                        scaled_dot1, _mm256_add_epi32(low_scaled1, high_scaled1));
                }
            }

            const std::int32_t minimum_correction0 =
                q4k_minimum_correction(paired_minimums0, activation_sums);
            accumulated0 = _mm256_fmadd_ps(
                _mm256_set1_ps(activation.scale * d0),
                _mm256_cvtepi32_ps(scaled_dot0), accumulated0);
            minimum_total0 += activation.scale * dmin0
                * static_cast<float>(minimum_correction0);

            if (active_rows == 2U) {
                const std::int32_t minimum_correction1 =
                    q4k_minimum_correction(paired_minimums1, activation_sums);
                accumulated1 = _mm256_fmadd_ps(
                    _mm256_set1_ps(activation.scale * d1),
                    _mm256_cvtepi32_ps(scaled_dot1), accumulated1);
                minimum_total1 += activation.scale * dmin1
                    * static_cast<float>(minimum_correction1);
            }
        }

        output[row_base] = horizontal_sum_8(accumulated0) - minimum_total0;
        if (active_rows == 2U) {
            output[row_base + 1U] =
                horizontal_sum_8(accumulated1) - minimum_total1;
        }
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

    // Store blocks in block-major, then token-major order. The projection
    // consumes one weight block across all prompt tokens, so this makes its
    // activation reads a forward stream instead of a stride of the full
    // input width between adjacent tokens.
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
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            activations[block * batch_size + token] = packed[block];
        }
    }

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    if (batch_size >= 8U) {
        const std::size_t token_tiles = (batch_size + 7U) / 8U;
        auto tiled_activations = q4k_make_activation_tiles(
            activations, batch_size, blocks_per_row);
        if (operations >= 750'000U && rows >= available_threads * 2U) {
            const auto grain = std::max<std::size_t>(
                8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
            pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
                q4k_rows_q8k_batched_token_tiles(
                    encoded, columns, tiled_activations, token_tiles, batch_size,
                    output, begin, end);
            });
            return;
        }
        q4k_rows_q8k_batched_token_tiles(
            encoded, columns, tiled_activations, token_tiles, batch_size,
            output, 0, rows);
        return;
    }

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
