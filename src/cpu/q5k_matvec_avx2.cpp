#include "inference/model/dequantize.hpp"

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

namespace inference {
namespace {

std::uint8_t q5_u8(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return std::to_integer<std::uint8_t>(bytes[offset]);
}

std::uint16_t q5_u16(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return static_cast<std::uint16_t>(q5_u8(bytes, offset))
        | static_cast<std::uint16_t>(static_cast<std::uint16_t>(q5_u8(bytes, offset + 1)) << 8U);
}

float q5_half_to_float(std::uint16_t half) noexcept {
    // Runtime dispatch ensures F16C is available before this quantized kernel
    // is called; one instruction replaces the branch-heavy software half decode.
    const __m128i packed = _mm_cvtsi32_si128(static_cast<int>(half));
    return _mm_cvtss_f32(_mm_cvtph_ps(packed));
}

inline std::pair<float, float> q5_half_pair_to_float(
    std::span<const std::byte> bytes) noexcept {
    const std::uint32_t packed =
        static_cast<std::uint32_t>(q5_u16(bytes, 0U))
        | (static_cast<std::uint32_t>(q5_u16(bytes, 2U)) << 16U);
    const __m128 converted = _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(packed)));
    const __m128 second = _mm_shuffle_ps(converted, converted, _MM_SHUFFLE(1, 1, 1, 1));
    return {_mm_cvtss_f32(converted), _mm_cvtss_f32(second)};
}

void q5_get_scale_min(
    int index, std::span<const std::byte> q,
    std::uint8_t& scale, std::uint8_t& minimum) noexcept {
    if (index < 4) {
        scale = static_cast<std::uint8_t>(q5_u8(q, static_cast<std::size_t>(index)) & 63U);
        minimum = static_cast<std::uint8_t>(q5_u8(q, static_cast<std::size_t>(index + 4)) & 63U);
    } else {
        scale = static_cast<std::uint8_t>(
            (q5_u8(q, static_cast<std::size_t>(index + 4)) & 0x0fU)
            | ((q5_u8(q, static_cast<std::size_t>(index - 4)) >> 6U) << 4U));
        minimum = static_cast<std::uint8_t>(
            (q5_u8(q, static_cast<std::size_t>(index + 4)) >> 4U)
            | ((q5_u8(q, static_cast<std::size_t>(index)) >> 6U) << 4U));
    }
}

void validate_q5k_matvec(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    if (rows == 0 || columns == 0 || columns % 256U != 0U
        || input.size() != columns || output.size() != rows
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q5_K matrix-vector dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(13, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q5_K matrix-vector payload size does not match its dimensions.");
    }
}

void q5k_rows(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256;
    constexpr std::size_t block_bytes = 176;
    const auto row_bytes = *ggml_storage_size_bytes(13, columns);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    const __m128i zero = _mm_setzero_si128();
    const __m128i sixteen = _mm_set1_epi8(16);

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * row_bytes, row_bytes);
        __m256 sum_low_even = _mm256_setzero_ps();
        __m256 sum_low_odd = _mm256_setzero_ps();
        __m256 sum_high_even = _mm256_setzero_ps();
        __m256 sum_high_odd = _mm256_setzero_ps();

        for (std::size_t block = 0; block < columns / block_elements; ++block) {
            const auto packed = row_data.subspan(block * block_bytes, block_bytes);
            const float d = q5_half_to_float(q5_u16(packed, 0));
            const float dmin = q5_half_to_float(q5_u16(packed, 2));
            const auto scales = packed.subspan(4, 12);
            const auto high_bits = packed.subspan(16, 32);
            const auto low_bits = packed.subspan(48, 128);
            const auto activation_base = block * block_elements;

            int scale_index = 0;
            std::uint8_t mask1 = 1;
            std::uint8_t mask2 = 2;
            for (std::size_t chunk = 0; chunk < block_elements; chunk += 64) {
                const bool odd_chunk = ((chunk / 64U) & 1U) != 0U;
                __m256& active_low = odd_chunk ? sum_low_odd : sum_low_even;
                __m256& active_high = odd_chunk ? sum_high_odd : sum_high_even;
                std::uint8_t scale = 0, minimum = 0;
                q5_get_scale_min(scale_index, scales, scale, minimum);
                const __m256 d1 = _mm256_set1_ps(d * static_cast<float>(scale));
                const __m256 m1 = _mm256_set1_ps(dmin * static_cast<float>(minimum));
                q5_get_scale_min(scale_index + 1, scales, scale, minimum);
                const __m256 d2 = _mm256_set1_ps(d * static_cast<float>(scale));
                const __m256 m2 = _mm256_set1_ps(dmin * static_cast<float>(minimum));

                const auto quant_offset = chunk / 2U;
                for (std::size_t i = 0; i < 32; i += 8) {
                    const auto* low_pointer = reinterpret_cast<const __m128i*>(
                        low_bits.data() + quant_offset + i);
                    const auto* high_pointer = reinterpret_cast<const __m128i*>(
                        high_bits.data() + i);
                    const __m128i low = _mm_loadl_epi64(low_pointer);
                    const __m128i high = _mm_loadl_epi64(high_pointer);
                    const __m128i low_nibbles = _mm_and_si128(low, nibble_mask);
                    const __m128i high_nibbles =
                        _mm_and_si128(_mm_srli_epi16(low, 4), nibble_mask);
                    const __m128i high_mask1 = _mm_and_si128(
                        high, _mm_set1_epi8(static_cast<char>(mask1)));
                    const __m128i high_mask2 = _mm_and_si128(
                        high, _mm_set1_epi8(static_cast<char>(mask2)));
                    const __m128i add16_1 = _mm_andnot_si128(
                        _mm_cmpeq_epi8(high_mask1, zero), sixteen);
                    const __m128i add16_2 = _mm_andnot_si128(
                        _mm_cmpeq_epi8(high_mask2, zero), sixteen);
                    const __m128i q1_bytes = _mm_or_si128(low_nibbles, add16_1);
                    const __m128i q2_bytes = _mm_or_si128(high_nibbles, add16_2);
                    const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1_bytes));
                    const __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q2_bytes));
                    const __m256 x1 = _mm256_loadu_ps(
                        input.data() + activation_base + chunk + i);
                    const __m256 x2 = _mm256_loadu_ps(
                        input.data() + activation_base + chunk + 32U + i);
                    const __m256 w1 = _mm256_sub_ps(_mm256_mul_ps(q1, d1), m1);
                    const __m256 w2 = _mm256_sub_ps(_mm256_mul_ps(q2, d2), m2);
                    active_low = _mm256_fmadd_ps(w1, x1, active_low);
                    active_high = _mm256_fmadd_ps(w2, x2, active_high);
                }
                scale_index += 2;
                mask1 = static_cast<std::uint8_t>(mask1 << 2U);
                mask2 = static_cast<std::uint8_t>(mask2 << 2U);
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

// Eight-token Q5_K prefill tile. Each weight group is consumed across eight
// independent tokens, with four contiguous features per token lane.
struct alignas(32) Q5KActivationTile {
    std::array<float, 8> scales{};
    std::array<std::int8_t, 2048> values{};
    // [16-value Q8_K subblock][token lane].
    std::array<std::int16_t, 128> sums{};
};

QuantizedQ8KActivationBlock quantize_q8k_activation_block(
    std::span<const float> source) {
    constexpr std::size_t block_elements = 256U;
    if (source.size() != block_elements) {
        throw std::invalid_argument("Q5_K Q8_K activation block must contain 256 values.");
    }
    QuantizedQ8KActivationBlock block;
    float signed_max = 0.0F;
    float absolute_max = 0.0F;
    for (const float value : source) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Q5_K activation contains a non-finite value.");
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
        throw std::invalid_argument("Q5_K Q8_K activation input must contain complete 256-value blocks.");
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

void q5k_unpack_pair_32(
    std::span<const std::byte> low_bits,
    __m256i high,
    std::size_t quant_offset,
    std::size_t pair_index,
    __m256i& low_group,
    __m256i& high_group) noexcept {
    const __m256i low = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(low_bits.data() + quant_offset));
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    const __m256i low_nibble = _mm256_and_si256(low, nibble_mask);
    const __m256i high_nibble = _mm256_and_si256(_mm256_srli_epi16(low, 4), nibble_mask);

    const auto low_mask_byte = static_cast<std::uint8_t>(1U << (pair_index * 2U));
    const auto high_mask_byte = static_cast<std::uint8_t>(1U << (pair_index * 2U + 1U));
    const __m256i low_mask = _mm256_set1_epi8(static_cast<char>(low_mask_byte));
    const __m256i high_mask = _mm256_set1_epi8(static_cast<char>(high_mask_byte));
    const __m256i zero = _mm256_setzero_si256();
    const __m256i sixteen = _mm256_set1_epi8(16);
    const __m256i low_high_clear = _mm256_cmpeq_epi8(
        _mm256_and_si256(high, low_mask), zero);
    const __m256i high_high_clear = _mm256_cmpeq_epi8(
        _mm256_and_si256(high, high_mask), zero);
    const __m256i low_high = _mm256_andnot_si256(low_high_clear, sixteen);
    const __m256i high_high = _mm256_andnot_si256(high_high_clear, sixteen);
    low_group = _mm256_or_si256(low_nibble, low_high);
    high_group = _mm256_or_si256(high_nibble, high_high);
}

void q5k_unpack_scale_min(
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

void q5k_prepare_groups(
    std::span<const std::byte> low_bits,
    std::span<const std::byte> high_bits,
    std::span<const std::byte> scales,
    std::array<__m256i, 8>& quantized_groups,
    std::array<int, 8>& group_scales,
    std::array<int, 8>& group_minimums) noexcept {
    const __m256i packed_high_bits = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(high_bits.data()));
    for (std::size_t pair = 0; pair < 4U; ++pair) {
        q5k_unpack_pair_32(
            low_bits, packed_high_bits, pair * 32U, pair,
            quantized_groups[pair * 2U], quantized_groups[pair * 2U + 1U]);
    }
    q5k_unpack_scale_min(scales, group_scales, group_minimums);
}

__m256i q5k_q8k_scaled_dot_lanes_32(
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

void q5k_rows_q8k_batched(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8KActivationBlock> activations,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t block_bytes = 176U;
    const auto weight_row_bytes = *ggml_storage_size_bytes(13, columns);
    const auto blocks_per_row = columns / block_elements;
    std::vector<std::array<float, 8>> dot_accumulators(batch_size);
    std::vector<float> minimum_accumulators(batch_size);

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * weight_row_bytes, weight_row_bytes);
        for (auto& lanes : dot_accumulators) lanes.fill(0.0F);
        std::fill(minimum_accumulators.begin(), minimum_accumulators.end(), 0.0F);

        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const auto packed = row_data.subspan(block_index * block_bytes, block_bytes);
            const auto [d, dmin] = q5_half_pair_to_float(packed);
            const auto scales = packed.subspan(4U, 12U);
            const auto high_bits = packed.subspan(16U, 32U);
            const auto low_bits = packed.subspan(48U, 128U);

            // Reconstruct each Q5 group once per row/block and keep
            // eight integer partial sums live across all groups for each
            // prompt token. Reduce only once per 256-weight block.
            std::array<__m256i, 8> quantized_groups{};
            std::array<int, 8> group_scales{};
            std::array<int, 8> group_minimums{};
            q5k_prepare_groups(
                low_bits, high_bits, scales,
                quantized_groups, group_scales, group_minimums);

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
                    const __m256i dot_lanes = q5k_q8k_scaled_dot_lanes_32(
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


std::vector<Q5KActivationTile> q5k_make_activation_tiles(
    std::span<const QuantizedQ8KActivationBlock> activations,
    std::size_t batch_size,
    std::size_t blocks_per_row) {
    constexpr std::size_t tokens_per_tile = 8U;
    if (batch_size == 0
        || batch_size > std::numeric_limits<std::size_t>::max() - (tokens_per_tile - 1U)
        || blocks_per_row > std::numeric_limits<std::size_t>::max() / batch_size
        || activations.size() != batch_size * blocks_per_row) {
        throw std::invalid_argument("Q5_K activation tile dimensions are invalid.");
    }

    const std::size_t token_tiles =
        (batch_size + tokens_per_tile - 1U) / tokens_per_tile;
    if (blocks_per_row > std::numeric_limits<std::size_t>::max() / token_tiles) {
        throw std::invalid_argument("Q5_K activation tile count overflows size_t.");
    }

    std::vector<Q5KActivationTile> tiles(blocks_per_row * token_tiles);
    for (std::size_t block = 0; block < blocks_per_row; ++block) {
        for (std::size_t tile_index = 0; tile_index < token_tiles; ++tile_index) {
            auto& tile = tiles[block * token_tiles + tile_index];
            for (std::size_t lane = 0; lane < tokens_per_tile; ++lane) {
                const std::size_t token = tile_index * tokens_per_tile + lane;
                if (token >= batch_size) continue;
                const auto& activation = activations[token * blocks_per_row + block];
                tile.scales[lane] = activation.scale;
                for (std::size_t subblock = 0; subblock < 16U; ++subblock) {
                    tile.sums[subblock * tokens_per_tile + lane] =
                        activation.sums[subblock];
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

void q5k_rows_q8k_batched_token_tiles(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const Q5KActivationTile> activations,
    std::size_t token_tiles,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t block_bytes = 176U;
    const auto weight_row_bytes = *ggml_storage_size_bytes(13, columns);
    const auto blocks_per_row = columns / block_elements;
    if (token_tiles == 0
        || blocks_per_row > std::numeric_limits<std::size_t>::max() / token_tiles
        || activations.size() != blocks_per_row * token_tiles
        || batch_size == 0 || batch_size > token_tiles * 8U) {
        throw std::invalid_argument("Q5_K tiled activation dimensions are invalid.");
    }

    const __m256i ones = _mm256_set1_epi16(1);
    std::vector<std::array<float, 8>> dot_accumulators(token_tiles);
    std::vector<std::array<float, 8>> minimum_accumulators(token_tiles);

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * weight_row_bytes, weight_row_bytes);
        for (auto& lanes : dot_accumulators) lanes.fill(0.0F);
        for (auto& lanes : minimum_accumulators) lanes.fill(0.0F);

        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const auto packed = row_data.subspan(block_index * block_bytes, block_bytes);
            const auto [d, dmin] = q5_half_pair_to_float(packed);
            const auto scales = packed.subspan(4U, 12U);
            const auto high_bits = packed.subspan(16U, 32U);
            const auto low_bits = packed.subspan(48U, 128U);

            std::array<__m256i, 8> quantized_groups{};
            std::array<int, 8> group_scales{};
            std::array<int, 8> group_minimums{};
            q5k_prepare_groups(
                low_bits, high_bits, scales,
                quantized_groups, group_scales, group_minimums);

            // Repack each 32-value Q5 group into eight four-value patterns.
            // A broadcast pattern then dots against the corresponding four
            // activations from all eight tokens in one AVX2 operation.
            alignas(32) std::array<std::array<std::uint8_t, 32>, 8> q5_bytes{};
            std::array<std::array<std::uint32_t, 8>, 8> q5_patterns{};
            for (std::size_t group = 0; group < 8U; ++group) {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(q5_bytes[group].data()),
                    quantized_groups[group]);
                for (std::size_t chunk = 0; chunk < 8U; ++chunk) {
                    std::memcpy(
                        &q5_patterns[group][chunk],
                        q5_bytes[group].data() + chunk * 4U,
                        sizeof(std::uint32_t));
                }
            }

            for (std::size_t tile_index = 0; tile_index < token_tiles; ++tile_index) {
                const auto& activation =
                    activations[block_index * token_tiles + tile_index];
                __m256i scaled_dot_lanes = _mm256_setzero_si256();
                __m256i minimum_correction = _mm256_setzero_si256();

                for (std::size_t group = 0; group < 8U; ++group) {
                    __m256i group_dot = _mm256_setzero_si256();
                    for (std::size_t chunk = 0; chunk < 8U; ++chunk) {
                        const __m256i weight_pattern = _mm256_set1_epi32(
                            static_cast<int>(q5_patterns[group][chunk]));
                        const __m256i input_values = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(
                                activation.values.data() + (group * 8U + chunk) * 32U));
                        const __m256i paired_products =
                            _mm256_maddubs_epi16(weight_pattern, input_values);
                        const __m256i dot = _mm256_madd_epi16(paired_products, ones);
                        group_dot = _mm256_add_epi32(group_dot, dot);
                    }
                    scaled_dot_lanes = _mm256_add_epi32(
                        scaled_dot_lanes,
                        _mm256_mullo_epi32(
                            group_dot, _mm256_set1_epi32(group_scales[group])));

                    // Q5_K minimum correction sums two adjacent 16-value
                    // Q8_K subblocks independently for each token lane.
                    const auto sum_offset = group * 2U * 8U;
                    const __m128i sum0_16 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(
                            activation.sums.data() + sum_offset));
                    const __m128i sum1_16 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(
                            activation.sums.data() + sum_offset + 8U));
                    const __m256i sum0 = _mm256_cvtepi16_epi32(sum0_16);
                    const __m256i sum1 = _mm256_cvtepi16_epi32(sum1_16);
                    const __m256i group_sum = _mm256_add_epi32(sum0, sum1);
                    minimum_correction = _mm256_add_epi32(
                        minimum_correction,
                        _mm256_mullo_epi32(
                            group_sum, _mm256_set1_epi32(group_minimums[group])));
                }

                const __m256 activation_scale = _mm256_mul_ps(
                    _mm256_loadu_ps(activation.scales.data()),
                    _mm256_set1_ps(d));
                __m256 accumulated = _mm256_loadu_ps(
                    dot_accumulators[tile_index].data());
                accumulated = _mm256_fmadd_ps(
                    activation_scale, _mm256_cvtepi32_ps(scaled_dot_lanes),
                    accumulated);
                _mm256_storeu_ps(
                    dot_accumulators[tile_index].data(), accumulated);

                const __m256 minimum_scale = _mm256_mul_ps(
                    _mm256_loadu_ps(activation.scales.data()),
                    _mm256_set1_ps(dmin));
                __m256 minimum = _mm256_loadu_ps(
                    minimum_accumulators[tile_index].data());
                minimum = _mm256_fmadd_ps(
                    minimum_scale, _mm256_cvtepi32_ps(minimum_correction),
                    minimum);
                _mm256_storeu_ps(
                    minimum_accumulators[tile_index].data(), minimum);
            }
        }

        for (std::size_t tile_index = 0; tile_index < token_tiles; ++tile_index) {
            const __m256 dot = _mm256_loadu_ps(dot_accumulators[tile_index].data());
            const __m256 minimum =
                _mm256_loadu_ps(minimum_accumulators[tile_index].data());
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

void q5k_rows_q8k_single(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8KActivationBlock> activations,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t block_bytes = 176U;
    const auto weight_row_bytes = *ggml_storage_size_bytes(13, columns);
    const auto blocks_per_row = columns / block_elements;

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * weight_row_bytes, weight_row_bytes);
        __m256 accumulated_lanes = _mm256_setzero_ps();
        float minimum_total = 0.0F;
        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const auto& activation = activations[block_index];
            if (activation.scale == 0.0F) continue;
            const auto packed = row_data.subspan(block_index * block_bytes, block_bytes);
            const auto [d, dmin] = q5_half_pair_to_float(packed);
            const auto scales = packed.subspan(4U, 12U);
            std::array<int, 8> group_scales{};
            std::array<int, 8> group_minimums{};
            q5k_unpack_scale_min(scales, group_scales, group_minimums);
            const auto high_bits = packed.subspan(16U, 32U);
            const auto low_bits = packed.subspan(48U, 128U);

            // Unpack each five-bit low/high group pair and consume it
            // immediately instead of storing eight YMM vectors on the stack.
            __m256i scaled_dot_lanes = _mm256_setzero_si256();
            std::int32_t minimum_correction = 0;
            const __m256i packed_high_bits = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(high_bits.data()));
            for (std::size_t pair = 0; pair < 4U; ++pair) {
                __m256i low_group;
                __m256i high_group;
                q5k_unpack_pair_32(
                    low_bits, packed_high_bits, pair * 32U, pair, low_group, high_group);
                const std::size_t low_index = pair * 2U;
                const std::size_t high_index = low_index + 1U;
                const int low_scale = group_scales[low_index];
                const int low_minimum = group_minimums[low_index];
                const int high_scale = group_scales[high_index];
                const int high_minimum = group_minimums[high_index];

                const auto low_dot = q5k_q8k_scaled_dot_lanes_32(
                    low_group, activation, low_index * 32U, static_cast<int>(low_scale));
                const auto high_dot = q5k_q8k_scaled_dot_lanes_32(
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



} // namespace

void ggml_q5_k_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    validate_q5k_matvec(encoded, rows, columns, input, output);

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    if (operations >= 750'000U && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q5k_rows(encoded, columns, input, output, begin, end);
        });
        return;
    }

    q5k_rows(encoded, columns, input, output, 0, rows);
}


void ggml_q5_k_matmul_f32_avx2(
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
        throw std::invalid_argument("Q5_K batched matrix dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(13, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q5_K batched matrix payload size does not match its dimensions.");
    }

    const auto blocks_per_row = columns / 256U;
    if (batch_size > std::numeric_limits<std::size_t>::max() / blocks_per_row) {
        throw std::invalid_argument("Q5_K activation batch size overflows size_t.");
    }
    std::vector<QuantizedQ8KActivationBlock> activations(batch_size * blocks_per_row);
    if (batch_size == 1U) {
        // Decode has contiguous activations; pack Q8_K blocks directly with
        // no temporary gather vector or intermediate block vector.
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
                q5k_rows_q8k_single(encoded, columns, activations, output, begin, end);
            });
            return;
        }
        q5k_rows_q8k_single(encoded, columns, activations, output, 0, rows);
        return;
    }

    std::vector<float> activation_column(columns);
    for (std::size_t token = 0; token < batch_size; ++token) {
        for (std::size_t feature = 0; feature < columns; ++feature) {
            const float value = input[feature * batch_size + token];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Q5_K batched input contains a non-finite activation.");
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
    if (batch_size >= 8U) {
        const std::size_t token_tiles = (batch_size + 7U) / 8U;
        auto tiled_activations = q5k_make_activation_tiles(
            activations, batch_size, blocks_per_row);
        if (operations >= 750'000U && rows >= available_threads * 2U) {
            const auto grain = std::max<std::size_t>(
                8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
            pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
                q5k_rows_q8k_batched_token_tiles(
                    encoded, columns, tiled_activations, token_tiles,
                    batch_size, output, begin, end);
            });
            return;
        }
        q5k_rows_q8k_batched_token_tiles(
            encoded, columns, tiled_activations, token_tiles,
            batch_size, output, 0, rows);
        return;
    }

    if (operations >= 750'000U && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q5k_rows_q8k_batched(encoded, columns, activations, batch_size, output, begin, end);
        });
        return;
    }

    q5k_rows_q8k_batched(encoded, columns, activations, batch_size, output, 0, rows);
}


} // namespace inference
