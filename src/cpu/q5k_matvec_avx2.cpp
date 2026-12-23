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


QuantizedQ8KActivationBlock quantize_q8k_activation_block_avx2(
    std::span<const float> source) {
    constexpr std::size_t block_elements = 256U;
    if (source.size() != block_elements) {
        throw std::invalid_argument("Q5_K Q8_K activation block must contain 256 values.");
    }

    QuantizedQ8KActivationBlock block;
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
                "Q5_K activation contains a non-finite value.");
        }
        maximum_lanes = _mm256_max_ps(maximum_lanes, absolute_values);
    }

    alignas(32) float lane_maxima[8];
    _mm256_store_ps(lane_maxima, maximum_lanes);
    const float absolute_max = *std::max_element(
        std::begin(lane_maxima), std::end(lane_maxima));
    if (absolute_max == 0.0F) return block;

    // Match the reference Q8_K signed-maximum tie break: choose the first
    // source value whose absolute magnitude equals the block maximum.
    float signed_max = 0.0F;
    const __m256 target_max = _mm256_set1_ps(absolute_max);
    for (std::size_t i = 0; i < block_elements; i += 8U) {
        const __m256 values = _mm256_loadu_ps(source.data() + i);
        const __m256 absolute_values = _mm256_andnot_ps(sign_mask, values);
        const __m256 matches = _mm256_cmp_ps(
            absolute_values, target_max, _CMP_EQ_OQ);
        const unsigned int mask = static_cast<unsigned int>(
            _mm256_movemask_ps(matches));
        if (mask != 0U) {
            signed_max = source[i + std::countr_zero(mask)];
            break;
        }
    }

    const float inverse_scale = -127.0F / signed_max;
    block.scale = 1.0F / inverse_scale;
    const __m256 inverse_scale_lanes = _mm256_set1_ps(inverse_scale);
    const __m256i minimum_quant = _mm256_set1_epi32(-127);
    const __m256i maximum_quant = _mm256_set1_epi32(127);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i zero = _mm_setzero_si128();

    // Quantize and pack sixteen signed Q8_K bytes per iteration. Calculate
    // each 16-value block sum with integer pairwise reductions, matching
    // the scalar reference quantizer exactly.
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

        __m128i pair_sums = _mm_add_epi32(
            _mm_madd_epi16(q16_0, ones16),
            _mm_madd_epi16(q16_1, ones16));
        pair_sums = _mm_hadd_epi32(pair_sums, pair_sums);
        pair_sums = _mm_hadd_epi32(pair_sums, pair_sums);
        block.sums[i / 16U] = static_cast<std::int16_t>(
            _mm_cvtsi128_si32(pair_sums));
    }
    return block;
}

void transpose_feature_major_x4_q5k(
    std::span<const float> input,
    std::size_t batch_size,
    std::size_t token_start,
    std::size_t feature_start,
    float* token_major) noexcept {
    for (std::size_t feature = 0; feature < 256U; feature += 4U) {
        __m128 row0 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 0U) * batch_size + token_start);
        __m128 row1 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 1U) * batch_size + token_start);
        __m128 row2 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 2U) * batch_size + token_start);
        __m128 row3 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 3U) * batch_size + token_start);
        _MM_TRANSPOSE4_PS(row0, row1, row2, row3);
        _mm_storeu_ps(token_major + 0U * 256U + feature, row0);
        _mm_storeu_ps(token_major + 1U * 256U + feature, row1);
        _mm_storeu_ps(token_major + 2U * 256U + feature, row2);
        _mm_storeu_ps(token_major + 3U * 256U + feature, row3);
    }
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

    // Transpose four adjacent tokens directly from feature-major storage,
    // then quantize each 256-value Q8_K block into its final batch slot. This
    // removes the per-token full-vector gather and the intermediate block copy.
    alignas(32) std::array<float, 4U * 256U> token_major_tile{};
    for (std::size_t token_start = 0; token_start < batch_size; token_start += 4U) {
        const std::size_t actual_tokens =
            std::min<std::size_t>(4U, batch_size - token_start);
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            const std::size_t feature_start = block * 256U;
            if (actual_tokens == 4U) {
                transpose_feature_major_x4_q5k(
                    input, batch_size, token_start, feature_start,
                    token_major_tile.data());
            } else {
                for (std::size_t token = 0; token < actual_tokens; ++token) {
                    float* row = token_major_tile.data() + token * 256U;
                    for (std::size_t feature = 0; feature < 256U; ++feature) {
                        const float value =
                            input[(feature_start + feature) * batch_size
                                + token_start + token];
                        row[feature] = value;
                    }
                }
            }

            for (std::size_t token = 0; token < actual_tokens; ++token) {
                const std::size_t global_token = token_start + token;
                activations[global_token * blocks_per_row + block] =
                    quantize_q8k_activation_block_avx2(
                        std::span<const float>(
                            token_major_tile.data() + token * 256U, 256U));
            }
        }
    }

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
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
