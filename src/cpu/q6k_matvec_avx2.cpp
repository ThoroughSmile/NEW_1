#include "inference/model/dequantize.hpp"
#include "inference/cpu/q6k_matvec_avx2.hpp"

#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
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

struct alignas(32) Q6KActivationTile {
    std::array<float, 8> scales{};
    // Unsigned Q8 values biased by +128 for the signed-weight AVX2 dot path.
    std::array<std::uint8_t, 2048> values{};
};

std::vector<QuantizedQ8KBlock> quantize_q8k(std::span<const float> input) {
    constexpr std::size_t block_elements = 256U;
    if (input.empty() || input.size() % block_elements != 0U) {
        throw std::invalid_argument("Q8_K activation input must contain complete 256-value blocks.");
    }

    std::vector<QuantizedQ8KBlock> blocks(input.size() / block_elements);
    const __m256 sign_mask = _mm256_set1_ps(-0.0F);
    const __m256 finite_limit = _mm256_set1_ps(std::numeric_limits<float>::max());
    const __m256i minimum_quant = _mm256_set1_epi32(-127);
    const __m256i maximum_quant = _mm256_set1_epi32(127);
    alignas(32) float lane_maxima[8];
    alignas(32) std::int32_t quantized_lanes[8];

    for (std::size_t block_index = 0; block_index < blocks.size(); ++block_index) {
        auto& block = blocks[block_index];
        const auto source = input.subspan(block_index * block_elements, block_elements);
        __m256 maximum_lanes = _mm256_setzero_ps();

        // Match Q8_K's scalar validation and maximum selection, but reduce
        // eight absolute activation values per AVX2 instruction.
        for (std::size_t i = 0; i < block_elements; i += 8U) {
            const __m256 values = _mm256_loadu_ps(source.data() + i);
            const __m256 absolute_values = _mm256_andnot_ps(sign_mask, values);
            const __m256 finite =
                _mm256_cmp_ps(absolute_values, finite_limit, _CMP_LE_OQ);
            if (_mm256_movemask_ps(finite) != 0xff) {
                throw std::invalid_argument("Q8_K activation input contains a non-finite value.");
            }
            maximum_lanes = _mm256_max_ps(maximum_lanes, absolute_values);
        }

        _mm256_store_ps(lane_maxima, maximum_lanes);
        float absolute_max = 0.0F;
        for (const float lane_maximum : lane_maxima) {
            absolute_max = std::max(absolute_max, lane_maximum);
        }
        if (absolute_max == 0.0F) continue;

        // Keep the original rule: the first occurrence of the absolute
        // maximum selects the signed scale used by the Q8_K block.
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

        // CVTPS2DQ obeys MXCSR rounding, the same rounding mode as nearbyint.
        // Eight Q8 values are quantized per iteration; sixteen-value sums are
        // still accumulated in the original scalar order.
        for (std::size_t i = 0; i < block_elements; i += 8U) {
            const __m256 values = _mm256_loadu_ps(source.data() + i);
            const __m256 scaled = _mm256_mul_ps(values, inverse_scale_lanes);
            __m256i quantized = _mm256_cvtps_epi32(scaled);
            quantized = _mm256_min_epi32(quantized, maximum_quant);
            quantized = _mm256_max_epi32(quantized, minimum_quant);
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(quantized_lanes), quantized);

            for (std::size_t lane = 0; lane < 8U; ++lane) {
                const int value = static_cast<int>(quantized_lanes[lane]);
                block.values[i + lane] = static_cast<std::int8_t>(value);
                const std::size_t subblock = (i + lane) / 16U;
                block.sums[subblock] = static_cast<std::int16_t>(
                    static_cast<int>(block.sums[subblock]) + value);
            }
        }
    }
    return blocks;
}

// Quantize eight adjacent tokens directly from the engine's feature-major
// activation matrix into the tiled Q8_K layout consumed by the Q6_K GEMM.
// This removes the per-token gather buffers and the separate tile-repacking pass.
std::vector<Q6KActivationTile> q6k_quantize_feature_major_tiles_avx2(
    std::span<const float> input,
    std::size_t batch_size,
    std::size_t columns) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t tokens_per_tile = 8U;
    if (batch_size == 0U
        || batch_size > std::numeric_limits<std::size_t>::max() - (tokens_per_tile - 1U)
        || columns == 0U || columns % block_elements != 0U
        || columns > std::numeric_limits<std::size_t>::max() / batch_size
        || input.size() != columns * batch_size) {
        throw std::invalid_argument("Q6_K feature-major activation dimensions are invalid.");
    }

    const std::size_t blocks_per_row = columns / block_elements;
    const std::size_t token_tiles =
        (batch_size + tokens_per_tile - 1U) / tokens_per_tile;
    if (blocks_per_row > std::numeric_limits<std::size_t>::max() / token_tiles) {
        throw std::invalid_argument("Q6_K activation tile count overflows size_t.");
    }

    std::vector<Q6KActivationTile> tiles(blocks_per_row * token_tiles);
    const __m256 sign_mask = _mm256_set1_ps(-0.0F);
    const __m256 finite_limit = _mm256_set1_ps(std::numeric_limits<float>::max());
    const __m256i minimum_quant = _mm256_set1_epi32(-127);
    const __m256i maximum_quant = _mm256_set1_epi32(127);

    alignas(32) float maximum_lanes[8];
    alignas(32) float signed_maximum_lanes[8];
    alignas(32) float inverse_scale_lanes[8];
    alignas(32) std::int32_t quantized_lanes[8];

    for (std::size_t block = 0; block < blocks_per_row; ++block) {
        const std::size_t feature_start = block * block_elements;
        for (std::size_t tile_index = 0; tile_index < token_tiles; ++tile_index) {
            const std::size_t token_start = tile_index * tokens_per_tile;
            const std::size_t valid_lanes =
                std::min(tokens_per_tile, batch_size - token_start);
            const int valid_bits = (1 << static_cast<int>(valid_lanes)) - 1;
            const __m256i lane_mask = _mm256_setr_epi32(
                valid_lanes > 0U ? -1 : 0,
                valid_lanes > 1U ? -1 : 0,
                valid_lanes > 2U ? -1 : 0,
                valid_lanes > 3U ? -1 : 0,
                valid_lanes > 4U ? -1 : 0,
                valid_lanes > 5U ? -1 : 0,
                valid_lanes > 6U ? -1 : 0,
                valid_lanes > 7U ? -1 : 0);
            const auto load_tokens = [&](std::size_t feature) noexcept {
                const float* source =
                    input.data() + (feature_start + feature) * batch_size + token_start;
                return valid_lanes == tokens_per_tile
                    ? _mm256_loadu_ps(source)
                    : _mm256_maskload_ps(source, lane_mask);
            };

            auto& tile = tiles[block * token_tiles + tile_index];
            __m256 maximum_absolute = _mm256_setzero_ps();
            __m256 signed_maximum = _mm256_setzero_ps();

            // Find each token's absolute maximum and preserve the first
            // signed value attaining it, matching quantize_q8k exactly.
            for (std::size_t feature = 0; feature < block_elements; ++feature) {
                const __m256 values = load_tokens(feature);
                const __m256 absolute_values = _mm256_andnot_ps(sign_mask, values);
                const __m256 finite =
                    _mm256_cmp_ps(absolute_values, finite_limit, _CMP_LE_OQ);
                if ((_mm256_movemask_ps(finite) & valid_bits) != valid_bits) {
                    throw std::invalid_argument(
                        "Q6_K batched input contains a non-finite activation.");
                }

                const __m256 is_new_maximum =
                    _mm256_cmp_ps(absolute_values, maximum_absolute, _CMP_GT_OQ);
                signed_maximum =
                    _mm256_blendv_ps(signed_maximum, values, is_new_maximum);
                maximum_absolute =
                    _mm256_max_ps(maximum_absolute, absolute_values);
            }

            _mm256_store_ps(maximum_lanes, maximum_absolute);
            _mm256_store_ps(signed_maximum_lanes, signed_maximum);
            std::fill(std::begin(inverse_scale_lanes),
                      std::end(inverse_scale_lanes), 0.0F);
            for (std::size_t lane = 0; lane < valid_lanes; ++lane) {
                if (maximum_lanes[lane] == 0.0F) {
                    continue;
                }
                const float inverse_scale = -127.0F / signed_maximum_lanes[lane];
                inverse_scale_lanes[lane] = inverse_scale;
                tile.scales[lane] = 1.0F / inverse_scale;
            }
            const __m256 inverse_scale = _mm256_load_ps(inverse_scale_lanes);

            // Quantize one feature across eight tokens per instruction. The
            // stores transpose directly into [32-feature piece][token][4 values].
            for (std::size_t feature = 0; feature < block_elements; ++feature) {
                const __m256 values = load_tokens(feature);
                const __m256 scaled = _mm256_mul_ps(values, inverse_scale);
                __m256i quantized = _mm256_cvtps_epi32(scaled);
                quantized = _mm256_min_epi32(quantized, maximum_quant);
                quantized = _mm256_max_epi32(quantized, minimum_quant);
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(quantized_lanes), quantized);

                const std::size_t value_offset =
                    (feature / 4U) * 32U + (feature % 4U);
                for (std::size_t lane = 0; lane < valid_lanes; ++lane) {
                    // Q6_K's signed weights are dotted with unsigned Q8
                    // activations biased by +128. The weight-side offset
                    // correction is calculated once per weight block below.
                    tile.values[value_offset + lane * 4U] =
                        static_cast<std::uint8_t>(quantized_lanes[lane] + 128);
                }
            }
        }
    }
    return tiles;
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
                const auto& activation = activations[token * blocks_per_row + block_index];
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

void q6k_rows_q8k_batched_token_tiles(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const Q6KActivationTile> activations,
    std::size_t token_tiles,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t block_bytes = 210U;
    const auto weight_row_bytes = *ggml_storage_size_bytes(14, columns);
    const auto blocks_per_row = columns / block_elements;
    if (token_tiles == 0
        || blocks_per_row > std::numeric_limits<std::size_t>::max() / token_tiles
        || activations.size() != blocks_per_row * token_tiles
        || batch_size == 0 || batch_size > token_tiles * 8U) {
        throw std::invalid_argument("Q6_K tiled activation dimensions are invalid.");
    }

    const __m256i low_two_bits = _mm256_set1_epi8(0x03);
    const __m256i low_nibble = _mm256_set1_epi8(0x0f);
    const __m256i bits_2_3 = _mm256_set1_epi8(0x0c);
    const __m256i bits_4_5 = _mm256_set1_epi8(0x30);
    const __m256i bits_6_7 = _mm256_set1_epi8(static_cast<char>(0xc0));

    std::vector<std::array<float, 8>> accumulators(token_tiles);
    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * weight_row_bytes, weight_row_bytes);
        for (auto& accumulator : accumulators) accumulator.fill(0.0F);

        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const auto packed =
                row_data.subspan(block_index * block_bytes, block_bytes);
            const __m128i scales = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(packed.data() + 192U));

            // Reconstruct the eight 32-value Q6 groups once for this weight block.
            const __m256i ql0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed.data()));
            const __m256i ql1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed.data() + 32U));
            const __m256i qh0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed.data() + 128U));

            const __m256i qh00 = _mm256_slli_epi16(
                _mm256_and_si256(qh0, low_two_bits), 4);
            const __m256i qh01 = _mm256_slli_epi16(
                _mm256_and_si256(qh0, bits_2_3), 2);
            const __m256i qh02 = _mm256_and_si256(qh0, bits_4_5);
            const __m256i qh03 = _mm256_srli_epi16(
                _mm256_and_si256(qh0, bits_6_7), 2);

            const __m256i q0 = _mm256_or_si256(
                _mm256_and_si256(ql0, low_nibble), qh00);
            const __m256i q1 = _mm256_or_si256(
                _mm256_and_si256(ql1, low_nibble), qh01);
            const __m256i q2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), low_nibble), qh02);
            const __m256i q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), low_nibble), qh03);

            const __m256i ql2 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed.data() + 64U));
            const __m256i ql3 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed.data() + 96U));
            const __m256i qh1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed.data() + 160U));

            const __m256i qh10 = _mm256_slli_epi16(
                _mm256_and_si256(qh1, low_two_bits), 4);
            const __m256i qh11 = _mm256_slli_epi16(
                _mm256_and_si256(qh1, bits_2_3), 2);
            const __m256i qh12 = _mm256_and_si256(qh1, bits_4_5);
            const __m256i qh13 = _mm256_srli_epi16(
                _mm256_and_si256(qh1, bits_6_7), 2);

            const __m256i q4 = _mm256_or_si256(
                _mm256_and_si256(ql2, low_nibble), qh10);
            const __m256i q5 = _mm256_or_si256(
                _mm256_and_si256(ql3, low_nibble), qh11);
            const __m256i q6 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql2, 4), low_nibble), qh12);
            const __m256i q7 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql3, 4), low_nibble), qh13);
            const __m256i q_values[8] = {q0, q1, q2, q3, q4, q5, q6, q7};

            alignas(16) std::array<std::int8_t, 16> scale_bytes{};
            _mm_store_si128(
                reinterpret_cast<__m128i*>(scale_bytes.data()), scales);

            // Move Q6_K's -32 weight offset to the activation side. The
            // activations are pre-biased by +128, so only one weight-only
            // correction is needed per 256-value block, not per token tile.
            const __m256i q6_bias = _mm256_set1_epi8(32);
            const __m128i ones8 = _mm_set1_epi8(1);
            const __m128i ones16 = _mm_set1_epi16(1);
            const auto sum_four_i32 = [](__m128i value) noexcept {
                value = _mm_hadd_epi32(value, value);
                value = _mm_hadd_epi32(value, value);
                return _mm_cvtsi128_si32(value);
            };

            alignas(32) std::array<std::array<std::int8_t, 32>, 8> q_bytes{};
            std::array<std::array<std::int32_t, 8>, 8> q_patterns{};
            std::int32_t weighted_q6_sum = 0;
            for (std::size_t piece = 0; piece < 8U; ++piece) {
                const __m256i signed_weights =
                    _mm256_sub_epi8(q_values[piece], q6_bias);
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(q_bytes[piece].data()),
                    signed_weights);
                for (std::size_t chunk = 0; chunk < 8U; ++chunk) {
                    std::memcpy(
                        &q_patterns[piece][chunk],
                        q_bytes[piece].data() + chunk * 4U,
                        sizeof(std::int32_t));
                }

                // The low/high 16-value halves have independent Q6 scales.
                const __m128i low_values = _mm256_castsi256_si128(signed_weights);
                const __m128i high_values = _mm256_extracti128_si256(signed_weights, 1);
                const __m128i low_pairs = _mm_maddubs_epi16(ones8, low_values);
                const __m128i high_pairs = _mm_maddubs_epi16(ones8, high_values);
                const __m128i low_quads = _mm_madd_epi16(low_pairs, ones16);
                const __m128i high_quads = _mm_madd_epi16(high_pairs, ones16);
                const int scale0 = static_cast<int>(scale_bytes[piece * 2U]);
                const int scale1 = static_cast<int>(scale_bytes[piece * 2U + 1U]);
                weighted_q6_sum += sum_four_i32(low_quads) * scale0
                    + sum_four_i32(high_quads) * scale1;
            }
            const std::int32_t weight_offset_correction = weighted_q6_sum * 128;
            const __m256i weight_offset_vector =
                _mm256_set1_epi32(weight_offset_correction);
            const float weight_scale = q6_half_to_float(q6_u16(packed, 208U));

            const __m256 weight_scale_vector = _mm256_set1_ps(weight_scale);

            // Process two eight-token tiles together. Q6 weight patterns and
            // their per-piece scales are broadcast once and reused across 16 tokens.
            for (std::size_t tile_index = 0; tile_index < token_tiles;
                 tile_index += 2U) {
                const auto& activation0 =
                    activations[block_index * token_tiles + tile_index];
                const bool has_second_tile = tile_index + 1U < token_tiles;
                const Q6KActivationTile* activation1 = has_second_tile
                    ? &activations[block_index * token_tiles + tile_index + 1U]
                    : nullptr;

                __m256i integer_sum0 = _mm256_setzero_si256();
                __m256i integer_sum1 = _mm256_setzero_si256();

                for (std::size_t piece = 0; piece < 8U; ++piece) {
                    const int scale0 = static_cast<int>(scale_bytes[piece * 2U]);
                    const int scale1 = static_cast<int>(scale_bytes[piece * 2U + 1U]);
                    const __m256i scale_vector0 =
                        _mm256_set1_epi16(static_cast<short>(scale0));
                    const __m256i scale_vector1 =
                        _mm256_set1_epi16(static_cast<short>(scale1));

                    for (std::size_t chunk = 0; chunk < 8U; ++chunk) {
                        const __m256i q6_values = _mm256_set1_epi32(
                            static_cast<int>(q_patterns[piece][chunk]));
                        const __m256i& q6_scale =
                            chunk < 4U ? scale_vector0 : scale_vector1;
                        const auto activation_offset = (piece * 8U + chunk) * 32U;

                        const __m256i q8_values0 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(
                                activation0.values.data() + activation_offset));
                        const __m256i paired_products0 =
                            _mm256_maddubs_epi16(q8_values0, q6_values);
                        const __m256i scaled_products0 = _mm256_madd_epi16(
                            paired_products0, q6_scale);
                        integer_sum0 = _mm256_add_epi32(
                            integer_sum0, scaled_products0);

                        if (has_second_tile) {
                            const __m256i q8_values1 = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(
                                    activation1->values.data() + activation_offset));
                            const __m256i paired_products1 =
                                _mm256_maddubs_epi16(q8_values1, q6_values);
                            const __m256i scaled_products1 = _mm256_madd_epi16(
                                paired_products1, q6_scale);
                            integer_sum1 = _mm256_add_epi32(
                                integer_sum1, scaled_products1);
                        }
                    }


                }

                integer_sum0 = _mm256_sub_epi32(
                    integer_sum0, weight_offset_vector);
                const __m256 activation_scales0 = _mm256_mul_ps(
                    _mm256_loadu_ps(activation0.scales.data()),
                    weight_scale_vector);
                __m256 accumulated0 = _mm256_loadu_ps(
                    accumulators[tile_index].data());
                accumulated0 = _mm256_fmadd_ps(
                    activation_scales0, _mm256_cvtepi32_ps(integer_sum0),
                    accumulated0);
                _mm256_storeu_ps(
                    accumulators[tile_index].data(), accumulated0);

                if (has_second_tile) {
                    integer_sum1 = _mm256_sub_epi32(
                        integer_sum1, weight_offset_vector);
                    const __m256 activation_scales1 = _mm256_mul_ps(
                        _mm256_loadu_ps(activation1->scales.data()),
                        weight_scale_vector);
                    __m256 accumulated1 = _mm256_loadu_ps(
                        accumulators[tile_index + 1U].data());
                    accumulated1 = _mm256_fmadd_ps(
                        activation_scales1, _mm256_cvtepi32_ps(integer_sum1),
                        accumulated1);
                    _mm256_storeu_ps(
                        accumulators[tile_index + 1U].data(), accumulated1);
                }
            }
        }

        for (std::size_t tile_index = 0; tile_index < token_tiles; ++tile_index) {
            alignas(32) float result[8];
            _mm256_store_ps(
                result, _mm256_loadu_ps(accumulators[tile_index].data()));
            for (std::size_t lane = 0; lane < 8U; ++lane) {
                const std::size_t token = tile_index * 8U + lane;
                if (token < batch_size) {
                    output[row * batch_size + token] = result[lane];
                }
            }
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

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;

    // Prefill uses the direct feature-major packer. Single-token decode and
    // small batches retain the established Q8_K quantizer and fallback GEMM.
    if (batch_size >= 8U) {
        const std::size_t token_tiles = (batch_size + 7U) / 8U;
        auto tiled_activations =
            q6k_quantize_feature_major_tiles_avx2(input, batch_size, columns);
        if (operations >= 750'000U && rows >= available_threads * 2U) {
            const auto grain = std::max<std::size_t>(
                8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
            pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
                q6k_rows_q8k_batched_token_tiles(
                    encoded, columns, tiled_activations, token_tiles,
                    batch_size, output, begin, end);
            });
            return;
        }
        q6k_rows_q8k_batched_token_tiles(
            encoded, columns, tiled_activations, token_tiles,
            batch_size, output, 0, rows);
        return;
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
        std::copy(packed.begin(), packed.end(),
                  activations.begin() + static_cast<std::ptrdiff_t>(token * blocks_per_row));
    }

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



namespace {

// IK llama's Q6_K_R4 block layout. Four ordinary Q6_K rows are interleaved
// without changing their quantized values or total encoded byte count.
constexpr std::size_t q6k_r4_d_offset = 0U;
constexpr std::size_t q6k_r4_scales_offset = 8U;
constexpr std::size_t q6k_r4_qh_offset = 72U;
constexpr std::size_t q6k_r4_ql_offset = 328U;
constexpr std::size_t q6k_r4_block_bytes = 840U;

void q6k_decode_unsigned_lanes(
    std::span<const std::byte> block,
    std::span<std::uint8_t, 256> lanes) noexcept {
    const auto* ql = reinterpret_cast<const std::uint8_t*>(block.data());
    const auto* qh = reinterpret_cast<const std::uint8_t*>(block.data() + 128U);
    for (std::size_t offset = 0; offset < 256U; offset += 128U) {
        for (std::size_t i = 0; i < 32U; ++i) {
            lanes[offset + i] = static_cast<std::uint8_t>(
                (ql[i] & 0x0fU) | (((qh[i] >> 0U) & 0x03U) << 4U));
            lanes[offset + i + 32U] = static_cast<std::uint8_t>(
                (ql[i + 32U] & 0x0fU) | (((qh[i] >> 2U) & 0x03U) << 4U));
            lanes[offset + i + 64U] = static_cast<std::uint8_t>(
                (ql[i] >> 4U) | (((qh[i] >> 4U) & 0x03U) << 4U));
            lanes[offset + i + 96U] = static_cast<std::uint8_t>(
                (ql[i + 32U] >> 4U) | (((qh[i] >> 6U) & 0x03U) << 4U));
        }
        ql += 64U;
        qh += 32U;
    }
}

void q6k_rows_r4_q8k(
    std::span<const std::byte> repacked,
    std::size_t rows,
    std::size_t columns,
    std::span<const QuantizedQ8KBlock> activations,
    std::span<float> output,
    std::size_t group_begin,
    std::size_t group_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t source_block_bytes = 210U;
    const std::size_t blocks_per_row = columns / block_elements;
    const std::size_t source_row_bytes = blocks_per_row * source_block_bytes;
    const std::size_t r4_group_bytes = source_row_bytes * 4U;
    const std::size_t expected_groups = rows / 4U;
    if (group_begin > group_end || group_end > expected_groups
        || activations.size() != blocks_per_row) {
        throw std::invalid_argument("Q6_K_R4 execution dimensions are invalid.");
    }

    const __m256i low_nibble = _mm256_set1_epi8(0x0f);
    const __m256i scale_nibble = _mm256_set1_epi8(0x30);
    const __m256i one16 = _mm256_set1_epi16(1);
    alignas(32) static constexpr std::uint8_t shuffle_bytes[32] = {
        0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
        0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15
    };
    const __m256i scale_shuffle =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(shuffle_bytes));

    for (std::size_t group = group_begin; group < group_end; ++group) {
        __m256 accumulator = _mm256_setzero_ps();
        const std::size_t group_offset = group * r4_group_bytes;

        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const auto block = repacked.subspan(
                group_offset + block_index * q6k_r4_block_bytes,
                q6k_r4_block_bytes);
            const auto& activation = activations[block_index];
            if (activation.scale == 0.0F) continue;

            const __m128i half_scales = _mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(block.data() + q6k_r4_d_offset));
            const __m128 row_scales = _mm_cvtph_ps(half_scales);
            // Low and high 128-bit halves each contain the four row scales.
            const __m256 row_scales8 = _mm256_set_m128(row_scales, row_scales);
            const __m256 negative_offset = _mm256_mul_ps(
                row_scales8, _mm256_set1_ps(-32.0F * activation.scale));

            const auto* packed_scales =
                reinterpret_cast<const std::uint8_t*>(block.data() + q6k_r4_scales_offset);
            const __m256i t1 = _mm256_shuffle_epi8(
                _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(packed_scales + 0U))),
                scale_shuffle);
            const __m256i t2 = _mm256_shuffle_epi8(
                _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(packed_scales + 16U))),
                scale_shuffle);
            const __m256i t3 = _mm256_shuffle_epi8(
                _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(packed_scales + 32U))),
                scale_shuffle);
            const __m256i t4 = _mm256_shuffle_epi8(
                _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(packed_scales + 48U))),
                scale_shuffle);
            const __m256i s1 = _mm256_set_m128i(
                _mm256_extracti128_si256(t3, 0),
                _mm256_extracti128_si256(t1, 0));
            const __m256i s2 = _mm256_set_m128i(
                _mm256_extracti128_si256(t3, 1),
                _mm256_extracti128_si256(t1, 1));
            const __m256i s3 = _mm256_set_m128i(
                _mm256_extracti128_si256(t4, 0),
                _mm256_extracti128_si256(t2, 0));
            const __m256i s4 = _mm256_set_m128i(
                _mm256_extracti128_si256(t4, 1),
                _mm256_extracti128_si256(t2, 1));

            // Q6_K stores unsigned 0..63 values. Correct the -32 offset
            // before accumulating the four output rows in SIMD lanes.
            const __m256i activation_sums = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(activation.sums.data()));
            __m256i offset_sum = _mm256_setzero_si256();
            offset_sum = _mm256_add_epi32(
                offset_sum, _mm256_madd_epi16(
                    s1, _mm256_shuffle_epi32(activation_sums, 0x00)));
            offset_sum = _mm256_add_epi32(
                offset_sum, _mm256_madd_epi16(
                    s2, _mm256_shuffle_epi32(activation_sums, 0x55)));
            offset_sum = _mm256_add_epi32(
                offset_sum, _mm256_madd_epi16(
                    s3, _mm256_shuffle_epi32(activation_sums, 0xaa)));
            offset_sum = _mm256_add_epi32(
                offset_sum, _mm256_madd_epi16(
                    s4, _mm256_shuffle_epi32(activation_sums, 0xff)));
            accumulator = _mm256_fmadd_ps(
                negative_offset, _mm256_cvtepi32_ps(offset_sum), accumulator);

            const auto* ql = reinterpret_cast<const __m256i*>(
                block.data() + q6k_r4_ql_offset);
            const auto* qh = reinterpret_cast<const __m256i*>(
                block.data() + q6k_r4_qh_offset);
            const auto* scale_words = reinterpret_cast<const std::uint8_t*>(
                block.data() + q6k_r4_scales_offset);

            for (std::size_t group32 = 0; group32 < 8U; ++group32) {
                const __m256i low1 = _mm256_loadu_si256(ql + group32 * 2U);
                const __m256i low2 = _mm256_loadu_si256(ql + group32 * 2U + 1U);
                const __m256i high = _mm256_loadu_si256(qh + group32);
                const __m256i qx0 = _mm256_or_si256(
                    _mm256_and_si256(low1, low_nibble),
                    _mm256_and_si256(scale_nibble, _mm256_slli_epi16(high, 4)));
                const __m256i qx1 = _mm256_or_si256(
                    _mm256_and_si256(low2, low_nibble),
                    _mm256_and_si256(scale_nibble, high));
                const __m256i qx2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(low1, 4), low_nibble),
                    _mm256_and_si256(scale_nibble, _mm256_slli_epi16(high, 2)));
                const __m256i qx3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(low2, 4), low_nibble),
                    _mm256_and_si256(scale_nibble, _mm256_srli_epi16(high, 2)));

                const __m256i q8 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(
                        activation.values.data() + group32 * 32U));
                const __m256i p01 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(qx0, _mm256_shuffle_epi32(q8, 0x00)),
                    _mm256_maddubs_epi16(qx1, _mm256_shuffle_epi32(q8, 0x55)));
                const __m256i p23 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(qx2, _mm256_shuffle_epi32(q8, 0xaa)),
                    _mm256_maddubs_epi16(qx3, _mm256_shuffle_epi32(q8, 0xff)));
                const __m256i dot_sum = _mm256_add_epi32(
                    _mm256_madd_epi16(one16, p01),
                    _mm256_madd_epi16(one16, p23));

                const __m128i scale_bytes = _mm_loadl_epi64(
                    reinterpret_cast<const __m128i*>(scale_words + 8U * group32));
                const __m256i scale_i32 = _mm256_cvtepi8_epi32(scale_bytes);
                const __m256 scales = _mm256_mul_ps(
                    row_scales8,
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(scale_i32),
                        _mm256_set1_ps(activation.scale)));
                accumulator = _mm256_fmadd_ps(
                    scales, _mm256_cvtepi32_ps(dot_sum), accumulator);
            }
        }

        const __m128 four_row_result = _mm_add_ps(
            _mm256_castps256_ps128(accumulator),
            _mm256_extractf128_ps(accumulator, 1));
        _mm_storeu_ps(output.data() + group * 4U, four_row_result);
    }
}


void q6k_rows_r4_q8k_batched(
    std::span<const std::byte> repacked,
    std::size_t rows,
    std::size_t columns,
    std::span<const QuantizedQ8KBlock> activations,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t group_begin,
    std::size_t group_end) {
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t source_block_bytes = 210U;
    const std::size_t blocks_per_row = columns / block_elements;
    const std::size_t source_row_bytes = blocks_per_row * source_block_bytes;
    const std::size_t r4_group_bytes = source_row_bytes * 4U;
    const std::size_t groups = rows / 4U;
    if (group_begin > group_end || group_end > groups
        || activations.size() != batch_size * blocks_per_row
        || batch_size == 0U || output.size() != rows * batch_size) {
        throw std::invalid_argument("Q6_K_R4 batched execution dimensions are invalid.");
    }

    const __m256i low_nibble = _mm256_set1_epi8(0x0f);
    const __m256i scale_nibble = _mm256_set1_epi8(0x30);
    const __m256i one16 = _mm256_set1_epi16(1);
    alignas(32) static constexpr std::uint8_t shuffle_bytes[32] = {
        0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
        0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15
    };
    const __m256i scale_shuffle =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(shuffle_bytes));

    // Allocate worker-local token accumulators once, then reuse them for
    // every four-row weight group instead of allocating once per group.
    std::vector<std::array<float, 8>> accumulators(batch_size);
    for (std::size_t group = group_begin; group < group_end; ++group) {
        for (auto& accumulator : accumulators) accumulator.fill(0.0F);
        const std::size_t group_offset = group * r4_group_bytes;

        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const auto block = repacked.subspan(
                group_offset + block_index * q6k_r4_block_bytes,
                q6k_r4_block_bytes);
            const __m128i half_scales = _mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(block.data() + q6k_r4_d_offset));
            const __m128 row_scales = _mm_cvtph_ps(half_scales);
            const __m256 row_scales8 = _mm256_set_m128(row_scales, row_scales);

            const auto* packed_scales =
                reinterpret_cast<const std::uint8_t*>(block.data() + q6k_r4_scales_offset);
            const __m256i t1 = _mm256_shuffle_epi8(
                _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(packed_scales + 0U))),
                scale_shuffle);
            const __m256i t2 = _mm256_shuffle_epi8(
                _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(packed_scales + 16U))),
                scale_shuffle);
            const __m256i t3 = _mm256_shuffle_epi8(
                _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(packed_scales + 32U))),
                scale_shuffle);
            const __m256i t4 = _mm256_shuffle_epi8(
                _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(packed_scales + 48U))),
                scale_shuffle);
            const __m256i s1 = _mm256_set_m128i(
                _mm256_extracti128_si256(t3, 0),
                _mm256_extracti128_si256(t1, 0));
            const __m256i s2 = _mm256_set_m128i(
                _mm256_extracti128_si256(t3, 1),
                _mm256_extracti128_si256(t1, 1));
            const __m256i s3 = _mm256_set_m128i(
                _mm256_extracti128_si256(t4, 0),
                _mm256_extracti128_si256(t2, 0));
            const __m256i s4 = _mm256_set_m128i(
                _mm256_extracti128_si256(t4, 1),
                _mm256_extracti128_si256(t2, 1));

            // Apply the Q6_K -32 zero-point correction once for each token,
            // reusing the four-row scale vectors for the entire prompt batch.
            for (std::size_t token = 0; token < batch_size; ++token) {
                const auto& activation = activations[token * blocks_per_row + block_index];
                if (activation.scale == 0.0F) continue;
                const __m256i activation_sums = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(activation.sums.data()));
                __m256i offset_sum = _mm256_setzero_si256();
                offset_sum = _mm256_add_epi32(
                    offset_sum, _mm256_madd_epi16(
                        s1, _mm256_shuffle_epi32(activation_sums, 0x00)));
                offset_sum = _mm256_add_epi32(
                    offset_sum, _mm256_madd_epi16(
                        s2, _mm256_shuffle_epi32(activation_sums, 0x55)));
                offset_sum = _mm256_add_epi32(
                    offset_sum, _mm256_madd_epi16(
                        s3, _mm256_shuffle_epi32(activation_sums, 0xaa)));
                offset_sum = _mm256_add_epi32(
                    offset_sum, _mm256_madd_epi16(
                        s4, _mm256_shuffle_epi32(activation_sums, 0xff)));
                const __m256 negative_offset = _mm256_mul_ps(
                    row_scales8, _mm256_set1_ps(-32.0F * activation.scale));
                __m256 accumulator = _mm256_loadu_ps(accumulators[token].data());
                accumulator = _mm256_fmadd_ps(
                    negative_offset, _mm256_cvtepi32_ps(offset_sum), accumulator);
                _mm256_storeu_ps(accumulators[token].data(), accumulator);
            }

            const auto* ql = reinterpret_cast<const __m256i*>(
                block.data() + q6k_r4_ql_offset);
            const auto* qh = reinterpret_cast<const __m256i*>(
                block.data() + q6k_r4_qh_offset);
            const auto* scale_words = reinterpret_cast<const std::uint8_t*>(
                block.data() + q6k_r4_scales_offset);

            // Unpack each 32-value Q6_K group once, then reuse that weight
            // panel across every token in this prefill batch.
            for (std::size_t group32 = 0; group32 < 8U; ++group32) {
                const __m256i low1 = _mm256_loadu_si256(ql + group32 * 2U);
                const __m256i low2 = _mm256_loadu_si256(ql + group32 * 2U + 1U);
                const __m256i high = _mm256_loadu_si256(qh + group32);
                const __m256i qx0 = _mm256_or_si256(
                    _mm256_and_si256(low1, low_nibble),
                    _mm256_and_si256(scale_nibble, _mm256_slli_epi16(high, 4)));
                const __m256i qx1 = _mm256_or_si256(
                    _mm256_and_si256(low2, low_nibble),
                    _mm256_and_si256(scale_nibble, high));
                const __m256i qx2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(low1, 4), low_nibble),
                    _mm256_and_si256(scale_nibble, _mm256_slli_epi16(high, 2)));
                const __m256i qx3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(low2, 4), low_nibble),
                    _mm256_and_si256(scale_nibble, _mm256_srli_epi16(high, 2)));
                const __m128i scale_bytes = _mm_loadl_epi64(
                    reinterpret_cast<const __m128i*>(scale_words + 8U * group32));
                const __m256i scale_i32 = _mm256_cvtepi8_epi32(scale_bytes);

                for (std::size_t token = 0; token < batch_size; ++token) {
                    const auto& activation = activations[token * blocks_per_row + block_index];
                    if (activation.scale == 0.0F) continue;
                    const __m256i q8 = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(
                            activation.values.data() + group32 * 32U));
                    const __m256i p01 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(qx0, _mm256_shuffle_epi32(q8, 0x00)),
                        _mm256_maddubs_epi16(qx1, _mm256_shuffle_epi32(q8, 0x55)));
                    const __m256i p23 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(qx2, _mm256_shuffle_epi32(q8, 0xaa)),
                        _mm256_maddubs_epi16(qx3, _mm256_shuffle_epi32(q8, 0xff)));
                    const __m256i dot_sum = _mm256_add_epi32(
                        _mm256_madd_epi16(one16, p01),
                        _mm256_madd_epi16(one16, p23));
                    const __m256 scales = _mm256_mul_ps(
                        row_scales8,
                        _mm256_mul_ps(
                            _mm256_cvtepi32_ps(scale_i32),
                            _mm256_set1_ps(activation.scale)));
                    __m256 accumulator = _mm256_loadu_ps(accumulators[token].data());
                    accumulator = _mm256_fmadd_ps(
                        scales, _mm256_cvtepi32_ps(dot_sum), accumulator);
                    _mm256_storeu_ps(accumulators[token].data(), accumulator);
                }
            }
        }

        for (std::size_t token = 0; token < batch_size; ++token) {
            const __m256 accumulated =
                _mm256_loadu_ps(accumulators[token].data());
            const __m128 four_row_result = _mm_add_ps(
                _mm256_castps256_ps128(accumulated),
                _mm256_extractf128_ps(accumulated, 1));
            alignas(16) float row_values[4];
            _mm_store_ps(row_values, four_row_result);
            for (std::size_t row = 0; row < 4U; ++row) {
                output[(group * 4U + row) * batch_size + token] = row_values[row];
            }
        }
    }
}
} // namespace

void ggml_q6_k_repack_rows_interleaved4_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<std::byte> repacked) {
    constexpr std::size_t source_block_bytes = 210U;
    if (rows == 0U || rows % 4U != 0U || columns == 0U || columns % 256U != 0U
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q6_K_R4 repack dimensions are invalid.");
    }
    const std::size_t blocks_per_row = columns / 256U;
    if (blocks_per_row > std::numeric_limits<std::size_t>::max() / source_block_bytes
        || rows > std::numeric_limits<std::size_t>::max()
            / (blocks_per_row * source_block_bytes)) {
        throw std::invalid_argument("Q6_K_R4 repack size overflows size_t.");
    }
    const std::size_t row_bytes = blocks_per_row * source_block_bytes;
    const std::size_t required = rows * row_bytes;
    if (encoded.size() != required || repacked.size() != required) {
        throw std::invalid_argument("Q6_K_R4 repack spans do not match tensor dimensions.");
    }

    for (std::size_t group = 0; group < rows / 4U; ++group) {
        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            const std::size_t out_offset =
                group * row_bytes * 4U + block_index * q6k_r4_block_bytes;
            auto out = repacked.subspan(out_offset, q6k_r4_block_bytes);
            auto* out_bytes = reinterpret_cast<std::uint8_t*>(out.data());
            for (std::size_t row_in_group = 0; row_in_group < 4U; ++row_in_group) {
                const std::size_t row = group * 4U + row_in_group;
                const auto source = encoded.subspan(
                    row * row_bytes + block_index * source_block_bytes,
                    source_block_bytes);
                const std::uint16_t d = q6_u16(source, 208U);
                out_bytes[q6k_r4_d_offset + row_in_group * 2U + 0U] =
                    static_cast<std::uint8_t>(d & 0xffU);
                out_bytes[q6k_r4_d_offset + row_in_group * 2U + 1U] =
                    static_cast<std::uint8_t>(d >> 8U);

                alignas(32) std::array<std::uint8_t, 256> lanes{};
                q6k_decode_unsigned_lanes(source, lanes);
                const auto* scales = reinterpret_cast<const std::uint8_t*>(
                    source.data() + 192U);
                const std::size_t k = row_in_group;

                for (std::size_t ib = 0; ib < 8U; ++ib) {
                    out_bytes[q6k_r4_scales_offset + 8U * ib + k + 0U] =
                        scales[2U * ib + 0U];
                    out_bytes[q6k_r4_scales_offset + 8U * ib + k + 4U] =
                        scales[2U * ib + 1U];
                    for (std::size_t i = 0; i < 4U; ++i) {
                        out_bytes[q6k_r4_ql_offset + 64U * ib + 4U * k + i + 0U] =
                            static_cast<std::uint8_t>(
                                (lanes[32U * ib + i + 0U] & 0x0fU)
                                | ((lanes[32U * ib + i + 8U] & 0x0fU) << 4U));
                        out_bytes[q6k_r4_ql_offset + 64U * ib + 4U * k + i + 16U] =
                            static_cast<std::uint8_t>(
                                (lanes[32U * ib + i + 16U] & 0x0fU)
                                | ((lanes[32U * ib + i + 24U] & 0x0fU) << 4U));
                        out_bytes[q6k_r4_ql_offset + 64U * ib + 4U * k + i + 32U] =
                            static_cast<std::uint8_t>(
                                (lanes[32U * ib + i + 4U] & 0x0fU)
                                | ((lanes[32U * ib + i + 12U] & 0x0fU) << 4U));
                        out_bytes[q6k_r4_ql_offset + 64U * ib + 4U * k + i + 48U] =
                            static_cast<std::uint8_t>(
                                (lanes[32U * ib + i + 20U] & 0x0fU)
                                | ((lanes[32U * ib + i + 28U] & 0x0fU) << 4U));
                        out_bytes[q6k_r4_qh_offset + 32U * ib + 4U * k + i + 0U] =
                            static_cast<std::uint8_t>(
                                (lanes[32U * ib + i + 0U] >> 4U)
                                | ((lanes[32U * ib + i + 8U] >> 4U) << 2U)
                                | ((lanes[32U * ib + i + 4U] >> 4U) << 4U)
                                | ((lanes[32U * ib + i + 12U] >> 4U) << 6U));
                        out_bytes[q6k_r4_qh_offset + 32U * ib + 4U * k + i + 16U] =
                            static_cast<std::uint8_t>(
                                (lanes[32U * ib + i + 16U] >> 4U)
                                | ((lanes[32U * ib + i + 24U] >> 4U) << 2U)
                                | ((lanes[32U * ib + i + 20U] >> 4U) << 4U)
                                | ((lanes[32U * ib + i + 28U] >> 4U) << 6U));
                    }
                }
            }
        }
    }
}

void ggml_q6_k_matvec_interleaved4_f32_avx2(
    std::span<const std::byte> repacked,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    if (rows == 0U || rows % 4U != 0U || columns == 0U || columns % 256U != 0U
        || rows > std::numeric_limits<std::size_t>::max() / columns
        || input.size() != columns || output.size() != rows) {
        throw std::invalid_argument("Q6_K_R4 matrix-vector dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(14U, rows * columns);
    if (!required || repacked.size() != *required) {
        throw std::invalid_argument("Q6_K_R4 matrix-vector payload size is invalid.");
    }
    const auto activations = quantize_q8k(input);
    auto& pool = CpuThreadPool::instance();
    const std::size_t groups = rows / 4U;
    const std::size_t operations = rows * columns;
    if (pool.concurrency() > 1U && operations >= 750'000U
        && groups >= pool.concurrency() * 2U) {
        const std::size_t grain = std::max<std::size_t>(
            1U, (groups + pool.concurrency() * 4U - 1U)
                / (pool.concurrency() * 4U));
        pool.parallel_for(groups, grain, [&](std::size_t begin, std::size_t end) {
            q6k_rows_r4_q8k(
                repacked, rows, columns, activations, output, begin, end);
        });
    } else {
        q6k_rows_r4_q8k(
            repacked, rows, columns, activations, output, 0U, groups);
    }
}


void ggml_q6_k_matmul_interleaved4_f32_avx2(
    std::span<const std::byte> repacked,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    if (rows == 0U || rows % 4U != 0U || columns == 0U || columns % 256U != 0U
        || batch_size < 8U
        || rows > std::numeric_limits<std::size_t>::max() / columns
        || columns > std::numeric_limits<std::size_t>::max() / batch_size
        || rows > std::numeric_limits<std::size_t>::max() / batch_size
        || input.size() != columns * batch_size
        || output.size() != rows * batch_size) {
        throw std::invalid_argument("Q6_K_R4 batched matrix dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(14U, rows * columns);
    if (!required || repacked.size() != *required) {
        throw std::invalid_argument("Q6_K_R4 batched matrix payload size is invalid.");
    }

    const std::size_t blocks_per_row = columns / 256U;
    if (batch_size > std::numeric_limits<std::size_t>::max() / blocks_per_row) {
        throw std::invalid_argument("Q6_K_R4 activation count overflows size_t.");
    }
    const std::size_t activation_count = batch_size * blocks_per_row;
    std::vector<QuantizedQ8KBlock> activations(activation_count);
    std::vector<float> activation_column(columns);
    for (std::size_t token = 0; token < batch_size; ++token) {
        for (std::size_t feature = 0; feature < columns; ++feature) {
            const float value = input[feature * batch_size + token];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Q6_K_R4 batched input contains a non-finite activation.");
            }
            activation_column[feature] = value;
        }
        const auto packed = quantize_q8k(activation_column);
        std::copy(
            packed.begin(), packed.end(),
            activations.begin() + static_cast<std::ptrdiff_t>(token * blocks_per_row));
    }

    auto& pool = CpuThreadPool::instance();
    const std::size_t groups = rows / 4U;
    const std::size_t operations = rows * columns;
    if (pool.concurrency() > 1U && operations >= 750'000U
        && groups >= pool.concurrency() * 2U) {
        const std::size_t grain = std::max<std::size_t>(
            1U, (groups + pool.concurrency() * 4U - 1U)
                / (pool.concurrency() * 4U));
        pool.parallel_for(groups, grain, [&](std::size_t begin, std::size_t end) {
            q6k_rows_r4_q8k_batched(
                repacked, rows, columns, activations,
                batch_size, output, begin, end);
        });
    } else {
        q6k_rows_r4_q8k_batched(
            repacked, rows, columns, activations,
            batch_size, output, 0U, groups);
    }
}

} // namespace inference
