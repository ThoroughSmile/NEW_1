#include "inference/model/dequantize.hpp"

#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <cassert>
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


struct Q4KInterleavedBlock8 {
    std::uint16_t d[8]{};
    std::uint16_t dmin[8]{};
    std::uint8_t scales[96]{};
    std::uint8_t qs[1024]{};
};
static_assert(sizeof(Q4KInterleavedBlock8) == 1152U);

inline __m256 q4k_load_half8(const std::uint16_t* values) noexcept {
    return _mm256_cvtph_ps(_mm_loadu_si128(
        reinterpret_cast<const __m128i*>(values)));
}

inline __m256 q4k_load_half8_rearranged(
    const std::uint16_t* values, __m128i mask) noexcept {
    const __m128i packed = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(values));
    return _mm256_cvtph_ps(_mm_shuffle_epi8(packed, mask));
}



QuantizedQ8KActivationBlock quantize_q8k_activation_block(
    std::span<const float> source);

// Q4_K batched AVX2 GEMM adapted from ggml-org/llama.cpp (MIT), pinned at
// d0a75b311e636c2aee571ba7ef0b555a60370523. Its eight-row weight format is already used by this engine's
// single-token Q4_K path. The corresponding MIT notice is retained in
// THIRD_PARTY_LICENSES/llama.cpp-MIT.txt.
struct alignas(16) Q8KInterleavedBlock4 {
    float d[4]{};
    std::int8_t qs[1024]{};
    std::int16_t bsums[64]{};
};
static_assert(sizeof(Q8KInterleavedBlock4) == 1168U);


/*
 * Four-row Q8_K activation quantizer adapted from ggml-org/llama.cpp (MIT),
 * pinned revision d0a75b311e636c2aee571ba7ef0b555a60370523. The upstream AVX2 routine writes directly into the
 * Q8_Kx4 layout consumed by the matching Q4_K 8x8 GEMM kernel.
 */

/*
 * The engine stores activations as [feature, token], while the upstream
 * Q8_Kx4 quantizer consumes four contiguous token rows. Transpose one
 * 8-feature x 4-token tile at a time with AVX2 instead of materializing a
 * full token-major copy of the input matrix for every Q4_K projection.
 */
void q4k_transpose_feature_major_x4(
    std::span<const float> input,
    std::size_t batch_size,
    std::size_t token_start,
    std::size_t feature_start,
    float* token_major_tile) {
    constexpr std::size_t tile_features = 256U;
    if (input.empty() || batch_size < 4U
        || token_start > batch_size - 4U
        || feature_start > input.size() / batch_size
        || tile_features > input.size() / batch_size - feature_start
        || token_major_tile == nullptr) {
        throw std::invalid_argument("Q4_K activation transpose dimensions are invalid.");
    }

    const __m128 sign_mask = _mm_set1_ps(-0.0F);
    const __m128 finite_limit = _mm_set1_ps(std::numeric_limits<float>::max());

    for (std::size_t feature = 0; feature < tile_features; feature += 8U) {
        __m128 a0 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 0U) * batch_size + token_start);
        __m128 a1 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 1U) * batch_size + token_start);
        __m128 a2 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 2U) * batch_size + token_start);
        __m128 a3 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 3U) * batch_size + token_start);
        __m128 b0 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 4U) * batch_size + token_start);
        __m128 b1 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 5U) * batch_size + token_start);
        __m128 b2 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 6U) * batch_size + token_start);
        __m128 b3 = _mm_loadu_ps(
            input.data() + (feature_start + feature + 7U) * batch_size + token_start);

        const auto validate = [&](const __m128 values) {
            const __m128 absolute = _mm_andnot_ps(sign_mask, values);
            return _mm_movemask_ps(_mm_cmple_ps(absolute, finite_limit)) == 0x0f;
        };
        if (!validate(a0) || !validate(a1) || !validate(a2) || !validate(a3)
            || !validate(b0) || !validate(b1) || !validate(b2) || !validate(b3)) {
            throw std::invalid_argument("Q4_K batched input contains a non-finite activation.");
        }

        _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
        _MM_TRANSPOSE4_PS(b0, b1, b2, b3);

        _mm256_storeu_ps(
            token_major_tile + feature,
            _mm256_insertf128_ps(_mm256_castps128_ps256(a0), b0, 1));
        _mm256_storeu_ps(
            token_major_tile + 256U + feature,
            _mm256_insertf128_ps(_mm256_castps128_ps256(a1), b1, 1));
        _mm256_storeu_ps(
            token_major_tile + 512U + feature,
            _mm256_insertf128_ps(_mm256_castps128_ps256(a2), b2, 1));
        _mm256_storeu_ps(
            token_major_tile + 768U + feature,
            _mm256_insertf128_ps(_mm256_castps128_ps256(a3), b3, 1));
    }
}

void q4k_quantize_q8k_4x8_avx2(
    const float* x,
    Q8KInterleavedBlock4* y,
    std::size_t columns) {
    constexpr std::size_t block_elements = 256U;
    if (x == nullptr || y == nullptr || columns == 0U
        || columns % block_elements != 0U
        || columns / block_elements > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Q8_Kx4 AVX2 quantizer dimensions are invalid.");
    }
    const std::size_t k = columns;
    const int nb = static_cast<int>(columns / block_elements);

    float iscale[4];
    __m256 srcv[4][32];
    __m256 iscale_vec[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            // Load elements into 4 AVX vectors
            __m256 v0 = _mm256_loadu_ps( x + row_iter * k + i * 256 );
            __m256 v1 = _mm256_loadu_ps( x + row_iter * k + i * 256 + 8 );
            __m256 v2 = _mm256_loadu_ps( x + row_iter * k + i * 256 + 16 );
            __m256 v3 = _mm256_loadu_ps( x + row_iter * k + i * 256 + 24 );

            // Compute max(abs(e)) for the block
            const __m256 signBit = _mm256_set1_ps( -0.0f );
            __m256 abs0 = _mm256_andnot_ps( signBit, v0 );
            __m256 abs1 = _mm256_andnot_ps( signBit, v1 );
            __m256 abs2 = _mm256_andnot_ps( signBit, v2 );
            __m256 abs3 = _mm256_andnot_ps( signBit, v3 );

            __m256 maxAbs = _mm256_max_ps( abs0, abs1 );
            maxAbs = _mm256_max_ps( maxAbs, abs2 );
            maxAbs = _mm256_max_ps( maxAbs, abs3 );

            __m256 mask0 = _mm256_cmp_ps( maxAbs, v0, _CMP_EQ_OQ );
            __m256 mask1 = _mm256_cmp_ps( maxAbs, v1, _CMP_EQ_OQ );
            __m256 mask2 = _mm256_cmp_ps( maxAbs, v2, _CMP_EQ_OQ );
            __m256 mask3 = _mm256_cmp_ps( maxAbs, v3, _CMP_EQ_OQ );

            __m256 maskAbs = _mm256_or_ps(_mm256_or_ps(mask0, mask1),_mm256_or_ps(mask2, mask3));

            srcv[row_iter][0] = v0;
            srcv[row_iter][1] = v1;
            srcv[row_iter][2] = v2;
            srcv[row_iter][3] = v3;

            for (int sb = 1; sb < 8; sb++) {
                // Temporarily stores absolute quant values
                __m256 tempAbs = maxAbs;

                // Load elements into 4 AVX vectors
                __m256 v0 = _mm256_loadu_ps( x + row_iter * k + i * 256 + sb * 32);
                __m256 v1 = _mm256_loadu_ps( x + row_iter * k + i * 256 + sb * 32 + 8 );
                __m256 v2 = _mm256_loadu_ps( x + row_iter * k + i * 256 + sb * 32 + 16 );
                __m256 v3 = _mm256_loadu_ps( x + row_iter * k + i * 256 + sb * 32 + 24 );

                // Compute max(abs(e)) for the block
                __m256 abs0 = _mm256_andnot_ps( signBit, v0 );
                __m256 abs1 = _mm256_andnot_ps( signBit, v1 );
                __m256 abs2 = _mm256_andnot_ps( signBit, v2 );
                __m256 abs3 = _mm256_andnot_ps( signBit, v3 );

                maxAbs = _mm256_max_ps( maxAbs, abs0 );
                maxAbs = _mm256_max_ps( maxAbs, abs1 );
                maxAbs = _mm256_max_ps( maxAbs, abs2 );
                maxAbs = _mm256_max_ps( maxAbs, abs3 );

                __m256 mask_prev = _mm256_cmp_ps( tempAbs, maxAbs, _CMP_EQ_OQ );
                maskAbs = _mm256_and_ps( maskAbs, mask_prev );

                mask0 = _mm256_cmp_ps( maxAbs, v0, _CMP_EQ_OQ );
                mask1 = _mm256_cmp_ps( maxAbs, v1, _CMP_EQ_OQ );
                mask2 = _mm256_cmp_ps( maxAbs, v2, _CMP_EQ_OQ );
                mask3 = _mm256_cmp_ps( maxAbs, v3, _CMP_EQ_OQ );

                __m256 mask_curr = _mm256_or_ps(_mm256_or_ps(mask0, mask1),_mm256_or_ps(mask2, mask3));
                maskAbs =  _mm256_or_ps(maskAbs, mask_curr);

                srcv[row_iter][sb * 4] = v0;
                srcv[row_iter][sb * 4 + 1] = v1;
                srcv[row_iter][sb * 4 + 2] = v2;
                srcv[row_iter][sb * 4 + 3] = v3;
            }

            __m128 max4 = _mm_max_ps( _mm256_extractf128_ps( maxAbs, 1 ), _mm256_castps256_ps128( maxAbs ) );
            max4 = _mm_max_ps( max4, _mm_movehl_ps( max4, max4 ) );
            max4 = _mm_max_ss( max4, _mm_movehdup_ps( max4 ) );
            const float maxScalar = _mm_cvtss_f32( max4 );

            __m256 maxScalarVec = _mm256_set1_ps(maxScalar);

            __m256 mask_next = _mm256_cmp_ps( maxScalarVec, maxAbs, _CMP_EQ_OQ );
            __m256 finalMask = _mm256_and_ps(maskAbs, mask_next);

            const int mask = _mm256_movemask_ps(finalMask);
            iscale[row_iter] = ( maxScalar != 0.0f ) ? 127.f / maxScalar : 0.0f;

            if(mask) {
                iscale[row_iter] = ( maxScalar != 0.0f ) ? -127.f / maxScalar: 0.0f;
            }

            y[i].d[row_iter] = maxScalar ? 1/iscale[row_iter] : 0;
            iscale_vec[row_iter] = _mm256_set1_ps(iscale[row_iter]);
        }

        __m256i quants_interleaved[32];
        for (int j = 0; j < 32; j++) {
            // Apply the multiplier
            __m256 v0 = _mm256_mul_ps(srcv[0][j], iscale_vec[0]);
            __m256 v1 = _mm256_mul_ps(srcv[1][j], iscale_vec[1]);
            __m256 v2 = _mm256_mul_ps(srcv[2][j], iscale_vec[2]);
            __m256 v3 = _mm256_mul_ps(srcv[3][j], iscale_vec[3]);

            // Round to nearest integer
            v0 = _mm256_round_ps( v0, _MM_ROUND_NEAREST );
            v1 = _mm256_round_ps( v1, _MM_ROUND_NEAREST );
            v2 = _mm256_round_ps( v2, _MM_ROUND_NEAREST );
            v3 = _mm256_round_ps( v3, _MM_ROUND_NEAREST );

            // Convert floats to integers
            __m256i i0 = _mm256_cvtps_epi32( v0 );
            __m256i i1 = _mm256_cvtps_epi32( v1 );
            __m256i i2 = _mm256_cvtps_epi32( v2 );
            __m256i i3 = _mm256_cvtps_epi32( v3 );

            // Convert int32 to int16
            i0 = _mm256_packs_epi32( i0, i1 );
            i2 = _mm256_packs_epi32( i2, i3 );
            // Convert int16 to int8
            i0 = _mm256_packs_epi16( i0, i2 );

            //  Permute and store the quantized weights in the required order after the pack instruction
            const __m256i perm = _mm256_setr_epi32( 0, 4, 1, 5, 2, 6, 3, 7 );
            i0 = _mm256_permutevar8x32_epi32( i0, perm );

            _mm256_storeu_si256((__m256i *)(y[i].qs + 32 * j), i0);
            quants_interleaved[j] = i0;
        }

        // Masks to shuffle the quants of corresponding sub blocks for rearranging quants for vectorized bsums computation
        __m256i shuffle_mask_sb2 = _mm256_castsi128_si256(_mm_setr_epi8(0, 1, 0, 1, 4, 5, 6, 7, 8, 9, 8, 9, 12, 13, 14, 15));
        shuffle_mask_sb2 = _mm256_permute2f128_si256(shuffle_mask_sb2, shuffle_mask_sb2, 0);
        __m256i shuffle_mask_sb3 = _mm256_castsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 0, 1, 6, 7, 8, 9, 10, 11, 8, 9, 14, 15));
        shuffle_mask_sb3 = _mm256_permute2f128_si256(shuffle_mask_sb3, shuffle_mask_sb3, 0);
        __m256i shuffle_mask_sb4 = _mm256_castsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 5, 0, 1, 8, 9, 10, 11, 12, 13, 8, 9));
        shuffle_mask_sb4 = _mm256_permute2f128_si256(shuffle_mask_sb4, shuffle_mask_sb4, 0);

        for (int k = 0; k < 4; k++) {
            // Quants from four different sub blocks are taken
            __m256i q0 = quants_interleaved[k * 8 + 0];
            __m256i q1 = quants_interleaved[k * 8 + 1];
            __m256i q2 = quants_interleaved[k * 8 + 2];
            __m256i q3 = quants_interleaved[k * 8 + 3];
            __m256i q4 = quants_interleaved[k * 8 + 4];
            __m256i q5 = quants_interleaved[k * 8 + 5];
            __m256i q6 = quants_interleaved[k * 8 + 6];
            __m256i q7 = quants_interleaved[k * 8 + 7];


            // The below code block has the first half of different sub blocks shuffled and blended so as to process 2 values from each sub block at a time
            __m256i sb2_h1_shuffled = _mm256_shuffle_epi8(q2, shuffle_mask_sb2);
            __m256i sb_h1_interleaved = _mm256_blend_epi16(q0, sb2_h1_shuffled, 34);
            __m256i sb3_h1_shuffled = _mm256_shuffle_epi8(q4, shuffle_mask_sb3);
            sb_h1_interleaved = _mm256_blend_epi16(sb_h1_interleaved, sb3_h1_shuffled, 68);
            __m256i sb4_h1_shuffled = _mm256_shuffle_epi8(q6, shuffle_mask_sb4);
            sb_h1_interleaved = _mm256_blend_epi16(sb_h1_interleaved, sb4_h1_shuffled, 136);

            __m256i one = _mm256_set1_epi8(1);
            __m256i bsums_r1 = _mm256_maddubs_epi16(one, sb_h1_interleaved);

            for (int l = 0; l < 3; l++) {
                // Quants value shifted to process next two values from each sub block
                q0 = _mm256_srli_epi64(q0, 16);
                q2 = _mm256_srli_epi64(q2, 16);
                q4 = _mm256_srli_epi64(q4, 16);
                q6 = _mm256_srli_epi64(q6, 16);

                sb2_h1_shuffled = _mm256_shuffle_epi8(q2, shuffle_mask_sb2);
                sb_h1_interleaved = _mm256_blend_epi16(q0, sb2_h1_shuffled, 34);
                sb3_h1_shuffled = _mm256_shuffle_epi8(q4, shuffle_mask_sb3);
                sb_h1_interleaved = _mm256_blend_epi16(sb_h1_interleaved, sb3_h1_shuffled, 68);
                sb4_h1_shuffled = _mm256_shuffle_epi8(q6, shuffle_mask_sb4);
                sb_h1_interleaved = _mm256_blend_epi16(sb_h1_interleaved, sb4_h1_shuffled, 136);

                bsums_r1 = _mm256_add_epi16(bsums_r1, _mm256_maddubs_epi16(one, sb_h1_interleaved));
            }

            // The below code block has the second half of different sub blocks shuffled and blended so as to process 2 values from each sub block at a time
            __m256i sb2_h2_shuffled = _mm256_shuffle_epi8(q3, shuffle_mask_sb2);
            __m256i sb_h2_interleaved = _mm256_blend_epi16(q1, sb2_h2_shuffled, 34);
            __m256i sb3_h2_shuffled = _mm256_shuffle_epi8(q5, shuffle_mask_sb3);
            sb_h2_interleaved = _mm256_blend_epi16(sb_h2_interleaved, sb3_h2_shuffled, 68);
            __m256i sb4_h2_shuffled = _mm256_shuffle_epi8(q7, shuffle_mask_sb4);
            sb_h2_interleaved = _mm256_blend_epi16(sb_h2_interleaved, sb4_h2_shuffled, 136);

            __m256i bsums_r2 = _mm256_maddubs_epi16(one, sb_h2_interleaved);

            for (int l = 0; l < 3; l++) {
                // Quants value shifted to process next two values from each sub block
                q1 = _mm256_srli_epi64(q1, 16);
                q3 = _mm256_srli_epi64(q3, 16);
                q5 = _mm256_srli_epi64(q5, 16);
                q7 = _mm256_srli_epi64(q7, 16);

                sb2_h2_shuffled = _mm256_shuffle_epi8(q3, shuffle_mask_sb2);
                sb_h2_interleaved = _mm256_blend_epi16(q1, sb2_h2_shuffled, 34);
                sb3_h2_shuffled = _mm256_shuffle_epi8(q5, shuffle_mask_sb3);
                sb_h2_interleaved = _mm256_blend_epi16(sb_h2_interleaved, sb3_h2_shuffled, 68);
                sb4_h2_shuffled = _mm256_shuffle_epi8(q7, shuffle_mask_sb4);
                sb_h2_interleaved = _mm256_blend_epi16(sb_h2_interleaved, sb4_h2_shuffled, 136);

                bsums_r2 = _mm256_add_epi16(bsums_r2, _mm256_maddubs_epi16(one, sb_h2_interleaved));
            }

            // Overall bsums in interleaved fashion computed by adding results of both halves
            __m256i bsums_r = _mm256_add_epi16(bsums_r1, bsums_r2);
            _mm256_storeu_si256((__m256i *)(y[i].bsums + 16 * k), bsums_r);
        }
    }

}


// Store the upstream GEMM's [token, output-row] microtile directly in the
// engine's [output-row, token] layout. This removes a full-size scratch matrix
// and its follow-up transpose from every batched Q4_K projection.
void q4k_store_output_8x8_avx2(
    float* output,
    std::size_t batch_stride,
    std::size_t output_row,
    std::size_t token,
    const __m256* token_rows) noexcept {
    const __m256 t0 = _mm256_unpacklo_ps(token_rows[0], token_rows[1]);
    const __m256 t1 = _mm256_unpackhi_ps(token_rows[0], token_rows[1]);
    const __m256 t2 = _mm256_unpacklo_ps(token_rows[2], token_rows[3]);
    const __m256 t3 = _mm256_unpackhi_ps(token_rows[2], token_rows[3]);
    const __m256 t4 = _mm256_unpacklo_ps(token_rows[4], token_rows[5]);
    const __m256 t5 = _mm256_unpackhi_ps(token_rows[4], token_rows[5]);
    const __m256 t6 = _mm256_unpacklo_ps(token_rows[6], token_rows[7]);
    const __m256 t7 = _mm256_unpackhi_ps(token_rows[6], token_rows[7]);

    const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    const __m256 c0 = _mm256_permute2f128_ps(s0, s4, 0x20);
    const __m256 c1 = _mm256_permute2f128_ps(s1, s5, 0x20);
    const __m256 c2 = _mm256_permute2f128_ps(s2, s6, 0x20);
    const __m256 c3 = _mm256_permute2f128_ps(s3, s7, 0x20);
    const __m256 c4 = _mm256_permute2f128_ps(s0, s4, 0x31);
    const __m256 c5 = _mm256_permute2f128_ps(s1, s5, 0x31);
    const __m256 c6 = _mm256_permute2f128_ps(s2, s6, 0x31);
    const __m256 c7 = _mm256_permute2f128_ps(s3, s7, 0x31);

    _mm256_storeu_ps(output + (output_row + 0U) * batch_stride + token, c0);
    _mm256_storeu_ps(output + (output_row + 1U) * batch_stride + token, c1);
    _mm256_storeu_ps(output + (output_row + 2U) * batch_stride + token, c2);
    _mm256_storeu_ps(output + (output_row + 3U) * batch_stride + token, c3);
    _mm256_storeu_ps(output + (output_row + 4U) * batch_stride + token, c4);
    _mm256_storeu_ps(output + (output_row + 5U) * batch_stride + token, c5);
    _mm256_storeu_ps(output + (output_row + 6U) * batch_stride + token, c6);
    _mm256_storeu_ps(output + (output_row + 7U) * batch_stride + token, c7);
}

// The GEMM's four-token remainder uses four __m256 rows. Transpose their two
// 128-bit halves independently and write eight contiguous output rows.
void q4k_store_output_4x8_avx2(
    float* output,
    std::size_t batch_stride,
    std::size_t output_row,
    std::size_t token,
    const __m256* token_rows) noexcept {
    __m128 lo0 = _mm256_castps256_ps128(token_rows[0]);
    __m128 lo1 = _mm256_castps256_ps128(token_rows[1]);
    __m128 lo2 = _mm256_castps256_ps128(token_rows[2]);
    __m128 lo3 = _mm256_castps256_ps128(token_rows[3]);
    __m128 hi0 = _mm256_extractf128_ps(token_rows[0], 1);
    __m128 hi1 = _mm256_extractf128_ps(token_rows[1], 1);
    __m128 hi2 = _mm256_extractf128_ps(token_rows[2], 1);
    __m128 hi3 = _mm256_extractf128_ps(token_rows[3], 1);
    _MM_TRANSPOSE4_PS(lo0, lo1, lo2, lo3);
    _MM_TRANSPOSE4_PS(hi0, hi1, hi2, hi3);

    _mm_storeu_ps(output + (output_row + 0U) * batch_stride + token, lo0);
    _mm_storeu_ps(output + (output_row + 1U) * batch_stride + token, lo1);
    _mm_storeu_ps(output + (output_row + 2U) * batch_stride + token, lo2);
    _mm_storeu_ps(output + (output_row + 3U) * batch_stride + token, lo3);
    _mm_storeu_ps(output + (output_row + 4U) * batch_stride + token, hi0);
    _mm_storeu_ps(output + (output_row + 5U) * batch_stride + token, hi1);
    _mm_storeu_ps(output + (output_row + 6U) * batch_stride + token, hi2);
    _mm_storeu_ps(output + (output_row + 7U) * batch_stride + token, hi3);
}

void q4k_gemm_interleaved8_avx2(
    int n,
    float* s,
    std::size_t bs,
    const void* vx,
    const void* vy,
    int nr,
    int nc) {
    constexpr int QK_K = 256;
    const int nb = n / QK_K;
    constexpr std::uint32_t kmask1 = 0x3f3f3f3fU;
    constexpr std::uint32_t kmask2 = 0x0f0f0f0fU;
    constexpr std::uint32_t kmask3 = 0x03030303U;
    assert(n % QK_K == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);
    const Q4KInterleavedBlock8 * b_ptr_start = (const Q4KInterleavedBlock8 * ) vx;
    const Q8KInterleavedBlock4 * a_ptr_start = (const Q8KInterleavedBlock4 * ) vy;
    std::int64_t b_nb = n / QK_K;
    std::int64_t y = 0;

    // Mask to mask out nibbles from packed bytes
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    // Permute mask used for easier vector processing at later stages
    __m256i requiredOrder = _mm256_set_epi32(3, 2, 1, 0, 7, 6, 5, 4);
    std::int64_t xstart = 0;
    int anr = nr - nr % 16;; // Used to align nr with boundary of 16


    // Take group of four Q8KInterleavedBlock4 structures at each pass of the loop and perform dot product operation
    for (; y < anr / 4; y += 4) {

        const Q8KInterleavedBlock4 * a_ptrs[4];

        a_ptrs[0] = a_ptr_start + (y * nb);
        for (int i = 0; i < 3; ++i) {
            a_ptrs[i + 1] = a_ptrs[i] + nb;
        }

        // Take group of eight block_q4_kx8 structures at each pass of the loop and perform dot product operation
        for (std::int64_t x = xstart; x < nc / 8; x++) {

            const Q4KInterleavedBlock8 * b_ptr = b_ptr_start + (x * b_nb);

            // Master FP accumulators
            __m256 acc_rows[16];
            for (int i = 0; i < 16; i++) {
                acc_rows[i] = _mm256_setzero_ps();
            }

            // For super block
            for (std::int64_t b = 0; b < nb; b++) {

                // Scale values - Load the eight scale values of block_q4_kx8
                const __m256 col_scale_f32 = q4k_load_half8(b_ptr[b].d);

                // dmin values - Load the eight dmin values of block_q4_kx8
                const __m256 col_dmin_f32 = q4k_load_half8(b_ptr[b].dmin);

                // Loop to iterate over the eight sub blocks of a super block - two sub blocks are processed per iteration
                for (int sb = 0; sb < QK_K / 64; sb++) {

                    // Load the eight block_q4_K for two sub blocks quantized values interleaved with each other in chunks of eight bytes - B0,B1 ....B6,B7
                    const __m256i rhs_raw_mat_0123_0 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + sb * 256));
                    const __m256i rhs_raw_mat_4567_0 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 32 + sb * 256));
                    const __m256i rhs_raw_mat_0123_1 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 64 + sb * 256));
                    const __m256i rhs_raw_mat_4567_1 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 96 + sb * 256));
                    const __m256i rhs_raw_mat_0123_2 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 128 + sb * 256));
                    const __m256i rhs_raw_mat_4567_2 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 160 + sb * 256));
                    const __m256i rhs_raw_mat_0123_3 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 192 + sb * 256));
                    const __m256i rhs_raw_mat_4567_3 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 224 + sb * 256));

                    // Save the values in the following vectors in the formats B0B1B4B5, B2B3B6B7 for further processing and storing of values
                    const __m256i rhs_raw_mat_0145_0 = _mm256_blend_epi32(rhs_raw_mat_0123_0, _mm256_permutevar8x32_epi32(rhs_raw_mat_4567_0, requiredOrder), 240);
                    const __m256i rhs_raw_mat_2367_0 = _mm256_blend_epi32(_mm256_permutevar8x32_epi32(rhs_raw_mat_0123_0, requiredOrder), rhs_raw_mat_4567_0, 240);
                    const __m256i rhs_raw_mat_0145_1 = _mm256_blend_epi32(rhs_raw_mat_0123_1, _mm256_permutevar8x32_epi32(rhs_raw_mat_4567_1, requiredOrder), 240);
                    const __m256i rhs_raw_mat_2367_1 = _mm256_blend_epi32(_mm256_permutevar8x32_epi32(rhs_raw_mat_0123_1, requiredOrder), rhs_raw_mat_4567_1, 240);
                    const __m256i rhs_raw_mat_0145_2 = _mm256_blend_epi32(rhs_raw_mat_0123_2, _mm256_permutevar8x32_epi32(rhs_raw_mat_4567_2, requiredOrder), 240);
                    const __m256i rhs_raw_mat_2367_2 = _mm256_blend_epi32(_mm256_permutevar8x32_epi32(rhs_raw_mat_0123_2, requiredOrder), rhs_raw_mat_4567_2, 240);
                    const __m256i rhs_raw_mat_0145_3 = _mm256_blend_epi32(rhs_raw_mat_0123_3, _mm256_permutevar8x32_epi32(rhs_raw_mat_4567_3, requiredOrder), 240);
                    const __m256i rhs_raw_mat_2367_3 = _mm256_blend_epi32(_mm256_permutevar8x32_epi32(rhs_raw_mat_0123_3, requiredOrder), rhs_raw_mat_4567_3, 240);

                    // 4-bit -> 8-bit
                    // First sub block of the two sub blocks processed in the iteration
                    const __m256i rhs_mat_0145_00 = _mm256_and_si256(rhs_raw_mat_0145_0, m4b); //B00(0-7) B01(0-7) B04(0-7) B05(0-7)
                    const __m256i rhs_mat_2367_00 = _mm256_and_si256(rhs_raw_mat_2367_0, m4b); //B02(0-7) B03(0-7) B06(0-7) B07(0-7)

                    const __m256i rhs_mat_0145_01 = _mm256_and_si256(rhs_raw_mat_0145_1, m4b); //B00(8-15) B01(8-15) B04(8-15) B05(8-15)
                    const __m256i rhs_mat_2367_01 = _mm256_and_si256(rhs_raw_mat_2367_1, m4b); //B02(8-15) B03(8-15) B06(8-15) B07(8-15)

                    const __m256i rhs_mat_0145_02 = _mm256_and_si256(rhs_raw_mat_0145_2, m4b); //B00(16-23) B01(16-23) B04(16-23) B05(16-23)
                    const __m256i rhs_mat_2367_02 = _mm256_and_si256(rhs_raw_mat_2367_2, m4b); //B02(16-23) B03(16-23) B06(16-23) B07(16-23)

                    const __m256i rhs_mat_0145_03 = _mm256_and_si256(rhs_raw_mat_0145_3, m4b); //B00(24-31) B01(24-31) B04(24-31) B05(24-31)
                    const __m256i rhs_mat_2367_03 = _mm256_and_si256(rhs_raw_mat_2367_3, m4b); //B02(24-31) B03(24-31) B06(24-31) B07(24-31)

                    // Second sub block of the two sub blocks processed in the iteration
                    const __m256i rhs_mat_0145_10 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_0145_0, 4), m4b); //B10(0-7) B11(0-7) B14(0-7) B15(0-7)
                    const __m256i rhs_mat_2367_10 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_2367_0, 4), m4b); //B12(0-7) B13(0-7) B16(0-7) B17(0-7)

                    const __m256i rhs_mat_0145_11 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_0145_1, 4), m4b); //B10(8-15) B11(8-15) B14(8-15) B15(8-15)
                    const __m256i rhs_mat_2367_11 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_2367_1, 4), m4b); //B12(8-15) B13(8-15) B16(8-15) B17(8-15)

                    const __m256i rhs_mat_0145_12 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_0145_2, 4), m4b); //B10(16-23) B11(16-23) B14(16-23) B15(16-23)
                    const __m256i rhs_mat_2367_12 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_2367_2, 4), m4b); //B12(16-23) B13(16-23) B16(16-23) B17(16-23)

                    const __m256i rhs_mat_0145_13 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_0145_3, 4), m4b); //B10(24-31) B11(24-31) B14(24-31) B15(24-31)
                    const __m256i rhs_mat_2367_13 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_2367_3, 4), m4b); //B12(24-31) B13(24-31) B16(24-31) B17(24-31)

                    // Shuffle pattern one - right side input
                    const __m256i rhs_mat_0145_00_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_00, 136); //B00(0-3) B01(0-3) B00(0-3) B01(0-3) B04(0-3) B05(0-3) B04(0-3) B05(0-3)
                    const __m256i rhs_mat_2367_00_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_00, 136); //B02(0-3) B03(0-3) B02(0-3) B03(0-3) B06(0-3) B07(0-3) B06(0-3) B07(0-3)

                    const __m256i rhs_mat_0145_01_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_01, 136); //B00(8-11) B01(8-11) B00(8-11) B01(8-11) B04(8-11) B05(8-11) B04(8-11) B05(8-11)
                    const __m256i rhs_mat_2367_01_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_01, 136); //B02(8-11) B03(8-11) B02(8-11) B03(8-11) B06(8-11) B07(8-11) B06(8-11) B07(8-11)

                    const __m256i rhs_mat_0145_02_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_02, 136); //B00(16-19) B01(16-19) B00(16-19) B01(16-19) B04(16-19) B05(16-19) B04(16-19) B05(16-19)
                    const __m256i rhs_mat_2367_02_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_02, 136); //B02(16-19) B03(16-19) B02(16-19) B03(16-19) B06(16-19) B07(16-19) B06(16-19) B07(16-19)

                    const __m256i rhs_mat_0145_03_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_03, 136); //B00(24-27) B01(24-27) B00(24-27) B01(24-27) B04(24-27) B05(24-27) B04(24-27) B05(24-27)
                    const __m256i rhs_mat_2367_03_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_03, 136); //B02(24-27) B03(24-27) B02(24-27) B03(24-27) B06(24-27) B07(24-27) B06(24-27) B07(24-27)

                    const __m256i rhs_mat_0145_10_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_10, 136); //B10(0-3) B11(0-3) B10(0-3) B11(0-3) B14(0-3) B15(0-3) B14(0-3) B15(0-3)
                    const __m256i rhs_mat_2367_10_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_10, 136); //B12(0-3) B13(0-3) B12(0-3) B13(0-3) B16(0-3) B17(0-3) B16(0-3) B17(0-3)

                    const __m256i rhs_mat_0145_11_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_11, 136); //B10(8-11) B11(8-11) B10(8-11) B11(8-11) B14(8-11) B15(8-11) B14(8-11) B15(8-11)
                    const __m256i rhs_mat_2367_11_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_11, 136); //B12(8-11) B13(8-11) B12(8-11) B13(8-11) B16(8-11) B17(8-11) B16(8-11) B17(8-11)

                    const __m256i rhs_mat_0145_12_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_12, 136); //B10(16-19) B11(16-19) B10(16-19) B11(16-19) B14(16-19) B15(16-19) B14(16-19) B15(16-19)
                    const __m256i rhs_mat_2367_12_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_12, 136); //B12(16-19) B13(16-19) B12(16-19) B13(16-19) B16(16-19) B17(16-19) B16(16-19) B17(16-19)

                    const __m256i rhs_mat_0145_13_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_13, 136); //B10(24-27) B11(24-27) B10(24-27) B11(24-27) B14(24-27) B15(24-27) B14(24-27) B15(24-27)
                    const __m256i rhs_mat_2367_13_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_13, 136); //B12(24-27) B13(24-27) B12(24-27) B13(24-27) B16(24-27) B17(24-27) B16(24-27) B17(24-27)


                    // Shuffle pattern two - right side input
                    const __m256i rhs_mat_0145_00_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_00, 221); //B00(4-7) B01(4-7) B00(4-7) B01(4-7) B04(4-7) B05(4-7) B04(4-7) B05(4-7)
                    const __m256i rhs_mat_2367_00_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_00, 221); //B02(4-7) B03(4-7) B02(4-7) B03(4-7) B06(4-7) B07(4-7) B06(4-7) B07(4-7)

                    const __m256i rhs_mat_0145_01_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_01, 221); //B00(12-15) B01(12-15) B00(12-15) B01(12-15) B04(12-15) B05(12-15) B04(12-15) B05(12-15)
                    const __m256i rhs_mat_2367_01_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_01, 221); //B02(12-15) B03(12-15) B02(12-15) B03(12-15) B06(12-15) B07(12-15) B06(12-15) B07(12-15)

                    const __m256i rhs_mat_0145_02_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_02, 221); //B00(20-23) B01(20-23) B00(20-23) B01(20-23) B04(20-23) B05(20-23) B04(20-23) B05(20-23)
                    const __m256i rhs_mat_2367_02_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_02, 221); //B02(20-23) B03(20-23) B02(20-23) B03(20-23) B06(20-23) B07(20-23) B06(20-23) B07(20-23)

                    const __m256i rhs_mat_0145_03_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_03, 221); //B00(28-31) B01(28-31) B00(28-31) B01(28-31) B04(28-31) B05(28-31) B04(28-31) B05(28-31)
                    const __m256i rhs_mat_2367_03_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_03, 221); //B02(28-31) B03(28-31) B02(28-31) B03(28-31) B06(28-31) B07(28-31) B06(28-31) B07(28-31)

                    const __m256i rhs_mat_0145_10_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_10, 221); //B10(4-7) B11(4-7) B10(4-7) B11(4-7) B14(4-7) B15(4-7) B14(4-7) B15(4-7)
                    const __m256i rhs_mat_2367_10_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_10, 221); //B12(4-7) B13(4-7) B12(4-7) B13(4-7) B16(4-7) B17(4-7) B16(4-7) B17(4-7)

                    const __m256i rhs_mat_0145_11_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_11, 221); //B10(12-15) B11(12-15) B10(12-15) B11(12-15) B14(12-15) B15(12-15) B14(12-15) B15(12-15)
                    const __m256i rhs_mat_2367_11_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_11, 221); //B12(12-15) B13(12-15) B12(12-15) B13(12-15) B16(12-15) B17(12-15) B16(12-15) B17(12-15)

                    const __m256i rhs_mat_0145_12_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_12, 221); //B10(20-23) B11(20-23) B10(20-23) B11(20-23) B14(20-23) B15(20-23) B14(20-23) B15(20-23)
                    const __m256i rhs_mat_2367_12_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_12, 221); //B12(20-23) B13(20-23) B12(20-23) B13(20-23) B16(20-23) B17(20-23) B16(20-23) B17(20-23)

                    const __m256i rhs_mat_0145_13_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_13, 221); //B10(28-31) B11(28-31) B10(28-31) B11(28-31) B14(28-31) B15(28-31) B14(28-31) B15(28-31)
                    const __m256i rhs_mat_2367_13_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_13, 221); //B12(28-31) B13(28-31) B12(28-31) B13(28-31) B16(28-31) B17(28-31) B16(28-31) B17(28-31)

                    uint32_t utmp_0[4], utmp_1[4];

                    // Scales and Mins of corresponding sub blocks from different Q4_K structures are stored together
                    // The below block is for eg to extract first sub block's scales and mins from different Q4_K structures for the sb loop
                    std::memcpy(utmp_0, b_ptr[b].scales + 24 * sb, 12);
                    utmp_0[3] = ((utmp_0[2] >> 4) & kmask2) | (((utmp_0[1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_0 = utmp_0[1] & kmask1;
                    utmp_0[1] = (utmp_0[2] & kmask2) | (((utmp_0[0] >> 6) & kmask3) << 4);
                    utmp_0[2] = uaux_0;
                    utmp_0[0] &= kmask1;

                    // The below block is for eg to extract second sub block's scales and mins from different Q4_K structures for the sb loop
                    std::memcpy(utmp_1, b_ptr[b].scales + 12 + sb * 24, 12);
                    utmp_1[3] = ((utmp_1[2] >> 4) & kmask2) | (((utmp_1[1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_1 = utmp_1[1] & kmask1;
                    utmp_1[1] = (utmp_1[2] & kmask2) | (((utmp_1[0] >> 6) & kmask3) << 4);
                    utmp_1[2] = uaux_1;
                    utmp_1[0] &= kmask1;

                    // Scales of first sub block in the sb loop
                    const __m128i mins_and_scales_0 = _mm_set_epi32(utmp_0[3], utmp_0[2], utmp_0[1], utmp_0[0]);
                    const __m256i scales_0 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mins_and_scales_0, mins_and_scales_0));

                    // Scales of second sub block in the sb loop
                    const __m128i mins_and_scales_1 = _mm_set_epi32(utmp_1[3], utmp_1[2], utmp_1[1], utmp_1[0]);
                    const __m256i scales_1 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mins_and_scales_1, mins_and_scales_1));

                    // Mins of first and second sub block of Q4_K block are arranged side by side
                    const __m256i mins_01 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(_mm_shuffle_epi32(mins_and_scales_0, 78), _mm_shuffle_epi32(mins_and_scales_1, 78)));

                    const __m256i scale_0145_0 = _mm256_shuffle_epi32(scales_0, 68);
                    const __m256i scale_2367_0 = _mm256_shuffle_epi32(scales_0, 238);

                    const __m256i scale_0145_1 = _mm256_shuffle_epi32(scales_1, 68);
                    const __m256i scale_2367_1 = _mm256_shuffle_epi32(scales_1, 238);

                    for (int rp = 0; rp < 4; rp++) {

                        // Load the four block_q8_k quantized values interleaved with each other in chunks of eight bytes - A0,A1,A2,A3
                        // Loaded as set of 128 bit vectors and repeated into a 256 bit vector
                        __m256i lhs_mat_0123_00 = _mm256_loadu_si256((const __m256i * )((a_ptrs[rp][b].qs + 256 * sb)));
                        __m256i lhs_mat_01_00 = _mm256_permute2f128_si256(lhs_mat_0123_00, lhs_mat_0123_00, 0);
                        __m256i lhs_mat_23_00 = _mm256_permute2f128_si256(lhs_mat_0123_00, lhs_mat_0123_00, 17);
                        __m256i lhs_mat_0123_01 = _mm256_loadu_si256((const __m256i * )((a_ptrs[rp][b].qs + 32 + 256 * sb)));
                        __m256i lhs_mat_01_01 = _mm256_permute2f128_si256(lhs_mat_0123_01, lhs_mat_0123_01, 0);
                        __m256i lhs_mat_23_01 = _mm256_permute2f128_si256(lhs_mat_0123_01, lhs_mat_0123_01, 17);
                        __m256i lhs_mat_0123_02 = _mm256_loadu_si256((const __m256i * )((a_ptrs[rp][b].qs + 64 + 256 * sb)));
                        __m256i lhs_mat_01_02 = _mm256_permute2f128_si256(lhs_mat_0123_02, lhs_mat_0123_02, 0);
                        __m256i lhs_mat_23_02 = _mm256_permute2f128_si256(lhs_mat_0123_02, lhs_mat_0123_02, 17);
                        __m256i lhs_mat_0123_03 = _mm256_loadu_si256((const __m256i * )((a_ptrs[rp][b].qs + 96 + 256 * sb)));
                        __m256i lhs_mat_01_03 = _mm256_permute2f128_si256(lhs_mat_0123_03, lhs_mat_0123_03, 0);
                        __m256i lhs_mat_23_03 = _mm256_permute2f128_si256(lhs_mat_0123_03, lhs_mat_0123_03, 17);
                        __m256i lhs_mat_0123_10 = _mm256_loadu_si256((const __m256i * )((a_ptrs[rp][b].qs + 128 + 256 * sb)));
                        __m256i lhs_mat_01_10 = _mm256_permute2f128_si256(lhs_mat_0123_10, lhs_mat_0123_10, 0);
                        __m256i lhs_mat_23_10 = _mm256_permute2f128_si256(lhs_mat_0123_10, lhs_mat_0123_10, 17);
                        __m256i lhs_mat_0123_11 = _mm256_loadu_si256((const __m256i * )((a_ptrs[rp][b].qs + 160 + 256 * sb)));
                        __m256i lhs_mat_01_11 = _mm256_permute2f128_si256(lhs_mat_0123_11, lhs_mat_0123_11, 0);
                        __m256i lhs_mat_23_11 = _mm256_permute2f128_si256(lhs_mat_0123_11, lhs_mat_0123_11, 17);
                        __m256i lhs_mat_0123_12 = _mm256_loadu_si256((const __m256i * )((a_ptrs[rp][b].qs + 192 + 256 * sb)));
                        __m256i lhs_mat_01_12 = _mm256_permute2f128_si256(lhs_mat_0123_12, lhs_mat_0123_12, 0);
                        __m256i lhs_mat_23_12 = _mm256_permute2f128_si256(lhs_mat_0123_12, lhs_mat_0123_12, 17);
                        __m256i lhs_mat_0123_13 = _mm256_loadu_si256((const __m256i * )((a_ptrs[rp][b].qs + 224 + 256 * sb)));
                        __m256i lhs_mat_01_13 = _mm256_permute2f128_si256(lhs_mat_0123_13, lhs_mat_0123_13, 0);
                        __m256i lhs_mat_23_13 = _mm256_permute2f128_si256(lhs_mat_0123_13, lhs_mat_0123_13, 17);

                        // Bsums are loaded - four bsums are loaded (for two sub blocks) for the different Q8_K blocks
                        __m256i lhs_bsums_0123_01 = _mm256_loadu_si256((const __m256i * )((a_ptrs[rp][b].bsums + 16 * sb)));
                        __m256i lhs_bsums_hsum_0123_01 = _mm256_castsi128_si256(_mm_hadd_epi16(_mm256_castsi256_si128(lhs_bsums_0123_01), _mm256_extractf128_si256(lhs_bsums_0123_01, 1)));
                        lhs_bsums_hsum_0123_01 = _mm256_permute2x128_si256(lhs_bsums_hsum_0123_01, lhs_bsums_hsum_0123_01, 0);

                        // Shuffle pattern one - left side input
                        const __m256i lhs_mat_01_00_sp1 = _mm256_shuffle_epi32(lhs_mat_01_00, 160); //A00(0-3) A00(0-3) A01(0-3) A01(0-3) A00(0-3) A00(0-3) A01(0-3) A01(0-3)
                        const __m256i lhs_mat_23_00_sp1 = _mm256_shuffle_epi32(lhs_mat_23_00, 160); //A02(0-3) A03(0-3) A02(0-3) A03(0-3) A02(0-3) A03(0-3) A02(0-3) A03(0-3)

                        const __m256i lhs_mat_01_01_sp1 = _mm256_shuffle_epi32(lhs_mat_01_01, 160);  //A00(8-11) A00(8-11) A01(8-11) A01(8-11) A00(8-11) A00(8-11) A01(8-11) A01(8-11)
                        const __m256i lhs_mat_23_01_sp1 = _mm256_shuffle_epi32(lhs_mat_23_01, 160);  //A02(8-11) A03(8-11) A02(8-11) A03(8-11) A02(8-11) A03(8-11) A02(8-11) A03(8-11)

                        const __m256i lhs_mat_01_02_sp1 = _mm256_shuffle_epi32(lhs_mat_01_02, 160);  //A00(16-19) A00(16-19) A01(16-19) A01(16-19) A00(16-19) A00(16-19) A01(16-19) A01(16-19)
                        const __m256i lhs_mat_23_02_sp1 = _mm256_shuffle_epi32(lhs_mat_23_02, 160);  //A02(16-19) A03(16-19) A02(16-19) A03(16-19) A02(16-19) A03(16-19) A02(16-19) A03(16-19)

                        const __m256i lhs_mat_01_03_sp1 = _mm256_shuffle_epi32(lhs_mat_01_03, 160);  //A00(24-27) A00(24-27) A01(24-27) A01(24-27) A00(24-27) A00(24-27) A01(24-27) A01(24-27)
                        const __m256i lhs_mat_23_03_sp1 = _mm256_shuffle_epi32(lhs_mat_23_03, 160); //A02(24-27) A03(24-27) A02(24-27) A03(24-27) A02(24-27) A03(24-27) A02(24-27) A03(24-27)

                        const __m256i lhs_mat_01_10_sp1 = _mm256_shuffle_epi32(lhs_mat_01_10, 160); //A10(0-3) A10(0-3) A11(0-3) A11(0-3) A10(0-3) A10(0-3) A11(0-3) A11(0-3)
                        const __m256i lhs_mat_23_10_sp1 = _mm256_shuffle_epi32(lhs_mat_23_10, 160); //A12(0-3) A13(0-3) A12(0-3) A13(0-3) A12(0-3) A13(0-3) A12(0-3) A13(0-3)

                        const __m256i lhs_mat_01_11_sp1 = _mm256_shuffle_epi32(lhs_mat_01_11, 160);  //A10(8-11) A10(8-11) A11(8-11) A11(8-11) A10(8-11) A10(8-11) A11(8-11) A11(8-11)
                        const __m256i lhs_mat_23_11_sp1 = _mm256_shuffle_epi32(lhs_mat_23_11, 160);  //A12(8-11) A13(8-11) A12(8-11) A13(8-11) A12(8-11) A13(8-11) A12(8-11) A13(8-11)

                        const __m256i lhs_mat_01_12_sp1 = _mm256_shuffle_epi32(lhs_mat_01_12, 160);  //A10(16-19) A10(16-19) A11(16-19) A11(16-19) A10(16-19) A10(16-19) A11(16-19) A11(16-19)
                        const __m256i lhs_mat_23_12_sp1 = _mm256_shuffle_epi32(lhs_mat_23_12, 160);  //A12(16-19) A13(16-19) A12(16-19) A13(16-19) A12(16-19) A13(16-19) A12(16-19) A13(16-19)

                        const __m256i lhs_mat_01_13_sp1 = _mm256_shuffle_epi32(lhs_mat_01_13, 160); //A10(24-27) A10(24-27) A11(24-27) A11(24-27) A10(24-27) A10(24-27) A11(24-27) A11(24-27)
                        const __m256i lhs_mat_23_13_sp1 = _mm256_shuffle_epi32(lhs_mat_23_13, 160); //A12(24-27) A13(24-27) A12(24-27) A13(24-27) A12(24-27) A13(24-27) A12(24-27) A13(24-27)

                        // Shuffle pattern two- left side input
                        const __m256i lhs_mat_01_00_sp2 = _mm256_shuffle_epi32(lhs_mat_01_00, 245); //A00(4-7) A00(4-7) A01(4-7) A01(4-7) A00(4-7) A00(4-7) A01(4-7) A01(4-7)
                        const __m256i lhs_mat_23_00_sp2 = _mm256_shuffle_epi32(lhs_mat_23_00, 245); //A02(4-7) A03(4-7) A02(4-7) A03(4-7) A02(4-7) A03(4-7) A02(4-7) A03(4-7)

                        const __m256i lhs_mat_01_01_sp2 = _mm256_shuffle_epi32(lhs_mat_01_01, 245); //A00(12-15) A00(12-15) A01(12-15) A01(12-15) A00(12-15) A00(12-15) A01(12-15) A01(12-15)
                        const __m256i lhs_mat_23_01_sp2 = _mm256_shuffle_epi32(lhs_mat_23_01, 245); //A02(12-15) A03(12-15) A02(12-15) A03(12-15) A02(12-15) A03(12-15) A02(12-15) A03(12-15)

                        const __m256i lhs_mat_01_02_sp2 = _mm256_shuffle_epi32(lhs_mat_01_02, 245); //A00(20-23) A00(20-23) A01(20-23) A01(20-23) A00(20-23) A00(20-23) A01(20-23) A01(20-23)
                        const __m256i lhs_mat_23_02_sp2 = _mm256_shuffle_epi32(lhs_mat_23_02, 245); //A02(20-23) A03(20-23) A02(20-23) A03(20-23) A02(20-23) A03(20-23) A02(20-23) A03(20-23)

                        const __m256i lhs_mat_01_03_sp2 = _mm256_shuffle_epi32(lhs_mat_01_03, 245); //A00(28-31) A00(28-31) A01(28-31) A01(28-31) A00(28-31) A00(28-31) A01(28-31) A01(28-31)
                        const __m256i lhs_mat_23_03_sp2 = _mm256_shuffle_epi32(lhs_mat_23_03, 245); //A02(28-31) A03(28-31) A02(28-31) A03(28-31) A02(28-31) A03(28-31) A02(28-31) A03(28-31)

                        const __m256i lhs_mat_01_10_sp2 = _mm256_shuffle_epi32(lhs_mat_01_10, 245); //A10(4-7) A10(4-7) A11(4-7) A11(4-7) A10(4-7) A10(4-7) A11(4-7) A11(4-7)
                        const __m256i lhs_mat_23_10_sp2 = _mm256_shuffle_epi32(lhs_mat_23_10, 245); //A12(4-7) A13(4-7) A12(4-7) A13(4-7) A12(4-7) A13(4-7) A12(4-7) A13(4-7)

                        const __m256i lhs_mat_01_11_sp2 = _mm256_shuffle_epi32(lhs_mat_01_11, 245); //A10(12-15) A10(12-15) A11(12-15) A11(12-15) A10(12-15) A10(12-15) A11(12-15) A11(12-15)
                        const __m256i lhs_mat_23_11_sp2 = _mm256_shuffle_epi32(lhs_mat_23_11, 245); //A12(12-15) A13(12-15) A12(12-15) A13(12-15) A12(12-15) A13(12-15) A12(12-15) A13(12-15)

                        const __m256i lhs_mat_01_12_sp2 = _mm256_shuffle_epi32(lhs_mat_01_12, 245); //A10(20-23) A10(20-23) A11(20-23) A11(20-23) A10(20-23) A10(20-23) A11(20-23) A11(20-23)
                        const __m256i lhs_mat_23_12_sp2 = _mm256_shuffle_epi32(lhs_mat_23_12, 245); //A12(20-23) A13(20-23) A12(20-23) A13(20-23) A12(20-23) A13(20-23) A12(20-23) A13(20-23)

                        const __m256i lhs_mat_01_13_sp2 = _mm256_shuffle_epi32(lhs_mat_01_13, 245); //A10(28-31) A10(28-31) A11(28-31) A11(28-31) A10(28-31) A10(28-31) A11(28-31) A11(28-31)
                        const __m256i lhs_mat_23_13_sp2 = _mm256_shuffle_epi32(lhs_mat_23_13, 245); //A12(28-31) A13(28-31) A12(28-31) A13(28-31) A12(28-31) A13(28-31) A12(28-31) A13(28-31)

                        // The values arranged in shuffle patterns are operated with dot product operation within 32 bit lane i.e corresponding bytes and multiplied and added into 32 bit integers within 32 bit lane
                        __m256i iacc_mat_00_0_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_03_sp1, lhs_mat_01_03_sp1), _mm256_maddubs_epi16(rhs_mat_0145_02_sp1, lhs_mat_01_02_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_01_sp1, lhs_mat_01_01_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_00_sp1, lhs_mat_01_00_sp1));
                        __m256i iacc_mat_01_0_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_03_sp1, lhs_mat_01_03_sp1), _mm256_maddubs_epi16(rhs_mat_2367_02_sp1, lhs_mat_01_02_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_01_sp1, lhs_mat_01_01_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_00_sp1, lhs_mat_01_00_sp1));
                        __m256i iacc_mat_10_0_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_03_sp1, lhs_mat_23_03_sp1), _mm256_maddubs_epi16(rhs_mat_0145_02_sp1, lhs_mat_23_02_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_01_sp1, lhs_mat_23_01_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_00_sp1, lhs_mat_23_00_sp1));
                        __m256i iacc_mat_11_0_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_03_sp1, lhs_mat_23_03_sp1), _mm256_maddubs_epi16(rhs_mat_2367_02_sp1, lhs_mat_23_02_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_01_sp1, lhs_mat_23_01_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_00_sp1, lhs_mat_23_00_sp1));
                        __m256i iacc_mat_00_1_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_13_sp1, lhs_mat_01_13_sp1), _mm256_maddubs_epi16(rhs_mat_0145_12_sp1, lhs_mat_01_12_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_11_sp1, lhs_mat_01_11_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_10_sp1, lhs_mat_01_10_sp1));
                        __m256i iacc_mat_01_1_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_13_sp1, lhs_mat_01_13_sp1), _mm256_maddubs_epi16(rhs_mat_2367_12_sp1, lhs_mat_01_12_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_11_sp1, lhs_mat_01_11_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_10_sp1, lhs_mat_01_10_sp1));
                        __m256i iacc_mat_10_1_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_13_sp1, lhs_mat_23_13_sp1), _mm256_maddubs_epi16(rhs_mat_0145_12_sp1, lhs_mat_23_12_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_11_sp1, lhs_mat_23_11_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_10_sp1, lhs_mat_23_10_sp1));
                        __m256i iacc_mat_11_1_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_13_sp1, lhs_mat_23_13_sp1), _mm256_maddubs_epi16(rhs_mat_2367_12_sp1, lhs_mat_23_12_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_11_sp1, lhs_mat_23_11_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_10_sp1, lhs_mat_23_10_sp1));

                        __m256i iacc_mat_00_0_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_03_sp2, lhs_mat_01_03_sp2), _mm256_maddubs_epi16(rhs_mat_0145_02_sp2, lhs_mat_01_02_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_01_sp2, lhs_mat_01_01_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_00_sp2, lhs_mat_01_00_sp2));
                        __m256i iacc_mat_01_0_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_03_sp2, lhs_mat_01_03_sp2), _mm256_maddubs_epi16(rhs_mat_2367_02_sp2, lhs_mat_01_02_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_01_sp2, lhs_mat_01_01_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_00_sp2, lhs_mat_01_00_sp2));
                        __m256i iacc_mat_10_0_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_03_sp2, lhs_mat_23_03_sp2), _mm256_maddubs_epi16(rhs_mat_0145_02_sp2, lhs_mat_23_02_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_01_sp2, lhs_mat_23_01_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_00_sp2, lhs_mat_23_00_sp2));
                        __m256i iacc_mat_11_0_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_03_sp2, lhs_mat_23_03_sp2), _mm256_maddubs_epi16(rhs_mat_2367_02_sp2, lhs_mat_23_02_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_01_sp2, lhs_mat_23_01_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_00_sp2, lhs_mat_23_00_sp2));
                        __m256i iacc_mat_00_1_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_13_sp2, lhs_mat_01_13_sp2), _mm256_maddubs_epi16(rhs_mat_0145_12_sp2, lhs_mat_01_12_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_11_sp2, lhs_mat_01_11_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_10_sp2, lhs_mat_01_10_sp2));
                        __m256i iacc_mat_01_1_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_13_sp2, lhs_mat_01_13_sp2), _mm256_maddubs_epi16(rhs_mat_2367_12_sp2, lhs_mat_01_12_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_11_sp2, lhs_mat_01_11_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_10_sp2, lhs_mat_01_10_sp2));
                        __m256i iacc_mat_10_1_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_13_sp2, lhs_mat_23_13_sp2), _mm256_maddubs_epi16(rhs_mat_0145_12_sp2, lhs_mat_23_12_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_11_sp2, lhs_mat_23_11_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_10_sp2, lhs_mat_23_10_sp2));
                        __m256i iacc_mat_11_1_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_13_sp2, lhs_mat_23_13_sp2), _mm256_maddubs_epi16(rhs_mat_2367_12_sp2, lhs_mat_23_12_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_11_sp2, lhs_mat_23_11_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_10_sp2, lhs_mat_23_10_sp2));

                        // Output of both shuffle patterns are added in order to sum dot product outputs of all 32 values in block
                        __m256i iacc_mat_00_0 = _mm256_add_epi16(iacc_mat_00_0_sp1, iacc_mat_00_0_sp2);
                        __m256i iacc_mat_01_0 = _mm256_add_epi16(iacc_mat_01_0_sp1, iacc_mat_01_0_sp2);
                        __m256i iacc_mat_10_0 = _mm256_add_epi16(iacc_mat_10_0_sp1, iacc_mat_10_0_sp2);
                        __m256i iacc_mat_11_0 = _mm256_add_epi16(iacc_mat_11_0_sp1, iacc_mat_11_0_sp2);

                        __m256i iacc_mat_00_1 = _mm256_add_epi16(iacc_mat_00_1_sp1, iacc_mat_00_1_sp2);
                        __m256i iacc_mat_01_1 = _mm256_add_epi16(iacc_mat_01_1_sp1, iacc_mat_01_1_sp2);
                        __m256i iacc_mat_10_1 = _mm256_add_epi16(iacc_mat_10_1_sp1, iacc_mat_10_1_sp2);
                        __m256i iacc_mat_11_1 = _mm256_add_epi16(iacc_mat_11_1_sp1, iacc_mat_11_1_sp2);

                        // Output of both shuffle patterns are added in order to sum dot product outputs of all 32 values in block
                        iacc_mat_00_0 = _mm256_madd_epi16(iacc_mat_00_0, scale_0145_0);
                        iacc_mat_01_0 = _mm256_madd_epi16(iacc_mat_01_0, scale_2367_0);
                        iacc_mat_10_0 = _mm256_madd_epi16(iacc_mat_10_0, scale_0145_0);
                        iacc_mat_11_0 = _mm256_madd_epi16(iacc_mat_11_0, scale_2367_0);

                        iacc_mat_00_1 = _mm256_madd_epi16(iacc_mat_00_1, scale_0145_1);
                        iacc_mat_01_1 = _mm256_madd_epi16(iacc_mat_01_1, scale_2367_1);
                        iacc_mat_10_1 = _mm256_madd_epi16(iacc_mat_10_1, scale_0145_1);
                        iacc_mat_11_1 = _mm256_madd_epi16(iacc_mat_11_1, scale_2367_1);

                        // Straighten out to make 4 row vectors (4 for each sub block which are accumulated together in the next step)
                        __m256i iacc_row_0_0 = _mm256_blend_epi32(iacc_mat_00_0, _mm256_shuffle_epi32(iacc_mat_01_0, 78), 204);
                        __m256i iacc_row_1_0 = _mm256_blend_epi32(_mm256_shuffle_epi32(iacc_mat_00_0, 78), iacc_mat_01_0, 204);
                        __m256i iacc_row_2_0 = _mm256_blend_epi32(iacc_mat_10_0, _mm256_shuffle_epi32(iacc_mat_11_0, 78), 204);
                        __m256i iacc_row_3_0 = _mm256_blend_epi32(_mm256_shuffle_epi32(iacc_mat_10_0, 78), iacc_mat_11_0, 204);
                        __m256i iacc_row_0_1 = _mm256_blend_epi32(iacc_mat_00_1, _mm256_shuffle_epi32(iacc_mat_01_1, 78), 204);
                        __m256i iacc_row_1_1 = _mm256_blend_epi32(_mm256_shuffle_epi32(iacc_mat_00_1, 78), iacc_mat_01_1, 204);
                        __m256i iacc_row_2_1 = _mm256_blend_epi32(iacc_mat_10_1, _mm256_shuffle_epi32(iacc_mat_11_1, 78), 204);
                        __m256i iacc_row_3_1 = _mm256_blend_epi32(_mm256_shuffle_epi32(iacc_mat_10_1, 78), iacc_mat_11_1, 204);

                        __m256i iacc_row_0 = _mm256_add_epi32(iacc_row_0_0, iacc_row_0_1);
                        __m256i iacc_row_1 = _mm256_add_epi32(iacc_row_1_0, iacc_row_1_1);
                        __m256i iacc_row_2 = _mm256_add_epi32(iacc_row_2_0, iacc_row_2_1);
                        __m256i iacc_row_3 = _mm256_add_epi32(iacc_row_3_0, iacc_row_3_1);

                        // Load the scale(d) values for all the 4 Q8_k blocks and repeat it across lanes
                        const __m128 row_scale_f32_sse = _mm_load_ps(a_ptrs[rp][b].d);
                        const __m256 row_scale_f32 = _mm256_set_m128(row_scale_f32_sse, row_scale_f32_sse);//GGML_F32Cx8_REPEAT_LOAD(a_ptrs[rp][b].d, loadMask);

                        // Multiply with appropriate scales and accumulate (for both d and dmin) below
                        acc_rows[rp * 4] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_row_0), _mm256_mul_ps(col_scale_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 0)), acc_rows[rp * 4]);
                        acc_rows[rp * 4 + 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_row_1), _mm256_mul_ps(col_scale_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 85)), acc_rows[rp * 4 + 1]);
                        acc_rows[rp * 4 + 2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_row_2), _mm256_mul_ps(col_scale_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 170)), acc_rows[rp * 4 + 2]);
                        acc_rows[rp * 4 + 3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_row_3), _mm256_mul_ps(col_scale_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 255)), acc_rows[rp * 4 + 3]);

                        __m256i iacc_row_min_0 = _mm256_madd_epi16(_mm256_shuffle_epi32(lhs_bsums_hsum_0123_01, 0), mins_01);
                        __m256i iacc_row_min_1 = _mm256_madd_epi16(_mm256_shuffle_epi32(lhs_bsums_hsum_0123_01, 85), mins_01);
                        __m256i iacc_row_min_2 = _mm256_madd_epi16(_mm256_shuffle_epi32(lhs_bsums_hsum_0123_01, 170), mins_01);
                        __m256i iacc_row_min_3 = _mm256_madd_epi16(_mm256_shuffle_epi32(lhs_bsums_hsum_0123_01, 255), mins_01);

                        acc_rows[rp * 4] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(iacc_row_min_0), _mm256_mul_ps(col_dmin_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 0)), acc_rows[rp * 4]);
                        acc_rows[rp * 4 + 1] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(iacc_row_min_1), _mm256_mul_ps(col_dmin_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 85)), acc_rows[rp * 4 + 1]);
                        acc_rows[rp * 4 + 2] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(iacc_row_min_2), _mm256_mul_ps(col_dmin_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 170)), acc_rows[rp * 4 + 2]);
                        acc_rows[rp * 4 + 3] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(iacc_row_min_3), _mm256_mul_ps(col_dmin_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 255)), acc_rows[rp * 4 + 3]);

                    }
                }
            }
            // Store two transposed 8x8 tiles directly into [output-row, token].
            // Avoid the token-major scratch matrix and the later whole-result transpose.
            __m256 output_tile[8];
            for (int i = 0; i < 8; ++i) {
                output_tile[i] = acc_rows[i];
            }
            q4k_store_output_8x8_avx2(
                s, bs, static_cast<std::size_t>(x) * 8U,
                static_cast<std::size_t>(y) * 4U, output_tile);
            for (int i = 0; i < 8; ++i) {
                output_tile[i] = acc_rows[i + 8];
            }
            q4k_store_output_8x8_avx2(
                s, bs, static_cast<std::size_t>(x) * 8U,
                static_cast<std::size_t>(y) * 4U + 8U, output_tile);
        }
    }
    for (; y < nr / 4; y++) {

        const Q8KInterleavedBlock4 * a_ptr = a_ptr_start + (y * nb);

        for (std::int64_t x = xstart; x < nc / 8; x++) {

            const Q4KInterleavedBlock8 * b_ptr = b_ptr_start + (x * b_nb);

            // Master FP accumulators
            __m256 acc_rows[4];
            for (int i = 0; i < 4; i++) {
                acc_rows[i] = _mm256_setzero_ps();
            }

            for (std::int64_t b = 0; b < nb; b++) {

                // Scale values - Load the eight scale values of Q4KInterleavedBlock8
                const __m256 col_scale_f32 = q4k_load_half8(b_ptr[b].d);

                // dmin values - Load the eight dmin values of Q4KInterleavedBlock8
                const __m256 col_dmin_f32 = q4k_load_half8(b_ptr[b].dmin);

                // Loop to iterate over the eight sub blocks of a super block - two sub blocks are processed per iteration
                for (int sb = 0; sb < QK_K / 64; sb++) {

                    // Load the eight block_q4_k for two sub blocks quantized values interleaved with each other in chunks of eight bytes - B0,B1 ....B6,B7
                    const __m256i rhs_raw_mat_0123_0 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + sb * 256));
                    const __m256i rhs_raw_mat_4567_0 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 32 + sb * 256));
                    const __m256i rhs_raw_mat_0123_1 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 64 + sb * 256));
                    const __m256i rhs_raw_mat_4567_1 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 96 + sb * 256));
                    const __m256i rhs_raw_mat_0123_2 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 128 + sb * 256));
                    const __m256i rhs_raw_mat_4567_2 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 160 + sb * 256));
                    const __m256i rhs_raw_mat_0123_3 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 192 + sb * 256));
                    const __m256i rhs_raw_mat_4567_3 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 224 + sb * 256));

                    // Save the values in the following vectors in the formats B0B1B4B5, B2B3B6B7 for further processing and storing of values
                    const __m256i rhs_raw_mat_0145_0 = _mm256_blend_epi32(rhs_raw_mat_0123_0, _mm256_permutevar8x32_epi32(rhs_raw_mat_4567_0, requiredOrder), 240);
                    const __m256i rhs_raw_mat_2367_0 = _mm256_blend_epi32(_mm256_permutevar8x32_epi32(rhs_raw_mat_0123_0, requiredOrder), rhs_raw_mat_4567_0, 240);
                    const __m256i rhs_raw_mat_0145_1 = _mm256_blend_epi32(rhs_raw_mat_0123_1, _mm256_permutevar8x32_epi32(rhs_raw_mat_4567_1, requiredOrder), 240);
                    const __m256i rhs_raw_mat_2367_1 = _mm256_blend_epi32(_mm256_permutevar8x32_epi32(rhs_raw_mat_0123_1, requiredOrder), rhs_raw_mat_4567_1, 240);
                    const __m256i rhs_raw_mat_0145_2 = _mm256_blend_epi32(rhs_raw_mat_0123_2, _mm256_permutevar8x32_epi32(rhs_raw_mat_4567_2, requiredOrder), 240);
                    const __m256i rhs_raw_mat_2367_2 = _mm256_blend_epi32(_mm256_permutevar8x32_epi32(rhs_raw_mat_0123_2, requiredOrder), rhs_raw_mat_4567_2, 240);
                    const __m256i rhs_raw_mat_0145_3 = _mm256_blend_epi32(rhs_raw_mat_0123_3, _mm256_permutevar8x32_epi32(rhs_raw_mat_4567_3, requiredOrder), 240);
                    const __m256i rhs_raw_mat_2367_3 = _mm256_blend_epi32(_mm256_permutevar8x32_epi32(rhs_raw_mat_0123_3, requiredOrder), rhs_raw_mat_4567_3, 240);

                    // 4-bit -> 8-bit
                    // First sub block of the two sub blocks processed in the iteration
                    const __m256i rhs_mat_0145_00 = _mm256_and_si256(rhs_raw_mat_0145_0, m4b); //B00(0-7) B01(0-7) B04(0-7) B05(0-7)
                    const __m256i rhs_mat_2367_00 = _mm256_and_si256(rhs_raw_mat_2367_0, m4b); //B02(0-7) B03(0-7) B06(0-7) B07(0-7)

                    const __m256i rhs_mat_0145_01 = _mm256_and_si256(rhs_raw_mat_0145_1, m4b); //B00(8-15) B01(8-15) B04(8-15) B05(8-15)
                    const __m256i rhs_mat_2367_01 = _mm256_and_si256(rhs_raw_mat_2367_1, m4b); //B02(8-15) B03(8-15) B06(8-15) B07(8-15)

                    const __m256i rhs_mat_0145_02 = _mm256_and_si256(rhs_raw_mat_0145_2, m4b); //B00(16-23) B01(16-23) B04(16-23) B05(16-23)
                    const __m256i rhs_mat_2367_02 = _mm256_and_si256(rhs_raw_mat_2367_2, m4b); //B02(16-23) B03(16-23) B06(16-23) B07(16-23)

                    const __m256i rhs_mat_0145_03 = _mm256_and_si256(rhs_raw_mat_0145_3, m4b); //B00(24-31) B01(24-31) B04(24-31) B05(24-31)
                    const __m256i rhs_mat_2367_03 = _mm256_and_si256(rhs_raw_mat_2367_3, m4b); //B02(24-31) B03(24-31) B06(24-31) B07(24-31)

                    // Second sub block of the two sub blocks processed in the iteration
                    const __m256i rhs_mat_0145_10 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_0145_0, 4), m4b); //B10(0-7) B11(0-7) B14(0-7) B15(0-7)
                    const __m256i rhs_mat_2367_10 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_2367_0, 4), m4b); //B12(0-7) B13(0-7) B16(0-7) B17(0-7)

                    const __m256i rhs_mat_0145_11 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_0145_1, 4), m4b); //B10(8-15) B11(8-15) B14(8-15) B15(8-15)
                    const __m256i rhs_mat_2367_11 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_2367_1, 4), m4b); //B12(8-15) B13(8-15) B16(8-15) B17(8-15)

                    const __m256i rhs_mat_0145_12 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_0145_2, 4), m4b); //B10(16-23) B11(16-23) B14(16-23) B15(16-23)
                    const __m256i rhs_mat_2367_12 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_2367_2, 4), m4b); //B12(16-23) B13(16-23) B16(16-23) B17(16-23)

                    const __m256i rhs_mat_0145_13 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_0145_3, 4), m4b); //B10(24-31) B11(24-31) B14(24-31) B15(24-31)
                    const __m256i rhs_mat_2367_13 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_mat_2367_3, 4), m4b); //B12(24-31) B13(24-31) B16(24-31) B17(24-31)

                    // Shuffle pattern one - right side input
                    const __m256i rhs_mat_0145_00_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_00, 136); //B00(0-3) B01(0-3) B00(0-3) B01(0-3) B04(0-3) B05(0-3) B04(0-3) B05(0-3)
                    const __m256i rhs_mat_2367_00_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_00, 136); //B02(0-3) B03(0-3) B02(0-3) B03(0-3) B06(0-3) B07(0-3) B06(0-3) B07(0-3)

                    const __m256i rhs_mat_0145_01_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_01, 136); //B00(8-11) B01(8-11) B00(8-11) B01(8-11) B04(8-11) B05(8-11) B04(8-11) B05(8-11)
                    const __m256i rhs_mat_2367_01_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_01, 136); //B02(8-11) B03(8-11) B02(8-11) B03(8-11) B06(8-11) B07(8-11) B06(8-11) B07(8-11)

                    const __m256i rhs_mat_0145_02_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_02, 136); //B00(16-19) B01(16-19) B00(16-19) B01(16-19) B04(16-19) B05(16-19) B04(16-19) B05(16-19)
                    const __m256i rhs_mat_2367_02_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_02, 136); //B02(16-19) B03(16-19) B02(16-19) B03(16-19) B06(16-19) B07(16-19) B06(16-19) B07(16-19)

                    const __m256i rhs_mat_0145_03_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_03, 136); //B00(24-27) B01(24-27) B00(24-27) B01(24-27) B04(24-27) B05(24-27) B04(24-27) B05(24-27)
                    const __m256i rhs_mat_2367_03_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_03, 136); //B02(24-27) B03(24-27) B02(24-27) B03(24-27) B06(24-27) B07(24-27) B06(24-27) B07(24-27)

                    const __m256i rhs_mat_0145_10_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_10, 136); //B10(0-3) B11(0-3) B10(0-3) B11(0-3) B14(0-3) B15(0-3) B14(0-3) B15(0-3)
                    const __m256i rhs_mat_2367_10_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_10, 136); //B12(0-3) B13(0-3) B12(0-3) B13(0-3) B16(0-3) B17(0-3) B16(0-3) B17(0-3)

                    const __m256i rhs_mat_0145_11_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_11, 136); //B10(8-11) B11(8-11) B10(8-11) B11(8-11) B14(8-11) B15(8-11) B14(8-11) B15(8-11)
                    const __m256i rhs_mat_2367_11_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_11, 136); //B12(8-11) B13(8-11) B12(8-11) B13(8-11) B16(8-11) B17(8-11) B16(8-11) B17(8-11)

                    const __m256i rhs_mat_0145_12_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_12, 136); //B10(16-19) B11(16-19) B10(16-19) B11(16-19) B14(16-19) B15(16-19) B14(16-19) B15(16-19)
                    const __m256i rhs_mat_2367_12_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_12, 136); //B12(16-19) B13(16-19) B12(16-19) B13(16-19) B16(16-19) B17(16-19) B16(16-19) B17(16-19)

                    const __m256i rhs_mat_0145_13_sp1 = _mm256_shuffle_epi32(rhs_mat_0145_13, 136); //B10(24-27) B11(24-27) B10(24-27) B11(24-27) B14(24-27) B15(24-27) B14(24-27) B15(24-27)
                    const __m256i rhs_mat_2367_13_sp1 = _mm256_shuffle_epi32(rhs_mat_2367_13, 136); //B12(24-27) B13(24-27) B12(24-27) B13(24-27) B16(24-27) B17(24-27) B16(24-27) B17(24-27)

                    // Shuffle pattern two - right side input
                    const __m256i rhs_mat_0145_00_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_00, 221); //B00(4-7) B01(4-7) B00(4-7) B01(4-7) B04(4-7) B05(4-7) B04(4-7) B05(4-7)
                    const __m256i rhs_mat_2367_00_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_00, 221); //B02(4-7) B03(4-7) B02(4-7) B03(4-7) B06(4-7) B07(4-7) B06(4-7) B07(4-7)

                    const __m256i rhs_mat_0145_01_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_01, 221); //B00(12-15) B01(12-15) B00(12-15) B01(12-15) B04(12-15) B05(12-15) B04(12-15) B05(12-15)
                    const __m256i rhs_mat_2367_01_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_01, 221); //B02(12-15) B03(12-15) B02(12-15) B03(12-15) B06(12-15) B07(12-15) B06(12-15) B07(12-15)

                    const __m256i rhs_mat_0145_02_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_02, 221); //B00(20-23) B01(20-23) B00(20-23) B01(20-23) B04(20-23) B05(20-23) B04(20-23) B05(20-23)
                    const __m256i rhs_mat_2367_02_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_02, 221); //B02(20-23) B03(20-23) B02(20-23) B03(20-23) B06(20-23) B07(20-23) B06(20-23) B07(20-23)

                    const __m256i rhs_mat_0145_03_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_03, 221); //B00(28-31) B01(28-31) B00(28-31) B01(28-31) B04(28-31) B05(28-31) B04(28-31) B05(28-31)
                    const __m256i rhs_mat_2367_03_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_03, 221); //B02(28-31) B03(28-31) B02(28-31) B03(28-31) B06(28-31) B07(28-31) B06(28-31) B07(28-31)

                    const __m256i rhs_mat_0145_10_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_10, 221); //B10(4-7) B11(4-7) B10(4-7) B11(4-7) B14(4-7) B15(4-7) B14(4-7) B15(4-7)
                    const __m256i rhs_mat_2367_10_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_10, 221); //B12(4-7) B13(4-7) B12(4-7) B13(4-7) B16(4-7) B17(4-7) B16(4-7) B17(4-7)

                    const __m256i rhs_mat_0145_11_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_11, 221); //B10(12-15) B11(12-15) B10(12-15) B11(12-15) B14(12-15) B15(12-15) B14(12-15) B15(12-15)
                    const __m256i rhs_mat_2367_11_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_11, 221); //B12(12-15) B13(12-15) B12(12-15) B13(12-15) B16(12-15) B17(12-15) B16(12-15) B17(12-15)

                    const __m256i rhs_mat_0145_12_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_12, 221); //B10(20-23) B11(20-23) B10(20-23) B11(20-23) B14(20-23) B15(20-23) B14(20-23) B15(20-23)
                    const __m256i rhs_mat_2367_12_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_12, 221); //B12(20-23) B13(20-23) B12(20-23) B13(20-23) B16(20-23) B17(20-23) B16(20-23) B17(20-23)

                    const __m256i rhs_mat_0145_13_sp2 = _mm256_shuffle_epi32(rhs_mat_0145_13, 221); //B10(28-31) B11(28-31) B10(28-31) B11(28-31) B14(28-31) B15(28-31) B14(28-31) B15(28-31)
                    const __m256i rhs_mat_2367_13_sp2 = _mm256_shuffle_epi32(rhs_mat_2367_13, 221); //B12(28-31) B13(28-31) B12(28-31) B13(28-31) B16(28-31) B17(28-31) B16(28-31) B17(28-31)

                    uint32_t utmp_0[4], utmp_1[4];

                    // Scales and Mins of corresponding sub blocks from different Q4_K structures are stored together
                    // The below block is for eg to extract first sub block's scales and mins from different Q4_K structures for the sb loop
                    std::memcpy(utmp_0, b_ptr[b].scales + 24 * sb, 12);
                    utmp_0[3] = ((utmp_0[2] >> 4) & kmask2) | (((utmp_0[1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_0 = utmp_0[1] & kmask1;
                    utmp_0[1] = (utmp_0[2] & kmask2) | (((utmp_0[0] >> 6) & kmask3) << 4);
                    utmp_0[2] = uaux_0;
                    utmp_0[0] &= kmask1;

                    // The below block is for eg to extract second sub block's scales and mins from different Q4_K structures when sb = 1
                    std::memcpy(utmp_1, b_ptr[b].scales + 12 + sb * 24, 12);
                    utmp_1[3] = ((utmp_1[2] >> 4) & kmask2) | (((utmp_1[1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_1 = utmp_1[1] & kmask1;
                    utmp_1[1] = (utmp_1[2] & kmask2) | (((utmp_1[0] >> 6) & kmask3) << 4);
                    utmp_1[2] = uaux_1;
                    utmp_1[0] &= kmask1;

                    // Scales of first sub block in the sb loop
                    const __m128i mins_and_scales_0 = _mm_set_epi32(utmp_0[3], utmp_0[2], utmp_0[1], utmp_0[0]);
                    const __m256i scales_0 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mins_and_scales_0, mins_and_scales_0));

                    // Scales of second sub block in the sb loop
                    const __m128i mins_and_scales_1 = _mm_set_epi32(utmp_1[3], utmp_1[2], utmp_1[1], utmp_1[0]);
                    const __m256i scales_1 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mins_and_scales_1, mins_and_scales_1));

                    // Mins of first and second sub block of Q4_K block are arranged side by side
                    const __m256i mins_01 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(_mm_shuffle_epi32(mins_and_scales_0, 78), _mm_shuffle_epi32(mins_and_scales_1, 78)));

                    const __m256i scale_0145_0 = _mm256_shuffle_epi32(scales_0, 68);
                    const __m256i scale_2367_0 = _mm256_shuffle_epi32(scales_0, 238);

                    const __m256i scale_0145_1 = _mm256_shuffle_epi32(scales_1, 68);
                    const __m256i scale_2367_1 = _mm256_shuffle_epi32(scales_1, 238);

                    // Load the four block_q8_k quantized values interleaved with each other in chunks of eight bytes - A0,A1,A2,A3
                    // Loaded as set of 128 bit vectors and repeated into a 256 bit vector
                    __m256i lhs_mat_0123_00 = _mm256_loadu_si256((const __m256i * )((a_ptr[b].qs + 256 * sb)));
                    __m256i lhs_mat_01_00 = _mm256_permute2f128_si256(lhs_mat_0123_00, lhs_mat_0123_00, 0);
                    __m256i lhs_mat_23_00 = _mm256_permute2f128_si256(lhs_mat_0123_00, lhs_mat_0123_00, 17);
                    __m256i lhs_mat_0123_01 = _mm256_loadu_si256((const __m256i * )((a_ptr[b].qs + 32 + 256 * sb)));
                    __m256i lhs_mat_01_01 = _mm256_permute2f128_si256(lhs_mat_0123_01, lhs_mat_0123_01, 0);
                    __m256i lhs_mat_23_01 = _mm256_permute2f128_si256(lhs_mat_0123_01, lhs_mat_0123_01, 17);
                    __m256i lhs_mat_0123_02 = _mm256_loadu_si256((const __m256i * )((a_ptr[b].qs + 64 + 256 * sb)));
                    __m256i lhs_mat_01_02 = _mm256_permute2f128_si256(lhs_mat_0123_02, lhs_mat_0123_02, 0);
                    __m256i lhs_mat_23_02 = _mm256_permute2f128_si256(lhs_mat_0123_02, lhs_mat_0123_02, 17);
                    __m256i lhs_mat_0123_03 = _mm256_loadu_si256((const __m256i * )((a_ptr[b].qs + 96 + 256 * sb)));
                    __m256i lhs_mat_01_03 = _mm256_permute2f128_si256(lhs_mat_0123_03, lhs_mat_0123_03, 0);
                    __m256i lhs_mat_23_03 = _mm256_permute2f128_si256(lhs_mat_0123_03, lhs_mat_0123_03, 17);
                    __m256i lhs_mat_0123_10 = _mm256_loadu_si256((const __m256i * )((a_ptr[b].qs + 128 + 256 * sb)));
                    __m256i lhs_mat_01_10 = _mm256_permute2f128_si256(lhs_mat_0123_10, lhs_mat_0123_10, 0);
                    __m256i lhs_mat_23_10 = _mm256_permute2f128_si256(lhs_mat_0123_10, lhs_mat_0123_10, 17);
                    __m256i lhs_mat_0123_11 = _mm256_loadu_si256((const __m256i * )((a_ptr[b].qs + 160 + 256 * sb)));
                    __m256i lhs_mat_01_11 = _mm256_permute2f128_si256(lhs_mat_0123_11, lhs_mat_0123_11, 0);
                    __m256i lhs_mat_23_11 = _mm256_permute2f128_si256(lhs_mat_0123_11, lhs_mat_0123_11, 17);
                    __m256i lhs_mat_0123_12 = _mm256_loadu_si256((const __m256i * )((a_ptr[b].qs + 192 + 256 * sb)));
                    __m256i lhs_mat_01_12 = _mm256_permute2f128_si256(lhs_mat_0123_12, lhs_mat_0123_12, 0);
                    __m256i lhs_mat_23_12 = _mm256_permute2f128_si256(lhs_mat_0123_12, lhs_mat_0123_12, 17);
                    __m256i lhs_mat_0123_13 = _mm256_loadu_si256((const __m256i * )((a_ptr[b].qs + 224 + 256 * sb)));
                    __m256i lhs_mat_01_13 = _mm256_permute2f128_si256(lhs_mat_0123_13, lhs_mat_0123_13, 0);
                    __m256i lhs_mat_23_13 = _mm256_permute2f128_si256(lhs_mat_0123_13, lhs_mat_0123_13, 17);

                    // Bsums are loaded - four bsums are loaded (for two sub blocks) for the different Q8_K blocks
                    __m256i lhs_bsums_0123_01 = _mm256_loadu_si256((const __m256i * )((a_ptr[b].bsums + 16 * sb)));
                    __m256i lhs_bsums_hsum_0123_01 = _mm256_castsi128_si256(_mm_hadd_epi16(_mm256_castsi256_si128(lhs_bsums_0123_01), _mm256_extractf128_si256(lhs_bsums_0123_01, 1)));
                    lhs_bsums_hsum_0123_01 = _mm256_permute2x128_si256(lhs_bsums_hsum_0123_01, lhs_bsums_hsum_0123_01, 0);

                    // Shuffle pattern one - left side input
                    const __m256i lhs_mat_01_00_sp1 = _mm256_shuffle_epi32(lhs_mat_01_00, 160); //A00(0-3) A00(0-3) A01(0-3) A01(0-3) A00(0-3) A00(0-3) A01(0-3) A01(0-3)
                    const __m256i lhs_mat_23_00_sp1 = _mm256_shuffle_epi32(lhs_mat_23_00, 160); //A02(0-3) A03(0-3) A02(0-3) A03(0-3) A02(0-3) A03(0-3) A02(0-3) A03(0-3)

                    const __m256i lhs_mat_01_01_sp1 = _mm256_shuffle_epi32(lhs_mat_01_01, 160);  //A00(8-11) A00(8-11) A01(8-11) A01(8-11) A00(8-11) A00(8-11) A01(8-11) A01(8-11)
                    const __m256i lhs_mat_23_01_sp1 = _mm256_shuffle_epi32(lhs_mat_23_01, 160);  //A02(8-11) A03(8-11) A02(8-11) A03(8-11) A02(8-11) A03(8-11) A02(8-11) A03(8-11)

                    const __m256i lhs_mat_01_02_sp1 = _mm256_shuffle_epi32(lhs_mat_01_02, 160);  //A00(16-19) A00(16-19) A01(16-19) A01(16-19) A00(16-19) A00(16-19) A01(16-19) A01(16-19)
                    const __m256i lhs_mat_23_02_sp1 = _mm256_shuffle_epi32(lhs_mat_23_02, 160);  //A02(16-19) A03(16-19) A02(16-19) A03(16-19) A02(16-19) A03(16-19) A02(16-19) A03(16-19)

                    const __m256i lhs_mat_01_03_sp1 = _mm256_shuffle_epi32(lhs_mat_01_03, 160);  //A00(24-27) A00(24-27) A01(24-27) A01(24-27) A00(24-27) A00(24-27) A01(24-27) A01(24-27)
                    const __m256i lhs_mat_23_03_sp1 = _mm256_shuffle_epi32(lhs_mat_23_03, 160); //A02(24-27) A03(24-27) A02(24-27) A03(24-27) A02(24-27) A03(24-27) A02(24-27) A03(24-27)

                    const __m256i lhs_mat_01_10_sp1 = _mm256_shuffle_epi32(lhs_mat_01_10, 160); //A10(0-3) A10(0-3) A11(0-3) A11(0-3) A10(0-3) A10(0-3) A11(0-3) A11(0-3)
                    const __m256i lhs_mat_23_10_sp1 = _mm256_shuffle_epi32(lhs_mat_23_10, 160); //A12(0-3) A13(0-3) A12(0-3) A13(0-3) A12(0-3) A13(0-3) A12(0-3) A13(0-3)

                    const __m256i lhs_mat_01_11_sp1 = _mm256_shuffle_epi32(lhs_mat_01_11, 160);  //A10(8-11) A10(8-11) A11(8-11) A11(8-11) A10(8-11) A10(8-11) A11(8-11) A11(8-11)
                    const __m256i lhs_mat_23_11_sp1 = _mm256_shuffle_epi32(lhs_mat_23_11, 160);  //A12(8-11) A13(8-11) A12(8-11) A13(8-11) A12(8-11) A13(8-11) A12(8-11) A13(8-11)

                    const __m256i lhs_mat_01_12_sp1 = _mm256_shuffle_epi32(lhs_mat_01_12, 160);  //A10(16-19) A10(16-19) A11(16-19) A11(16-19) A10(16-19) A10(16-19) A11(16-19) A11(16-19)
                    const __m256i lhs_mat_23_12_sp1 = _mm256_shuffle_epi32(lhs_mat_23_12, 160);  //A12(16-19) A13(16-19) A12(16-19) A13(16-19) A12(16-19) A13(16-19) A12(16-19) A13(16-19)

                    const __m256i lhs_mat_01_13_sp1 = _mm256_shuffle_epi32(lhs_mat_01_13, 160); //A10(24-27) A10(24-27) A11(24-27) A11(24-27) A10(24-27) A10(24-27) A11(24-27) A11(24-27)
                    const __m256i lhs_mat_23_13_sp1 = _mm256_shuffle_epi32(lhs_mat_23_13, 160); //A12(24-27) A13(24-27) A12(24-27) A13(24-27) A12(24-27) A13(24-27) A12(24-27) A13(24-27)

                    // Shuffle pattern two- left side input
                    const __m256i lhs_mat_01_00_sp2 = _mm256_shuffle_epi32(lhs_mat_01_00, 245); //A00(4-7) A00(4-7) A01(4-7) A01(4-7) A00(4-7) A00(4-7) A01(4-7) A01(4-7)
                    const __m256i lhs_mat_23_00_sp2 = _mm256_shuffle_epi32(lhs_mat_23_00, 245); //A02(4-7) A03(4-7) A02(4-7) A03(4-7) A02(4-7) A03(4-7) A02(4-7) A03(4-7)

                    const __m256i lhs_mat_01_01_sp2 = _mm256_shuffle_epi32(lhs_mat_01_01, 245); //A00(12-15) A00(12-15) A01(12-15) A01(12-15) A00(12-15) A00(12-15) A01(12-15) A01(12-15)
                    const __m256i lhs_mat_23_01_sp2 = _mm256_shuffle_epi32(lhs_mat_23_01, 245); //A02(12-15) A03(12-15) A02(12-15) A03(12-15) A02(12-15) A03(12-15) A02(12-15) A03(12-15)

                    const __m256i lhs_mat_01_02_sp2 = _mm256_shuffle_epi32(lhs_mat_01_02, 245); //A00(20-23) A00(20-23) A01(20-23) A01(20-23) A00(20-23) A00(20-23) A01(20-23) A01(20-23)
                    const __m256i lhs_mat_23_02_sp2 = _mm256_shuffle_epi32(lhs_mat_23_02, 245); //A02(20-23) A03(20-23) A02(20-23) A03(20-23) A02(20-23) A03(20-23) A02(20-23) A03(20-23)

                    const __m256i lhs_mat_01_03_sp2 = _mm256_shuffle_epi32(lhs_mat_01_03, 245); //A00(28-31) A00(28-31) A01(28-31) A01(28-31) A00(28-31) A00(28-31) A01(28-31) A01(28-31)
                    const __m256i lhs_mat_23_03_sp2 = _mm256_shuffle_epi32(lhs_mat_23_03, 245); //A02(28-31) A03(28-31) A02(28-31) A03(28-31) A02(28-31) A03(28-31) A02(28-31) A03(28-31)

                    const __m256i lhs_mat_01_10_sp2 = _mm256_shuffle_epi32(lhs_mat_01_10, 245); //A10(4-7) A10(4-7) A11(4-7) A11(4-7) A10(4-7) A10(4-7) A11(4-7) A11(4-7)
                    const __m256i lhs_mat_23_10_sp2 = _mm256_shuffle_epi32(lhs_mat_23_10, 245); //A12(4-7) A13(4-7) A12(4-7) A13(4-7) A12(4-7) A13(4-7) A12(4-7) A13(4-7)

                    const __m256i lhs_mat_01_11_sp2 = _mm256_shuffle_epi32(lhs_mat_01_11, 245); //A10(12-15) A10(12-15) A11(12-15) A11(12-15) A10(12-15) A10(12-15) A11(12-15) A11(12-15)
                    const __m256i lhs_mat_23_11_sp2 = _mm256_shuffle_epi32(lhs_mat_23_11, 245); //A12(12-15) A13(12-15) A12(12-15) A13(12-15) A12(12-15) A13(12-15) A12(12-15) A13(12-15)

                    const __m256i lhs_mat_01_12_sp2 = _mm256_shuffle_epi32(lhs_mat_01_12, 245); //A10(20-23) A10(20-23) A11(20-23) A11(20-23) A10(20-23) A10(20-23) A11(20-23) A11(20-23)
                    const __m256i lhs_mat_23_12_sp2 = _mm256_shuffle_epi32(lhs_mat_23_12, 245); //A12(20-23) A13(20-23) A12(20-23) A13(20-23) A12(20-23) A13(20-23) A12(20-23) A13(20-23)

                    const __m256i lhs_mat_01_13_sp2 = _mm256_shuffle_epi32(lhs_mat_01_13, 245); //A10(28-31) A10(28-31) A11(28-31) A11(28-31) A10(28-31) A10(28-31) A11(28-31) A11(28-31)
                    const __m256i lhs_mat_23_13_sp2 = _mm256_shuffle_epi32(lhs_mat_23_13, 245); //A12(28-31) A13(28-31) A12(28-31) A13(28-31) A12(28-31) A13(28-31) A12(28-31) A13(28-31)

                    // The values arranged in shuffle patterns are operated with dot product operation within 32 bit lane i.e corresponding bytes and multiplied and added into 32 bit integers within 32 bit lane
                    __m256i iacc_mat_00_0_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_03_sp1, lhs_mat_01_03_sp1), _mm256_maddubs_epi16(rhs_mat_0145_02_sp1, lhs_mat_01_02_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_01_sp1, lhs_mat_01_01_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_00_sp1, lhs_mat_01_00_sp1));
                    __m256i iacc_mat_01_0_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_03_sp1, lhs_mat_01_03_sp1), _mm256_maddubs_epi16(rhs_mat_2367_02_sp1, lhs_mat_01_02_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_01_sp1, lhs_mat_01_01_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_00_sp1, lhs_mat_01_00_sp1));
                    __m256i iacc_mat_10_0_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_03_sp1, lhs_mat_23_03_sp1), _mm256_maddubs_epi16(rhs_mat_0145_02_sp1, lhs_mat_23_02_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_01_sp1, lhs_mat_23_01_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_00_sp1, lhs_mat_23_00_sp1));
                    __m256i iacc_mat_11_0_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_03_sp1, lhs_mat_23_03_sp1), _mm256_maddubs_epi16(rhs_mat_2367_02_sp1, lhs_mat_23_02_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_01_sp1, lhs_mat_23_01_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_00_sp1, lhs_mat_23_00_sp1));
                    __m256i iacc_mat_00_1_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_13_sp1, lhs_mat_01_13_sp1), _mm256_maddubs_epi16(rhs_mat_0145_12_sp1, lhs_mat_01_12_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_11_sp1, lhs_mat_01_11_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_10_sp1, lhs_mat_01_10_sp1));
                    __m256i iacc_mat_01_1_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_13_sp1, lhs_mat_01_13_sp1), _mm256_maddubs_epi16(rhs_mat_2367_12_sp1, lhs_mat_01_12_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_11_sp1, lhs_mat_01_11_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_10_sp1, lhs_mat_01_10_sp1));
                    __m256i iacc_mat_10_1_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_13_sp1, lhs_mat_23_13_sp1), _mm256_maddubs_epi16(rhs_mat_0145_12_sp1, lhs_mat_23_12_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_11_sp1, lhs_mat_23_11_sp1)), _mm256_maddubs_epi16(rhs_mat_0145_10_sp1, lhs_mat_23_10_sp1));
                    __m256i iacc_mat_11_1_sp1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_13_sp1, lhs_mat_23_13_sp1), _mm256_maddubs_epi16(rhs_mat_2367_12_sp1, lhs_mat_23_12_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_11_sp1, lhs_mat_23_11_sp1)), _mm256_maddubs_epi16(rhs_mat_2367_10_sp1, lhs_mat_23_10_sp1));

                    __m256i iacc_mat_00_0_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_03_sp2, lhs_mat_01_03_sp2), _mm256_maddubs_epi16(rhs_mat_0145_02_sp2, lhs_mat_01_02_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_01_sp2, lhs_mat_01_01_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_00_sp2, lhs_mat_01_00_sp2));
                    __m256i iacc_mat_01_0_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_03_sp2, lhs_mat_01_03_sp2), _mm256_maddubs_epi16(rhs_mat_2367_02_sp2, lhs_mat_01_02_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_01_sp2, lhs_mat_01_01_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_00_sp2, lhs_mat_01_00_sp2));
                    __m256i iacc_mat_10_0_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_03_sp2, lhs_mat_23_03_sp2), _mm256_maddubs_epi16(rhs_mat_0145_02_sp2, lhs_mat_23_02_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_01_sp2, lhs_mat_23_01_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_00_sp2, lhs_mat_23_00_sp2));
                    __m256i iacc_mat_11_0_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_03_sp2, lhs_mat_23_03_sp2), _mm256_maddubs_epi16(rhs_mat_2367_02_sp2, lhs_mat_23_02_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_01_sp2, lhs_mat_23_01_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_00_sp2, lhs_mat_23_00_sp2));
                    __m256i iacc_mat_00_1_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_13_sp2, lhs_mat_01_13_sp2), _mm256_maddubs_epi16(rhs_mat_0145_12_sp2, lhs_mat_01_12_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_11_sp2, lhs_mat_01_11_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_10_sp2, lhs_mat_01_10_sp2));
                    __m256i iacc_mat_01_1_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_13_sp2, lhs_mat_01_13_sp2), _mm256_maddubs_epi16(rhs_mat_2367_12_sp2, lhs_mat_01_12_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_11_sp2, lhs_mat_01_11_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_10_sp2, lhs_mat_01_10_sp2));
                    __m256i iacc_mat_10_1_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_0145_13_sp2, lhs_mat_23_13_sp2), _mm256_maddubs_epi16(rhs_mat_0145_12_sp2, lhs_mat_23_12_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_11_sp2, lhs_mat_23_11_sp2)), _mm256_maddubs_epi16(rhs_mat_0145_10_sp2, lhs_mat_23_10_sp2));
                    __m256i iacc_mat_11_1_sp2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(rhs_mat_2367_13_sp2, lhs_mat_23_13_sp2), _mm256_maddubs_epi16(rhs_mat_2367_12_sp2, lhs_mat_23_12_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_11_sp2, lhs_mat_23_11_sp2)), _mm256_maddubs_epi16(rhs_mat_2367_10_sp2, lhs_mat_23_10_sp2));

                    // Output of both shuffle patterns are added in order to sum dot product outputs of all 32 values in block
                    __m256i iacc_mat_00_0 = _mm256_add_epi16(iacc_mat_00_0_sp1, iacc_mat_00_0_sp2);
                    __m256i iacc_mat_01_0 = _mm256_add_epi16(iacc_mat_01_0_sp1, iacc_mat_01_0_sp2);
                    __m256i iacc_mat_10_0 = _mm256_add_epi16(iacc_mat_10_0_sp1, iacc_mat_10_0_sp2);
                    __m256i iacc_mat_11_0 = _mm256_add_epi16(iacc_mat_11_0_sp1, iacc_mat_11_0_sp2);

                    __m256i iacc_mat_00_1 = _mm256_add_epi16(iacc_mat_00_1_sp1, iacc_mat_00_1_sp2);
                    __m256i iacc_mat_01_1 = _mm256_add_epi16(iacc_mat_01_1_sp1, iacc_mat_01_1_sp2);
                    __m256i iacc_mat_10_1 = _mm256_add_epi16(iacc_mat_10_1_sp1, iacc_mat_10_1_sp2);
                    __m256i iacc_mat_11_1 = _mm256_add_epi16(iacc_mat_11_1_sp1, iacc_mat_11_1_sp2);

                    // Output of both shuffle patterns are added in order to sum dot product outputs of all 32 values in block
                    iacc_mat_00_0 = _mm256_madd_epi16(iacc_mat_00_0, scale_0145_0);
                    iacc_mat_01_0 = _mm256_madd_epi16(iacc_mat_01_0, scale_2367_0);
                    iacc_mat_10_0 = _mm256_madd_epi16(iacc_mat_10_0, scale_0145_0);
                    iacc_mat_11_0 = _mm256_madd_epi16(iacc_mat_11_0, scale_2367_0);

                    iacc_mat_00_1 = _mm256_madd_epi16(iacc_mat_00_1, scale_0145_1);
                    iacc_mat_01_1 = _mm256_madd_epi16(iacc_mat_01_1, scale_2367_1);
                    iacc_mat_10_1 = _mm256_madd_epi16(iacc_mat_10_1, scale_0145_1);
                    iacc_mat_11_1 = _mm256_madd_epi16(iacc_mat_11_1, scale_2367_1);

                    // Straighten out to make 4 row vectors (4 for each sub block which are accumulated together in the next step)
                    __m256i iacc_row_0_0 = _mm256_blend_epi32(iacc_mat_00_0, _mm256_shuffle_epi32(iacc_mat_01_0, 78), 204);
                    __m256i iacc_row_1_0 = _mm256_blend_epi32(_mm256_shuffle_epi32(iacc_mat_00_0, 78), iacc_mat_01_0, 204);
                    __m256i iacc_row_2_0 = _mm256_blend_epi32(iacc_mat_10_0, _mm256_shuffle_epi32(iacc_mat_11_0, 78), 204);
                    __m256i iacc_row_3_0 = _mm256_blend_epi32(_mm256_shuffle_epi32(iacc_mat_10_0, 78), iacc_mat_11_0, 204);
                    __m256i iacc_row_0_1 = _mm256_blend_epi32(iacc_mat_00_1, _mm256_shuffle_epi32(iacc_mat_01_1, 78), 204);
                    __m256i iacc_row_1_1 = _mm256_blend_epi32(_mm256_shuffle_epi32(iacc_mat_00_1, 78), iacc_mat_01_1, 204);
                    __m256i iacc_row_2_1 = _mm256_blend_epi32(iacc_mat_10_1, _mm256_shuffle_epi32(iacc_mat_11_1, 78), 204);
                    __m256i iacc_row_3_1 = _mm256_blend_epi32(_mm256_shuffle_epi32(iacc_mat_10_1, 78), iacc_mat_11_1, 204);

                    __m256i iacc_row_0 = _mm256_add_epi32(iacc_row_0_0, iacc_row_0_1);
                    __m256i iacc_row_1 = _mm256_add_epi32(iacc_row_1_0, iacc_row_1_1);
                    __m256i iacc_row_2 = _mm256_add_epi32(iacc_row_2_0, iacc_row_2_1);
                    __m256i iacc_row_3 = _mm256_add_epi32(iacc_row_3_0, iacc_row_3_1);

                    // Load the scale(d) values for all the 4 Q8_k blocks and repeat it across lanes
                    const __m128 row_scale_f32_sse = _mm_load_ps(a_ptr[b].d);
                    const __m256 row_scale_f32 = _mm256_set_m128(row_scale_f32_sse, row_scale_f32_sse); //GGML_F32Cx8_REPEAT_LOAD(a_ptrs[rp][b].d, loadMask);

                    // Multiply with appropriate scales and accumulate (for both d and dmin) below
                    acc_rows[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_row_0), _mm256_mul_ps(col_scale_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 0)), acc_rows[0]);
                    acc_rows[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_row_1), _mm256_mul_ps(col_scale_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 85)), acc_rows[1]);
                    acc_rows[2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_row_2), _mm256_mul_ps(col_scale_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 170)), acc_rows[2]);
                    acc_rows[3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_row_3), _mm256_mul_ps(col_scale_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 255)), acc_rows[3]);

                    __m256i iacc_row_min_0 = _mm256_madd_epi16(_mm256_shuffle_epi32(lhs_bsums_hsum_0123_01, 0), mins_01);
                    __m256i iacc_row_min_1 = _mm256_madd_epi16(_mm256_shuffle_epi32(lhs_bsums_hsum_0123_01, 85), mins_01);
                    __m256i iacc_row_min_2 = _mm256_madd_epi16(_mm256_shuffle_epi32(lhs_bsums_hsum_0123_01, 170), mins_01);
                    __m256i iacc_row_min_3 = _mm256_madd_epi16(_mm256_shuffle_epi32(lhs_bsums_hsum_0123_01, 255), mins_01);

                    acc_rows[0] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(iacc_row_min_0), _mm256_mul_ps(col_dmin_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 0)), acc_rows[0]);
                    acc_rows[1] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(iacc_row_min_1), _mm256_mul_ps(col_dmin_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 85)), acc_rows[1]);
                    acc_rows[2] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(iacc_row_min_2), _mm256_mul_ps(col_dmin_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 170)), acc_rows[2]);
                    acc_rows[3] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(iacc_row_min_3), _mm256_mul_ps(col_dmin_f32, _mm256_shuffle_ps(row_scale_f32, row_scale_f32, 255)), acc_rows[3]);
                }
            }

            // Store the final four-token tile directly into feature-major output.
            __m256 output_tile[4];
            for (int i = 0; i < 4; ++i) {
                output_tile[i] = acc_rows[i];
            }
            q4k_store_output_4x8_avx2(
                s, bs, static_cast<std::size_t>(x) * 8U,
                static_cast<std::size_t>(y) * 4U, output_tile);
        }
    }


}

void q4k_repack_rows_interleaved8_impl(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<std::byte> repacked) {
    constexpr std::size_t rows_per_group = 8U;
    constexpr std::size_t block_elements = 256U;
    constexpr std::size_t block_bytes = 144U;
    if (rows == 0U || rows % rows_per_group != 0U
        || columns == 0U || columns % block_elements != 0U
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q4_K interleaved repack dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(12U, rows * columns);
    if (!required || encoded.size() != *required || repacked.size() != *required) {
        throw std::invalid_argument("Q4_K interleaved repack buffer sizes are invalid.");
    }

    const std::size_t blocks_per_row = columns / block_elements;
    const std::size_t row_bytes = blocks_per_row * block_bytes;
    const std::size_t groups = rows / rows_per_group;
    auto* destination = reinterpret_cast<Q4KInterleavedBlock8*>(repacked.data());

    for (std::size_t group = 0; group < groups; ++group) {
        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            std::array<std::span<const std::byte>, rows_per_group> source_blocks{};
            std::array<std::array<std::uint8_t, 12>, rows_per_group> source_scales{};
            auto& target = destination[group * blocks_per_row + block_index];

            for (std::size_t row = 0; row < rows_per_group; ++row) {
                const std::size_t offset =
                    (group * rows_per_group + row) * row_bytes + block_index * block_bytes;
                source_blocks[row] = encoded.subspan(offset, block_bytes);
                target.d[row] = q4_u16(source_blocks[row], 0U);
                target.dmin[row] = q4_u16(source_blocks[row], 2U);
                for (std::size_t i = 0; i < 12U; ++i) {
                    source_scales[row][i] = q4_u8(source_blocks[row], 4U + i);
                }
            }

            for (std::size_t i = 0; i < 128U; ++i) {
                const std::size_t source_row = i % rows_per_group;
                const std::size_t source_offset = (i / rows_per_group) * 8U;
                std::memcpy(
                    target.qs + i * 8U,
                    source_blocks[source_row].data() + 16U + source_offset,
                    8U);
            }

            std::uint8_t scales[8]{};
            std::uint8_t minimums[8]{};
            for (std::size_t i = 0; i < 4U; ++i) {
                for (std::size_t row = 0; row < rows_per_group; ++row) {
                    scales[row] = source_scales[row][i] & 63U;
                    minimums[row] = source_scales[row][i + 4U] & 63U;
                }
                const std::size_t base = i * 12U;
                for (std::size_t row = 0; row < 4U; ++row) {
                    target.scales[base + row] = static_cast<std::uint8_t>(
                        (scales[row] & 63U) + ((scales[row + 4U] & 48U) << 2U));
                    target.scales[base + 4U + row] = static_cast<std::uint8_t>(
                        (minimums[row] & 63U) + ((minimums[row + 4U] & 48U) << 2U));
                    target.scales[base + 8U + row] = static_cast<std::uint8_t>(
                        (scales[row + 4U] & 15U) + ((minimums[row + 4U] & 15U) << 4U));
                }
            }

            for (std::size_t i = 0; i < 4U; ++i) {
                for (std::size_t row = 0; row < rows_per_group; ++row) {
                    scales[row] = static_cast<std::uint8_t>(
                        ((source_scales[row][i] & 192U) >> 2U)
                        | (source_scales[row][i + 8U] & 15U));
                    minimums[row] = static_cast<std::uint8_t>(
                        ((source_scales[row][i + 4U] & 192U) >> 2U)
                        | ((source_scales[row][i + 8U] & 240U) >> 4U));
                }
                const std::size_t base = i * 12U + 48U;
                for (std::size_t row = 0; row < 4U; ++row) {
                    target.scales[base + row] = static_cast<std::uint8_t>(
                        (scales[row] & 63U) + ((scales[row + 4U] & 48U) << 2U));
                    target.scales[base + 4U + row] = static_cast<std::uint8_t>(
                        (minimums[row] & 63U) + ((minimums[row + 4U] & 48U) << 2U));
                    target.scales[base + 8U + row] = static_cast<std::uint8_t>(
                        (scales[row + 4U] & 15U) + ((minimums[row + 4U] & 15U) << 4U));
                }
            }
        }
    }
}

void q4k_rows_q8k_interleaved8(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const QuantizedQ8KActivationBlock> activations,
    std::span<float> output,
    std::size_t group_begin,
    std::size_t group_end) {
    constexpr std::size_t block_elements = 256U;
    const std::size_t nb = columns / block_elements;
    const auto* b_ptr_start =
        reinterpret_cast<const Q4KInterleavedBlock8*>(encoded.data());

    static constexpr std::uint32_t kmask1 = 0x3f3f3f3fU;
    static constexpr std::uint32_t kmask2 = 0x0f0f0f0fU;
    static constexpr std::uint32_t kmask3 = 0x03030303U;
    const __m128i deltamask = _mm_set_epi8(
        15, 14, 7, 6, 13, 12, 5, 4, 11, 10, 3, 2, 9, 8, 1, 0);
    const __m128i scalemask = _mm_set_epi8(
        7, 7, 3, 3, 6, 6, 2, 2, 5, 5, 1, 1, 4, 4, 0, 0);
    const __m256i finalpermutemask =
        _mm256_set_epi32(7, 5, 3, 1, 6, 4, 2, 0);
    const __m256i m4b = _mm256_set1_epi8(0x0F);

    for (std::size_t group_index = group_begin;
         group_index < group_end; ++group_index) {
        const Q4KInterleavedBlock8* b_ptr =
            b_ptr_start + group_index * nb;
            // Master FP accumulators
            __m256 acc_row = _mm256_setzero_ps();
            __m256 acc_min_rows = _mm256_setzero_ps();

            for (std::size_t b = 0; b < nb; ++b) {
                const auto& activation = activations[b];

                // Load and convert to FP32 scale from block_q8_K
                const __m256 row_scale_f32 = _mm256_set1_ps((activation.scale));

                // Load the scale values for the 8 blocks interleaved in block_q4_Kx8
                // col_scale_f32 rearranged so as to multiply with appropriate quants
                const __m256 col_scale_f32 = q4k_load_half8_rearranged(b_ptr[b].d, deltamask);
                const __m256 col_dmin_f32 = q4k_load_half8(b_ptr[b].dmin);

                __m256i iacc_b = _mm256_setzero_si256();
                __m256i iacc_min_b = _mm256_setzero_si256();

                const __m256i q8sums = _mm256_loadu_si256((const __m256i * )(activation.subblock_sums.data()));
                __m256i q8s = _mm256_castsi128_si256(_mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1)));
                q8s = _mm256_permute2f128_si256(q8s, q8s, 0);

                // Processes two sub blocks from each Q4_K in each iteration
                for (int sb = 0; sb < 256 / 64; sb++) {

                    // Load the eight block_q4_K for two sub blocks quantized values interleaved with each other in chunks of eight - B0,B1 ....B6,B7
                    const __m256i rhs_raw_vec_0123_0 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + sb * 256));
                    const __m256i rhs_raw_vec_4567_0 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 32 + sb * 256));
                    const __m256i rhs_raw_vec_0123_1 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 64 + sb * 256));
                    const __m256i rhs_raw_vec_4567_1 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 96 + sb * 256));
                    const __m256i rhs_raw_vec_0123_2 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 128 + sb * 256));
                    const __m256i rhs_raw_vec_4567_2 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 160 + sb * 256));
                    const __m256i rhs_raw_vec_0123_3 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 192 + sb * 256));
                    const __m256i rhs_raw_vec_4567_3 = _mm256_loadu_si256((const __m256i * )(b_ptr[b].qs + 224 + sb * 256));

                    // 4-bit -> 8-bit
                    // Values of the first sub block of eight block_q4_K structures for the sb loop
                    const __m256i rhs_vec_0123_00 = _mm256_and_si256(rhs_raw_vec_0123_0, m4b);
                    const __m256i rhs_vec_4567_00 = _mm256_and_si256(rhs_raw_vec_4567_0, m4b);
                    const __m256i rhs_vec_0123_01 = _mm256_and_si256(rhs_raw_vec_0123_1, m4b);
                    const __m256i rhs_vec_4567_01 = _mm256_and_si256(rhs_raw_vec_4567_1, m4b);
                    const __m256i rhs_vec_0123_02 = _mm256_and_si256(rhs_raw_vec_0123_2, m4b);
                    const __m256i rhs_vec_4567_02 = _mm256_and_si256(rhs_raw_vec_4567_2, m4b);
                    const __m256i rhs_vec_0123_03 = _mm256_and_si256(rhs_raw_vec_0123_3, m4b);
                    const __m256i rhs_vec_4567_03 = _mm256_and_si256(rhs_raw_vec_4567_3, m4b);

                    // Values of the second sub block of eight block_q4_K structures when sb = 1
                    const __m256i rhs_vec_0123_10 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_vec_0123_0, 4), m4b);
                    const __m256i rhs_vec_4567_10 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_vec_4567_0, 4), m4b);
                    const __m256i rhs_vec_0123_11 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_vec_0123_1, 4), m4b);
                    const __m256i rhs_vec_4567_11 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_vec_4567_1, 4), m4b);
                    const __m256i rhs_vec_0123_12 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_vec_0123_2, 4), m4b);
                    const __m256i rhs_vec_4567_12 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_vec_4567_2, 4), m4b);
                    const __m256i rhs_vec_0123_13 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_vec_0123_3, 4), m4b);
                    const __m256i rhs_vec_4567_13 = _mm256_and_si256(_mm256_srli_epi16(rhs_raw_vec_4567_3, 4), m4b);

                    std::uint32_t utmp_0[4], utmp_1[4];

                    // Scales and Mins of corresponding sub blocks from different Q8_K structures are stored together
                    // The below block is for eg to extract first sub block's scales and mins from different Q4_K structures for the sb loop
                    std::memcpy(utmp_0, b_ptr[b].scales + 24 * sb, 12);
                    utmp_0[3] = ((utmp_0[2] >> 4) & kmask2) | (((utmp_0[1] >> 6) & kmask3) << 4);
                    const std::uint32_t uaux_0 = utmp_0[1] & kmask1;
                    utmp_0[1] = (utmp_0[2] & kmask2) | (((utmp_0[0] >> 6) & kmask3) << 4);
                    utmp_0[2] = uaux_0;
                    utmp_0[0] &= kmask1;

                    // The below block is for eg to extract second sub block's scales and mins from different Q4_K structures for the sb loop
                    std::memcpy(utmp_1, b_ptr[b].scales + 12 + sb * 24, 12);
                    utmp_1[3] = ((utmp_1[2] >> 4) & kmask2) | (((utmp_1[1] >> 6) & kmask3) << 4);
                    const std::uint32_t uaux_1 = utmp_1[1] & kmask1;
                    utmp_1[1] = (utmp_1[2] & kmask2) | (((utmp_1[0] >> 6) & kmask3) << 4);
                    utmp_1[2] = uaux_1;
                    utmp_1[0] &= kmask1;

                    // Scales of first sub block in the sb loop
                    const __m128i mins_and_scales_0 = _mm_set_epi32(utmp_0[3], utmp_0[2], utmp_0[1], utmp_0[0]);
                    __m128i scales_rearrange_0 = _mm_shuffle_epi8(mins_and_scales_0, scalemask);
                    __m256i scales_0 = _mm256_cvtepu8_epi16(scales_rearrange_0);

                    // Scales of second sub block in the sb loop
                    __m128i mins_and_scales_1 = _mm_set_epi32(utmp_1[3], utmp_1[2], utmp_1[1], utmp_1[0]);
                    __m128i scales_rearrange_1 = _mm_shuffle_epi8(mins_and_scales_1, scalemask);
                    __m256i scales_1 = _mm256_cvtepu8_epi16(scales_rearrange_1);

                    // Mins of first and second sub block of Q4_K block are arranged side by side
                    __m256i mins_01 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(_mm_shuffle_epi32(mins_and_scales_0, 78), _mm_shuffle_epi32(mins_and_scales_1, 78)));

                    // Load the two sub block values corresponding to sb in block_q8_K in batches of 16 bytes and replicate the same across 256 bit vector
                    __m256i lhs_vec_00 = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(activation.values.data() + sb * 64)));
                    __m256i lhs_vec_01 = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(activation.values.data() + 16 + sb * 64)));
                    __m256i lhs_vec_10 = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(activation.values.data() + 32 + sb * 64)));
                    __m256i lhs_vec_11 = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(activation.values.data() + 48 + sb * 64)));

                    lhs_vec_00 = _mm256_permute2f128_si256(lhs_vec_00, lhs_vec_00, 0);
                    lhs_vec_01 = _mm256_permute2f128_si256(lhs_vec_01, lhs_vec_01, 0);
                    lhs_vec_10 = _mm256_permute2f128_si256(lhs_vec_10, lhs_vec_10, 0);
                    lhs_vec_11 = _mm256_permute2f128_si256(lhs_vec_11, lhs_vec_11, 0);

                    // Dot product done within 32 bit lanes and accumulated in the same vector
                    // First done for first sub block and then for second sub block in each sb
                    // B0(0-3) B4(0-3) B1(0-3) B5(0-3) B2(0-3) B6(0-3) B3(0-3) B7(0-3) with A0(0-3)
                    // B0(4-7) B4(4-7) B1(4-7) B5(4-7) B2(4-7) B6(4-7) B3(4-7) B7(4-7) with A0(4-7)
                    // ...........................................................................
                    // B0(28-31) B4(28-31) B1(28-31) B5(28-31) B2(28-31) B6(28-31) B3(28-31) B7(28-31) with A0(28-31)


                    __m256i iacc_0 = _mm256_setzero_si256();
                    __m256i iacc_1 = _mm256_setzero_si256();

                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(rhs_vec_0123_00 ,_mm256_shuffle_epi32(rhs_vec_4567_00, 177), 170), _mm256_shuffle_epi32(lhs_vec_00, 0)));
                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(rhs_vec_0123_00, 177) ,rhs_vec_4567_00, 170), _mm256_shuffle_epi32(lhs_vec_00, 85)));

                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(rhs_vec_0123_01 ,_mm256_shuffle_epi32(rhs_vec_4567_01, 177), 170), _mm256_shuffle_epi32(lhs_vec_00, 170)));
                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(rhs_vec_0123_01, 177) ,rhs_vec_4567_01, 170), _mm256_shuffle_epi32(lhs_vec_00, 255)));

                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(rhs_vec_0123_02 ,_mm256_shuffle_epi32(rhs_vec_4567_02, 177), 170), _mm256_shuffle_epi32(lhs_vec_01, 0)));
                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(rhs_vec_0123_02, 177) ,rhs_vec_4567_02, 170), _mm256_shuffle_epi32(lhs_vec_01, 85)));

                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(rhs_vec_0123_03 ,_mm256_shuffle_epi32(rhs_vec_4567_03, 177), 170), _mm256_shuffle_epi32(lhs_vec_01, 170)));
                    iacc_0 = _mm256_add_epi16(iacc_0, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(rhs_vec_0123_03, 177) ,rhs_vec_4567_03, 170), _mm256_shuffle_epi32(lhs_vec_01, 255)));

                    iacc_0 = _mm256_madd_epi16(iacc_0, scales_0);

                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(rhs_vec_0123_10 ,_mm256_shuffle_epi32(rhs_vec_4567_10, 177), 170), _mm256_shuffle_epi32(lhs_vec_10, 0)));
                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(rhs_vec_0123_10, 177) ,rhs_vec_4567_10, 170), _mm256_shuffle_epi32(lhs_vec_10, 85)));

                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(rhs_vec_0123_11 ,_mm256_shuffle_epi32(rhs_vec_4567_11, 177), 170), _mm256_shuffle_epi32(lhs_vec_10, 170)));
                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(rhs_vec_0123_11, 177) ,rhs_vec_4567_11, 170), _mm256_shuffle_epi32(lhs_vec_10, 255)));

                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(rhs_vec_0123_12 ,_mm256_shuffle_epi32(rhs_vec_4567_12, 177), 170), _mm256_shuffle_epi32(lhs_vec_11, 0)));
                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(rhs_vec_0123_12, 177) ,rhs_vec_4567_12, 170), _mm256_shuffle_epi32(lhs_vec_11, 85)));

                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(rhs_vec_0123_13 ,_mm256_shuffle_epi32(rhs_vec_4567_13, 177), 170), _mm256_shuffle_epi32(lhs_vec_11, 170)));
                    iacc_1 = _mm256_add_epi16(iacc_1, _mm256_maddubs_epi16(_mm256_blend_epi32(_mm256_shuffle_epi32(rhs_vec_0123_13, 177) ,rhs_vec_4567_13, 170), _mm256_shuffle_epi32(lhs_vec_11, 255)));

                    iacc_1 = _mm256_madd_epi16(iacc_1, scales_1);

                    // Accumulate the iacc value for one sb
                    __m256i iacc_sb = _mm256_add_epi32(iacc_0, iacc_1);

                    // Broadcast the bsums of the two sub blocks  of the iteration of Q8_K across the vector
                    // Multiply-Add with corresponding mins of Q4_Kx8 with bsums
                    __m256i q8s_sb = _mm256_shuffle_epi32(q8s, 0);
                    __m256i iacc_min_sb = _mm256_madd_epi16(q8s_sb, mins_01);
                    q8s = _mm256_bsrli_epi128(q8s, 4);

                    // Accumulate for the complete block
                    iacc_b = _mm256_add_epi32(iacc_b, iacc_sb);
                    iacc_min_b = _mm256_add_epi32(iacc_min_b, iacc_min_sb);
                }

                // Multiply-Add with scale values for the complete super block
                acc_row = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_b), _mm256_mul_ps(col_scale_f32, row_scale_f32), acc_row);
                acc_min_rows = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_min_b), _mm256_mul_ps(col_dmin_f32, row_scale_f32), acc_min_rows);

            }

            // Accumulated output values permuted so as to be stored in appropriate order post accumulation
            acc_row = _mm256_permutevar8x32_ps(acc_row, finalpermutemask);
            _mm256_storeu_ps(output.data() + group_index * 8U, _mm256_sub_ps(acc_row, acc_min_rows));
    }
}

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
void ggml_q4_k_repack_rows_interleaved8_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<std::byte> repacked) {
    q4k_repack_rows_interleaved8_impl(encoded, rows, columns, repacked);
}

void ggml_q4_k_matvec_interleaved8_f32_avx2(
    std::span<const std::byte> interleaved,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    if (rows == 0U || rows % 8U != 0U || columns == 0U
        || columns % 256U != 0U || input.size() != columns || output.size() != rows
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q4_K interleaved matrix-vector dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(12U, rows * columns);
    if (!required || interleaved.size() != *required) {
        throw std::invalid_argument("Q4_K interleaved matrix payload size is invalid.");
    }

    const auto activations = quantize_q8k_activations(input);
    const std::size_t groups = rows / 8U;
    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    if (operations >= 750'000U && groups >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            1U, (groups + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(groups, grain, [&](std::size_t begin, std::size_t end) {
            q4k_rows_q8k_interleaved8(
                interleaved, columns, activations, output, begin, end);
        });
        return;
    }
    q4k_rows_q8k_interleaved8(
        interleaved, columns, activations, output, 0U, groups);
}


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



// Q4_K batched GEMM using the same eight-row interleaved weights as llama.cpp.
void ggml_q4_k_matmul_interleaved8_f32_avx2(
    std::span<const std::byte> interleaved,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    const auto maximum_int = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (rows == 0U || rows % 8U != 0U
        || columns == 0U || columns % 256U != 0U
        || batch_size == 0U || batch_size % 4U != 0U
        || rows > maximum_int || columns > maximum_int || batch_size > maximum_int
        || rows > std::numeric_limits<std::size_t>::max() / batch_size
        || columns > std::numeric_limits<std::size_t>::max() / batch_size
        || rows > std::numeric_limits<std::size_t>::max() / columns
        || rows * columns > std::numeric_limits<std::size_t>::max() / batch_size
        || input.size() != columns * batch_size
        || output.size() != rows * batch_size) {
        throw std::invalid_argument("Q4_K interleaved batched matrix dimensions are invalid.");
    }

    const auto required = ggml_storage_size_bytes(12U, rows * columns);
    if (!required || interleaved.size() != *required) {
        throw std::invalid_argument("Q4_K interleaved batched weight payload size is invalid.");
    }

    const std::size_t blocks_per_row = columns / 256U;
    const std::size_t row_groups = rows / 8U;
    const std::size_t activation_groups = batch_size / 4U;
    if (activation_groups > std::numeric_limits<std::size_t>::max() / blocks_per_row) {
        throw std::invalid_argument("Q4_K interleaved activation dimensions overflow size_t.");
    }

    // Q8_Kx4 holds four token rows in one packed block. Build only one
    // 256-feature tile at a time from the engine's feature-major activations;
    // avoid copying the complete [features, tokens] matrix before every
    // Q4_K projection.
    std::vector<Q8KInterleavedBlock4> activations(activation_groups * blocks_per_row);
    alignas(32) std::array<float, 1024> token_major_tile{};
    for (std::size_t group = 0; group < activation_groups; ++group) {
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            q4k_transpose_feature_major_x4(
                input, batch_size, group * 4U, block * 256U,
                token_major_tile.data());
            q4k_quantize_q8k_4x8_avx2(
                token_major_tile.data(),
                &activations[group * blocks_per_row + block],
                256U);
        }
    }

    // Write directly into the engine's [output-row, token] layout. The GEMM
    // transposes each 8x8 (or 4x8 tail) output tile while storing it, so no
    // full-size token-major result buffer or post-GEMM transpose is required.
    const auto* interleaved_rows =
        reinterpret_cast<const Q4KInterleavedBlock8*>(interleaved.data());

    auto& pool = CpuThreadPool::instance();
    const std::size_t available_threads = pool.concurrency();
    const std::size_t operations = rows * columns * batch_size;
    const auto run_groups = [&](std::size_t begin, std::size_t end) {
        const std::size_t row_begin = begin * 8U;
        const std::size_t row_count = (end - begin) * 8U;
        const auto* weight_group =
            interleaved_rows + (row_begin / 8U) * blocks_per_row;
        float* output_group = output.data() + row_begin * batch_size;
        q4k_gemm_interleaved8_avx2(
            static_cast<int>(columns),
            output_group,
            batch_size,
            weight_group,
            activations.data(),
            static_cast<int>(batch_size),
            static_cast<int>(row_count));
    };

    if (operations >= 750'000U && row_groups >= available_threads * 2U) {
        const std::size_t grain = std::max<std::size_t>(
            1U, (row_groups + available_threads * 4U - 1U)
                / (available_threads * 4U));
        pool.parallel_for(row_groups, grain, run_groups);
    } else {
        run_groups(0U, row_groups);
    }
}


namespace {

struct Q4KInterleavedBlock8Meta {
    float d[8]{};
    float dmin[8]{};
    std::int16_t scales[192]{};
};
static_assert(sizeof(Q4KInterleavedBlock8Meta) == 448U);

inline __m256i q4k_panel_broadcast_q8(const std::int64_t* value) noexcept {
    return _mm256_broadcastq_epi64(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(value)));
}

inline __m256 q4k_panel_row_sum(
    __m256i low,
    __m256i high,
    __m256i scales) noexcept {
    return _mm256_cvtepi32_ps(
        _mm256_madd_epi16(_mm256_hadd_epi16(low, high), scales));
}

void q4k_panel_gemm_one_group(
    const Q4KInterleavedBlock8* weights,
    const Q4KInterleavedBlock8Meta* meta,
    const Q8KInterleavedBlock4* activations,
    std::size_t blocks_per_row,
    std::size_t output_group,
    std::size_t token_group,
    std::size_t batch_size,
    float* output) noexcept {
    const Q4KInterleavedBlock8* b_ptr = weights + output_group * blocks_per_row;
    const Q4KInterleavedBlock8Meta* meta_ptr = meta + output_group * blocks_per_row;
    const Q8KInterleavedBlock4* a_ptr =
        activations + token_group * blocks_per_row;

    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    const __m256i column_permutation =
        _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    __m256 min0 = _mm256_setzero_ps();
    __m256 min1 = _mm256_setzero_ps();
    __m256 min2 = _mm256_setzero_ps();
    __m256 min3 = _mm256_setzero_ps();

    for (std::size_t block = 0; block < blocks_per_row; ++block) {
        const __m256 col_scale = _mm256_permutevar8x32_ps(
            _mm256_loadu_ps(meta_ptr[block].d), column_permutation);
        const __m128 row_scale4 = _mm_loadu_ps(a_ptr[block].d);
        const __m256 row_scale = _mm256_set_m128(row_scale4, row_scale4);
        const __m256 cs0 = _mm256_mul_ps(col_scale, _mm256_shuffle_ps(row_scale, row_scale, 0));
        const __m256 cs1 = _mm256_mul_ps(col_scale, _mm256_shuffle_ps(row_scale, row_scale, 85));
        const __m256 cs2 = _mm256_mul_ps(col_scale, _mm256_shuffle_ps(row_scale, row_scale, 170));
        const __m256 cs3 = _mm256_mul_ps(col_scale, _mm256_shuffle_ps(row_scale, row_scale, 255));

        const std::uint8_t* qs = b_ptr[block].qs;
        const std::int8_t* aqs = a_ptr[block].qs;
        const std::int16_t* scale_ptr = meta_ptr[block].scales;

        for (std::size_t pair = 0; pair < 4; ++pair) {
            // Low nibble of the first Q4_K sub-block.
            const std::uint8_t* q = qs;
            const std::int64_t* a = reinterpret_cast<const std::int64_t*>(aqs);
            __m256i r0123 = _mm256_and_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)), nibble_mask);
            __m256i r4567 = _mm256_and_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32)), nibble_mask);

            __m256i i0a = _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a));
            __m256i i0b = _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a));
            __m256i i1a = _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a + 1));
            __m256i i1b = _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a + 1));
            __m256i i2a = _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a + 2));
            __m256i i2b = _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a + 2));
            __m256i i3a = _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a + 3));
            __m256i i3b = _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a + 3));
            q += 64;
            a += 4;

            for (std::size_t step = 1; step < 4; ++step) {
                r0123 = _mm256_and_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)), nibble_mask);
                r4567 = _mm256_and_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32)), nibble_mask);
                i0a = _mm256_add_epi16(i0a, _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a)));
                i0b = _mm256_add_epi16(i0b, _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a)));
                i1a = _mm256_add_epi16(i1a, _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a + 1)));
                i1b = _mm256_add_epi16(i1b, _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a + 1)));
                i2a = _mm256_add_epi16(i2a, _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a + 2)));
                i2b = _mm256_add_epi16(i2b, _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a + 2)));
                i3a = _mm256_add_epi16(i3a, _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a + 3)));
                i3b = _mm256_add_epi16(i3b, _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a + 3)));
                q += 64;
                a += 4;
            }

            const __m256i scales_lo =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale_ptr));
            acc0 = _mm256_fmadd_ps(q4k_panel_row_sum(i0a, i0b, scales_lo), cs0, acc0);
            acc1 = _mm256_fmadd_ps(q4k_panel_row_sum(i1a, i1b, scales_lo), cs1, acc1);
            acc2 = _mm256_fmadd_ps(q4k_panel_row_sum(i2a, i2b, scales_lo), cs2, acc2);
            acc3 = _mm256_fmadd_ps(q4k_panel_row_sum(i3a, i3b, scales_lo), cs3, acc3);

            // High nibble of the same packed Q4_K bytes. The Q8 pointer now
            // addresses the second 32-value sub-block for each activation row.
            q = qs;
            r0123 = _mm256_and_si256(
                _mm256_srli_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)), 4),
                nibble_mask);
            r4567 = _mm256_and_si256(
                _mm256_srli_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32)), 4),
                nibble_mask);

            i0a = _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a));
            i0b = _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a));
            i1a = _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a + 1));
            i1b = _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a + 1));
            i2a = _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a + 2));
            i2b = _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a + 2));
            i3a = _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a + 3));
            i3b = _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a + 3));
            q += 64;
            a += 4;

            for (std::size_t step = 1; step < 4; ++step) {
                r0123 = _mm256_and_si256(
                    _mm256_srli_epi16(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)), 4),
                    nibble_mask);
                r4567 = _mm256_and_si256(
                    _mm256_srli_epi16(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32)), 4),
                    nibble_mask);
                i0a = _mm256_add_epi16(i0a, _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a)));
                i0b = _mm256_add_epi16(i0b, _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a)));
                i1a = _mm256_add_epi16(i1a, _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a + 1)));
                i1b = _mm256_add_epi16(i1b, _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a + 1)));
                i2a = _mm256_add_epi16(i2a, _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a + 2)));
                i2b = _mm256_add_epi16(i2b, _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a + 2)));
                i3a = _mm256_add_epi16(i3a, _mm256_maddubs_epi16(r0123, q4k_panel_broadcast_q8(a + 3)));
                i3b = _mm256_add_epi16(i3b, _mm256_maddubs_epi16(r4567, q4k_panel_broadcast_q8(a + 3)));
                q += 64;
                a += 4;
            }

            const __m256i scales_hi =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale_ptr + 16));
            acc0 = _mm256_fmadd_ps(q4k_panel_row_sum(i0a, i0b, scales_hi), cs0, acc0);
            acc1 = _mm256_fmadd_ps(q4k_panel_row_sum(i1a, i1b, scales_hi), cs1, acc1);
            acc2 = _mm256_fmadd_ps(q4k_panel_row_sum(i2a, i2b, scales_hi), cs2, acc2);
            acc3 = _mm256_fmadd_ps(q4k_panel_row_sum(i3a, i3b, scales_hi), cs3, acc3);

            qs += 256;
            aqs += 256;
            scale_ptr += 48;
        }

        __m256i min_acc0 = _mm256_setzero_si256();
        __m256i min_acc1 = _mm256_setzero_si256();
        __m256i min_acc2 = _mm256_setzero_si256();
        __m256i min_acc3 = _mm256_setzero_si256();
        const std::int16_t* bs = a_ptr[block].bsums;
        const std::int16_t* mins = meta_ptr[block].scales + 32;
        for (std::size_t pair = 0; pair < 4; ++pair) {
            const __m256i bsums =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bs));
            const __m128i bsum_h = _mm_hadd_epi16(
                _mm256_castsi256_si128(bsums),
                _mm256_extractf128_si256(bsums, 1));
            const __m256i bsum_dup = _mm256_set_m128i(bsum_h, bsum_h);
            const __m256i mins01 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins));
            min_acc0 = _mm256_add_epi32(
                min_acc0, _mm256_madd_epi16(_mm256_shuffle_epi32(bsum_dup, 0), mins01));
            min_acc1 = _mm256_add_epi32(
                min_acc1, _mm256_madd_epi16(_mm256_shuffle_epi32(bsum_dup, 85), mins01));
            min_acc2 = _mm256_add_epi32(
                min_acc2, _mm256_madd_epi16(_mm256_shuffle_epi32(bsum_dup, 170), mins01));
            min_acc3 = _mm256_add_epi32(
                min_acc3, _mm256_madd_epi16(_mm256_shuffle_epi32(bsum_dup, 255), mins01));
            bs += 16;
            mins += 48;
        }

        const __m256 col_dmin = _mm256_loadu_ps(meta_ptr[block].dmin);
        const __m256 min_scale0 =
            _mm256_mul_ps(col_dmin, _mm256_shuffle_ps(row_scale, row_scale, 0));
        const __m256 min_scale1 =
            _mm256_mul_ps(col_dmin, _mm256_shuffle_ps(row_scale, row_scale, 85));
        const __m256 min_scale2 =
            _mm256_mul_ps(col_dmin, _mm256_shuffle_ps(row_scale, row_scale, 170));
        const __m256 min_scale3 =
            _mm256_mul_ps(col_dmin, _mm256_shuffle_ps(row_scale, row_scale, 255));
        min0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(min_acc0), min_scale0, min0);
        min1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(min_acc1), min_scale1, min1);
        min2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(min_acc2), min_scale2, min2);
        min3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(min_acc3), min_scale3, min3);
    }

    const __m256 output_tile[4] = {
        _mm256_sub_ps(_mm256_permutevar8x32_ps(acc0, column_permutation), min0),
        _mm256_sub_ps(_mm256_permutevar8x32_ps(acc1, column_permutation), min1),
        _mm256_sub_ps(_mm256_permutevar8x32_ps(acc2, column_permutation), min2),
        _mm256_sub_ps(_mm256_permutevar8x32_ps(acc3, column_permutation), min3)
    };
    q4k_store_output_4x8_avx2(
        output, batch_size, output_group * 8U, token_group * 4U, output_tile);
}

void validate_q4k_interleaved8_meta(
    std::size_t rows,
    std::size_t columns,
    std::size_t supplied_bytes) {
    if (rows == 0U || rows % 8U != 0U || columns == 0U || columns % 256U != 0U) {
        throw std::invalid_argument("Q4_K interleaved metadata dimensions are invalid.");
    }
    const std::size_t groups = rows / 8U;
    const std::size_t blocks = columns / 256U;
    if (groups > std::numeric_limits<std::size_t>::max() / blocks
        || groups * blocks > std::numeric_limits<std::size_t>::max()
            / sizeof(Q4KInterleavedBlock8Meta)
        || supplied_bytes != groups * blocks * sizeof(Q4KInterleavedBlock8Meta)) {
        throw std::invalid_argument("Q4_K interleaved metadata storage size is invalid.");
    }
}

} // namespace

void ggml_q4_k_build_interleaved8_meta_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<std::byte> meta_output) {
    if (rows == 0U || rows % 8U != 0U || columns == 0U || columns % 256U != 0U
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q4_K interleaved metadata source dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(12U, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q4_K interleaved metadata source payload size is invalid.");
    }
    validate_q4k_interleaved8_meta(rows, columns, meta_output.size());

    constexpr std::array<std::size_t, 16> scale_order{
        0, 0, 1, 1, 4, 4, 5, 5, 2, 2, 3, 3, 6, 6, 7, 7};
    constexpr std::size_t row_bytes = 144U;
    const std::size_t blocks_per_row = columns / 256U;
    auto* destination = reinterpret_cast<Q4KInterleavedBlock8Meta*>(meta_output.data());

    for (std::size_t group = 0; group < rows / 8U; ++group) {
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            auto& target = destination[group * blocks_per_row + block];
            std::array<std::uint8_t, 8> scales{};
            std::array<std::uint8_t, 8> mins{};

            for (std::size_t row = 0; row < 8U; ++row) {
                const std::size_t offset = (group * 8U + row) * columns / 256U * row_bytes
                    + block * row_bytes;
                target.d[row] = q4_half_to_float(q4_u16(encoded, offset));
                target.dmin[row] = q4_half_to_float(q4_u16(encoded, offset + 2U));
            }

            for (std::size_t pair = 0; pair < 4U; ++pair) {
                std::int16_t* scale_lo = target.scales + pair * 48U;
                std::int16_t* scale_hi = scale_lo + 16U;
                std::int16_t* pair_mins = scale_lo + 32U;
                for (std::size_t half = 0; half < 2U; ++half) {
                    const std::size_t sub_block = pair * 2U + half;
                    for (std::size_t row = 0; row < 8U; ++row) {
                        const std::size_t offset = (group * 8U + row) * columns / 256U * row_bytes
                            + block * row_bytes + 4U;
                        std::uint8_t scale = 0, minimum = 0;
                        q4_get_scale_min(
                            static_cast<int>(sub_block),
                            encoded.subspan(offset, 12U), scale, minimum);
                        scales[row] = scale;
                        mins[row] = minimum;
                    }
                    std::int16_t* packed = half == 0U ? scale_lo : scale_hi;
                    for (std::size_t lane = 0; lane < 16U; ++lane) {
                        packed[lane] = static_cast<std::int16_t>(scales[scale_order[lane]]);
                    }
                    for (std::size_t row = 0; row < 8U; ++row) {
                        pair_mins[row * 2U + half] = static_cast<std::int16_t>(mins[row]);
                    }
                }
            }
        }
    }
}

void ggml_q4_k_matmul_interleaved8_4x8_f32_avx2(
    std::span<const std::byte> interleaved,
    std::span<const std::byte> meta,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    const std::size_t max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (rows == 0U || rows % 8U != 0U
        || columns == 0U || columns % 256U != 0U
        || batch_size == 0U || batch_size % 4U != 0U
        || rows > max_int || columns > max_int || batch_size > max_int
        || rows > std::numeric_limits<std::size_t>::max() / columns
        || columns > std::numeric_limits<std::size_t>::max() / batch_size
        || rows > std::numeric_limits<std::size_t>::max() / batch_size
        || input.size() != columns * batch_size
        || output.size() != rows * batch_size) {
        throw std::invalid_argument("Q4_K interleaved 4x8 GEMM dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(12U, rows * columns);
    if (!required || interleaved.size() != *required) {
        throw std::invalid_argument("Q4_K interleaved 4x8 GEMM weight payload size is invalid.");
    }
    validate_q4k_interleaved8_meta(rows, columns, meta.size());

    const std::size_t blocks_per_row = columns / 256U;
    const std::size_t row_groups = rows / 8U;
    const std::size_t token_groups = batch_size / 4U;
    if (token_groups > std::numeric_limits<std::size_t>::max() / blocks_per_row) {
        throw std::invalid_argument("Q4_K interleaved 4x8 activation dimensions overflow size_t.");
    }

    std::vector<Q8KInterleavedBlock4> activations(token_groups * blocks_per_row);
    alignas(32) std::array<float, 1024> token_major_tile{};
    for (std::size_t group = 0; group < token_groups; ++group) {
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            q4k_transpose_feature_major_x4(
                input, batch_size, group * 4U, block * 256U,
                token_major_tile.data());
            q4k_quantize_q8k_4x8_avx2(
                token_major_tile.data(),
                &activations[group * blocks_per_row + block],
                256U);
        }
    }

    const auto* weights = reinterpret_cast<const Q4KInterleavedBlock8*>(interleaved.data());
    const auto* metadata = reinterpret_cast<const Q4KInterleavedBlock8Meta*>(meta.data());
    auto& pool = CpuThreadPool::instance();
    const std::size_t operations = rows * columns * batch_size;
    const auto run_output_groups = [&](std::size_t begin, std::size_t end) {
        for (std::size_t output_group = begin; output_group < end; ++output_group) {
            for (std::size_t token_group = 0; token_group < token_groups; ++token_group) {
                q4k_panel_gemm_one_group(
                    weights, metadata, activations.data(), blocks_per_row,
                    output_group, token_group, batch_size, output.data());
            }
        }
    };
    if (operations >= 750'000U && row_groups >= pool.concurrency() * 2U) {
        const std::size_t grain = std::max<std::size_t>(
            1U, (row_groups + pool.concurrency() * 4U - 1U)
                / (pool.concurrency() * 4U));
        pool.parallel_for(row_groups, grain, run_output_groups);
    } else {
        run_output_groups(0U, row_groups);
    }
}


} // namespace inference
