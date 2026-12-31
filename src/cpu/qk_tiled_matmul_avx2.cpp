// Large-batch Q4_K/Q6_K AVX2 tiled GEMM.
//
// The 16x16 microkernel and integer-dot schedule are adapted from
// ggml-org/llama.cpp commit 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098
// (MIT; see THIRD_PARTY_LICENSES/llama.cpp-MIT.txt). Tile unpacking,
// activation packing, and task scheduling are engine-specific.
//
// Each decoded 256-weight block is reused across up to 256 prompt tokens.
#include "inference/model/dequantize.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <immintrin.h>

#ifndef INFERENCE_ENABLE_WEIGHT_PROFILING
#define INFERENCE_ENABLE_WEIGHT_PROFILING 0
#endif
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace inference {
namespace {

#define TILED_TILE_K 256
#define TILED_TILE_ROWS 256
#define TILED_MICRO 16
#define TILED_WEIGHT_ROWS TILED_MICRO

// Weight/output row panels span one 16-row microkernel task. Activation
// panels retain 256 tokens so each decoded weight panel is reused across a
// full 256-token prompt tile.
struct tiled_tile_src0 {
    alignas(64) std::uint8_t q[TILED_WEIGHT_ROWS * TILED_TILE_K];
    float d[TILED_WEIGHT_ROWS];
    float dmin[TILED_WEIGHT_ROWS];
    std::int32_t scales[TILED_WEIGHT_ROWS * 16];
    std::int32_t mins[TILED_WEIGHT_ROWS * 16];
};

struct tiled_tile_src1 {
    alignas(64) std::int8_t q[TILED_TILE_ROWS * TILED_TILE_K];
    alignas(64) std::int32_t bsums[(TILED_TILE_K / 16) * TILED_TILE_ROWS];
    alignas(64) float d[TILED_TILE_ROWS];
};

struct tiled_workspace {
    alignas(64) float acc[TILED_WEIGHT_ROWS * TILED_TILE_ROWS];
};

struct Q8KActivationBlock {
    float scale{0.0F};
    std::array<std::int8_t, 256> values{};
    std::array<std::int16_t, 16> sums{};
};

// Profile-only stage counters. Worker nanoseconds are summed across the
// persistent pool; they measure CPU work, not wall-clock latency.
struct TiledMatmulProfile {
    std::atomic<std::uint64_t> weight_unpack_worker_ns{0};
    std::atomic<std::uint64_t> matrix_compute_worker_ns{0};
    std::atomic<std::uint64_t> output_copy_worker_ns{0};
};

template <int SUBBLK, bool HAS_MIN, int BIAS, int NK, bool ACTBIAS>
static void tiled_run_microtile_avx2(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                     int i0, int j0, int num_k, int slab, float * buf, int buf_stride) {
    constexpr int NB = TILED_TILE_K / SUBBLK;
    constexpr int GROUP = 8; // Process 8 src1 columns concurrently (1 YMM vector)

    static_assert(SUBBLK == 16 || SUBBLK == 32, "unsupported SUBBLK");

    // num_k/slab: the narrow path holds num_k slabs at row stride num_k*256 (num_k=1, slab=0 = standard)
    // NK: 1 = standard single-slab (offsets 0, strides compile-time); 0 = runtime
    // (num_k/slab from the args). The narrow path is memory-bound, so one runtime
    // version serves all of it.
    const int nkr  = (NK > 0) ? NK : num_k;
    const int seff = (NK > 0) ? 0 : slab;
    const int qk_stride = nkr * TILED_TILE_K;
    const int qk_off = seff * TILED_TILE_K;
    const int nb_stride = NB * nkr;
    const int nb_off = seff * NB;
    const int bs_stride = (nkr == 1) ? TILED_TILE_ROWS : TILED_MICRO;
    const int bs_off = seff * TILED_MICRO;

    for (int i = 0; i < TILED_MICRO; i++) {
        const int ar = i0 + i;
        const int d_off = seff * TILED_MICRO + ar;
        const float d0 = src0.d[d_off];
        const float dmin0 = src0.dmin[d_off];
        const uint8_t * q0 = &src0.q[ar * qk_stride + qk_off];
        const int32_t * scales_row = &src0.scales[ar * nb_stride + nb_off];
        const int32_t * mins_row = &src0.mins[ar * nb_stride + nb_off];

        for (int g = 0; g < TILED_MICRO; g += GROUP) {
            // Pre-calculate weight pointers for this column group
            const int8_t * q1_ptr[GROUP];
            for (int t = 0; t < GROUP; t++) {
                q1_ptr[t] = &src1.q[(j0 + g + t) * qk_stride + qk_off];
            }

            __m256i s2   = _mm256_setzero_si256();

            __m256i acc[GROUP];
            for (int t = 0; t < GROUP; t++) {
                acc[t] = _mm256_setzero_si256();
            }

            if constexpr (SUBBLK == 32) {
                for (int s = 0; s < NB; s++) {
                    // OPTIMIZATION 1: Use aligned loads (_mm256_load_si256)
                    const __m256i q0_32 = _mm256_load_si256((const __m256i *) &q0[s * SUBBLK]);
                    const __m256i scales16 = _mm256_set1_epi16(scales_row[s]);

                    if constexpr (BIAS != 0) {
                        const __m256i w = _mm256_sub_epi8(q0_32, _mm256_set1_epi8((int8_t) BIAS)); // debiased weight
                        if constexpr (ACTBIAS) {
                            // activation pre-biased (+128) by repack; q1b unsigned, w signed
                                            for (int t = 0; t < GROUP; t++) {
                                const __m256i q1b_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][s * SUBBLK]);
                                acc[t] = _mm256_add_epi32(acc[t],
                                    _mm256_madd_epi16(scales16, _mm256_maddubs_epi16(q1b_32, w)));
                            }
                        } else {
                            // iq4_xs (Wmax > 64 overflows act-bias): sign trick, both operands <= 127
                            const __m256i ax = _mm256_sign_epi8(w, w);
                                            for (int t = 0; t < GROUP; t++) {
                                const __m256i q1_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][s * SUBBLK]);
                                acc[t] = _mm256_add_epi32(acc[t],
                                    _mm256_madd_epi16(scales16, _mm256_maddubs_epi16(ax, _mm256_sign_epi8(q1_32, w))));
                            }
                        }
                    } else {
                                    for (int t = 0; t < GROUP; t++) {
                            const __m256i q1_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][s * SUBBLK]);
                            acc[t] = _mm256_add_epi32(acc[t],
                                _mm256_madd_epi16(scales16, _mm256_maddubs_epi16(q0_32, q1_32)));
                        }
                    }

                    if constexpr (HAS_MIN) {
                        const __m256i bsums_v = _mm256_add_epi32(
                            _mm256_load_si256((const __m256i *) &src1.bsums[(bs_off + s * 2) * bs_stride + j0 + g]),
                            _mm256_load_si256((const __m256i *) &src1.bsums[(bs_off + s * 2 + 1) * bs_stride + j0 + g]));
                        s2 = _mm256_add_epi32(s2, _mm256_mullo_epi32(bsums_v, _mm256_set1_epi32(mins_row[s])));
                    }
                }
            } else { // SUBBLK == 16
                for (int sp = 0; sp < NB; sp += 2) {
                    const __m256i q0_32 = _mm256_load_si256((const __m256i *) &q0[sp * SUBBLK]);
                    const __m256i scalesv = _mm256_set_m128i(_mm_set1_epi16(scales_row[sp + 1]), _mm_set1_epi16(scales_row[sp]));
                    if constexpr (BIAS != 0) {
                        const __m256i w = _mm256_sub_epi8(q0_32, _mm256_set1_epi8((int8_t) BIAS)); // debiased weight
                        if constexpr (ACTBIAS) {
                            // activation pre-biased (+128) by repack; q1b unsigned, w signed
                                            for (int t = 0; t < GROUP; t++) {
                                const __m256i q1b_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][sp * SUBBLK]);
                                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(
                                    scalesv, _mm256_maddubs_epi16(q1b_32, w)));
                            }
                        } else {
                            // iq4_xs (Wmax > 64 overflows act-bias): sign trick, both operands <= 127
                            const __m256i ax = _mm256_sign_epi8(w, w);
                                            for (int t = 0; t < GROUP; t++) {
                                const __m256i q1_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][sp * SUBBLK]);
                                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(
                                    scalesv, _mm256_maddubs_epi16(ax, _mm256_sign_epi8(q1_32, w))));
                            }
                        }
                    } else {
                                    for (int t = 0; t < GROUP; t++) {
                            const __m256i q1_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][sp * SUBBLK]);
                            acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(
                                scalesv, _mm256_maddubs_epi16(q0_32, q1_32)));
                        }
                    }

                    if constexpr (HAS_MIN) {
                        const __m256i bsums0_v = _mm256_load_si256((const __m256i *) &src1.bsums[(bs_off + sp) * bs_stride + j0 + g]);
                        const __m256i bsums1_v = _mm256_load_si256((const __m256i *) &src1.bsums[(bs_off + sp + 1) * bs_stride + j0 + g]);
                        s2 = _mm256_add_epi32(s2, _mm256_add_epi32(
                            _mm256_mullo_epi32(bsums0_v, _mm256_set1_epi32(mins_row[sp])),
                            _mm256_mullo_epi32(bsums1_v, _mm256_set1_epi32(mins_row[sp + 1]))));
                    }
                }
            }

            // Reduce the eight accumulators to column sums in acc[0]..acc[7] order, with additions modulo 2^32.
            const __m256i ab = _mm256_hadd_epi32(acc[0], acc[1]);
            const __m256i cd = _mm256_hadd_epi32(acc[2], acc[3]);
            const __m256i ef = _mm256_hadd_epi32(acc[4], acc[5]);
            const __m256i gh = _mm256_hadd_epi32(acc[6], acc[7]);

            // Each 128-bit half now holds four column sums over input lanes 0..3 or 4..7.
            const __m256i abcd = _mm256_hadd_epi32(ab, cd);
            const __m256i efgh = _mm256_hadd_epi32(ef, gh);
            const __m256i lo = _mm256_permute2x128_si256(abcd, efgh, 0x20);
            const __m256i hi = _mm256_permute2x128_si256(abcd, efgh, 0x31);
            __m256i s1_vec = _mm256_add_epi32(lo, hi);

            // OPTIMIZATION 2: Vectorized Epilogue with FMA3 gating
            if constexpr (BIAS != 0 && ACTBIAS) {
                // act-bias correction: raw = desired + 128*sum_s scales[s]*w_bsum[s]; corr precomputed in repack_src0
                s1_vec = _mm256_sub_epi32(s1_vec, _mm256_set1_epi32(mins_row[0]));
            }

            const __m256 src1_d_vec = _mm256_load_ps(&src1.d[seff * TILED_MICRO + j0 + g]);
            __m256 res_vec = _mm256_mul_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s1_vec));

            if constexpr (HAS_MIN) {
#if defined(__FMA__)
                // FMA3 implementation: res_vec = res_vec - (dmin0 * s2)
                res_vec = _mm256_fnmadd_ps(_mm256_set1_ps(dmin0), _mm256_cvtepi32_ps(s2), res_vec);
#else
                // Non-FMA fallback
                res_vec = _mm256_sub_ps(res_vec, _mm256_mul_ps(_mm256_set1_ps(dmin0), _mm256_cvtepi32_ps(s2)));
#endif
            }

            float * buf_ptr = &buf[ar * buf_stride + j0 + g];
            __m256 current_buf = _mm256_loadu_ps(buf_ptr);

#if defined(__FMA__)
            // FMA3 accumulation: current_buf + (res_vec * src1_d_vec)
            __m256 updated_buf = _mm256_fmadd_ps(res_vec, src1_d_vec, current_buf);
#else
            __m256 updated_buf = _mm256_add_ps(current_buf, _mm256_mul_ps(res_vec, src1_d_vec));
#endif

            _mm256_storeu_ps(buf_ptr, updated_buf);
        }
    }
}


inline std::int32_t tiled_reduce_i32x8_avx2(__m256i values) noexcept {
    __m128i sum = _mm_add_epi32(
        _mm256_castsi256_si128(values),
        _mm256_extracti128_si256(values, 1));
    sum = _mm_hadd_epi32(sum, sum);
    sum = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(sum);
}

// A 2-row x 4-token Q4_K register tile balances both reuse dimensions:
// each activation vector serves two output rows, and each decoded weight
// vector serves four tokens. The four-token epilogue also computes the
// affine minimum correction with contiguous SSE loads.
static void tiled_run_q4k_microtile_2x4_avx2(
    const tiled_tile_src0& src0,
    const tiled_tile_src1& src1,
    int i0,
    int j0,
    float* buf,
    int buf_stride) {
    for (int row_block = 0; row_block < TILED_MICRO; row_block += 2) {
        const int row_indices[2] = {
            i0 + row_block + 0,
            i0 + row_block + 1,
        };
        const std::uint8_t* weight_rows[2];
        const std::int32_t* scale_rows[2];
        const std::int32_t* min_rows[2];
        float weight_d[2];
        float weight_dmin[2];

        for (int row = 0; row < 2; ++row) {
            const int index = row_indices[row];
            weight_rows[row] = src0.q + index * TILED_TILE_K;
            scale_rows[row] = src0.scales + index * 8;
            min_rows[row] = src0.mins + index * 8;
            weight_d[row] = src0.d[index];
            weight_dmin[row] = src0.dmin[index];
        }

        for (int token_offset = 0; token_offset < TILED_MICRO; token_offset += 4) {
            const int token_begin = j0 + token_offset;
            __m256i accum[2][4];
            for (int row = 0; row < 2; ++row) {
                for (int token = 0; token < 4; ++token) {
                    accum[row][token] = _mm256_setzero_si256();
                }
            }

            for (int subblock = 0; subblock < 8; ++subblock) {
                const int activation_offset = subblock * 32;
                __m256i activations[4];
                for (int token = 0; token < 4; ++token) {
                    activations[token] = _mm256_load_si256(
                        reinterpret_cast<const __m256i*>(
                            src1.q + (token_begin + token) * TILED_TILE_K
                                + activation_offset));
                }

                for (int row = 0; row < 2; ++row) {
                    const __m256i weights = _mm256_load_si256(
                        reinterpret_cast<const __m256i*>(
                            weight_rows[row] + activation_offset));
                    const __m256i scales = _mm256_set1_epi16(
                        static_cast<std::int16_t>(scale_rows[row][subblock]));
                    for (int token = 0; token < 4; ++token) {
                        const __m256i partial = _mm256_madd_epi16(
                            scales,
                            _mm256_maddubs_epi16(weights, activations[token]));
                        accum[row][token] = _mm256_add_epi32(
                            accum[row][token], partial);
                    }
                }
            }

            for (int row = 0; row < 2; ++row) {
                const int index = row_indices[row];
                const __m128i dot = _mm_setr_epi32(
                    tiled_reduce_i32x8_avx2(accum[row][0]),
                    tiled_reduce_i32x8_avx2(accum[row][1]),
                    tiled_reduce_i32x8_avx2(accum[row][2]),
                    tiled_reduce_i32x8_avx2(accum[row][3]));

                __m128i min_dot = _mm_setzero_si128();
                for (int subblock = 0; subblock < 8; ++subblock) {
                    const __m128i sums0 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(
                            src1.bsums
                                + (subblock * 2) * TILED_TILE_ROWS
                                + token_begin));
                    const __m128i sums1 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(
                            src1.bsums
                                + (subblock * 2 + 1) * TILED_TILE_ROWS
                                + token_begin));
                    min_dot = _mm_add_epi32(
                        min_dot,
                        _mm_mullo_epi32(
                            _mm_add_epi32(sums0, sums1),
                            _mm_set1_epi32(min_rows[row][subblock])));
                }

                __m128 result = _mm_mul_ps(
                    _mm_set1_ps(weight_d[row]), _mm_cvtepi32_ps(dot));
#if defined(__FMA__)
                result = _mm_fnmadd_ps(
                    _mm_set1_ps(weight_dmin[row]),
                    _mm_cvtepi32_ps(min_dot), result);
#else
                result = _mm_sub_ps(
                    result,
                    _mm_mul_ps(
                        _mm_set1_ps(weight_dmin[row]),
                        _mm_cvtepi32_ps(min_dot)));
#endif
                const __m128 activation_scales =
                    _mm_loadu_ps(src1.d + token_begin);
                float* destination =
                    buf + index * buf_stride + token_begin;
                const __m128 previous = _mm_loadu_ps(destination);
#if defined(__FMA__)
                const __m128 updated = _mm_fmadd_ps(
                    result, activation_scales, previous);
#else
                const __m128 updated = _mm_add_ps(
                    previous, _mm_mul_ps(result, activation_scales));
#endif
                _mm_storeu_ps(destination, updated);
            }
        }
    }
}


// Q4_K two-row/eight-token AVX2 kernel using paired-row weight storage.
// Each aligned 256-bit load provides one 128-bit weight vector per output
// row, eliminating repeated scalar-lane assembly in the inner subblock loop.
// Q4_K prompt-prefill two-row/eight-token kernel that consumes the original packed
// 4-bit weights directly. Each 32-byte source group encodes two adjacent
// 32-value subblocks (low and high nibbles), so one packed load pair serves
// both subblocks instead of reloading the byte-expanded panel eight times.
static void tiled_run_q4k_microtile_2x8_packed_avx2(
    std::span<const std::byte> encoded,
    std::size_t row_bytes,
    std::size_t row_begin,
    std::size_t actual_rows,
    std::size_t block_index,
    const tiled_tile_src0& src0,
    const tiled_tile_src1& src1,
    int i0,
    int j0,
    float* buf,
    int buf_stride) {
    alignas(32) std::int32_t dots0[8];
    alignas(32) std::int32_t dots1[8];
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);

    for (int row_offset = 0; row_offset < TILED_MICRO; row_offset += 2) {
        const int row0 = i0 + row_offset;
        const int row1 = row0 + 1;
        const std::size_t safe_row0 = std::min<std::size_t>(
            static_cast<std::size_t>(row0), actual_rows - 1U);
        const std::size_t safe_row1 = std::min<std::size_t>(
            static_cast<std::size_t>(row1), actual_rows - 1U);
        const auto* packed_row0 = reinterpret_cast<const std::uint8_t*>(
            encoded.data() + (row_begin + safe_row0) * row_bytes
                + block_index * 144U + 16U);
        const auto* packed_row1 = reinterpret_cast<const std::uint8_t*>(
            encoded.data() + (row_begin + safe_row1) * row_bytes
                + block_index * 144U + 16U);
        const std::int32_t* scales0 = src0.scales + row0 * 8;
        const std::int32_t* scales1 = src0.scales + row1 * 8;
        const std::int32_t* mins0 = src0.mins + row0 * 8;
        const std::int32_t* mins1 = src0.mins + row1 * 8;
        const float d0 = src0.d[row0];
        const float d1 = src0.d[row1];
        const float dmin0 = src0.dmin[row0];
        const float dmin1 = src0.dmin[row1];

        for (int group = 0; group < TILED_MICRO; group += 8) {
            const int token_begin = j0 + group;
            __m256i accum[8];
            __m256i min_accum0 = _mm256_setzero_si256();
            __m256i min_accum1 = _mm256_setzero_si256();
            for (int token = 0; token < 8; ++token) {
                accum[token] = _mm256_setzero_si256();
            }

            const auto accumulate_subblock = [&](
                int subblock, const __m256i weights_lo,
                const __m256i weights_hi) {
                const __m256i packed_scales = _mm256_set_m128i(
                    _mm_set1_epi16(static_cast<std::int16_t>(scales1[subblock])),
                    _mm_set1_epi16(static_cast<std::int16_t>(scales0[subblock])));
                const __m256i minimum_scale0 =
                    _mm256_set1_epi32(mins0[subblock]);
                const __m256i minimum_scale1 =
                    _mm256_set1_epi32(mins1[subblock]);
                const __m256i sums = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(
                        src1.bsums + subblock * TILED_TILE_ROWS + token_begin));
                min_accum0 = _mm256_add_epi32(
                    min_accum0, _mm256_mullo_epi32(sums, minimum_scale0));
                min_accum1 = _mm256_add_epi32(
                    min_accum1, _mm256_mullo_epi32(sums, minimum_scale1));

                for (int token = 0; token < 8; ++token) {
                    const std::int8_t* activation =
                        src1.q + (token_begin + token) * TILED_TILE_K
                            + subblock * 32;
                    const __m128i activation_lo = _mm_load_si128(
                        reinterpret_cast<const __m128i*>(activation));
                    const __m128i activation_hi = _mm_load_si128(
                        reinterpret_cast<const __m128i*>(activation + 16));
                    const __m256i duplicated_lo =
                        _mm256_broadcastsi128_si256(activation_lo);
                    const __m256i duplicated_hi =
                        _mm256_broadcastsi128_si256(activation_hi);
                    const __m256i partial_lo = _mm256_madd_epi16(
                        packed_scales,
                        _mm256_maddubs_epi16(weights_lo, duplicated_lo));
                    const __m256i partial_hi = _mm256_madd_epi16(
                        packed_scales,
                        _mm256_maddubs_epi16(weights_hi, duplicated_hi));
                    accum[token] = _mm256_add_epi32(
                        accum[token],
                        _mm256_add_epi32(partial_lo, partial_hi));
                }
            };

            for (int packed_group = 0; packed_group < 4; ++packed_group) {
                const std::size_t source_offset =
                    static_cast<std::size_t>(packed_group) * 32U;
                const __m256i packed_lo = _mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        packed_row1 + source_offset)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        packed_row0 + source_offset)));
                const __m256i packed_hi = _mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        packed_row1 + source_offset + 16U)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        packed_row0 + source_offset + 16U)));

                // Low nibbles are the even subblock; high nibbles are the
                // following odd subblock. Keep the packed loads live and
                // reuse them for both sets of weights.
                accumulate_subblock(
                    packed_group * 2,
                    _mm256_and_si256(packed_lo, nibble_mask),
                    _mm256_and_si256(packed_hi, nibble_mask));
                accumulate_subblock(
                    packed_group * 2 + 1,
                    _mm256_and_si256(
                        _mm256_srli_epi32(packed_lo, 4), nibble_mask),
                    _mm256_and_si256(
                        _mm256_srli_epi32(packed_hi, 4), nibble_mask));
            }

            for (int token = 0; token < 8; token += 2) {
                const __m256i pair = _mm256_hadd_epi32(
                    accum[token], accum[token + 1]);
                const __m256i reduced = _mm256_hadd_epi32(pair, pair);
                _mm_storel_epi64(
                    reinterpret_cast<__m128i*>(dots0 + token),
                    _mm256_castsi256_si128(reduced));
                _mm_storel_epi64(
                    reinterpret_cast<__m128i*>(dots1 + token),
                    _mm256_extracti128_si256(reduced, 1));
            }

            const __m256 dot0 = _mm256_cvtepi32_ps(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(dots0)));
            const __m256 dot1 = _mm256_cvtepi32_ps(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(dots1)));
            const __m256 min0 = _mm256_cvtepi32_ps(min_accum0);
            const __m256 min1 = _mm256_cvtepi32_ps(min_accum1);
            const __m256 activation_scales =
                _mm256_load_ps(src1.d + token_begin);

            __m256 result0 = _mm256_mul_ps(_mm256_set1_ps(d0), dot0);
            __m256 result1 = _mm256_mul_ps(_mm256_set1_ps(d1), dot1);
#if defined(__FMA__)
            result0 = _mm256_fnmadd_ps(_mm256_set1_ps(dmin0), min0, result0);
            result1 = _mm256_fnmadd_ps(_mm256_set1_ps(dmin1), min1, result1);
            result0 = _mm256_fmadd_ps(
                result0, activation_scales,
                _mm256_load_ps(buf + row0 * buf_stride + token_begin));
            result1 = _mm256_fmadd_ps(
                result1, activation_scales,
                _mm256_load_ps(buf + row1 * buf_stride + token_begin));
#else
            result0 = _mm256_sub_ps(
                result0, _mm256_mul_ps(_mm256_set1_ps(dmin0), min0));
            result1 = _mm256_sub_ps(
                result1, _mm256_mul_ps(_mm256_set1_ps(dmin1), min1));
            result0 = _mm256_add_ps(
                _mm256_mul_ps(result0, activation_scales),
                _mm256_load_ps(buf + row0 * buf_stride + token_begin));
            result1 = _mm256_add_ps(
                _mm256_mul_ps(result1, activation_scales),
                _mm256_load_ps(buf + row1 * buf_stride + token_begin));
#endif
            _mm256_store_ps(buf + row0 * buf_stride + token_begin, result0);
            _mm256_store_ps(buf + row1 * buf_stride + token_begin, result1);
        }
    }
}


// Four-row/eight-token Q6_K microkernel. The activation vector is loaded
// once per token/subblock and reused by two paired-row accumulators, cutting
// activation loads in half relative to the 2x8 implementation.
// Four output rows share each eight-token activation panel.
// Process the existing eight-token group as two sequential output-row pairs.
// This keeps eight vector dot accumulators live instead of sixteen. Q4_K
// minimum corrections are reduced after the dot loop so they do not compete
// with the dot accumulators for YMM registers.
#define TILED_Q4_ACCUMULATE_TOKEN(TOKEN_INDEX, ACCUMULATOR) do { \
    const std::int8_t* activation_ptr = \
        src1.q + (tb + (TOKEN_INDEX)) * TILED_TILE_K + sb * 32; \
    const __m128i activation_lo = _mm_load_si128( \
        reinterpret_cast<const __m128i*>(activation_ptr)); \
    const __m128i activation_hi = _mm_load_si128( \
        reinterpret_cast<const __m128i*>(activation_ptr + 16)); \
    const __m256i activation_lo_pair = _mm256_broadcastsi128_si256(activation_lo); \
    const __m256i activation_hi_pair = _mm256_broadcastsi128_si256(activation_hi); \
    const __m256i partial = _mm256_add_epi32( \
        _mm256_madd_epi16(packed_scales, \
            _mm256_maddubs_epi16(weight_lo, activation_lo_pair)), \
        _mm256_madd_epi16(packed_scales, \
            _mm256_maddubs_epi16(weight_hi, activation_hi_pair))); \
    (ACCUMULATOR) = _mm256_add_epi32((ACCUMULATOR), partial); \
} while (false)

static void tiled_run_q4k_microtile_4x8_decoded_avx2(
    const tiled_tile_src0& src0, const tiled_tile_src1& src1,
    int i0, int j0, float* buf, int buf_stride) {
    alignas(32) std::int32_t dots0[8];
    alignas(32) std::int32_t dots1[8];

    for (int row_offset = 0; row_offset < TILED_MICRO; row_offset += 4) {
        // Each pair is completed before the next pair starts. The activation
        // panel is intentionally reread for pair 1; it remains cache-resident.
        for (int row_pair = 0; row_pair < 2; ++row_pair) {
            const int row0 = i0 + row_offset + row_pair * 2;
            const int row1 = row0 + 1;
            const std::uint8_t* weight0 = src0.q + row0 * TILED_TILE_K;
            const std::uint8_t* weight1 = src0.q + row1 * TILED_TILE_K;
            const std::int32_t* scales0 = src0.scales + row0 * 8;
            const std::int32_t* scales1 = src0.scales + row1 * 8;
            const std::int32_t* mins0 = src0.mins + row0 * 8;
            const std::int32_t* mins1 = src0.mins + row1 * 8;
            const float d0 = src0.d[row0];
            const float d1 = src0.d[row1];
            const float dmin0 = src0.dmin[row0];
            const float dmin1 = src0.dmin[row1];

            for (int token_group = 0; token_group < TILED_MICRO; token_group += 8) {
                const int tb = j0 + token_group;
                __m256i acc0 = _mm256_setzero_si256();
                __m256i acc1 = _mm256_setzero_si256();
                __m256i acc2 = _mm256_setzero_si256();
                __m256i acc3 = _mm256_setzero_si256();
                __m256i acc4 = _mm256_setzero_si256();
                __m256i acc5 = _mm256_setzero_si256();
                __m256i acc6 = _mm256_setzero_si256();
                __m256i acc7 = _mm256_setzero_si256();

                for (int sb = 0; sb < 8; ++sb) {
                    const std::size_t offset = static_cast<std::size_t>(sb) * 32U;
                    const __m256i weight_lo = _mm256_set_m128i(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(weight1 + offset)),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(weight0 + offset)));
                    const __m256i weight_hi = _mm256_set_m128i(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(weight1 + offset + 16U)),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(weight0 + offset + 16U)));
                    const __m256i packed_scales = _mm256_set_m128i(
                        _mm_set1_epi16(static_cast<std::int16_t>(scales1[sb])),
                        _mm_set1_epi16(static_cast<std::int16_t>(scales0[sb])));

                    TILED_Q4_ACCUMULATE_TOKEN(0, acc0);
                    TILED_Q4_ACCUMULATE_TOKEN(1, acc1);
                    TILED_Q4_ACCUMULATE_TOKEN(2, acc2);
                    TILED_Q4_ACCUMULATE_TOKEN(3, acc3);
                    TILED_Q4_ACCUMULATE_TOKEN(4, acc4);
                    TILED_Q4_ACCUMULATE_TOKEN(5, acc5);
                    TILED_Q4_ACCUMULATE_TOKEN(6, acc6);
                    TILED_Q4_ACCUMULATE_TOKEN(7, acc7);
                }

                // Reduce and retire the dot accumulators before constructing
                // the independent Q4_K affine-minimum corrections.
                const __m256i p01 = _mm256_hadd_epi32(acc0, acc1);
                const __m256i r01 = _mm256_hadd_epi32(p01, p01);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots0 + 0),
                                 _mm256_castsi256_si128(r01));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots1 + 0),
                                 _mm256_extracti128_si256(r01, 1));
                const __m256i p23 = _mm256_hadd_epi32(acc2, acc3);
                const __m256i r23 = _mm256_hadd_epi32(p23, p23);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots0 + 2),
                                 _mm256_castsi256_si128(r23));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots1 + 2),
                                 _mm256_extracti128_si256(r23, 1));
                const __m256i p45 = _mm256_hadd_epi32(acc4, acc5);
                const __m256i r45 = _mm256_hadd_epi32(p45, p45);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots0 + 4),
                                 _mm256_castsi256_si128(r45));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots1 + 4),
                                 _mm256_extracti128_si256(r45, 1));
                const __m256i p67 = _mm256_hadd_epi32(acc6, acc7);
                const __m256i r67 = _mm256_hadd_epi32(p67, p67);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots0 + 6),
                                 _mm256_castsi256_si128(r67));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots1 + 6),
                                 _mm256_extracti128_si256(r67, 1));

                __m256i minacc0 = _mm256_setzero_si256();
                __m256i minacc1 = _mm256_setzero_si256();
                for (int sb = 0; sb < 8; ++sb) {
                    const __m256i sums = _mm256_load_si256(
                        reinterpret_cast<const __m256i*>(
                            src1.bsums + sb * TILED_TILE_ROWS + tb));
                    minacc0 = _mm256_add_epi32(
                        minacc0, _mm256_mullo_epi32(
                            sums, _mm256_set1_epi32(mins0[sb])));
                    minacc1 = _mm256_add_epi32(
                        minacc1, _mm256_mullo_epi32(
                            sums, _mm256_set1_epi32(mins1[sb])));
                }

                const __m256 dot0 = _mm256_cvtepi32_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(dots0)));
                const __m256 dot1 = _mm256_cvtepi32_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(dots1)));
                const __m256 min0 = _mm256_cvtepi32_ps(minacc0);
                const __m256 min1 = _mm256_cvtepi32_ps(minacc1);
                const __m256 activation_scales = _mm256_load_ps(src1.d + tb);
                __m256 result0 = _mm256_mul_ps(_mm256_set1_ps(d0), dot0);
                __m256 result1 = _mm256_mul_ps(_mm256_set1_ps(d1), dot1);
#if defined(__FMA__)
                result0 = _mm256_fnmadd_ps(_mm256_set1_ps(dmin0), min0, result0);
                result1 = _mm256_fnmadd_ps(_mm256_set1_ps(dmin1), min1, result1);
                result0 = _mm256_fmadd_ps(
                    result0, activation_scales,
                    _mm256_loadu_ps(buf + row0 * buf_stride + tb));
                result1 = _mm256_fmadd_ps(
                    result1, activation_scales,
                    _mm256_loadu_ps(buf + row1 * buf_stride + tb));
#else
                result0 = _mm256_add_ps(
                    _mm256_mul_ps(
                        _mm256_sub_ps(result0, _mm256_mul_ps(_mm256_set1_ps(dmin0), min0)),
                        activation_scales),
                    _mm256_loadu_ps(buf + row0 * buf_stride + tb));
                result1 = _mm256_add_ps(
                    _mm256_mul_ps(
                        _mm256_sub_ps(result1, _mm256_mul_ps(_mm256_set1_ps(dmin1), min1)),
                        activation_scales),
                    _mm256_loadu_ps(buf + row1 * buf_stride + tb));
#endif
                _mm256_storeu_ps(buf + row0 * buf_stride + tb, result0);
                _mm256_storeu_ps(buf + row1 * buf_stride + tb, result1);
            }
        }
    }

    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set(std::memory_order_relaxed)) {
        std::fputs("NEW1_Q4K_ACCUM_PAIR_2X8=active\\n", stderr);
    }
}
#undef TILED_Q4_ACCUMULATE_TOKEN


static void tiled_run_q4k_microtile_4x8_packed_avx2(
    std::span<const std::byte> encoded, std::size_t row_bytes,
    std::size_t row_begin, std::size_t actual_rows, std::size_t block_index,
    const tiled_tile_src0& src0, const tiled_tile_src1& src1,
    int i0, int j0, float* buf, int buf_stride) {
    alignas(32) std::int32_t dots[4][8];
    const __m256i mask = _mm256_set1_epi8(0x0f);
    for (int ro=0; ro<TILED_MICRO; ro+=4) {
        const int row[4]={i0+ro,i0+ro+1,i0+ro+2,i0+ro+3};
        const std::size_t safe[4]={
            std::min<std::size_t>(row[0],actual_rows-1U),
            std::min<std::size_t>(row[1],actual_rows-1U),
            std::min<std::size_t>(row[2],actual_rows-1U),
            std::min<std::size_t>(row[3],actual_rows-1U)};
        const std::uint8_t* packed[4];
        const std::int32_t* scales[4];
        const std::int32_t* mins[4];
        float d[4],dmin[4];
        for(int r=0;r<4;++r) {
            packed[r]=reinterpret_cast<const std::uint8_t*>(
                encoded.data()+(row_begin+safe[r])*row_bytes+block_index*144U+16U);
            scales[r]=src0.scales+row[r]*8;
            mins[r]=src0.mins+row[r]*8;
            d[r]=src0.d[row[r]];
            dmin[r]=src0.dmin[row[r]];
        }
        for(int g=0;g<TILED_MICRO;g+=8) {
            const int tb=j0+g;
            __m256i acc01[8],acc23[8];
            __m256i minacc[4]={
                _mm256_setzero_si256(),_mm256_setzero_si256(),
                _mm256_setzero_si256(),_mm256_setzero_si256()};
            for(int t=0;t<8;++t){acc01[t]=_mm256_setzero_si256();acc23[t]=_mm256_setzero_si256();}
            auto accum=[&](int sb,__m256i lo01,__m256i hi01,__m256i lo23,__m256i hi23){
                const __m256i sc01=_mm256_set_m128i(
                    _mm_set1_epi16((std::int16_t)scales[1][sb]),
                    _mm_set1_epi16((std::int16_t)scales[0][sb]));
                const __m256i sc23=_mm256_set_m128i(
                    _mm_set1_epi16((std::int16_t)scales[3][sb]),
                    _mm_set1_epi16((std::int16_t)scales[2][sb]));
                const __m256i sums=_mm256_load_si256(
                    reinterpret_cast<const __m256i*>(src1.bsums+sb*TILED_TILE_ROWS+tb));
                for(int r=0;r<4;++r)
                    minacc[r]=_mm256_add_epi32(minacc[r],
                        _mm256_mullo_epi32(sums,_mm256_set1_epi32(mins[r][sb])));
                for(int t=0;t<8;++t) {
                    const std::int8_t* ap=src1.q+(tb+t)*TILED_TILE_K+sb*32;
                    const __m128i al=_mm_load_si128(reinterpret_cast<const __m128i*>(ap));
                    const __m128i ah=_mm_load_si128(reinterpret_cast<const __m128i*>(ap+16));
                    const __m256i dl=_mm256_broadcastsi128_si256(al);
                    const __m256i dh=_mm256_broadcastsi128_si256(ah);
                    const __m256i p01=_mm256_add_epi32(
                        _mm256_madd_epi16(sc01,_mm256_maddubs_epi16(lo01,dl)),
                        _mm256_madd_epi16(sc01,_mm256_maddubs_epi16(hi01,dh)));
                    const __m256i p23=_mm256_add_epi32(
                        _mm256_madd_epi16(sc23,_mm256_maddubs_epi16(lo23,dl)),
                        _mm256_madd_epi16(sc23,_mm256_maddubs_epi16(hi23,dh)));
                    acc01[t]=_mm256_add_epi32(acc01[t],p01);
                    acc23[t]=_mm256_add_epi32(acc23[t],p23);
                }
            };
            for(int pg=0;pg<4;++pg) {
                const std::size_t off=(std::size_t)pg*32U;
                const __m256i lo01=_mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed[1]+off)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed[0]+off)));
                const __m256i hi01=_mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed[1]+off+16U)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed[0]+off+16U)));
                const __m256i lo23=_mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed[3]+off)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed[2]+off)));
                const __m256i hi23=_mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed[3]+off+16U)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed[2]+off+16U)));
                accum(pg*2,_mm256_and_si256(lo01,mask),_mm256_and_si256(hi01,mask),
                    _mm256_and_si256(lo23,mask),_mm256_and_si256(hi23,mask));
                accum(pg*2+1,
                    _mm256_and_si256(_mm256_srli_epi32(lo01,4),mask),
                    _mm256_and_si256(_mm256_srli_epi32(hi01,4),mask),
                    _mm256_and_si256(_mm256_srli_epi32(lo23,4),mask),
                    _mm256_and_si256(_mm256_srli_epi32(hi23,4),mask));
            }
            for(int t=0;t<8;t+=2) {
                const __m256i p01=_mm256_hadd_epi32(acc01[t],acc01[t+1]);
                const __m256i r01=_mm256_hadd_epi32(p01,p01);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots[0]+t),_mm256_castsi256_si128(r01));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots[1]+t),_mm256_extracti128_si256(r01,1));
                const __m256i p23=_mm256_hadd_epi32(acc23[t],acc23[t+1]);
                const __m256i r23=_mm256_hadd_epi32(p23,p23);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots[2]+t),_mm256_castsi256_si128(r23));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots[3]+t),_mm256_extracti128_si256(r23,1));
            }
            const __m256 ascale=_mm256_load_ps(src1.d+tb);
            for(int r=0;r<4;++r) {
                const __m256 dot=_mm256_cvtepi32_ps(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(dots[r])));
                const __m256 minv=_mm256_cvtepi32_ps(minacc[r]);
                __m256 value=_mm256_mul_ps(_mm256_set1_ps(d[r]),dot);
#if defined(__FMA__)
                value=_mm256_fnmadd_ps(_mm256_set1_ps(dmin[r]),minv,value);
                value=_mm256_fmadd_ps(value,ascale,
                    _mm256_loadu_ps(buf+row[r]*buf_stride+tb));
#else
                value=_mm256_add_ps(_mm256_mul_ps(
                    _mm256_sub_ps(value,_mm256_mul_ps(_mm256_set1_ps(dmin[r]),minv)),
                    ascale),_mm256_loadu_ps(buf+row[r]*buf_stride+tb));
#endif
                _mm256_storeu_ps(buf+row[r]*buf_stride+tb,value);
            }
        }
    }
}

// Q6_K uses the same eight-token group but completes its two output-row
// pairs sequentially. The eight scalar-named accumulators remain live only for
// one pair; there is no simultaneous second-pair accumulator bank.
#define TILED_Q6_ACCUMULATE_TOKEN(TOKEN_INDEX, ACCUMULATOR) do { \
    const std::int8_t* activation_ptr = \
        src1.q + (token_begin + (TOKEN_INDEX)) * TILED_TILE_K + weight_offset; \
    const __m128i activation_values = _mm_load_si128( \
        reinterpret_cast<const __m128i*>(activation_ptr)); \
    const __m128i unsigned_activation = \
        _mm_xor_si128(activation_values, activation_bias); \
    const __m256i duplicated_activation = \
        _mm256_broadcastsi128_si256(unsigned_activation); \
    const __m256i partial = _mm256_madd_epi16( \
        packed_scales, _mm256_maddubs_epi16(duplicated_activation, centered_weights)); \
    (ACCUMULATOR) = _mm256_add_epi32((ACCUMULATOR), partial); \
} while (false)

static void tiled_run_q6k_microtile_4x8_avx2(
    const tiled_tile_src0& src0,
    const tiled_tile_src1& src1,
    int i0,
    int j0,
    float* buf,
    int buf_stride) {
    alignas(32) std::int32_t dots0[8];
    alignas(32) std::int32_t dots1[8];
    const __m256i weight_bias = _mm256_set1_epi8(32);
    const __m128i activation_bias = _mm_set1_epi8(static_cast<char>(0x80));

    for (int row_offset = 0; row_offset < TILED_MICRO; row_offset += 4) {
        for (int row_pair = 0; row_pair < 2; ++row_pair) {
            const int row0 = i0 + row_offset + row_pair * 2;
            const int row1 = row0 + 1;
            const std::uint8_t* weights0 = src0.q + row0 * TILED_TILE_K;
            const std::uint8_t* weights1 = src0.q + row1 * TILED_TILE_K;
            const std::int32_t* scales0 = src0.scales + row0 * 16;
            const std::int32_t* scales1 = src0.scales + row1 * 16;
            const float d0 = src0.d[row0];
            const float d1 = src0.d[row1];
            const std::int32_t min0 = src0.mins[row0 * 16];
            const std::int32_t min1 = src0.mins[row1 * 16];

            for (int token_group = 0; token_group < TILED_MICRO; token_group += 8) {
                const int token_begin = j0 + token_group;
                __m256i acc0 = _mm256_setzero_si256();
                __m256i acc1 = _mm256_setzero_si256();
                __m256i acc2 = _mm256_setzero_si256();
                __m256i acc3 = _mm256_setzero_si256();
                __m256i acc4 = _mm256_setzero_si256();
                __m256i acc5 = _mm256_setzero_si256();
                __m256i acc6 = _mm256_setzero_si256();
                __m256i acc7 = _mm256_setzero_si256();

                for (int subblock = 0; subblock < 16; ++subblock) {
                    const int weight_offset = subblock * 16;
                    const __m128i weight0 = _mm_load_si128(
                        reinterpret_cast<const __m128i*>(weights0 + weight_offset));
                    const __m128i weight1 = _mm_load_si128(
                        reinterpret_cast<const __m128i*>(weights1 + weight_offset));
                    const __m256i centered_weights = _mm256_sub_epi8(
                        _mm256_set_m128i(weight1, weight0), weight_bias);
                    const __m256i packed_scales = _mm256_set_m128i(
                        _mm_set1_epi16(static_cast<std::int16_t>(scales1[subblock])),
                        _mm_set1_epi16(static_cast<std::int16_t>(scales0[subblock])));

                    TILED_Q6_ACCUMULATE_TOKEN(0, acc0);
                    TILED_Q6_ACCUMULATE_TOKEN(1, acc1);
                    TILED_Q6_ACCUMULATE_TOKEN(2, acc2);
                    TILED_Q6_ACCUMULATE_TOKEN(3, acc3);
                    TILED_Q6_ACCUMULATE_TOKEN(4, acc4);
                    TILED_Q6_ACCUMULATE_TOKEN(5, acc5);
                    TILED_Q6_ACCUMULATE_TOKEN(6, acc6);
                    TILED_Q6_ACCUMULATE_TOKEN(7, acc7);
                }

                const __m256i p01 = _mm256_hadd_epi32(acc0, acc1);
                const __m256i r01 = _mm256_hadd_epi32(p01, p01);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots0 + 0),
                                 _mm256_castsi256_si128(r01));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots1 + 0),
                                 _mm256_extracti128_si256(r01, 1));
                const __m256i p23 = _mm256_hadd_epi32(acc2, acc3);
                const __m256i r23 = _mm256_hadd_epi32(p23, p23);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots0 + 2),
                                 _mm256_castsi256_si128(r23));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots1 + 2),
                                 _mm256_extracti128_si256(r23, 1));
                const __m256i p45 = _mm256_hadd_epi32(acc4, acc5);
                const __m256i r45 = _mm256_hadd_epi32(p45, p45);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots0 + 4),
                                 _mm256_castsi256_si128(r45));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots1 + 4),
                                 _mm256_extracti128_si256(r45, 1));
                const __m256i p67 = _mm256_hadd_epi32(acc6, acc7);
                const __m256i r67 = _mm256_hadd_epi32(p67, p67);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots0 + 6),
                                 _mm256_castsi256_si128(r67));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dots1 + 6),
                                 _mm256_extracti128_si256(r67, 1));

                const __m256i corrected0 = _mm256_sub_epi32(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(dots0)),
                    _mm256_set1_epi32(min0));
                const __m256i corrected1 = _mm256_sub_epi32(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(dots1)),
                    _mm256_set1_epi32(min1));
                const __m256 activation_scales = _mm256_load_ps(src1.d + token_begin);
                const __m256 result0 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(corrected0)),
                    activation_scales,
                    _mm256_loadu_ps(buf + row0 * buf_stride + token_begin));
                const __m256 result1 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(corrected1)),
                    activation_scales,
                    _mm256_loadu_ps(buf + row1 * buf_stride + token_begin));
                _mm256_storeu_ps(buf + row0 * buf_stride + token_begin, result0);
                _mm256_storeu_ps(buf + row1 * buf_stride + token_begin, result1);
            }
        }
    }

    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set(std::memory_order_relaxed)) {
        std::fputs("NEW1_Q6K_ACCUM_PAIR_2X8=active\\n", stderr);
    }
}
#undef TILED_Q6_ACCUMULATE_TOKEN


float half_to_float(std::uint16_t half) noexcept {
    const __m128i packed = _mm_cvtsi32_si128(static_cast<int>(half));
    return _mm_cvtss_f32(_mm_cvtph_ps(packed));
}

std::uint16_t read_u16(const std::byte* source) noexcept {
    return static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(source[0]))
        | static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(source[1])) << 8U);
}

Q8KActivationBlock quantize_q8k_block(std::span<const float> source) {
    if (source.size() != 256U) {
        throw std::invalid_argument("Q8_K activation blocks must contain 256 values.");
    }

    Q8KActivationBlock block;
    const __m256 sign_mask = _mm256_set1_ps(-0.0F);
    const __m256 finite_limit = _mm256_set1_ps(std::numeric_limits<float>::max());
    __m256 maximum_lanes = _mm256_setzero_ps();

    for (std::size_t i = 0; i < 256U; i += 8U) {
        const __m256 values = _mm256_loadu_ps(source.data() + i);
        const __m256 absolute_values = _mm256_andnot_ps(sign_mask, values);
        const __m256 finite = _mm256_cmp_ps(
            absolute_values, finite_limit, _CMP_LE_OQ);
        if (_mm256_movemask_ps(finite) != 0xff) {
            throw std::invalid_argument(
                "Q8_K activation input contains a non-finite value.");
        }
        maximum_lanes = _mm256_max_ps(maximum_lanes, absolute_values);
    }

    alignas(32) float lane_maxima[8];
    _mm256_store_ps(lane_maxima, maximum_lanes);
    const float absolute_max = *std::max_element(
        std::begin(lane_maxima), std::end(lane_maxima));
    if (absolute_max == 0.0F) return block;

    // Preserve the reference quantizer's first-occurrence tie break, but
    // locate the signed extremum eight floats at a time instead of scanning
    // all 256 values with scalar abs/compare operations.
    float signed_max = 0.0F;
    const __m256 target_max = _mm256_set1_ps(absolute_max);
    for (std::size_t i = 0; i < 256U; i += 8U) {
        const __m256 values = _mm256_loadu_ps(source.data() + i);
        const __m256 absolute_values = _mm256_andnot_ps(sign_mask, values);
        const __m256 matches = _mm256_cmp_ps(
            absolute_values, target_max, _CMP_EQ_OQ);
        const unsigned int mask = static_cast<unsigned int>(
            _mm256_movemask_ps(matches));
        if (mask != 0U) {
            const unsigned int lane = std::countr_zero(mask);
            signed_max = source[i + lane];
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

    // Quantize sixteen values per iteration. Pack and store the sixteen
    // signed bytes as one vector, and derive the matching Q8_K sum with
    // integer pairwise dot products rather than sixteen scalar updates.
    for (std::size_t i = 0; i < 256U; i += 16U) {
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(
            _mm256_loadu_ps(source.data() + i), inverse_scale_lanes));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(
            _mm256_loadu_ps(source.data() + i + 8U), inverse_scale_lanes));
        q0 = _mm256_min_epi32(q0, maximum_quant);
        q0 = _mm256_max_epi32(q0, minimum_quant);
        q1 = _mm256_min_epi32(q1, maximum_quant);
        q1 = _mm256_max_epi32(q1, minimum_quant);

        const __m128i q16_0 = _mm_packs_epi32(
            _mm256_castsi256_si128(q0),
            _mm256_extracti128_si256(q0, 1));
        const __m128i q16_1 = _mm_packs_epi32(
            _mm256_castsi256_si128(q1),
            _mm256_extracti128_si256(q1, 1));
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
void transpose_feature_major_x4(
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
        throw std::invalid_argument("Tiled activation transpose dimensions are invalid.");
    }

    // Feature-major input has four adjacent prompt tokens at each feature.
    // Transpose an 8-feature by 4-token microtile into four contiguous rows,
    // so Q8_K quantization no longer gathers one float from every long row.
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

std::vector<tiled_tile_src1> quantize_feature_major(
    std::span<const float> input,
    std::size_t batch_size,
    std::size_t columns,
    bool bias_activations) {
    if (batch_size == 0U || columns == 0U || columns % 256U != 0U
        || batch_size > std::numeric_limits<std::size_t>::max() / columns
        || input.size() != columns * batch_size) {
        throw std::invalid_argument("Tiled quantized activation dimensions are invalid.");
    }

    const std::size_t blocks_per_token = columns / 256U;
    const std::size_t token_tiles =
        (batch_size + TILED_TILE_ROWS - 1U) / TILED_TILE_ROWS;
    if (token_tiles > std::numeric_limits<std::size_t>::max() / blocks_per_token) {
        throw std::invalid_argument("Tiled activation panel count overflows size_t.");
    }

    // Build the final microkernel-ready panels directly. The previous path
    // first materialized every Q8_K block in a second full-size vector, then
    // copied and transposed that data into these panels for each matrix.
    std::vector<tiled_tile_src1> panels(token_tiles * blocks_per_token);
    for (auto& panel : panels) {
        std::memset(&panel, 0, sizeof(panel));
    }

    alignas(32) std::array<float, 1024> token_major_tile{};
    const __m256i activation_bias = _mm256_set1_epi8(static_cast<char>(0x80));

    // Quantize four adjacent tokens together. The source is feature-major;
    // transpose each 8x4 patch, quantize each row, and write directly to its
    // final token-major activation panel.
    for (std::size_t token_start = 0; token_start < batch_size; token_start += 4U) {
        const std::size_t actual_tokens =
            std::min<std::size_t>(4U, batch_size - token_start);
        for (std::size_t block_index = 0;
             block_index < blocks_per_token; ++block_index) {
            const std::size_t feature_start = block_index * 256U;
            if (actual_tokens == 4U) {
                transpose_feature_major_x4(
                    input, batch_size, token_start, feature_start,
                    token_major_tile.data());
            } else {
                // Preserve arbitrary batch tails without reading beyond the
                // final token. The full groups use the AVX2 transpose above.
                for (std::size_t token = 0; token < actual_tokens; ++token) {
                    float* row = token_major_tile.data() + token * 256U;
                    for (std::size_t feature = 0; feature < 256U; ++feature) {
                        row[feature] =
                            input[(feature_start + feature) * batch_size
                                + token_start + token];
                    }
                }
            }

            for (std::size_t token = 0; token < actual_tokens; ++token) {
                const std::size_t global_token = token_start + token;
                const std::size_t token_tile = global_token / TILED_TILE_ROWS;
                const std::size_t local_token = global_token % TILED_TILE_ROWS;
                auto& panel =
                    panels[token_tile * blocks_per_token + block_index];
                const Q8KActivationBlock block = quantize_q8k_block(
                    std::span<const float>(
                        token_major_tile.data() + token * 256U, 256U));

                panel.d[local_token] = block.scale;
                std::uint8_t* destination =
                    reinterpret_cast<std::uint8_t*>(
                        panel.q + local_token * TILED_TILE_K);
                if (bias_activations) {
                    for (std::size_t i = 0; i < 256U; i += 32U) {
                        const __m256i values = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(
                                block.values.data() + i));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(destination + i),
                            _mm256_xor_si256(values, activation_bias));
                    }
                } else {
                    std::memcpy(destination, block.values.data(), 256U);
                }

                if (bias_activations) {
                    // Q6_K consumes sixteen independent 16-value sums.
                    for (std::size_t subblock = 0; subblock < 16U; ++subblock) {
                        panel.bsums[subblock * TILED_TILE_ROWS + local_token] =
                            static_cast<std::int32_t>(block.sums[subblock]);
                    }
                } else {
                    // Q4_K minima cover 32 weights, so combine each adjacent
                    // pair of Q8_K 16-value sums while writing the final panel.
                    for (std::size_t subblock = 0; subblock < 8U; ++subblock) {
                        panel.bsums[subblock * TILED_TILE_ROWS + local_token] =
                            static_cast<std::int32_t>(block.sums[subblock * 2U])
                            + static_cast<std::int32_t>(
                                block.sums[subblock * 2U + 1U]);
                    }
                }
            }
        }
    }
    return panels;
}
void q4_scale_min(
    const std::uint8_t* packed,
    std::size_t index,
    std::uint8_t& scale,
    std::uint8_t& minimum) noexcept {
    if (index < 4U) {
        scale = static_cast<std::uint8_t>(packed[index] & 63U);
        minimum = static_cast<std::uint8_t>(packed[index + 4U] & 63U);
    } else {
        scale = static_cast<std::uint8_t>(
            (packed[index + 4U] & 0x0fU) | ((packed[index - 4U] >> 6U) << 4U));
        minimum = static_cast<std::uint8_t>(
            (packed[index + 4U] >> 4U) | ((packed[index] >> 6U) << 4U));
    }
}

// AVX2 unpack primitives follow the pinned ggml tiled-kernel layout:
// one 32-byte input becomes separate low/high nibble vectors. The shifts are
// performed within 32-bit lanes, then masked per byte to prevent cross-byte
// contamination.
inline void tiled_unpk_nib4_avx2(
    const std::uint8_t* source,
    std::uint8_t* low,
    std::uint8_t* high) noexcept {
    const __m256i packed = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(source));
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(low),
        _mm256_and_si256(packed, nibble_mask));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(high),
        _mm256_and_si256(
            _mm256_srli_epi32(packed, 4), nibble_mask));
}

template <int Shift>
inline void tiled_unpk_q6_high_avx2(
    std::uint8_t* destination,
    const std::uint8_t* source) noexcept {
    const __m256i packed = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(source));
    const __m256i mask = _mm256_set1_epi8(0x03);
    const __m256i high_bits = _mm256_slli_epi32(
        _mm256_and_si256(_mm256_srli_epi32(packed, Shift), mask), 4);
    const __m256i current = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(destination));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(destination),
        _mm256_or_si256(current, high_bits));
}

void unpack_q4k_metadata_panel(
    tiled_tile_src0& tile,
    std::span<const std::byte> encoded,
    std::size_t row_bytes,
    std::size_t row_begin,
    std::size_t rows,
    std::size_t block_index) {
    const std::size_t padded_rows =
        (rows + TILED_MICRO - 1U) / TILED_MICRO * TILED_MICRO;
    for (std::size_t row = rows; row < padded_rows; ++row) {
        tile.d[row] = 0.0F;
        tile.dmin[row] = 0.0F;
        std::fill_n(tile.q + row * TILED_TILE_K, TILED_TILE_K, 0U);
        std::fill_n(tile.scales + row * 8U, 8U, 0);
        std::fill_n(tile.mins + row * 8U, 8U, 0);
    }

    // Expand the packed Q4_K nibbles once into this 16x256 worker panel.
    // The decoded values are reused by every token tile in this projection.
    for (std::size_t row = 0; row < rows; ++row) {
        const std::byte* packed = encoded.data()
            + (row_begin + row) * row_bytes + block_index * 144U;
        tile.d[row] = half_to_float(read_u16(packed));
        tile.dmin[row] = half_to_float(read_u16(packed + 2U));
        const auto* packed_scales =
            reinterpret_cast<const std::uint8_t*>(packed + 4U);
        const auto* packed_quants =
            reinterpret_cast<const std::uint8_t*>(packed + 16U);
        for (std::size_t subblock = 0; subblock < 8U; ++subblock) {
            std::uint8_t scale = 0;
            std::uint8_t minimum = 0;
            q4_scale_min(packed_scales, subblock, scale, minimum);
            tile.scales[row * 8U + subblock] =
                static_cast<std::int32_t>(scale);
            tile.mins[row * 8U + subblock] =
                static_cast<std::int32_t>(minimum);
        }

        // Each 32-byte Q4_K packed group stores 32 low-nibble values and
        // 32 high-nibble values for adjacent 32-value subblocks. Expand both
        // with one AVX2 load and two vector stores instead of 64 scalar
        // byte loads/shifts/stores in the nested subblock loop.
        for (std::size_t pair = 0; pair < 4U; ++pair) {
            auto* low = tile.q + row * TILED_TILE_K + pair * 64U;
            auto* high = low + 32U;
            tiled_unpk_nib4_avx2(
                packed_quants + pair * 32U,
                low,
                high);
        }
    }
}
void unpack_q6k_panel(
    tiled_tile_src0& tile,
    std::span<const std::byte> encoded,
    std::size_t row_bytes,
    std::size_t row_begin,
    std::size_t rows,
    std::size_t block_index) {
    // Every full 256-row panel is overwritten. Clear only padded rows in
    // a partial final tile, up to the boundary read by the 16-row microkernel.
    const std::size_t padded_rows =
        (rows + TILED_MICRO - 1U) / TILED_MICRO * TILED_MICRO;
    for (std::size_t row = rows; row < padded_rows; ++row) {
        std::memset(tile.q + row * TILED_TILE_K, 0, TILED_TILE_K);
        tile.d[row] = 0.0F;
        tile.dmin[row] = 0.0F;
        std::fill_n(tile.scales + row * 16U, 16U, 0);
        std::fill_n(tile.mins + row * 16U, 16U, 0);
    }
    for (std::size_t row = 0; row < rows; ++row) {
        const std::byte* packed = encoded.data()
            + (row_begin + row) * row_bytes + block_index * 210U;
        const auto* ql = reinterpret_cast<const std::uint8_t*>(packed);
        const auto* qh = reinterpret_cast<const std::uint8_t*>(packed + 128U);
        const auto* scales =
            reinterpret_cast<const std::uint8_t*>(packed + 192U);
        tile.d[row] = half_to_float(read_u16(packed + 208U));
        auto* q = tile.q + row * TILED_TILE_K;

        for (std::size_t half = 0; half < 2U; ++half) {
            const std::size_t ql_offset = half * 64U;
            const std::size_t qh_offset = half * 32U;
            const std::size_t out = half * 128U;
            tiled_unpk_nib4_avx2(
                ql + ql_offset, q + out, q + out + 64U);
            tiled_unpk_nib4_avx2(
                ql + ql_offset + 32U, q + out + 32U, q + out + 96U);
            tiled_unpk_q6_high_avx2<0>(q + out, qh + qh_offset);
            tiled_unpk_q6_high_avx2<2>(q + out + 32U, qh + qh_offset);
            tiled_unpk_q6_high_avx2<4>(q + out + 64U, qh + qh_offset);
            tiled_unpk_q6_high_avx2<6>(q + out + 96U, qh + qh_offset);
        }

        // Precompute the correction for activation bias (+128). For each
        // subblock, the biased dot adds 128 * scale * sum(q6 - 32).
        // The microkernel subtracts this once from each row's integer dot.
        std::int32_t bias_correction = 0;
        auto* row_scales = tile.scales + row * 16U;
        auto* row_corrections = tile.mins + row * 16U;
        std::fill_n(row_corrections, 16U, 0);
        for (std::size_t subblock = 0; subblock < 16U; ++subblock) {
            const auto scale = static_cast<std::int32_t>(
                std::bit_cast<std::int8_t>(scales[subblock]));
            row_scales[subblock] = scale;
            const auto* quantized = q + subblock * 16U;
            std::int32_t centered_sum = 0;
            for (std::size_t element = 0; element < 16U; ++element) {
                centered_sum += static_cast<std::int32_t>(quantized[element]) - 32;
            }
            bias_correction += 128 * scale * centered_sum;
        }
        row_corrections[0] = bias_correction;
    }
}

template <bool Q6>
void tiled_matmul_prepared_impl(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::size_t batch_size,
    std::span<float> output,
    const std::vector<tiled_tile_src1>& activation_panels,
    TiledMatmulProfile* profile = nullptr) {
    const std::uint32_t ggml_type = Q6 ? 14U : 12U;
    if (rows == 0U || columns == 0U || columns % TILED_TILE_K != 0U
        || batch_size == 0U
        || rows > std::numeric_limits<std::size_t>::max() / columns
        || columns > std::numeric_limits<std::size_t>::max() / batch_size
        || rows > std::numeric_limits<std::size_t>::max() / batch_size
        || output.size() != rows * batch_size) {
        throw std::invalid_argument("Tiled Q4_K/Q6_K matrix dimensions are invalid.");
    }
    const auto expected = ggml_storage_size_bytes(ggml_type, rows * columns);
    if (!expected || encoded.size() != *expected) {
        throw std::invalid_argument("Tiled Q4_K/Q6_K weight payload size is invalid.");
    }

    const std::size_t row_bytes = *ggml_storage_size_bytes(ggml_type, columns);
    const std::size_t blocks_per_token = columns / TILED_TILE_K;
    // Schedule one 16-row microtile per task. The previous 256-row
    // task shape left workers idle for matrices with only a few hundred
    // output rows and retained a 256x256 scratch tile per worker.
    const std::size_t row_tiles =
        (rows + TILED_WEIGHT_ROWS - 1U) / TILED_WEIGHT_ROWS;
    const std::size_t token_tiles =
        (batch_size + TILED_TILE_ROWS - 1U) / TILED_TILE_ROWS;
    if (token_tiles > std::numeric_limits<std::size_t>::max() / blocks_per_token
        || activation_panels.size() != token_tiles * blocks_per_token) {
        throw std::invalid_argument("Prepared Q8_K activation panel dimensions are invalid.");
    }

    // One persistent scratch set per calling/worker thread. The row tasks
    // are dynamically scheduled, so thread-local storage lets a worker reuse
    // its 16x256 accumulator and decoded-weight panels across many tasks instead
    // of allocating both buffers for every 16-row tile.
    struct worker_scratch {
        tiled_workspace workspace;
        std::vector<tiled_tile_src0> weight_panels;
    };
    static thread_local worker_scratch scratch;

    // Assign independent 16-row output tiles. Keep roughly four tasks per
    // worker, matching the upstream scheduler's oversubscription target while
    // retaining enough parallel chunks for load balancing.
    auto& pool = CpuThreadPool::instance();
    const std::size_t available_threads = pool.concurrency();
    const std::size_t target_chunks = available_threads * 4U;
    const std::size_t grain_size = std::max<std::size_t>(
        1U, (row_tiles + target_chunks - 1U) / target_chunks);
    if constexpr (!Q6) {
        static std::atomic_flag reported_q4_panel = ATOMIC_FLAG_INIT;
        if (!reported_q4_panel.test_and_set(std::memory_order_relaxed)) {
            std::fputs("NEW1_Q4K_DECODED_PANEL=active\\n", stderr);
        }
    }
    const auto run = [&](std::size_t begin, std::size_t end) {
        if (scratch.weight_panels.size() < blocks_per_token) {
            scratch.weight_panels.resize(blocks_per_token);
        }
        auto& workspace = scratch.workspace;
        auto& weight_panels = scratch.weight_panels;
        for (std::size_t row_tile = begin; row_tile < end; ++row_tile) {
            const std::size_t row_begin = row_tile * TILED_WEIGHT_ROWS;
            const std::size_t actual_rows =
                std::min<std::size_t>(TILED_WEIGHT_ROWS, rows - row_begin);
            const int padded_rows = static_cast<int>(
                (actual_rows + TILED_MICRO - 1U) / TILED_MICRO * TILED_MICRO);

#if INFERENCE_ENABLE_WEIGHT_PROFILING
            const auto weight_unpack_started = std::chrono::steady_clock::now();
#endif
            for (std::size_t block_index = 0;
                 block_index < blocks_per_token; ++block_index) {
                if constexpr (Q6) {
                    unpack_q6k_panel(
                        weight_panels[block_index], encoded, row_bytes,
                        row_begin, actual_rows, block_index);
                } else {
                    unpack_q4k_metadata_panel(
                        weight_panels[block_index], encoded, row_bytes,
                        row_begin, actual_rows, block_index);
                }
            }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
            if (profile) {
                const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - weight_unpack_started).count();
                profile->weight_unpack_worker_ns.fetch_add(
                    static_cast<std::uint64_t>(std::max<std::int64_t>(0, elapsed)),
                    std::memory_order_relaxed);
            }
#endif

            for (std::size_t token_tile = 0; token_tile < token_tiles; ++token_tile) {
                const std::size_t token_begin = token_tile * TILED_TILE_ROWS;
                const std::size_t actual_tokens =
                    std::min<std::size_t>(TILED_TILE_ROWS, batch_size - token_begin);
                const int padded_tokens = static_cast<int>(
                    (actual_tokens + TILED_MICRO - 1U) / TILED_MICRO * TILED_MICRO);
                std::fill_n(
                    workspace.acc, TILED_WEIGHT_ROWS * TILED_TILE_ROWS, 0.0F);

#if INFERENCE_ENABLE_WEIGHT_PROFILING
                const auto matrix_compute_started = std::chrono::steady_clock::now();
#endif
                for (std::size_t block_index = 0;
                     block_index < blocks_per_token; ++block_index) {
                    const auto& weight_panel = weight_panels[block_index];
                    const auto& activation_panel =
                        activation_panels[token_tile * blocks_per_token + block_index];
                    for (int j0 = 0; j0 < padded_tokens; j0 += TILED_MICRO) {
                        for (int i0 = 0; i0 < padded_rows; i0 += TILED_MICRO) {
                            if constexpr (Q6) {
                                tiled_run_q6k_microtile_4x8_avx2(
                                    weight_panel, activation_panel,
                                    i0, j0, workspace.acc, TILED_TILE_ROWS);
                            } else {
                                tiled_run_q4k_microtile_4x8_decoded_avx2(
                                    weight_panel, activation_panel,
                                    i0, j0, workspace.acc, TILED_TILE_ROWS);
                            }
                        }
                    }
                }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
                if (profile) {
                    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - matrix_compute_started).count();
                    profile->matrix_compute_worker_ns.fetch_add(
                        static_cast<std::uint64_t>(std::max<std::int64_t>(0, elapsed)),
                        std::memory_order_relaxed);
                }
                const auto output_copy_started = std::chrono::steady_clock::now();
#endif

                for (std::size_t row = 0; row < actual_rows; ++row) {
                    const float* tile_row =
                        workspace.acc + row * TILED_TILE_ROWS;
                    float* output_row =
                        output.data() + (row_begin + row) * batch_size + token_begin;
                    std::copy_n(tile_row, actual_tokens, output_row);
                }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
                if (profile) {
                    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - output_copy_started).count();
                    profile->output_copy_worker_ns.fetch_add(
                        static_cast<std::uint64_t>(std::max<std::int64_t>(0, elapsed)),
                        std::memory_order_relaxed);
                }
#endif
            }
        }
    };

    if (row_tiles >= 2U && available_threads > 1U) {
        pool.parallel_for(row_tiles, grain_size, run);
    } else {
        run(0U, row_tiles);
    }
}

template <bool Q6>
void tiled_matmul_impl(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    if (batch_size == 0U || rows > std::numeric_limits<std::size_t>::max() / batch_size
        || output.size() != rows * batch_size) {
        throw std::invalid_argument("Tiled Q4_K/Q6_K matrix dimensions are invalid.");
    }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const auto activation_pack_started = std::chrono::steady_clock::now();
#endif
    auto activation_panels =
        quantize_feature_major(input, batch_size, columns, false);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const auto activation_pack_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - activation_pack_started).count();
    TiledMatmulProfile profile;
    const auto prepared_started = std::chrono::steady_clock::now();
    tiled_matmul_prepared_impl<Q6>(
        encoded, rows, columns, batch_size, output, activation_panels, &profile);
    const auto prepared_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - prepared_started).count();
    std::fprintf(stderr,
        "TILED_GEMM_PROFILE TYPE=%s ROWS=%zu COLUMNS=%zu BATCH=%zu "
        "ACTIVATION_PACK_MS=%.3f WEIGHT_UNPACK_WORKER_MS=%.3f "
        "MATRIX_COMPUTE_WORKER_MS=%.3f OUTPUT_COPY_WORKER_MS=%.3f "
        "PREPARED_WALL_MS=%.3f\n",
        Q6 ? "Q6_K" : "Q4_K", rows, columns, batch_size,
        static_cast<double>(activation_pack_ns) / 1.0e6,
        static_cast<double>(profile.weight_unpack_worker_ns.load(std::memory_order_relaxed)) / 1.0e6,
        static_cast<double>(profile.matrix_compute_worker_ns.load(std::memory_order_relaxed)) / 1.0e6,
        static_cast<double>(profile.output_copy_worker_ns.load(std::memory_order_relaxed)) / 1.0e6,
        static_cast<double>(prepared_ns) / 1.0e6);
#else
    tiled_matmul_prepared_impl<Q6>(
        encoded, rows, columns, batch_size, output, activation_panels);
#endif
}

void tiled_matmul_q4k_q6k_concat_impl(
    std::span<const std::byte> q4_encoded,
    std::size_t q4_rows,
    std::span<const std::byte> q6_encoded,
    std::size_t q6_rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> q4_output,
    std::span<float> q6_output) {
    if (batch_size < 64U || columns == 0U || columns % TILED_TILE_K != 0U
        || batch_size > std::numeric_limits<std::size_t>::max() / columns
        || q4_rows > std::numeric_limits<std::size_t>::max() / batch_size
        || q6_rows > std::numeric_limits<std::size_t>::max() / batch_size
        || input.size() != columns * batch_size
        || q4_output.size() != q4_rows * batch_size
        || q6_output.size() != q6_rows * batch_size) {
        throw std::invalid_argument("Mixed Q4_K/Q6_K concatenated projection dimensions are invalid.");
    }

    // Both kernels can consume the exact same signed Q8_K activation panel.
    // Q4_K uses unsigned nibble weights directly. Q6_K uses its AVX2 sign-trick
    // path (absolute weight bytes + activation sign) instead of +128-biased
    // activations, so there is no second panel allocation or full-panel XOR pass.
    const auto activation_panels =
        quantize_feature_major(input, batch_size, columns, false);

    tiled_matmul_prepared_impl<false>(
        q4_encoded, q4_rows, columns, batch_size, q4_output, activation_panels);
    tiled_matmul_prepared_impl<true>(
        q6_encoded, q6_rows, columns, batch_size, q6_output, activation_panels);
}
} // namespace

void ggml_q4_k_matmul_tiled_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    tiled_matmul_impl<false>(encoded, rows, columns, input, batch_size, output);
}

void ggml_q6_k_matmul_tiled_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    tiled_matmul_impl<true>(encoded, rows, columns, input, batch_size, output);
}


void ggml_q4_k_q6_k_matmul_concat_tiled_avx2(
    std::span<const std::byte> q4_encoded,
    std::size_t q4_rows,
    std::span<const std::byte> q6_encoded,
    std::size_t q6_rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> q4_output,
    std::span<float> q6_output) {
    tiled_matmul_q4k_q6k_concat_impl(
        q4_encoded, q4_rows, q6_encoded, q6_rows,
        columns, input, batch_size, q4_output, q6_output);
}

} // namespace inference

#undef TILED_MICRO
#undef TILED_TILE_ROWS
#undef TILED_TILE_K
