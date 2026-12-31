#include "inference/cpu/qwen35_recurrent.hpp"

#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <limits>

namespace inference {
namespace {


inline __m256 exp_approx_ps(__m256 x) noexcept {
    const __m256 one = _mm256_set1_ps(1.0F);
    const __m256 half = _mm256_set1_ps(0.5F);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341F);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375F);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4F);
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949F));
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949F));
    __m256 fx = _mm256_fmadd_ps(x, log2e, half);
    const __m256i exponent_integer = _mm256_cvttps_epi32(fx);
    const __m256 rounded = _mm256_cvtepi32_ps(exponent_integer);
    const __m256 adjust = _mm256_and_ps(_mm256_cmp_ps(rounded, fx, _CMP_GT_OQ), one);
    fx = _mm256_sub_ps(rounded, adjust);
    x = _mm256_fnmadd_ps(fx, ln2_hi, x);
    x = _mm256_fnmadd_ps(fx, ln2_lo, x);
    const __m256 square = _mm256_mul_ps(x, x);
    __m256 polynomial = _mm256_set1_ps(1.9875691500e-4F);
    polynomial = _mm256_fmadd_ps(polynomial, x, _mm256_set1_ps(1.3981999507e-3F));
    polynomial = _mm256_fmadd_ps(polynomial, x, _mm256_set1_ps(8.3334519073e-3F));
    polynomial = _mm256_fmadd_ps(polynomial, x, _mm256_set1_ps(4.1665795894e-2F));
    polynomial = _mm256_fmadd_ps(polynomial, x, _mm256_set1_ps(1.6666665459e-1F));
    polynomial = _mm256_fmadd_ps(polynomial, x, _mm256_set1_ps(5.0000001201e-1F));
    polynomial = _mm256_add_ps(_mm256_fmadd_ps(polynomial, square, x), one);
    __m256i exponent = _mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127));
    exponent = _mm256_slli_epi32(exponent, 23);
    return _mm256_mul_ps(polynomial, _mm256_castsi256_ps(exponent));
}
inline __m256 sigmoid_approx_ps(__m256 x) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0F);
    const __m256 two = _mm256_set1_ps(2.0F);
    const __m256 sign_mask = _mm256_set1_ps(-0.0F);
    const __m256 absolute = _mm256_andnot_ps(sign_mask, x);
    const __m256 exponential = exp_approx_ps(_mm256_sub_ps(zero, absolute));
    const __m256 denominator = _mm256_add_ps(one, exponential);
    __m256 inverse = _mm256_rcp_ps(denominator);
    inverse = _mm256_mul_ps(inverse, _mm256_fnmadd_ps(denominator, inverse, two));
    const __m256 negative_result = _mm256_mul_ps(exponential, inverse);
    return _mm256_blendv_ps(negative_result, inverse, _mm256_cmp_ps(x, zero, _CMP_GE_OQ));
}
inline float silu_scalar(float x) noexcept {
    const float exponential = std::exp(-std::fabs(x));
    const float sigmoid = x >= 0.0F ? 1.0F / (1.0F + exponential)
                                    : exponential / (1.0F + exponential);
    return x * sigmoid;
}

float horizontal_sum(__m256 value) noexcept {
    const __m128 low = _mm256_castps256_ps128(value);
    const __m128 high = _mm256_extractf128_ps(value, 1);
    const __m128 pair = _mm_add_ps(low, high);
    const __m128 pairs = _mm_hadd_ps(pair, pair);
    const __m128 total = _mm_hadd_ps(pairs, pairs);
    return _mm_cvtss_f32(total);
}

float dot_product_avx2(
    const float* left, const float* right, std::size_t count) noexcept {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    std::size_t index = 0;

    for (; index + 31U < count; index += 32U) {
        sum0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(left + index),
            _mm256_loadu_ps(right + index), sum0);
        sum1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(left + index + 8U),
            _mm256_loadu_ps(right + index + 8U), sum1);
        sum2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(left + index + 16U),
            _mm256_loadu_ps(right + index + 16U), sum2);
        sum3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(left + index + 24U),
            _mm256_loadu_ps(right + index + 24U), sum3);
    }
    for (; index + 7U < count; index += 8U) {
        sum0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(left + index),
            _mm256_loadu_ps(right + index), sum0);
    }

    const __m256 total = _mm256_add_ps(
        _mm256_add_ps(sum0, sum1),
        _mm256_add_ps(sum2, sum3));
    float result = horizontal_sum(total);
    for (; index < count; ++index) {
        result += left[index] * right[index];
    }
    return result;
}

template <std::size_t RowCount>
void update_value_rows_avx2(
    float* state,
    const float* q,
    const float* k,
    const float* v,
    float decay_scalar,
    float beta_scalar,
    float* output,
    std::size_t key_dimension,
    float output_scale) noexcept {
    const __m256 decay = _mm256_set1_ps(decay_scalar);
    __m256 state_dot_k_vectors[RowCount];
    for (std::size_t row = 0; row < RowCount; ++row) {
        state_dot_k_vectors[row] = _mm256_setzero_ps();
    }

    std::size_t column = 0;
    for (; column + 8U <= key_dimension; column += 8U) {
        const __m256 k_values = _mm256_loadu_ps(k + column);
        for (std::size_t row = 0; row < RowCount; ++row) {
            const __m256 decayed = _mm256_mul_ps(
                _mm256_loadu_ps(state + row * key_dimension + column), decay);
            state_dot_k_vectors[row] = _mm256_fmadd_ps(
                decayed, k_values, state_dot_k_vectors[row]);
        }
    }

    float deltas[RowCount];
    for (std::size_t row = 0; row < RowCount; ++row) {
        const float predicted = horizontal_sum(state_dot_k_vectors[row]);
        deltas[row] = (v[row] - predicted) * beta_scalar;
    }

    __m256 state_dot_q_vectors[RowCount];
    for (std::size_t row = 0; row < RowCount; ++row) {
        state_dot_q_vectors[row] = _mm256_setzero_ps();
    }
    column = 0;
    for (; column + 8U <= key_dimension; column += 8U) {
        const __m256 k_values = _mm256_loadu_ps(k + column);
        const __m256 q_values = _mm256_loadu_ps(q + column);
        for (std::size_t row = 0; row < RowCount; ++row) {
            const __m256 old_state =
                _mm256_loadu_ps(state + row * key_dimension + column);
            const __m256 updated = _mm256_fmadd_ps(
                _mm256_set1_ps(deltas[row]), k_values,
                _mm256_mul_ps(old_state, decay));
            _mm256_storeu_ps(state + row * key_dimension + column, updated);
            state_dot_q_vectors[row] = _mm256_fmadd_ps(
                updated, q_values, state_dot_q_vectors[row]);
        }
    }

    for (std::size_t row = 0; row < RowCount; ++row) {
        output[row] = horizontal_sum(state_dot_q_vectors[row]) * output_scale;
    }
}

float update_state_column_and_dot(
    float* state_column,
    const float* key,
    const float* query,
    std::size_t count,
    float decay,
    float amount) noexcept {
    const __m256 decay_factor = _mm256_set1_ps(decay);
    const __m256 update_factor = _mm256_set1_ps(amount);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    std::size_t index = 0;

    // Update each 32-value segment and consume the new values in the output
    // dot product before they leave the registers. This replaces a separate
    // full read of the just-updated state matrix.
    for (; index + 31U < count; index += 32U) {
        const __m256 state0 = _mm256_loadu_ps(state_column + index);
        const __m256 state1 = _mm256_loadu_ps(state_column + index + 8U);
        const __m256 state2 = _mm256_loadu_ps(state_column + index + 16U);
        const __m256 state3 = _mm256_loadu_ps(state_column + index + 24U);
        const __m256 key0 = _mm256_loadu_ps(key + index);
        const __m256 key1 = _mm256_loadu_ps(key + index + 8U);
        const __m256 key2 = _mm256_loadu_ps(key + index + 16U);
        const __m256 key3 = _mm256_loadu_ps(key + index + 24U);
        const __m256 updated0 = _mm256_fmadd_ps(
            key0, update_factor, _mm256_mul_ps(state0, decay_factor));
        const __m256 updated1 = _mm256_fmadd_ps(
            key1, update_factor, _mm256_mul_ps(state1, decay_factor));
        const __m256 updated2 = _mm256_fmadd_ps(
            key2, update_factor, _mm256_mul_ps(state2, decay_factor));
        const __m256 updated3 = _mm256_fmadd_ps(
            key3, update_factor, _mm256_mul_ps(state3, decay_factor));
        _mm256_storeu_ps(state_column + index, updated0);
        _mm256_storeu_ps(state_column + index + 8U, updated1);
        _mm256_storeu_ps(state_column + index + 16U, updated2);
        _mm256_storeu_ps(state_column + index + 24U, updated3);
        sum0 = _mm256_fmadd_ps(
            updated0, _mm256_loadu_ps(query + index), sum0);
        sum1 = _mm256_fmadd_ps(
            updated1, _mm256_loadu_ps(query + index + 8U), sum1);
        sum2 = _mm256_fmadd_ps(
            updated2, _mm256_loadu_ps(query + index + 16U), sum2);
        sum3 = _mm256_fmadd_ps(
            updated3, _mm256_loadu_ps(query + index + 24U), sum3);
    }

    __m256 total = _mm256_add_ps(
        _mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    for (; index + 7U < count; index += 8U) {
        const __m256 state = _mm256_loadu_ps(state_column + index);
        const __m256 key_values = _mm256_loadu_ps(key + index);
        const __m256 updated = _mm256_fmadd_ps(
            key_values, update_factor, _mm256_mul_ps(state, decay_factor));
        _mm256_storeu_ps(state_column + index, updated);
        total = _mm256_fmadd_ps(
            updated, _mm256_loadu_ps(query + index), total);
    }

    float result = horizontal_sum(total);
    for (; index < count; ++index) {
        const float decayed = state_column[index] * decay;
        const float updated = decayed + key[index] * amount;
        state_column[index] = updated;
        result = std::fma(updated, query[index], result);
    }
    return result;
}


// Adapted from Danmoreng/qwen35-cpu commit
// 940cb16c11ac15ccf7eda855ae82a24d7cdacf67, src/cpu/delta_net_avx2.cpp
// (MIT; THIRD_PARTY_LICENSES/qwen35-cpu-MIT.txt). Pack NEW_1's
// [value-row][key-column] state into [key-row][8 value-row] tiles.
inline __m256 sum_column_chains_avx2(const __m256 sums[8]) noexcept {
    const __m256 low_high_0 = _mm256_add_ps(sums[0], sums[4]);
    const __m256 low_high_1 = _mm256_add_ps(sums[1], sums[5]);
    const __m256 low_high_2 = _mm256_add_ps(sums[2], sums[6]);
    const __m256 low_high_3 = _mm256_add_ps(sums[3], sums[7]);
    const __m256 pair_0 = _mm256_add_ps(low_high_0, low_high_2);
    const __m256 pair_1 = _mm256_add_ps(low_high_1, low_high_3);
    return _mm256_add_ps(pair_0, pair_1);
}

inline void transpose8(
    const float* input,
    std::size_t source_stride,
    float* output,
    std::size_t destination_stride) noexcept {
    const __m256 r0 = _mm256_loadu_ps(input + 0U * source_stride);
    const __m256 r1 = _mm256_loadu_ps(input + 1U * source_stride);
    const __m256 r2 = _mm256_loadu_ps(input + 2U * source_stride);
    const __m256 r3 = _mm256_loadu_ps(input + 3U * source_stride);
    const __m256 r4 = _mm256_loadu_ps(input + 4U * source_stride);
    const __m256 r5 = _mm256_loadu_ps(input + 5U * source_stride);
    const __m256 r6 = _mm256_loadu_ps(input + 6U * source_stride);
    const __m256 r7 = _mm256_loadu_ps(input + 7U * source_stride);
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xee);
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xee);
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xee);
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xee);
    _mm256_storeu_ps(output + 0U * destination_stride, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(output + 1U * destination_stride, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(output + 2U * destination_stride, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(output + 3U * destination_stride, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(output + 4U * destination_stride, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(output + 5U * destination_stride, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(output + 6U * destination_stride, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(output + 7U * destination_stride, _mm256_permute2f128_ps(s3, s7, 0x31));
}

} // namespace

void qwen35_gated_delta_step_f32_avx2_unchecked(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> beta,
    Qwen35GatedDeltaState& state,
    std::span<float> output) {
    const std::size_t heads = state.heads;
    const std::size_t dimension = state.dimension;
    const std::size_t matrix_size = dimension * dimension;
    constexpr std::size_t rows_per_tile = 4U;
    const std::size_t tiles_per_head = dimension / rows_per_tile;
    const float output_scale = 1.0F / std::sqrt(static_cast<float>(dimension));
    const auto& decays = state.decay_scratch;

    auto& pool = CpuThreadPool::instance();
    pool.parallel_for(heads, 1U,
        [&](std::size_t begin, std::size_t end) {
            for (std::size_t head = begin; head < end; ++head) {
                const float* q_head = q.data() + head * dimension;
                const float* k_head = k.data() + head * dimension;
                const float* v_head = v.data() + head * dimension;
                float* output_head = output.data() + head * dimension;
                float* matrix = state.values.data() + head * matrix_size;
                for (std::size_t tile = 0; tile < tiles_per_head; ++tile) {
                    const std::size_t value_start = tile * rows_per_tile;
                    update_value_rows_avx2<rows_per_tile>(
                        matrix + value_start * dimension,
                        q_head, k_head, v_head + value_start,
                        decays[head], beta[head], output_head + value_start,
                        dimension, output_scale);
                }
            }
        });
}

void qwen35_gated_delta_prefill_f32_avx2_unchecked(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> decays,
    std::span<const float> beta,
    std::size_t batch_size,
    Qwen35GatedDeltaState& state,
    std::span<float> output) {
    // 32 independent value rows per task. This path runs before the existing
    // 8-row path for long prompt batches with dimensions divisible by 32.
    constexpr std::size_t kValueRows32 = 32U;
    if (batch_size >= kValueRows32 && state.dimension >= kValueRows32
        && state.dimension % kValueRows32 == 0U) {
        const std::size_t heads = state.heads;
        const std::size_t dimension = state.dimension;
        const std::size_t matrix_size = dimension * dimension;
        const std::size_t tiles_per_head = dimension / kValueRows32;
        const float output_scale = 1.0F / std::sqrt(static_cast<float>(dimension));

        struct TileScratch32 {
            std::vector<float> q;
            std::vector<float> k;
            std::vector<float> state;
            void resize(std::size_t d) {
                q.resize(d);
                k.resize(d);
                state.resize(d * kValueRows32);
            }
        };

        auto& pool = CpuThreadPool::instance();
        pool.parallel_for(heads * tiles_per_head, 1U,
            [&](std::size_t begin, std::size_t end) {
                thread_local TileScratch32 scratch;
                scratch.resize(dimension);
                auto& q_head = scratch.q;
                auto& k_head = scratch.k;
                auto& state_tile = scratch.state;
                alignas(32) std::array<float, kValueRows32> v_tile{};
                alignas(32) std::array<float, kValueRows32> v_delta{};
                alignas(32) std::array<float, kValueRows32> output_tile{};

                for (std::size_t task = begin; task < end; ++task) {
                    const std::size_t head = task / tiles_per_head;
                    const std::size_t tile = task % tiles_per_head;
                    const std::size_t value_start = tile * kValueRows32;
                    float* matrix = state.values.data() + head * matrix_size;

                    for (std::size_t key_row = 0; key_row < dimension; ++key_row) {
                        for (std::size_t lane = 0; lane < kValueRows32; ++lane) {
                            state_tile[key_row * kValueRows32 + lane] =
                                matrix[(value_start + lane) * dimension + key_row];
                        }
                    }

                    for (std::size_t token = 0; token < batch_size; ++token) {
                        for (std::size_t feature = 0; feature < dimension; ++feature) {
                            const std::size_t source =
                                (head * dimension + feature) * batch_size + token;
                            q_head[feature] = q[source];
                            k_head[feature] = k[source];
                        }
                        for (std::size_t lane = 0; lane < kValueRows32; ++lane) {
                            const std::size_t feature = value_start + lane;
                            v_tile[lane] =
                                v[(head * dimension + feature) * batch_size + token];
                        }

                        const float decay = decays[head * batch_size + token];
                        const float beta_value = beta[head * batch_size + token];
                        const float kq_sum =
                            dot_product_avx2(k_head.data(), q_head.data(), dimension);
                        const __m256 decay_vec = _mm256_set1_ps(decay);
                        const __m256 beta_vec = _mm256_set1_ps(beta_value);
                        const __m256 decay_scale_vec = _mm256_set1_ps(decay * output_scale);
                        const __m256 kq_scale_vec = _mm256_set1_ps(kq_sum * output_scale);

                        __m256 pred0 = _mm256_setzero_ps();
                        __m256 pred1 = _mm256_setzero_ps();
                        __m256 pred2 = _mm256_setzero_ps();
                        __m256 pred3 = _mm256_setzero_ps();
                        __m256 out0 = _mm256_setzero_ps();
                        __m256 out1 = _mm256_setzero_ps();
                        __m256 out2 = _mm256_setzero_ps();
                        __m256 out3 = _mm256_setzero_ps();

                        for (std::size_t key_row = 0; key_row < dimension; ++key_row) {
                            const float* state_row =
                                state_tile.data() + key_row * kValueRows32;
                            const __m256 state0 = _mm256_loadu_ps(state_row);
                            const __m256 state1 = _mm256_loadu_ps(state_row + 8U);
                            const __m256 state2 = _mm256_loadu_ps(state_row + 16U);
                            const __m256 state3 = _mm256_loadu_ps(state_row + 24U);
                            const __m256 key_vec = _mm256_set1_ps(k_head[key_row]);
                            const __m256 query_vec = _mm256_set1_ps(q_head[key_row]);
                            pred0 = _mm256_fmadd_ps(state0, key_vec, pred0);
                            pred1 = _mm256_fmadd_ps(state1, key_vec, pred1);
                            pred2 = _mm256_fmadd_ps(state2, key_vec, pred2);
                            pred3 = _mm256_fmadd_ps(state3, key_vec, pred3);
                            out0 = _mm256_fmadd_ps(state0, query_vec, out0);
                            out1 = _mm256_fmadd_ps(state1, query_vec, out1);
                            out2 = _mm256_fmadd_ps(state2, query_vec, out2);
                            out3 = _mm256_fmadd_ps(state3, query_vec, out3);
                        }

                        const __m256 delta0 = _mm256_mul_ps(
                            _mm256_sub_ps(_mm256_loadu_ps(v_tile.data()),
                                          _mm256_mul_ps(pred0, decay_vec)), beta_vec);
                        const __m256 delta1 = _mm256_mul_ps(
                            _mm256_sub_ps(_mm256_loadu_ps(v_tile.data() + 8U),
                                          _mm256_mul_ps(pred1, decay_vec)), beta_vec);
                        const __m256 delta2 = _mm256_mul_ps(
                            _mm256_sub_ps(_mm256_loadu_ps(v_tile.data() + 16U),
                                          _mm256_mul_ps(pred2, decay_vec)), beta_vec);
                        const __m256 delta3 = _mm256_mul_ps(
                            _mm256_sub_ps(_mm256_loadu_ps(v_tile.data() + 24U),
                                          _mm256_mul_ps(pred3, decay_vec)), beta_vec);
                        _mm256_storeu_ps(v_delta.data(), delta0);
                        _mm256_storeu_ps(v_delta.data() + 8U, delta1);
                        _mm256_storeu_ps(v_delta.data() + 16U, delta2);
                        _mm256_storeu_ps(v_delta.data() + 24U, delta3);

                        const __m256 result0 = _mm256_add_ps(
                            _mm256_mul_ps(out0, decay_scale_vec),
                            _mm256_mul_ps(delta0, kq_scale_vec));
                        const __m256 result1 = _mm256_add_ps(
                            _mm256_mul_ps(out1, decay_scale_vec),
                            _mm256_mul_ps(delta1, kq_scale_vec));
                        const __m256 result2 = _mm256_add_ps(
                            _mm256_mul_ps(out2, decay_scale_vec),
                            _mm256_mul_ps(delta2, kq_scale_vec));
                        const __m256 result3 = _mm256_add_ps(
                            _mm256_mul_ps(out3, decay_scale_vec),
                            _mm256_mul_ps(delta3, kq_scale_vec));
                        _mm256_storeu_ps(output_tile.data(), result0);
                        _mm256_storeu_ps(output_tile.data() + 8U, result1);
                        _mm256_storeu_ps(output_tile.data() + 16U, result2);
                        _mm256_storeu_ps(output_tile.data() + 24U, result3);
                        for (std::size_t lane = 0; lane < kValueRows32; ++lane) {
                            output[(head * dimension + value_start + lane) * batch_size + token] =
                                output_tile[lane];
                        }

                        for (std::size_t key_row = 0; key_row < dimension; ++key_row) {
                            float* state_row =
                                state_tile.data() + key_row * kValueRows32;
                            const __m256 key_vec = _mm256_set1_ps(k_head[key_row]);
                            _mm256_storeu_ps(state_row, _mm256_fmadd_ps(
                                _mm256_loadu_ps(v_delta.data()), key_vec,
                                _mm256_mul_ps(_mm256_loadu_ps(state_row), decay_vec)));
                            _mm256_storeu_ps(state_row + 8U, _mm256_fmadd_ps(
                                _mm256_loadu_ps(v_delta.data() + 8U), key_vec,
                                _mm256_mul_ps(_mm256_loadu_ps(state_row + 8U), decay_vec)));
                            _mm256_storeu_ps(state_row + 16U, _mm256_fmadd_ps(
                                _mm256_loadu_ps(v_delta.data() + 16U), key_vec,
                                _mm256_mul_ps(_mm256_loadu_ps(state_row + 16U), decay_vec)));
                            _mm256_storeu_ps(state_row + 24U, _mm256_fmadd_ps(
                                _mm256_loadu_ps(v_delta.data() + 24U), key_vec,
                                _mm256_mul_ps(_mm256_loadu_ps(state_row + 24U), decay_vec)));
                        }
                    }

                    for (std::size_t key_row = 0; key_row < dimension; ++key_row) {
                        for (std::size_t lane = 0; lane < kValueRows32; ++lane) {
                            matrix[(value_start + lane) * dimension + key_row] =
                                state_tile[key_row * kValueRows32 + lane];
                        }
                    }
                }
            });
        return;
    }

    // Eight output/value rows share the key and query vectors. NEW_1's
    // state is [value-row][key-column], so transpose each 8x8 tile into
    // [key-row][8 value-row] SIMD layout and restore it after the prompt.
    if (state.dimension == 128U && batch_size >= 32U) {
        constexpr std::size_t dimension = 128U;
        constexpr std::size_t tile_rows = 8U;
        constexpr float output_scale = 0.08838834764831845F; // 1 / sqrt(128)
        constexpr std::size_t matrix_size = dimension * dimension;
        auto& pool = CpuThreadPool::instance();
        pool.parallel_for(state.heads, 1U, [&](std::size_t begin, std::size_t end) {
            alignas(32) float tile[dimension * tile_rows];
            alignas(32) float q_head[dimension];
            alignas(32) float k_head[dimension];
            alignas(32) float v_head[tile_rows];
            alignas(32) float output_lanes[tile_rows];
            for (std::size_t head = begin; head < end; ++head) {
                float* matrix = state.values.data() + head * matrix_size;
                for (std::size_t value_row = 0; value_row < dimension; value_row += tile_rows) {
                    float* state_rows = matrix + value_row * dimension;
                    for (std::size_t key_column = 0; key_column < dimension; key_column += tile_rows) {
                        transpose8(
                            state_rows + key_column, dimension,
                            tile + key_column * tile_rows, tile_rows);
                    }

                    for (std::size_t token = 0; token < batch_size; ++token) {
                        for (std::size_t feature = 0; feature < dimension; ++feature) {
                            const std::size_t source =
                                (head * dimension + feature) * batch_size + token;
                            q_head[feature] = q[source];
                            k_head[feature] = k[source];
                        }
                        for (std::size_t lane = 0; lane < tile_rows; ++lane) {
                            const std::size_t source =
                                (head * dimension + value_row + lane) * batch_size + token;
                            v_head[lane] = v[source];
                        }

                        const __m256 decay_vector =
                            _mm256_set1_ps(decays[head * batch_size + token]);
                        const __m256 beta_vector =
                            _mm256_set1_ps(beta[head * batch_size + token]);
                        __m256 key_sums[8];
                        for (std::size_t chain = 0; chain < 8U; ++chain) {
                            key_sums[chain] = _mm256_setzero_ps();
                        }
                        for (std::size_t key_column = 0; key_column < dimension; key_column += 8U) {
                            for (std::size_t chain = 0; chain < 8U; ++chain) {
                                const std::size_t key_index = key_column + chain;
                                const __m256 decayed = _mm256_mul_ps(
                                    _mm256_load_ps(tile + key_index * tile_rows),
                                    decay_vector);
                                key_sums[chain] = _mm256_fmadd_ps(
                                    decayed, _mm256_set1_ps(k_head[key_index]),
                                    key_sums[chain]);
                            }
                        }

                        const __m256 delta = _mm256_mul_ps(
                            _mm256_sub_ps(
                                _mm256_load_ps(v_head),
                                sum_column_chains_avx2(key_sums)),
                            beta_vector);
                        __m256 query_sums[8];
                        for (std::size_t chain = 0; chain < 8U; ++chain) {
                            query_sums[chain] = _mm256_setzero_ps();
                        }
                        for (std::size_t key_column = 0; key_column < dimension; key_column += 8U) {
                            for (std::size_t chain = 0; chain < 8U; ++chain) {
                                const std::size_t key_index = key_column + chain;
                                float* state_values = tile + key_index * tile_rows;
                                const __m256 decayed =
                                    _mm256_mul_ps(_mm256_load_ps(state_values), decay_vector);
                                const __m256 updated = _mm256_fmadd_ps(
                                    delta, _mm256_set1_ps(k_head[key_index]), decayed);
                                _mm256_store_ps(state_values, updated);
                                query_sums[chain] = _mm256_fmadd_ps(
                                    updated, _mm256_set1_ps(q_head[key_index]),
                                    query_sums[chain]);
                            }
                        }

                        _mm256_store_ps(
                            output_lanes,
                            _mm256_mul_ps(
                                sum_column_chains_avx2(query_sums),
                                _mm256_set1_ps(output_scale)));
                        for (std::size_t lane = 0; lane < tile_rows; ++lane) {
                            output[(head * dimension + value_row + lane) * batch_size + token] =
                                output_lanes[lane];
                        }
                    }

                    for (std::size_t key_column = 0; key_column < dimension; key_column += tile_rows) {
                        transpose8(
                            tile + key_column * tile_rows, tile_rows,
                            state_rows + key_column, dimension);
                    }
                }
            }
        });
        return;
    }

    const std::size_t heads = state.heads;
    const std::size_t dimension = state.dimension;
    const std::size_t matrix_size = dimension * dimension;
    const float output_scale = 1.0F / std::sqrt(static_cast<float>(dimension));

    auto& pool = CpuThreadPool::instance();
    pool.parallel_for(heads, 1U, [&](std::size_t begin, std::size_t end) {
        std::vector<float> q_head(dimension), k_head(dimension), v_head(dimension);
        std::vector<float> scaled_key(dimension), delta(dimension);
        for (std::size_t head = begin; head < end; ++head) {
            float* matrix = state.values.data() + head * matrix_size;
            for (std::size_t token = 0; token < batch_size; ++token) {
                for (std::size_t feature = 0; feature < dimension; ++feature) {
                    const std::size_t source = (head * dimension + feature) * batch_size + token;
                    q_head[feature] = q[source];
                    k_head[feature] = k[source];
                    v_head[feature] = v[source];
                }

                const float decay = decays[head * batch_size + token];
                const float beta_value = beta[head * batch_size + token];
                const __m256 decay_factor = _mm256_set1_ps(decay);
                std::size_t row = 0;
                for (; row + 7U < dimension; row += 8U) {
                    _mm256_storeu_ps(
                        scaled_key.data() + row,
                        _mm256_mul_ps(
                            _mm256_loadu_ps(k_head.data() + row), decay_factor));
                }
                for (; row < dimension; ++row) {
                    scaled_key[row] = k_head[row] * decay;
                }

                for (std::size_t column = 0; column < dimension; ++column) {
                    const float* state_column = matrix + column * dimension;
                    const float predicted = dot_product_avx2(
                        state_column, scaled_key.data(), dimension);
                    delta[column] = (v_head[column] - predicted) * beta_value;
                }

                for (std::size_t column = 0; column < dimension; ++column) {
                    float* state_column = matrix + column * dimension;
                    output[(head * dimension + column) * batch_size + token] =
                        update_state_column_and_dot(
                            state_column, k_head.data(), q_head.data(),
                            dimension, decay, delta[column]) * output_scale;
                }
            }
        }
    });
}

void qwen35_ssm_conv_prefill_f32_avx2_unchecked(
    std::span<const float> input,
    std::span<const float> packed_kernel_weights,
    std::size_t batch_size,
    Qwen35ConvState& state,
    std::span<float> output,
    bool apply_silu) {
    constexpr std::size_t history_size = 3U;
    constexpr std::size_t token_tile = 8U;
    const std::size_t channels = state.channels;
    const bool in_place = input.data() == output.data();

    auto& pool = CpuThreadPool::instance();
    pool.parallel_for(channels, 32U, [&](std::size_t begin, std::size_t end) {
        for (std::size_t channel = begin; channel < end; ++channel) {
            float carry[history_size] = {
                state.values[channel],
                state.values[channels + channel],
                state.values[2U * channels + channel]
            };
            const float* weights = packed_kernel_weights.data() + channel;
            const float weight0 = weights[0U * channels];
            const float weight1 = weights[1U * channels];
            const float weight2 = weights[2U * channels];
            const float weight3 = weights[3U * channels];
            const std::size_t offset = channel * batch_size;

            if (in_place) {
                // Three prior inputs plus the next eight raw samples form an
                // 11-float window. Copy the next tile before writing outputs,
                // then retain its last three raw values for the next tile.
                alignas(32) float rolling[history_size + token_tile];
                const __m256 w0 = _mm256_set1_ps(weight0);
                const __m256 w1 = _mm256_set1_ps(weight1);
                const __m256 w2 = _mm256_set1_ps(weight2);
                const __m256 w3 = _mm256_set1_ps(weight3);
                for (std::size_t token = 0; token + token_tile <= batch_size;
                     token += token_tile) {
                    rolling[0] = carry[0];
                    rolling[1] = carry[1];
                    rolling[2] = carry[2];
                    for (std::size_t i = 0; i < token_tile; ++i) {
                        rolling[history_size + i] = input[offset + token + i];
                    }

                    const __m256 x0 = _mm256_loadu_ps(rolling + 0U);
                    const __m256 x1 = _mm256_loadu_ps(rolling + 1U);
                    const __m256 x2 = _mm256_loadu_ps(rolling + 2U);
                    const __m256 x3 = _mm256_loadu_ps(rolling + 3U);
                    __m256 sum = _mm256_mul_ps(x0, w0);
                    sum = _mm256_fmadd_ps(x1, w1, sum);
                    sum = _mm256_fmadd_ps(x2, w2, sum);
                    sum = _mm256_fmadd_ps(x3, w3, sum);
                    if (apply_silu) sum = _mm256_mul_ps(sum, sigmoid_approx_ps(sum));
                    _mm256_storeu_ps(output.data() + offset + token, sum);

                    carry[0] = rolling[history_size + 5U];
                    carry[1] = rolling[history_size + 6U];
                    carry[2] = rolling[history_size + 7U];
                }

                // Scalar tail, reading each raw input before overwriting it.
                const std::size_t tail_start = (batch_size / token_tile) * token_tile;
                for (std::size_t token = tail_start; token < batch_size; ++token) {
                    const float current = input[offset + token];
                    float sum = 0.0F;
                    sum += carry[0] * weight0;
                    sum += carry[1] * weight1;
                    sum += carry[2] * weight2;
                    sum += current * weight3;
                    output[offset + token] = apply_silu ? silu_scalar(sum) : sum;
                    carry[0] = carry[1];
                    carry[1] = carry[2];
                    carry[2] = current;
                }
            } else {
                // Out-of-place path: the original input remains available for
                // shifted AVX2 windows across all prompt tokens.
                const std::size_t prefix_tokens = std::min(batch_size, history_size);
                for (std::size_t token = 0; token < prefix_tokens; ++token) {
                    const float tap0 = carry[token];
                    const float tap1 = token + 1U < history_size
                        ? carry[token + 1U] : input[offset + token - 2U];
                    const float tap2 = token + 2U < history_size
                        ? carry[token + 2U] : input[offset + token - 1U];
                    float sum = 0.0F;
                    sum += tap0 * weight0;
                    sum += tap1 * weight1;
                    sum += tap2 * weight2;
                    sum += input[offset + token] * weight3;
                    output[offset + token] = apply_silu ? silu_scalar(sum) : sum;
                }

                std::size_t token = history_size;
                const __m256 w0 = _mm256_set1_ps(weight0);
                const __m256 w1 = _mm256_set1_ps(weight1);
                const __m256 w2 = _mm256_set1_ps(weight2);
                const __m256 w3 = _mm256_set1_ps(weight3);
                for (; token + 7U < batch_size; token += token_tile) {
                    const __m256 x0 = _mm256_loadu_ps(input.data() + offset + token - 3U);
                    const __m256 x1 = _mm256_loadu_ps(input.data() + offset + token - 2U);
                    const __m256 x2 = _mm256_loadu_ps(input.data() + offset + token - 1U);
                    const __m256 x3 = _mm256_loadu_ps(input.data() + offset + token);
                    __m256 sum = _mm256_mul_ps(x0, w0);
                    sum = _mm256_fmadd_ps(x1, w1, sum);
                    sum = _mm256_fmadd_ps(x2, w2, sum);
                    sum = _mm256_fmadd_ps(x3, w3, sum);
                    if (apply_silu) sum = _mm256_mul_ps(sum, sigmoid_approx_ps(sum));
                    _mm256_storeu_ps(output.data() + offset + token, sum);
                }
                for (; token < batch_size; ++token) {
                    float sum = 0.0F;
                    sum += input[offset + token - 3U] * weight0;
                    sum += input[offset + token - 2U] * weight1;
                    sum += input[offset + token - 1U] * weight2;
                    sum += input[offset + token] * weight3;
                    output[offset + token] = apply_silu ? silu_scalar(sum) : sum;
                }

                const std::size_t saved_count = std::min(batch_size, history_size);
                const std::size_t input_start = batch_size - saved_count;
                float input_tail[history_size]{};
                for (std::size_t i = 0; i < saved_count; ++i) {
                    input_tail[history_size - saved_count + i] =
                        input[offset + input_start + i];
                }
                const std::size_t retained_old = history_size - saved_count;
                for (std::size_t row = 0; row < history_size; ++row) {
                    carry[row] =
                        row < retained_old ? carry[row + saved_count] : input_tail[row];
                }
            }

            for (std::size_t row = 0; row < history_size; ++row) {
                state.values[row * channels + channel] = carry[row];
            }
        }
    });
}

void qwen35_ssm_conv_step_f32_avx2_unchecked(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    Qwen35ConvState& state,
    std::span<float> output) {
    const std::size_t channels = state.channels;
    const std::size_t kernel_size = state.kernel_size;
    std::size_t channel = 0;

    // History, input, and cached convolution weights are all tap-major
    // / channel-contiguous. Each eight-channel tap is now a single vector
    // load rather than a gather from the channel-major GGUF tensor.
    for (; channel + 7U < channels; channel += 8U) {
        __m256 sum = _mm256_setzero_ps();

        for (std::size_t tap = 0; tap < kernel_size; ++tap) {
            const float* activation = tap + 1U == kernel_size
                ? input.data() + channel
                : state.values.data() + tap * channels + channel;
            const float* tap_weights = kernel_weights.data() + tap * channels + channel;
            const __m256 x = _mm256_loadu_ps(activation);
            const __m256 weights = _mm256_loadu_ps(tap_weights);
            sum = _mm256_fmadd_ps(x, weights, sum);
        }
        _mm256_storeu_ps(output.data() + channel, sum);
    }

    // Scalar tail for a channel count that is not a multiple of eight.
    for (; channel < channels; ++channel) {
        float sum = 0.0F;
        for (std::size_t tap = 0; tap + 1U < kernel_size; ++tap) {
            sum += state.values[tap * channels + channel]
                * kernel_weights[tap * channels + channel];
        }
        sum += input[channel]
            * kernel_weights[(kernel_size - 1U) * channels + channel];
        output[channel] = sum;
    }

    if (kernel_size > 2U) {
        std::move(state.values.begin() + static_cast<std::ptrdiff_t>(channels),
                  state.values.end(), state.values.begin());
    }
    const auto last_offset = (kernel_size - 2U) * channels;
    std::copy(input.begin(), input.end(),
              state.values.begin() + static_cast<std::ptrdiff_t>(last_offset));
}


void qwen35_ssm_conv_silu_step_f32_avx2_unchecked(
    std::span<const float> input,
    std::span<const float> packed_kernel_weights,
    Qwen35ConvState& state,
    std::span<float> output) {
    constexpr std::size_t channels_per_vector = 8U;
    constexpr std::size_t groups_per_chunk = 8U;
    const std::size_t channels = state.channels;
    if (state.kernel_size != 4U || channels == 0U
        || channels % channels_per_vector != 0U
        || input.size() != channels || output.size() != channels
        || state.values.size() != channels * 3U
        || packed_kernel_weights.size() != channels * 4U) {
        throw std::invalid_argument(
            "Parallel AVX2 convolution+SiLU dimensions are invalid.");
    }

    const std::size_t groups = channels / channels_per_vector;
    auto& pool = CpuThreadPool::instance();
    pool.parallel_for(groups, groups_per_chunk,
        [&](std::size_t begin, std::size_t end) {
            for (std::size_t group = begin; group < end; ++group) {
                const std::size_t channel = group * channels_per_vector;
                const __m256 previous0 = _mm256_loadu_ps(
                    state.values.data() + channel);
                const __m256 previous1 = _mm256_loadu_ps(
                    state.values.data() + channels + channel);
                const __m256 previous2 = _mm256_loadu_ps(
                    state.values.data() + 2U * channels + channel);
                const __m256 current = _mm256_loadu_ps(input.data() + channel);
                const __m256 weight0 = _mm256_loadu_ps(
                    packed_kernel_weights.data() + channel);
                const __m256 weight1 = _mm256_loadu_ps(
                    packed_kernel_weights.data() + channels + channel);
                const __m256 weight2 = _mm256_loadu_ps(
                    packed_kernel_weights.data() + 2U * channels + channel);
                const __m256 weight3 = _mm256_loadu_ps(
                    packed_kernel_weights.data() + 3U * channels + channel);

                __m256 convolved = _mm256_mul_ps(previous0, weight0);
                convolved = _mm256_fmadd_ps(previous1, weight1, convolved);
                convolved = _mm256_fmadd_ps(previous2, weight2, convolved);
                convolved = _mm256_fmadd_ps(current, weight3, convolved);
                const __m256 activated = _mm256_mul_ps(
                    convolved, sigmoid_approx_ps(convolved));
                _mm256_storeu_ps(output.data() + channel, activated);

                // Preserve raw QKV values in chronological three-tap history.
                _mm256_storeu_ps(state.values.data() + channel, previous1);
                _mm256_storeu_ps(
                    state.values.data() + channels + channel, previous2);
                _mm256_storeu_ps(
                    state.values.data() + 2U * channels + channel, current);
            }
        });
}

} // namespace inference
