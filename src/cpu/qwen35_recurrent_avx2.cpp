#include "inference/cpu/qwen35_recurrent.hpp"

#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <limits>

namespace inference {
namespace {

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
// (MIT; THIRD_PARTY_LICENSES/qwen35-cpu-MIT.txt). NEW_1 stores recurrent
// state as [head][key-column][value-row], so eight value rows are contiguous
// for each key column and need no source-engine state-tile transpose.
inline __m256 sum_eight_chains_avx2(const __m256 sums[8]) noexcept {
    const __m256 a = _mm256_add_ps(sums[0], sums[4]);
    const __m256 b = _mm256_add_ps(sums[1], sums[5]);
    const __m256 c = _mm256_add_ps(sums[2], sums[6]);
    const __m256 d = _mm256_add_ps(sums[3], sums[7]);
    return _mm256_add_ps(_mm256_add_ps(a, c), _mm256_add_ps(b, d));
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
    const float output_scale = 1.0F / std::sqrt(static_cast<float>(dimension));

    const auto& decays = state.decay_scratch;
    auto& delta = state.delta_scratch;
    for (std::size_t head = 0; head < heads; ++head) {
        float* matrix = state.values.data() + head * matrix_size;
        const float* q_head = q.data() + head * dimension;
        const float* k_head = k.data() + head * dimension;
        const float* v_head = v.data() + head * dimension;
        float* out_head = output.data() + head * dimension;

        const float decay = decays[head];

        // The decay factor is constant for all 128 state columns in this
        // head. Pre-scale the key once, then reuse it for every state-column
        // dot product instead of multiplying every state value by decay.
        float* scaled_key = state.scaled_key_scratch.data();
        const __m256 decay_factor = _mm256_set1_ps(decay);
        std::size_t scaled_index = 0;
        for (; scaled_index + 7U < dimension; scaled_index += 8U) {
            const __m256 key_values = _mm256_loadu_ps(k_head + scaled_index);
            _mm256_storeu_ps(
                scaled_key + scaled_index,
                _mm256_mul_ps(key_values, decay_factor));
        }
        for (; scaled_index < dimension; ++scaled_index) {
            scaled_key[scaled_index] = k_head[scaled_index] * decay;
        }

        for (std::size_t column = 0; column < dimension; ++column) {
            const float* state_column = matrix + column * dimension;
            const float predicted = dot_product_avx2(
                state_column, scaled_key, dimension);
            delta[column] = (v_head[column] - predicted) * beta[head];
        }

        for (std::size_t column = 0; column < dimension; ++column) {
            float* state_column = matrix + column * dimension;
            out_head[column] = update_state_column_and_dot(
                state_column, k_head, q_head, dimension, decay, delta[column])
                * output_scale;
        }
    }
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
    // Eight value rows are updated together for the common 128-wide Qwen3.5
    // linear-attention state. This shares Q/K broadcasts across the row tile,
    // keeps state vectors contiguous, and fuses the update with Q projection.
    if (state.dimension == 128U && batch_size >= 32U) {
        constexpr std::size_t dimension = 128U;
        constexpr float output_scale = 0.08838834764831845F; // 1 / sqrt(128)
        const std::size_t heads = state.heads;
        const std::size_t matrix_size = dimension * dimension;
        auto& pool = CpuThreadPool::instance();
        pool.parallel_for(heads, 1U, [&](std::size_t begin, std::size_t end) {
            alignas(32) float q_head[dimension];
            alignas(32) float k_head[dimension];
            alignas(32) float v_head[dimension];
            alignas(32) float output_lanes[8];
            const __m256 scale_vector = _mm256_set1_ps(output_scale);
            for (std::size_t head = begin; head < end; ++head) {
                float* matrix = state.values.data() + head * matrix_size;
                for (std::size_t token = 0; token < batch_size; ++token) {
                    for (std::size_t feature = 0; feature < dimension; ++feature) {
                        const std::size_t source =
                            (head * dimension + feature) * batch_size + token;
                        q_head[feature] = q[source];
                        k_head[feature] = k[source];
                        v_head[feature] = v[source];
                    }

                    const float decay = decays[head * batch_size + token];
                    const float beta_value = beta[head * batch_size + token];
                    const __m256 decay_vector = _mm256_set1_ps(decay);
                    const __m256 beta_vector = _mm256_set1_ps(beta_value);

                    for (std::size_t value_row = 0; value_row < dimension; value_row += 8U) {
                        __m256 key_sums[8];
                        __m256 query_sums[8];
                        for (std::size_t chain = 0; chain < 8U; ++chain) {
                            key_sums[chain] = _mm256_setzero_ps();
                            query_sums[chain] = _mm256_setzero_ps();
                        }

                        // Predict all eight value rows, keeping eight
                        // independent chains to hide FMA dependency latency.
                        for (std::size_t column = 0; column < dimension; column += 8U) {
                            for (std::size_t chain = 0; chain < 8U; ++chain) {
                                const std::size_t key_column = column + chain;
                                const __m256 state_values = _mm256_loadu_ps(
                                    matrix + key_column * dimension + value_row);
                                const __m256 decayed = _mm256_mul_ps(state_values, decay_vector);
                                key_sums[chain] = _mm256_fmadd_ps(
                                    decayed, _mm256_set1_ps(k_head[key_column]),
                                    key_sums[chain]);
                            }
                        }

                        const __m256 targets = _mm256_loadu_ps(v_head + value_row);
                        const __m256 deltas = _mm256_mul_ps(
                            _mm256_sub_ps(targets, sum_eight_chains_avx2(key_sums)),
                            beta_vector);

                        // Update each state element once and consume the
                        // updated value in its query dot product immediately.
                        for (std::size_t column = 0; column < dimension; column += 8U) {
                            for (std::size_t chain = 0; chain < 8U; ++chain) {
                                const std::size_t key_column = column + chain;
                                float* state_values =
                                    matrix + key_column * dimension + value_row;
                                const __m256 original = _mm256_loadu_ps(state_values);
                                const __m256 decayed = _mm256_mul_ps(original, decay_vector);
                                const __m256 updated = _mm256_fmadd_ps(
                                    deltas, _mm256_set1_ps(k_head[key_column]), decayed);
                                _mm256_storeu_ps(state_values, updated);
                                query_sums[chain] = _mm256_fmadd_ps(
                                    updated, _mm256_set1_ps(q_head[key_column]),
                                    query_sums[chain]);
                            }
                        }

                        _mm256_store_ps(
                            output_lanes,
                            _mm256_mul_ps(sum_eight_chains_avx2(query_sums), scale_vector));
                        for (std::size_t lane = 0; lane < 8U; ++lane) {
                            output[(head * dimension + value_row + lane) * batch_size + token] =
                                output_lanes[lane];
                        }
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

} // namespace inference
