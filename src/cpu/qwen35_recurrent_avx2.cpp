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

    // Share each Q/K vector load across four independent value-state rows.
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

    // One state read/update/write pass also produces S_new @ q.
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
                _mm256_set1_ps(deltas[row]),
                k_values,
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
    const std::size_t tiles_per_head = dimension / 4U;
    const float output_scale = 1.0F / std::sqrt(static_cast<float>(dimension));
    const auto& decays = state.decay_scratch;

    // Match IK's decode structure: schedule independent four-value-row tiles,
    // reuse each Q/K vector load across the four rows, and fuse state writeback
    // with the output dot product. The caller only dispatches AVX2 for key
    // dimensions that are multiples of eight, so every tile is complete.
    auto& pool = CpuThreadPool::instance();
    pool.parallel_for(heads * tiles_per_head, 1U,
        [&](std::size_t begin, std::size_t end) {
            for (std::size_t task = begin; task < end; ++task) {
                const std::size_t head = task / tiles_per_head;
                const std::size_t tile = task % tiles_per_head;
                const std::size_t value_start = tile * 4U;
                float* state_rows = state.values.data()
                    + head * matrix_size + value_start * dimension;
                const float* q_head = q.data() + head * dimension;
                const float* k_head = k.data() + head * dimension;
                const float* v_rows = v.data() + head * dimension + value_start;
                float* output_rows = output.data() + head * dimension + value_start;

                update_value_rows_avx2<4>(
                    state_rows, q_head, k_head, v_rows,
                    decays[head], beta[head], output_rows,
                    dimension, output_scale);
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
