#include "inference/cpu/qwen35_recurrent.hpp"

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

float scaled_dot_product_avx2(
    const float* left,
    const float* right,
    std::size_t count,
    float scale) noexcept {
    const __m256 factor = _mm256_set1_ps(scale);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    std::size_t index = 0;

    for (; index + 31U < count; index += 32U) {
        const __m256 l0 = _mm256_mul_ps(_mm256_loadu_ps(left + index), factor);
        const __m256 l1 = _mm256_mul_ps(_mm256_loadu_ps(left + index + 8U), factor);
        const __m256 l2 = _mm256_mul_ps(_mm256_loadu_ps(left + index + 16U), factor);
        const __m256 l3 = _mm256_mul_ps(_mm256_loadu_ps(left + index + 24U), factor);
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(l0, _mm256_loadu_ps(right + index)));
        sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(l1, _mm256_loadu_ps(right + index + 8U)));
        sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(l2, _mm256_loadu_ps(right + index + 16U)));
        sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(l3, _mm256_loadu_ps(right + index + 24U)));
    }
    for (; index + 7U < count; index += 8U) {
        const __m256 left_scaled = _mm256_mul_ps(
            _mm256_loadu_ps(left + index), factor);
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(
            left_scaled, _mm256_loadu_ps(right + index)));
    }

    const __m256 total = _mm256_add_ps(
        _mm256_add_ps(sum0, sum1),
        _mm256_add_ps(sum2, sum3));
    float result = horizontal_sum(total);
    for (; index < count; ++index) {
        const float scaled = left[index] * scale;
        result += scaled * right[index];
    }
    return result;
}

float dot_product_avx2(
    const float* left, const float* right, std::size_t count) noexcept {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    std::size_t index = 0;

    for (; index + 31U < count; index += 32U) {
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(
            _mm256_loadu_ps(left + index),
            _mm256_loadu_ps(right + index)));
        sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(
            _mm256_loadu_ps(left + index + 8U),
            _mm256_loadu_ps(right + index + 8U)));
        sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(
            _mm256_loadu_ps(left + index + 16U),
            _mm256_loadu_ps(right + index + 16U)));
        sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(
            _mm256_loadu_ps(left + index + 24U),
            _mm256_loadu_ps(right + index + 24U)));
    }
    for (; index + 7U < count; index += 8U) {
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(
            _mm256_loadu_ps(left + index),
            _mm256_loadu_ps(right + index)));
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

void update_state_column(
    float* state_column,
    const float* key,
    std::size_t count,
    float decay,
    float amount) noexcept {
    const __m256 decay_factor = _mm256_set1_ps(decay);
    const __m256 update_factor = _mm256_set1_ps(amount);
    std::size_t index = 0;
    for (; index + 7U < count; index += 8U) {
        const __m256 state = _mm256_loadu_ps(state_column + index);
        const __m256 key_values = _mm256_loadu_ps(key + index);
        const __m256 decayed = _mm256_mul_ps(state, decay_factor);
        const __m256 update = _mm256_mul_ps(key_values, update_factor);
        _mm256_storeu_ps(state_column + index, _mm256_add_ps(decayed, update));
    }
    for (; index < count; ++index) {
        const float decayed = state_column[index] * decay;
        const float update = key[index] * amount;
        state_column[index] = decayed + update;
    }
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
        for (std::size_t column = 0; column < dimension; ++column) {
            const float* state_column = matrix + column * dimension;
            const float predicted = scaled_dot_product_avx2(
                state_column, k_head, dimension, decay);
            delta[column] = (v_head[column] - predicted) * beta[head];
        }

        for (std::size_t column = 0; column < dimension; ++column) {
            float* state_column = matrix + column * dimension;
            update_state_column(state_column, k_head, dimension, decay, delta[column]);
        }

        for (std::size_t column = 0; column < dimension; ++column) {
            const float* state_column = matrix + column * dimension;
            out_head[column] = dot_product_avx2(
                state_column, q_head, dimension) * output_scale;
        }
    }
}


void qwen35_ssm_conv_step_f32_avx2_unchecked(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    Qwen35ConvState& state,
    std::span<float> output) {
    const std::size_t channels = state.channels;
    const std::size_t kernel_size = state.kernel_size;
    std::size_t channel = 0;

    // History and input are channel-contiguous. GGUF convolution weights
    // are channel-major with a short tap stride, so gather eight channels
    // of each tap and accumulate taps in the same order as the scalar path.
    const __m256i channel_offsets = _mm256_setr_epi32(
        0, 1, 2, 3, 4, 5, 6, 7);
    for (; channel + 7U < channels; channel += 8U) {
        const __m256i weight_offsets = _mm256_add_epi32(
            _mm256_set1_epi32(static_cast<int>(channel * kernel_size)),
            _mm256_mullo_epi32(
                channel_offsets, _mm256_set1_epi32(static_cast<int>(kernel_size))));
        __m256 sum = _mm256_setzero_ps();

        for (std::size_t tap = 0; tap < kernel_size; ++tap) {
            const float* activation = tap + 1U == kernel_size
                ? input.data() + channel
                : state.values.data() + tap * channels + channel;
            const __m256 x = _mm256_loadu_ps(activation);
            const __m256i offsets = _mm256_add_epi32(
                weight_offsets, _mm256_set1_epi32(static_cast<int>(tap)));
            const __m256 weights = _mm256_i32gather_ps(
                kernel_weights.data(), offsets, static_cast<int>(sizeof(float)));
            sum = _mm256_add_ps(sum, _mm256_mul_ps(x, weights));
        }
        _mm256_storeu_ps(output.data() + channel, sum);
    }

    // Scalar tail for a channel count that is not a multiple of eight.
    for (; channel < channels; ++channel) {
        float sum = 0.0F;
        for (std::size_t tap = 0; tap + 1U < kernel_size; ++tap) {
            sum += state.values[tap * channels + channel]
                * kernel_weights[channel * kernel_size + tap];
        }
        sum += input[channel]
            * kernel_weights[channel * kernel_size + kernel_size - 1U];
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
