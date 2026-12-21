#include "inference/cpu/qwen35_recurrent.hpp"

#include <cmath>
#include <immintrin.h>
#include <stdexcept>
#include <vector>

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

void multiply_state(
    float* matrix, std::size_t count, float amount) noexcept {
    const __m256 factor = _mm256_set1_ps(amount);
    std::size_t index = 0;
    for (; index + 7U < count; index += 8U) {
        const __m256 values = _mm256_loadu_ps(matrix + index);
        _mm256_storeu_ps(matrix + index, _mm256_mul_ps(values, factor));
    }
    for (; index < count; ++index) matrix[index] *= amount;
}

void update_state_column(
    float* state_column,
    const float* key,
    std::size_t count,
    float amount) noexcept {
    const __m256 factor = _mm256_set1_ps(amount);
    std::size_t index = 0;
    for (; index + 7U < count; index += 8U) {
        const __m256 state = _mm256_loadu_ps(state_column + index);
        const __m256 key_values = _mm256_loadu_ps(key + index);
        const __m256 update = _mm256_mul_ps(key_values, factor);
        _mm256_storeu_ps(state_column + index, _mm256_add_ps(state, update));
    }
    for (; index < count; ++index) {
        state_column[index] += key[index] * amount;
    }
}

} // namespace

void qwen35_gated_delta_step_f32_avx2_unchecked(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> gate,
    std::span<const float> beta,
    Qwen35GatedDeltaState& state,
    std::span<float> output) {
    const std::size_t heads = state.heads;
    const std::size_t dimension = state.dimension;
    const std::size_t matrix_size = dimension * dimension;
    const float output_scale = 1.0F / std::sqrt(static_cast<float>(dimension));

    // Validate every decay before mutating recurrent state.
    std::vector<float> decays(heads);
    for (std::size_t head = 0; head < heads; ++head) {
        decays[head] = std::exp(gate[head]);
        if (!std::isfinite(decays[head])) {
            throw std::invalid_argument("GDN gate produces a non-finite state decay.");
        }
    }

    std::vector<float> delta(dimension);
    for (std::size_t head = 0; head < heads; ++head) {
        float* matrix = state.values.data() + head * matrix_size;
        const float* q_head = q.data() + head * dimension;
        const float* k_head = k.data() + head * dimension;
        const float* v_head = v.data() + head * dimension;
        float* out_head = output.data() + head * dimension;

        multiply_state(matrix, matrix_size, decays[head]);

        for (std::size_t column = 0; column < dimension; ++column) {
            const float* state_column = matrix + column * dimension;
            const float predicted = dot_product_avx2(state_column, k_head, dimension);
            delta[column] = (v_head[column] - predicted) * beta[head];
        }

        for (std::size_t column = 0; column < dimension; ++column) {
            float* state_column = matrix + column * dimension;
            update_state_column(state_column, k_head, dimension, delta[column]);
        }

        for (std::size_t column = 0; column < dimension; ++column) {
            const float* state_column = matrix + column * dimension;
            out_head[column] = dot_product_avx2(
                state_column, q_head, dimension) * output_scale;
        }
    }
}

} // namespace inference
