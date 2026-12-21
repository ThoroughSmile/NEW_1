#include "inference/cpu/qwen35_attention.hpp"

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <stdexcept>

namespace inference {

float qwen35_attention_dot_f32_avx2(
    std::span<const float> query,
    std::span<const float> key) {
    if (query.size() != key.size()) {
        throw std::invalid_argument("Attention dot-product spans have different sizes.");
    }
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    std::size_t index = 0;
    for (; index + 31U < query.size(); index += 32U) {
        const __m256 q0 = _mm256_loadu_ps(query.data() + index);
        const __m256 q1 = _mm256_loadu_ps(query.data() + index + 8U);
        const __m256 q2 = _mm256_loadu_ps(query.data() + index + 16U);
        const __m256 q3 = _mm256_loadu_ps(query.data() + index + 24U);
        const __m256 k0 = _mm256_loadu_ps(key.data() + index);
        const __m256 k1 = _mm256_loadu_ps(key.data() + index + 8U);
        const __m256 k2 = _mm256_loadu_ps(key.data() + index + 16U);
        const __m256 k3 = _mm256_loadu_ps(key.data() + index + 24U);
        sum0 = _mm256_fmadd_ps(q0, k0, sum0);
        sum1 = _mm256_fmadd_ps(q1, k1, sum1);
        sum2 = _mm256_fmadd_ps(q2, k2, sum2);
        sum3 = _mm256_fmadd_ps(q3, k3, sum3);
    }
    __m256 sum = _mm256_add_ps(
        _mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    __m128 lower = _mm_add_ps(
        _mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    lower = _mm_add_ps(lower, _mm_movehl_ps(lower, lower));
    lower = _mm_add_ss(lower, _mm_movehdup_ps(lower));
    float result = _mm_cvtss_f32(lower);
    for (; index < query.size(); ++index) {
        result = std::fma(query[index], key[index], result);
    }
    return result;
}

void qwen35_attention_weighted_accumulate_f32_avx2(
    std::span<float> output,
    std::span<const float> value,
    float probability) {
    if (output.size() != value.size() || !std::isfinite(probability)) {
        throw std::invalid_argument("Attention weighted-accumulate spans or probability are invalid.");
    }
    const __m256 weight = _mm256_set1_ps(probability);
    std::size_t index = 0;
    for (; index + 7U < output.size(); index += 8U) {
        const __m256 previous = _mm256_loadu_ps(output.data() + index);
        const __m256 values = _mm256_loadu_ps(value.data() + index);
        _mm256_storeu_ps(
            output.data() + index,
            _mm256_fmadd_ps(weight, values, previous));
    }
    for (; index < output.size(); ++index) {
        output[index] = std::fma(probability, value[index], output[index]);
    }
}

} // namespace inference
