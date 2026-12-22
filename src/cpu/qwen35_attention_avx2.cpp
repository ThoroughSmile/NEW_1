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

void qwen35_attention_dot_pair_f32_avx2(
    std::span<const float> query,
    std::span<const float> key0,
    std::span<const float> key1,
    float& score0,
    float& score1) {
    if (query.size() != key0.size() || query.size() != key1.size()) {
        throw std::invalid_argument("Attention paired AVX2 dot spans have different sizes.");
    }

    __m256 sum0_0 = _mm256_setzero_ps();
    __m256 sum0_1 = _mm256_setzero_ps();
    __m256 sum0_2 = _mm256_setzero_ps();
    __m256 sum0_3 = _mm256_setzero_ps();
    __m256 sum1_0 = _mm256_setzero_ps();
    __m256 sum1_1 = _mm256_setzero_ps();
    __m256 sum1_2 = _mm256_setzero_ps();
    __m256 sum1_3 = _mm256_setzero_ps();
    std::size_t index = 0U;

    for (; index + 31U < query.size(); index += 32U) {
        const __m256 q0 = _mm256_loadu_ps(query.data() + index);
        const __m256 q1 = _mm256_loadu_ps(query.data() + index + 8U);
        const __m256 q2 = _mm256_loadu_ps(query.data() + index + 16U);
        const __m256 q3 = _mm256_loadu_ps(query.data() + index + 24U);

        // Consume each key vector immediately. This keeps the eight accumulators
        // and four shared query vectors live without eight extra key registers.
        __m256 k = _mm256_loadu_ps(key0.data() + index + 0U);
        sum0_0 = _mm256_fmadd_ps(q0, k, sum0_0);
        k = _mm256_loadu_ps(key0.data() + index + 8U);
        sum0_1 = _mm256_fmadd_ps(q1, k, sum0_1);
        k = _mm256_loadu_ps(key0.data() + index + 16U);
        sum0_2 = _mm256_fmadd_ps(q2, k, sum0_2);
        k = _mm256_loadu_ps(key0.data() + index + 24U);
        sum0_3 = _mm256_fmadd_ps(q3, k, sum0_3);

        k = _mm256_loadu_ps(key1.data() + index + 0U);
        sum1_0 = _mm256_fmadd_ps(q0, k, sum1_0);
        k = _mm256_loadu_ps(key1.data() + index + 8U);
        sum1_1 = _mm256_fmadd_ps(q1, k, sum1_1);
        k = _mm256_loadu_ps(key1.data() + index + 16U);
        sum1_2 = _mm256_fmadd_ps(q2, k, sum1_2);
        k = _mm256_loadu_ps(key1.data() + index + 24U);
        sum1_3 = _mm256_fmadd_ps(q3, k, sum1_3);
    }

    const auto horizontal = [](
        __m256 a, __m256 b, __m256 c, __m256 d) noexcept {
        const __m256 sum = _mm256_add_ps(
            _mm256_add_ps(a, b), _mm256_add_ps(c, d));
        __m128 lower = _mm_add_ps(
            _mm256_castps256_ps128(sum),
            _mm256_extractf128_ps(sum, 1));
        lower = _mm_add_ps(lower, _mm_movehl_ps(lower, lower));
        lower = _mm_add_ss(lower, _mm_movehdup_ps(lower));
        return _mm_cvtss_f32(lower);
    };

    score0 = horizontal(sum0_0, sum0_1, sum0_2, sum0_3);
    score1 = horizontal(sum1_0, sum1_1, sum1_2, sum1_3);
    for (; index < query.size(); ++index) {
        score0 = std::fma(query[index], key0[index], score0);
        score1 = std::fma(query[index], key1[index], score1);
    }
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
