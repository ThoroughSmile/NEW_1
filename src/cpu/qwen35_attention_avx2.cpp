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

void qwen35_attention_dot4_f32_avx2(
    const std::array<std::span<const float>, 4>& queries,
    std::span<const float> key,
    std::array<float, 4>& scores) {
    for (const auto query : queries) {
        if (query.size() != key.size()) {
            throw std::invalid_argument("Grouped attention AVX2 query/key sizes differ.");
        }
    }

    std::array<std::array<__m256, 2>, 4> sums;
    for (auto& head : sums) {
        head[0] = _mm256_setzero_ps();
        head[1] = _mm256_setzero_ps();
    }
    std::size_t index = 0;
    for (; index + 7U < key.size(); index += 8U) {
        const __m256 key_values = _mm256_loadu_ps(key.data() + index);
        const std::size_t accumulator = (index / 8U) & 1U;
        for (std::size_t head = 0; head < 4U; ++head) {
            sums[head][accumulator] = _mm256_fmadd_ps(
                _mm256_loadu_ps(queries[head].data() + index),
                key_values, sums[head][accumulator]);
        }
    }

    for (std::size_t head = 0; head < 4U; ++head) {
        const __m256 total = _mm256_add_ps(sums[head][0], sums[head][1]);
        const __m128 low = _mm256_castps256_ps128(total);
        const __m128 high = _mm256_extractf128_ps(total, 1);
        __m128 reduced = _mm_add_ps(low, high);
        reduced = _mm_add_ps(reduced, _mm_movehl_ps(reduced, reduced));
        reduced = _mm_add_ss(reduced, _mm_movehdup_ps(reduced));
        float result = _mm_cvtss_f32(reduced);
        for (std::size_t tail = index; tail < key.size(); ++tail) {
            result = std::fma(
                queries[head][tail], key[tail], result);
        }
        scores[head] = result;
    }
}

void qwen35_attention_weighted_accumulate4_f32_avx2(
    const std::array<std::span<float>, 4>& outputs,
    std::span<const float> value,
    const std::array<float, 4>& probabilities) {
    for (const auto output : outputs) {
        if (output.size() != value.size()) {
            throw std::invalid_argument(
                "Grouped attention AVX2 output/value sizes differ.");
        }
    }
    const std::array<__m256, 4> weights{
        _mm256_set1_ps(probabilities[0]), _mm256_set1_ps(probabilities[1]),
        _mm256_set1_ps(probabilities[2]), _mm256_set1_ps(probabilities[3])};
    std::size_t index = 0;
    for (; index + 7U < value.size(); index += 8U) {
        const __m256 values = _mm256_loadu_ps(value.data() + index);
        for (std::size_t head = 0; head < 4U; ++head) {
            const __m256 previous = _mm256_loadu_ps(outputs[head].data() + index);
            _mm256_storeu_ps(
                outputs[head].data() + index,
                _mm256_fmadd_ps(weights[head], values, previous));
        }
    }
    for (; index < value.size(); ++index) {
        for (std::size_t head = 0; head < 4U; ++head) {
            outputs[head][index] = std::fma(
                probabilities[head], value[index], outputs[head][index]);
        }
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
