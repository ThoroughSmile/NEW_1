#include "inference/cpu/operators_f32.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cmath>
#include <cstddef>
#include <immintrin.h>
#include <stdexcept>

namespace inference {
namespace {


inline float horizontal_sum_ps(__m256 values) noexcept {
    __m128 sum = _mm_add_ps(
        _mm256_castps256_ps128(values),
        _mm256_extractf128_ps(values, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
    return _mm_cvtss_f32(sum);
}

inline __m256 sum_squares_32(
    std::span<const float> input,
    std::size_t& index) noexcept {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    for (; index + 31U < input.size(); index += 32U) {
        const __m256 x0 = _mm256_loadu_ps(input.data() + index);
        const __m256 x1 = _mm256_loadu_ps(input.data() + index + 8U);
        const __m256 x2 = _mm256_loadu_ps(input.data() + index + 16U);
        const __m256 x3 = _mm256_loadu_ps(input.data() + index + 24U);
        sum0 = _mm256_fmadd_ps(x0, x0, sum0);
        sum1 = _mm256_fmadd_ps(x1, x1, sum1);
        sum2 = _mm256_fmadd_ps(x2, x2, sum2);
        sum3 = _mm256_fmadd_ps(x3, x3, sum3);
    }
    const __m256 combined = _mm256_add_ps(
        _mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    return combined;
}

void scale_normalized_f32(
    std::span<const float> input,
    std::span<const float> weight,
    float scale,
    std::span<float> output) noexcept {
    const __m256 scale_vector = _mm256_set1_ps(scale);
    std::size_t index = 0;
    for (; index + 7U < input.size(); index += 8U) {
        const __m256 values = _mm256_loadu_ps(input.data() + index);
        const __m256 weights = weight.empty()
            ? _mm256_set1_ps(1.0F)
            : _mm256_loadu_ps(weight.data() + index);
        const __m256 normalized = _mm256_mul_ps(values, scale_vector);
        _mm256_storeu_ps(output.data() + index, _mm256_mul_ps(normalized, weights));
    }
    for (; index < input.size(); ++index) {
        const float normalized = input[index] * scale;
        output[index] = normalized * (weight.empty() ? 1.0F : weight[index]);
    }
}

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
    const __m256 adjust = _mm256_and_ps(
        _mm256_cmp_ps(rounded, fx, _CMP_GT_OQ), one);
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
    polynomial = _mm256_fmadd_ps(polynomial, square, x);
    polynomial = _mm256_add_ps(polynomial, one);

    __m256i exponent = _mm256_add_epi32(
        _mm256_cvttps_epi32(fx), _mm256_set1_epi32(127));
    exponent = _mm256_slli_epi32(exponent, 23);
    const __m256 power_of_two = _mm256_castsi256_ps(exponent);
    return _mm256_mul_ps(polynomial, power_of_two);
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
    const __m256 correction = _mm256_fnmadd_ps(denominator, inverse, two);
    inverse = _mm256_mul_ps(inverse, correction);
    const __m256 negative_result = _mm256_mul_ps(exponential, inverse);
    const __m256 positive = _mm256_cmp_ps(x, zero, _CMP_GE_OQ);
    return _mm256_blendv_ps(negative_result, inverse, positive);
}

inline float sigmoid_scalar(float value) noexcept {
    if (value >= 0.0F) {
        const float exponential = std::exp(-value);
        return 1.0F / (1.0F + exponential);
    }
    const float exponential = std::exp(value);
    return exponential / (1.0F + exponential);
}

} // namespace



void softmax_f32_avx2_fma(
    std::span<const float> input,
    float maximum,
    std::span<float> output) {
    if (input.size() != output.size() || !std::isfinite(maximum)) {
        throw std::invalid_argument("Softmax AVX2 input/output or maximum is invalid.");
    }
    const __m256 max_vector = _mm256_set1_ps(maximum);
    const __m256 negative_infinity = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    const __m256 zero = _mm256_setzero_ps();
    __m256 sum0 = zero;
    __m256 sum1 = zero;
    __m256 sum2 = zero;
    __m256 sum3 = zero;
    std::size_t index = 0;
    for (; index + 31U < input.size(); index += 32U) {
        const __m256 x0 = _mm256_loadu_ps(input.data() + index);
        const __m256 x1 = _mm256_loadu_ps(input.data() + index + 8U);
        const __m256 x2 = _mm256_loadu_ps(input.data() + index + 16U);
        const __m256 x3 = _mm256_loadu_ps(input.data() + index + 24U);
        const __m256 e0 = _mm256_blendv_ps(
            exp_approx_ps(_mm256_sub_ps(x0, max_vector)),
            zero, _mm256_cmp_ps(x0, negative_infinity, _CMP_EQ_OQ));
        const __m256 e1 = _mm256_blendv_ps(
            exp_approx_ps(_mm256_sub_ps(x1, max_vector)),
            zero, _mm256_cmp_ps(x1, negative_infinity, _CMP_EQ_OQ));
        const __m256 e2 = _mm256_blendv_ps(
            exp_approx_ps(_mm256_sub_ps(x2, max_vector)),
            zero, _mm256_cmp_ps(x2, negative_infinity, _CMP_EQ_OQ));
        const __m256 e3 = _mm256_blendv_ps(
            exp_approx_ps(_mm256_sub_ps(x3, max_vector)),
            zero, _mm256_cmp_ps(x3, negative_infinity, _CMP_EQ_OQ));
        _mm256_storeu_ps(output.data() + index, e0);
        _mm256_storeu_ps(output.data() + index + 8U, e1);
        _mm256_storeu_ps(output.data() + index + 16U, e2);
        _mm256_storeu_ps(output.data() + index + 24U, e3);
        sum0 = _mm256_add_ps(sum0, e0);
        sum1 = _mm256_add_ps(sum1, e1);
        sum2 = _mm256_add_ps(sum2, e2);
        sum3 = _mm256_add_ps(sum3, e3);
    }

    const __m256 combined = _mm256_add_ps(
        _mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    double sum = static_cast<double>(horizontal_sum_ps(combined));
    for (; index < input.size(); ++index) {
        const float value = input[index] == -std::numeric_limits<float>::infinity()
            ? 0.0F : std::exp(input[index] - maximum);
        output[index] = value;
        sum += value;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        throw std::runtime_error("SIMD softmax encountered an invalid exponential sum.");
    }

    const float inverse_sum = static_cast<float>(1.0 / sum);
    const __m256 inverse_vector = _mm256_set1_ps(inverse_sum);
    index = 0;
    for (; index + 7U < output.size(); index += 8U) {
        const __m256 values = _mm256_loadu_ps(output.data() + index);
        _mm256_storeu_ps(output.data() + index, _mm256_mul_ps(values, inverse_vector));
    }
    for (; index < output.size(); ++index) {
        output[index] *= inverse_sum;
    }
}

void rms_norm_f32_avx2_fma(
    std::span<const float> input,
    std::span<const float> weight,
    float epsilon,
    std::span<float> output) {
    if (input.size() != weight.size() || input.size() != output.size()
        || !(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("RMSNorm AVX2 input dimensions or epsilon are invalid.");
    }
    if (input.empty()) return;

    std::size_t index = 0;
    __m256 vector_sum = sum_squares_32(input, index);
    float sum_squares = horizontal_sum_ps(vector_sum);
    for (; index < input.size(); ++index) {
        sum_squares = std::fma(input[index], input[index], sum_squares);
    }
    const float mean_square = sum_squares / static_cast<float>(input.size());
    const float scale = 1.0F / std::sqrt(mean_square + epsilon);
    scale_normalized_f32(input, weight, scale, output);
}

void rms_norm_batch_feature_major_f32_avx2_fma(
    std::span<const float> input,
    std::span<const float> weight,
    std::size_t batch_size,
    float epsilon,
    std::span<float> output) {
    const std::size_t features = weight.size();
    if (batch_size == 0U || input.size() != features * batch_size
        || output.size() != input.size()
        || !(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("Batched feature-major RMSNorm AVX2 dimensions are invalid.");
    }

    constexpr std::size_t lanes = 4U;
    const __m256d epsilon_v = _mm256_set1_pd(static_cast<double>(epsilon));
    const __m256d one = _mm256_set1_pd(1.0);
    std::size_t token = 0U;

    for (; token + lanes <= batch_size; token += lanes) {
        __m256d sum0 = _mm256_setzero_pd();
        __m256d sum1 = _mm256_setzero_pd();
        __m256d sum2 = _mm256_setzero_pd();
        __m256d sum3 = _mm256_setzero_pd();
        std::size_t feature = 0U;

        for (; feature + 3U < features; feature += 4U) {
            const __m256d x0 = _mm256_cvtps_pd(
                _mm_loadu_ps(input.data() + (feature + 0U) * batch_size + token));
            const __m256d x1 = _mm256_cvtps_pd(
                _mm_loadu_ps(input.data() + (feature + 1U) * batch_size + token));
            const __m256d x2 = _mm256_cvtps_pd(
                _mm_loadu_ps(input.data() + (feature + 2U) * batch_size + token));
            const __m256d x3 = _mm256_cvtps_pd(
                _mm_loadu_ps(input.data() + (feature + 3U) * batch_size + token));
            sum0 = _mm256_fmadd_pd(x0, x0, sum0);
            sum1 = _mm256_fmadd_pd(x1, x1, sum1);
            sum2 = _mm256_fmadd_pd(x2, x2, sum2);
            sum3 = _mm256_fmadd_pd(x3, x3, sum3);
        }
        for (; feature < features; ++feature) {
            const __m256d x = _mm256_cvtps_pd(
                _mm_loadu_ps(input.data() + feature * batch_size + token));
            sum0 = _mm256_fmadd_pd(x, x, sum0);
        }

        const __m256d sum = _mm256_add_pd(
            _mm256_add_pd(sum0, sum1), _mm256_add_pd(sum2, sum3));
        const __m256d mean = _mm256_add_pd(
            _mm256_div_pd(sum, _mm256_set1_pd(static_cast<double>(features))),
            epsilon_v);
        const __m256d scale = _mm256_div_pd(one, _mm256_sqrt_pd(mean));

        for (feature = 0U; feature < features; ++feature) {
            const __m256d x = _mm256_cvtps_pd(
                _mm_loadu_ps(input.data() + feature * batch_size + token));
            const __m256d w = _mm256_set1_pd(static_cast<double>(weight[feature]));
            const __m256d y = _mm256_mul_pd(_mm256_mul_pd(x, scale), w);
            _mm_storeu_ps(
                output.data() + feature * batch_size + token,
                _mm256_cvtpd_ps(y));
        }
    }

    // Scalar tails preserve full double-precision accumulation for 1-3
    // remaining tokens. The main model batches are typically multiples of 4.
    for (; token < batch_size; ++token) {
        double sum_squares = 0.0;
        for (std::size_t feature = 0; feature < features; ++feature) {
            const float value = input[feature * batch_size + token];
            sum_squares += static_cast<double>(value) * value;
        }
        const float scale = static_cast<float>(
            1.0 / std::sqrt(sum_squares / static_cast<double>(features)
                            + static_cast<double>(epsilon)));
        for (std::size_t feature = 0; feature < features; ++feature) {
            const std::size_t index = feature * batch_size + token;
            output[index] = input[index] * scale * weight[feature];
        }
    }
}

void l2_normalize_f32_avx2_fma(
    std::span<const float> input,
    float epsilon,
    std::span<float> output) {
    if (input.size() != output.size() || !(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("L2-normalization AVX2 input dimensions or epsilon are invalid.");
    }
    if (input.empty()) return;

    std::size_t index = 0;
    __m256 vector_sum = sum_squares_32(input, index);
    float sum_squares = horizontal_sum_ps(vector_sum);
    for (; index < input.size(); ++index) {
        sum_squares = std::fma(input[index], input[index], sum_squares);
    }
    const float inverse_norm = 1.0F / std::sqrt(sum_squares + epsilon);
    scale_normalized_f32(input, {}, inverse_norm, output);
}

void silu_f32_avx2_fma(
    std::span<const float> input,
    std::span<float> output) {
    if (input.size() != output.size()) {
        throw std::invalid_argument("SiLU AVX2 input/output dimensions differ.");
    }
    std::size_t index = 0;
    for (; index + 7U < input.size(); index += 8U) {
        const __m256 values = _mm256_loadu_ps(input.data() + index);
        const __m256 activated = _mm256_mul_ps(values, sigmoid_approx_ps(values));
        _mm256_storeu_ps(output.data() + index, activated);
    }
    for (; index < input.size(); ++index) {
        output[index] = input[index] * sigmoid_scalar(input[index]);
    }
}

void sigmoid_f32_avx2_fma(
    std::span<const float> input,
    std::span<float> output) {
    if (input.size() != output.size()) {
        throw std::invalid_argument("Sigmoid AVX2 input/output dimensions differ.");
    }
    std::size_t index = 0;
    for (; index + 7U < input.size(); index += 8U) {
        const __m256 values = _mm256_loadu_ps(input.data() + index);
        _mm256_storeu_ps(output.data() + index, sigmoid_approx_ps(values));
    }
    for (; index < input.size(); ++index) {
        output[index] = sigmoid_scalar(input[index]);
    }
}

void swiglu_f32_avx2_fma(
    std::span<const float> gate,
    std::span<const float> up,
    std::span<float> output) {
    if (gate.size() != up.size() || gate.size() != output.size()) {
        throw std::invalid_argument("SwiGLU AVX2 input/output dimensions differ.");
    }

    constexpr std::size_t vector_width = 8U;
    constexpr std::size_t parallel_threshold = 8192U;
    const std::size_t vector_blocks = gate.size() / vector_width;
    const auto run_blocks = [&](std::size_t begin, std::size_t end) {
        for (std::size_t block = begin; block < end; ++block) {
            const std::size_t index = block * vector_width;
            const __m256 gate_values = _mm256_loadu_ps(gate.data() + index);
            const __m256 up_values = _mm256_loadu_ps(up.data() + index);
            const __m256 activated = _mm256_mul_ps(
                _mm256_mul_ps(gate_values, sigmoid_approx_ps(gate_values)), up_values);
            _mm256_storeu_ps(output.data() + index, activated);
        }
    };

    // FFN SwiGLU handles millions of independent values per prompt. Share
    // those AVX2 blocks across the persistent projection workers; small calls
    // remain serial to avoid dispatch overhead.
    if (gate.size() >= parallel_threshold) {
        auto& pool = CpuThreadPool::instance();
        const std::size_t workers = pool.concurrency();
        if (workers > 1U && vector_blocks >= workers * 2U) {
            static std::atomic_flag reported_parallel_swiglu = ATOMIC_FLAG_INIT;
            if (!reported_parallel_swiglu.test_and_set(std::memory_order_relaxed)) {
                std::fputs("NEW1_PARALLEL_SWIGLU_AVX2=active\\n", stderr);
            }
            const std::size_t target_chunks = workers * 4U;
            const std::size_t grain = std::max<std::size_t>(
                1U, (vector_blocks + target_chunks - 1U) / target_chunks);
            pool.parallel_for(vector_blocks, grain, run_blocks);
        } else {
            run_blocks(0U, vector_blocks);
        }
    } else {
        run_blocks(0U, vector_blocks);
    }

    // Process the final zero-to-seven values only after all vector workers
    // have finished. Their output range is disjoint from the parallel blocks.
    for (std::size_t index = vector_blocks * vector_width; index < gate.size(); ++index) {
        output[index] = (gate[index] * sigmoid_scalar(gate[index])) * up[index];
    }
}

} // namespace inference
