#include "inference/cpu/operators_f32.hpp"
#include "inference/cpu/cpu_features.hpp"

#ifndef INFERENCE_HAS_AVX2_KERNEL
#define INFERENCE_HAS_AVX2_KERNEL 0
#endif

#if INFERENCE_HAS_AVX2_KERNEL
namespace inference {
void rms_norm_f32_avx2_fma(
    std::span<const float>, std::span<const float>, float, std::span<float>);
void rms_norm_batch_feature_major_f32_avx2_fma(
    std::span<const float>, std::span<const float>, std::size_t, float, std::span<float>);
void l2_normalize_f32_avx2_fma(std::span<const float>, float, std::span<float>);
void silu_f32_avx2_fma(std::span<const float>, std::span<float>);
void softmax_f32_avx2_fma(std::span<const float>, float, std::span<float>);
void sigmoid_f32_avx2_fma(std::span<const float>, std::span<float>);
void swiglu_f32_avx2_fma(
    std::span<const float>, std::span<const float>, std::span<float>);
}
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace inference {
namespace {
void require_equal_sizes(std::size_t expected, std::size_t actual, const char* name) {
    if (expected != actual) throw std::invalid_argument(std::string(name) + " span has an invalid element count.");
}
void require_finite(std::span<const float> values, const char* name) {
    for (float value : values) if (!std::isfinite(value))
        throw std::invalid_argument(std::string(name) + " contains a non-finite value.");
}
float sigmoid_value(float value) noexcept {
    if (value >= 0.0F) { const float e = std::exp(-value); return 1.0F / (1.0F + e); }
    const float e = std::exp(value); return e / (1.0F + e);
}
float softplus_value(float value) noexcept {
    if (value > 20.0F) return value;
    if (value < -20.0F) return std::exp(value);
    return std::log1p(std::exp(value));
}
}
void rms_norm_f32(std::span<const float> input, std::span<const float> weight, float epsilon, std::span<float> output) {
    require_equal_sizes(input.size(), weight.size(), "RMSNorm weight");
    require_equal_sizes(input.size(), output.size(), "RMSNorm output");
    if (!(epsilon > 0.0F) || !std::isfinite(epsilon)) throw std::invalid_argument("RMSNorm epsilon must be a finite positive value.");
    if (input.empty()) return;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (!std::isfinite(input[i])) {
            throw std::invalid_argument("RMSNorm input contains a non-finite value.");
        }
        if (!std::isfinite(weight[i])) {
            throw std::invalid_argument("RMSNorm weight contains a non-finite value.");
        }
    }
#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && input.size() >= 32U) {
        rms_norm_f32_avx2_fma(input, weight, epsilon, output);
        return;
    }
#endif
    double sum_squares = 0.0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        sum_squares += static_cast<double>(input[i]) * input[i];
    }
    const double mean_square = sum_squares / static_cast<double>(input.size());
    const float scale = static_cast<float>(1.0 / std::sqrt(mean_square + static_cast<double>(epsilon)));
    for (std::size_t i = 0; i < input.size(); ++i) output[i] = input[i] * scale * weight[i];
}
void rms_norm_batch_feature_major_f32(
    std::span<const float> input,
    std::span<const float> weight,
    std::size_t batch_size,
    float epsilon,
    std::span<float> output) {
    if (!(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("Batched RMSNorm epsilon must be finite and positive.");
    }
    if (batch_size == 0U) {
        if (!input.empty() || !output.empty()) {
            throw std::invalid_argument("A zero-sized RMSNorm batch must have empty input and output.");
        }
        return;
    }
    const std::size_t features = weight.size();
    if (features != 0U && batch_size > std::numeric_limits<std::size_t>::max() / features) {
        throw std::invalid_argument("Batched RMSNorm dimensions overflow size_t.");
    }
    const std::size_t expected = features * batch_size;
    require_equal_sizes(expected, input.size(), "Batched RMSNorm input");
    require_equal_sizes(expected, output.size(), "Batched RMSNorm output");
    if (features == 0U) return;

    // Validate the entire batch before writing any output, including in-place
    // operation, so a non-finite value cannot leave a partially updated tensor.
    require_finite(input, "Batched RMSNorm input");
    require_finite(weight, "Batched RMSNorm weight");

#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && batch_size >= 4U && features >= 8U) {
        rms_norm_batch_feature_major_f32_avx2_fma(
            input, weight, batch_size, epsilon, output);
        return;
    }
#endif

    for (std::size_t token = 0; token < batch_size; ++token) {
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

void rms_norm_gated_f32(std::span<const float> input, std::span<const float> weight, std::span<const float> gate, float epsilon, std::span<float> output) {
    require_equal_sizes(input.size(), gate.size(), "RMSNorm gate");
    require_equal_sizes(input.size(), output.size(), "RMSNorm gated output");
    require_finite(gate, "RMSNorm gate");
    std::vector<float> normalized(input.size());
    rms_norm_f32(input, weight, epsilon, normalized);
    for (std::size_t i = 0; i < input.size(); ++i) output[i] = normalized[i] * (gate[i] * sigmoid_value(gate[i]));
}
void l2_normalize_f32(std::span<const float> input, float epsilon, std::span<float> output) {
    require_equal_sizes(input.size(), output.size(), "L2-normalization output");
    if (!(epsilon > 0.0F) || !std::isfinite(epsilon)) throw std::invalid_argument("L2-normalization epsilon must be finite and positive.");
    if (input.empty()) return;
    require_finite(input, "L2-normalization input");
#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && input.size() >= 32U) {
        l2_normalize_f32_avx2_fma(input, epsilon, output);
        return;
    }
#endif
    double sum_squares = 0.0;
    for (float value : input) {
        sum_squares += static_cast<double>(value) * value;
    }
    const float inverse_norm = static_cast<float>(1.0 / std::sqrt(sum_squares + static_cast<double>(epsilon)));
    for (std::size_t i = 0; i < input.size(); ++i) output[i] = input[i] * inverse_norm;
}
void silu_f32(std::span<const float> input, std::span<float> output) {
    require_equal_sizes(input.size(), output.size(), "SiLU output");
    require_finite(input, "SiLU input");
#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported) {
        silu_f32_avx2_fma(input, output);
        return;
    }
#endif
    for (std::size_t i = 0; i < input.size(); ++i) output[i] = input[i] * sigmoid_value(input[i]);
}
void sigmoid_f32(std::span<const float> input, std::span<float> output) {
    require_equal_sizes(input.size(), output.size(), "sigmoid output");
    require_finite(input, "sigmoid input");
#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported) {
        sigmoid_f32_avx2_fma(input, output);
        return;
    }
#endif
    for (std::size_t i = 0; i < input.size(); ++i) output[i] = sigmoid_value(input[i]);
}
void softplus_f32(std::span<const float> input, std::span<float> output) {
    require_equal_sizes(input.size(), output.size(), "softplus output"); require_finite(input, "softplus input");
    for (std::size_t i = 0; i < input.size(); ++i) output[i] = softplus_value(input[i]);
}
void swiglu_f32(std::span<const float> gate, std::span<const float> up, std::span<float> output) {
    require_equal_sizes(gate.size(), up.size(), "SwiGLU up");
    require_equal_sizes(gate.size(), output.size(), "SwiGLU output");
    require_finite(gate, "SwiGLU gate");
    require_finite(up, "SwiGLU up");
#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported) {
        swiglu_f32_avx2_fma(gate, up, output);
        return;
    }
#endif
    for (std::size_t i = 0; i < gate.size(); ++i) output[i] = (gate[i] * sigmoid_value(gate[i])) * up[i];
}
void softmax_f32(std::span<const float> input, std::span<float> output) {
    require_equal_sizes(input.size(), output.size(), "softmax output"); if (input.empty()) return;
    float maximum = -std::numeric_limits<float>::infinity(); std::size_t positive_infinities = 0;
    for (float value : input) {
        if (std::isnan(value)) throw std::invalid_argument("Softmax input contains NaN.");
        if (value == std::numeric_limits<float>::infinity()) ++positive_infinities;
        maximum = std::max(maximum, value);
    }
    if (positive_infinities != 0) {
        const float p = 1.0F / static_cast<float>(positive_infinities);
        for (std::size_t i = 0; i < input.size(); ++i) output[i] = input[i] == std::numeric_limits<float>::infinity() ? p : 0.0F;
        return;
    }
    if (maximum == -std::numeric_limits<float>::infinity()) { std::fill(output.begin(), output.end(), 0.0F); return; }
#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && input.size() >= 32U) {
        softmax_f32_avx2_fma(input, maximum, output);
        return;
    }
#endif
    double sum = 0.0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const double value = input[i] == -std::numeric_limits<float>::infinity() ? 0.0 : std::exp(static_cast<double>(input[i] - maximum));
        output[i] = static_cast<float>(value); sum += value;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) throw std::runtime_error("Softmax normalization encountered an invalid exponential sum.");
    const float inverse_sum = static_cast<float>(1.0 / sum);
    for (float& value : output) value *= inverse_sum;
}
}
