#include "inference/cpu/qwen35_recurrent.hpp"

#include "inference/cpu/cpu_features.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef INFERENCE_HAS_AVX2_KERNEL
#define INFERENCE_HAS_AVX2_KERNEL 0
#endif

namespace inference {

#if INFERENCE_HAS_AVX2_KERNEL
void qwen35_gated_delta_step_f32_avx2_unchecked(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> beta,
    Qwen35GatedDeltaState& state,
    std::span<float> output);
#endif
#if INFERENCE_HAS_AVX2_KERNEL
void qwen35_ssm_conv_step_f32_avx2_unchecked(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    Qwen35ConvState& state,
    std::span<float> output);
#endif

namespace {

void require_finite(std::span<const float> values, const char* label) {
    for (const float value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(std::string(label) + " contains a non-finite value.");
        }
    }
}

std::size_t checked_product(std::size_t a, std::size_t b, const char* label) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::invalid_argument(std::string(label) + " dimensions overflow size_t.");
    }
    return a * b;
}

} // namespace

Qwen35GatedDeltaState::Qwen35GatedDeltaState(
    std::size_t head_count, std::size_t head_dimension)
    : heads(head_count), dimension(head_dimension),
      values(checked_product(checked_product(head_count, head_dimension, "GDN state"),
                             head_dimension, "GDN state"), 0.0F),
      delta_scratch(checked_product(head_count, head_dimension, "GDN delta scratch"), 0.0F),
      decay_scratch(head_count, 0.0F),
      scaled_key_scratch(checked_product(head_count, head_dimension, "GDN key scratch"), 0.0F) {
    if (heads == 0 || dimension == 0) {
        throw std::invalid_argument("GDN state dimensions must be non-zero.");
    }
}

void Qwen35GatedDeltaState::reset() noexcept {
    std::fill(values.begin(), values.end(), 0.0F);
}

void qwen35_gated_delta_step_f32(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> gate,
    std::span<const float> beta,
    Qwen35GatedDeltaState& state,
    std::span<float> output) {
    if (state.heads == 0 || state.dimension == 0
        || state.heads > std::numeric_limits<std::size_t>::max() / state.dimension) {
        throw std::invalid_argument("GDN state dimensions are invalid.");
    }
    const std::size_t vector_size = state.heads * state.dimension;
    const std::size_t state_size = checked_product(vector_size, state.dimension, "GDN state");
    if (state.values.size() != state_size
        || state.delta_scratch.size() != vector_size
        || state.decay_scratch.size() != state.heads
        || q.size() != vector_size || k.size() != vector_size || v.size() != vector_size
        || output.size() != vector_size || gate.size() != state.heads || beta.size() != state.heads) {
        throw std::invalid_argument("GDN input, output or state dimensions do not match.");
    }
    require_finite(q, "GDN query");
    require_finite(k, "GDN key");
    require_finite(v, "GDN value");
    require_finite(gate, "GDN gate");
    require_finite(beta, "GDN beta");

    auto& delta_scratch = state.delta_scratch;
    auto& decays = state.decay_scratch;

    // Validate all head decays before mutating any recurrent state.
    for (std::size_t head = 0; head < state.heads; ++head) {
        decays[head] = std::exp(gate[head]);
        if (!std::isfinite(decays[head])) {
            throw std::invalid_argument("GDN gate produces a non-finite state decay.");
        }
    }

#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && state.dimension >= 8U && state.dimension % 8U == 0U) {
        qwen35_gated_delta_step_f32_avx2_unchecked(
            q, k, v, beta, state, output);
        return;
    }
#endif

    const float scale = 1.0F / std::sqrt(static_cast<float>(state.dimension));
    const std::size_t matrix_size = state.dimension * state.dimension;

    for (std::size_t head = 0; head < state.heads; ++head) {
        const float decay = decays[head];
        float* delta = delta_scratch.data() + head * state.dimension;
        float* matrix = state.values.data() + head * matrix_size;
        const float* q_head = q.data() + head * state.dimension;
        const float* k_head = k.data() + head * state.dimension;
        const float* v_head = v.data() + head * state.dimension;
        float* out_head = output.data() + head * state.dimension;

        // The reference stores S transposed so each output column is contiguous:
        // matrix[column * D + row] == S[row][column]. Apply decay during the
        // prediction read, then fuse decay with the in-place rank-one update.
        // This preserves the per-element arithmetic while avoiding a separate
        // full-matrix scale read/write pass.
        for (std::size_t column = 0; column < state.dimension; ++column) {
            const float* state_column = matrix + column * state.dimension;
            float predicted = 0.0F;
            for (std::size_t row = 0; row < state.dimension; ++row) {
                const float decayed = state_column[row] * decay;
                predicted += decayed * k_head[row];
            }
            delta[column] = (v_head[column] - predicted) * beta[head];
        }

        for (std::size_t column = 0; column < state.dimension; ++column) {
            float* state_column = matrix + column * state.dimension;
            const float amount = delta[column];
            for (std::size_t row = 0; row < state.dimension; ++row) {
                const float decayed = state_column[row] * decay;
                const float update = k_head[row] * amount;
                state_column[row] = decayed + update;
            }
        }

        for (std::size_t column = 0; column < state.dimension; ++column) {
            const float* state_column = matrix + column * state.dimension;
            float value = 0.0F;
            for (std::size_t row = 0; row < state.dimension; ++row) {
                value += state_column[row] * q_head[row];
            }
            out_head[column] = value * scale;
        }
    }
}

Qwen35ConvState::Qwen35ConvState(std::size_t channel_count, std::size_t kernel)
    : channels(channel_count), kernel_size(kernel),
      values(checked_product(channel_count, kernel > 0 ? kernel - 1 : 0,
                             "SSM convolution state"), 0.0F) {
    if (channels == 0 || kernel_size < 2) {
        throw std::invalid_argument("SSM convolution state requires positive channels and a kernel of at least two.");
    }
}

void Qwen35ConvState::reset() noexcept {
    std::fill(values.begin(), values.end(), 0.0F);
}

void qwen35_ssm_conv_step_f32(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    Qwen35ConvState& state,
    std::span<float> output) {
    if (state.channels == 0 || state.kernel_size < 2) {
        throw std::invalid_argument("SSM convolution state dimensions are invalid.");
    }
    const auto kernel_elements = checked_product(state.channels, state.kernel_size,
                                                  "SSM convolution kernel");
    const auto history_elements = checked_product(state.channels, state.kernel_size - 1,
                                                    "SSM convolution history");
    if (state.values.size() != history_elements || input.size() != state.channels
        || output.size() != state.channels || kernel_weights.size() != kernel_elements) {
        throw std::invalid_argument("SSM convolution input, kernel or state dimensions do not match.");
    }
    require_finite(input, "SSM convolution input");

#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && state.channels >= 8U
        && state.kernel_size <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())
        && state.channels <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())
            / state.kernel_size) {
        if (!state.kernel_weights_cached) {
            require_finite(kernel_weights, "SSM convolution kernel");
            state.packed_kernel_weights.resize(kernel_elements);
            for (std::size_t tap = 0; tap < state.kernel_size; ++tap) {
                for (std::size_t channel = 0; channel < state.channels; ++channel) {
                    state.packed_kernel_weights[tap * state.channels + channel] =
                        kernel_weights[channel * state.kernel_size + tap];
                }
            }
            state.kernel_weights_cached = true;
        }
        qwen35_ssm_conv_step_f32_avx2_unchecked(
            input, state.packed_kernel_weights, state, output);
        return;
    }
#endif

    require_finite(kernel_weights, "SSM convolution kernel");
    for (std::size_t channel = 0; channel < state.channels; ++channel) {
        float sum = 0.0F;
        for (std::size_t tap = 0; tap + 1 < state.kernel_size; ++tap) {
            sum += state.values[tap * state.channels + channel]
                * kernel_weights[channel * state.kernel_size + tap];
        }
        sum += input[channel]
            * kernel_weights[channel * state.kernel_size + state.kernel_size - 1];
        output[channel] = sum;
    }

    if (state.kernel_size > 2) {
        std::move(state.values.begin() + static_cast<std::ptrdiff_t>(state.channels),
                  state.values.end(), state.values.begin());
    }
    const auto last_offset = (state.kernel_size - 2) * state.channels;
    std::copy(input.begin(), input.end(), state.values.begin() + static_cast<std::ptrdiff_t>(last_offset));
}

} // namespace inference
