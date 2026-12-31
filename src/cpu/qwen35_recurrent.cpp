#include "inference/cpu/qwen35_recurrent.hpp"
#include "inference/cpu/operators_f32.hpp"

#ifndef INFERENCE_HAS_GGML_CPU_GDN
#define INFERENCE_HAS_GGML_CPU_GDN 0
#endif
#if INFERENCE_HAS_GGML_CPU_GDN
#include "inference/cpu/ggml_cpu_matmul.hpp"
#endif

#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef INFERENCE_HAS_AVX2_KERNEL
#define INFERENCE_HAS_AVX2_KERNEL 0
#endif

#ifndef INFERENCE_ENABLE_PARALLEL_CONV_SILU
#define INFERENCE_ENABLE_PARALLEL_CONV_SILU 0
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
void qwen35_gated_delta_prefill_f32_avx2_unchecked(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> decays,
    std::span<const float> beta,
    std::size_t batch_size,
    Qwen35GatedDeltaState& state,
    std::span<float> output);
#endif
#if INFERENCE_HAS_AVX2_KERNEL
void qwen35_ssm_conv_step_f32_avx2_unchecked(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    Qwen35ConvState& state,
    std::span<float> output);
void qwen35_ssm_conv_silu_step_f32_avx2_unchecked(
    std::span<const float> input,
    std::span<const float> packed_kernel_weights,
    Qwen35ConvState& state,
    std::span<float> output);
void qwen35_ssm_conv_prefill_f32_avx2_unchecked(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    std::size_t batch_size,
    Qwen35ConvState& state,
    std::span<float> output,
    bool apply_silu);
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
      delta_scratch(head_dimension, 0.0F),
      decay_scratch(head_count, 0.0F),
      scaled_key_scratch(head_dimension, 0.0F) {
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
        || state.delta_scratch.size() != state.dimension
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

    auto& delta = state.delta_scratch;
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
            float value = 0.0F;
            for (std::size_t row = 0; row < state.dimension; ++row) {
                const float decayed = state_column[row] * decay;
                const float updated = decayed + k_head[row] * amount;
                state_column[row] = updated;
                value += updated * q_head[row];
            }
            out_head[column] = value * scale;
        }
    }
}

void qwen35_gated_delta_prefill_f32(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> gate,
    std::span<const float> beta,
    std::size_t batch_size,
    Qwen35GatedDeltaState& state,
    std::span<float> output) {
    if (batch_size == 0 || state.heads == 0 || state.dimension == 0
        || state.heads > std::numeric_limits<std::size_t>::max() / state.dimension) {
        throw std::invalid_argument("GDN prefill dimensions are invalid.");
    }
    const std::size_t vector_size = state.heads * state.dimension;
    const std::size_t activation_count =
        checked_product(vector_size, batch_size, "GDN prefill activations");
    const std::size_t gate_count =
        checked_product(state.heads, batch_size, "GDN prefill gates");
    const std::size_t state_size =
        checked_product(vector_size, state.dimension, "GDN prefill state");
    if (state.values.size() != state_size
        || q.size() != activation_count || k.size() != activation_count
        || v.size() != activation_count || output.size() != activation_count
        || gate.size() != gate_count || beta.size() != gate_count) {
        throw std::invalid_argument("GDN prefill input, output or state dimensions do not match.");
    }
    require_finite(q, "GDN prefill query");
    require_finite(k, "GDN prefill key");
    require_finite(v, "GDN prefill value");
    require_finite(gate, "GDN prefill gate");
    require_finite(beta, "GDN prefill beta");

    // Validate and materialize every decay before any head mutates its state.
    std::vector<float> decays(gate_count);
    for (std::size_t i = 0; i < gate_count; ++i) {
        decays[i] = std::exp(gate[i]);
        if (!std::isfinite(decays[i])) {
            throw std::invalid_argument("GDN prefill gate produces a non-finite state decay.");
        }
    }

#if INFERENCE_HAS_GGML_CPU_GDN
    // Use ggml's optimized, head-parallel Gated DeltaNet CPU op for full prompt
    // batches. Single-token decode keeps NEW_1's direct AVX2 recurrent kernel.
    if (batch_size >= 8U
        && ggml_cpu_gated_delta_prefill(
            q, k, v, gate, beta,
            state.heads, state.dimension, batch_size,
            state.values, output, 4U)) {
        return;
    }
#endif


#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && state.dimension >= 8U && state.dimension % 8U == 0U) {
        qwen35_gated_delta_prefill_f32_avx2_unchecked(
            q, k, v, decays, beta, batch_size, state, output);
        return;
    }
#endif

    const std::size_t dimension = state.dimension;
    const std::size_t matrix_size = dimension * dimension;
    const float output_scale = 1.0F / std::sqrt(static_cast<float>(dimension));
    auto& pool = CpuThreadPool::instance();
    pool.parallel_for(state.heads, 1U, [&](std::size_t begin, std::size_t end) {
        std::vector<float> q_head(dimension), k_head(dimension), v_head(dimension);
        std::vector<float> delta(dimension);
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

                for (std::size_t column = 0; column < dimension; ++column) {
                    const float* state_column = matrix + column * dimension;
                    float predicted = 0.0F;
                    for (std::size_t row = 0; row < dimension; ++row) {
                        const float decayed = state_column[row] * decay;
                        predicted += decayed * k_head[row];
                    }
                    delta[column] = (v_head[column] - predicted) * beta_value;
                }

                for (std::size_t column = 0; column < dimension; ++column) {
                    float* state_column = matrix + column * dimension;
                    float value = 0.0F;
                    for (std::size_t row = 0; row < dimension; ++row) {
                        const float decayed = state_column[row] * decay;
                        const float updated = decayed + k_head[row] * delta[column];
                        state_column[row] = updated;
                        value += updated * q_head[row];
                    }
                    output[(head * dimension + column) * batch_size + token] =
                        value * output_scale;
                }
            }
        }
    });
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

void qwen35_ssm_conv_silu_step_f32(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    Qwen35ConvState& state,
    std::span<float> output) {
    if (state.channels == 0U || state.kernel_size < 2U) {
        throw std::invalid_argument("SSM convolution state dimensions are invalid.");
    }
    const auto kernel_elements = checked_product(
        state.channels, state.kernel_size, "SSM convolution kernel");
    const auto history_elements = checked_product(
        state.channels, state.kernel_size - 1U, "SSM convolution history");
    if (state.values.size() != history_elements
        || input.size() != state.channels
        || output.size() != state.channels
        || kernel_weights.size() != kernel_elements) {
        throw std::invalid_argument(
            "SSM convolution+SiLU input, kernel or state dimensions do not match.");
    }
    require_finite(input, "SSM convolution+SiLU input");

#if INFERENCE_ENABLE_PARALLEL_CONV_SILU && INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && state.kernel_size == 4U
        && state.channels >= 8U
        && state.channels % 8U == 0U) {
        if (!state.kernel_weights_cached) {
            require_finite(kernel_weights, "SSM convolution+SiLU kernel");
            state.packed_kernel_weights.resize(kernel_elements);
            for (std::size_t tap = 0; tap < state.kernel_size; ++tap) {
                for (std::size_t channel = 0; channel < state.channels; ++channel) {
                    state.packed_kernel_weights[tap * state.channels + channel] =
                        kernel_weights[channel * state.kernel_size + tap];
                }
            }
            state.kernel_weights_cached = true;
        }
        qwen35_ssm_conv_silu_step_f32_avx2_unchecked(
            input, state.packed_kernel_weights, state, output);
        static std::atomic_flag reported_parallel_conv_silu = ATOMIC_FLAG_INIT;
        if (!reported_parallel_conv_silu.test_and_set(std::memory_order_relaxed)) {
            std::fputs("NEW1_PARALLEL_CONV_SILU=active\n", stderr);
        }
        return;
    }
#endif

    qwen35_ssm_conv_step_f32(input, kernel_weights, state, output);
    silu_f32(output, output);
}

static void qwen35_ssm_conv_prefill_impl(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    std::size_t batch_size,
    Qwen35ConvState& state,
    std::span<float> output,
    bool apply_silu) {
    if (state.channels == 0 || state.kernel_size < 2 || batch_size == 0
        || batch_size > std::numeric_limits<std::size_t>::max() / state.channels) {
        throw std::invalid_argument("SSM convolution prefill dimensions are invalid.");
    }
    const std::size_t activation_count = state.channels * batch_size;
    const std::size_t kernel_elements = checked_product(
        state.channels, state.kernel_size, "SSM convolution kernel");
    const std::size_t history_elements = checked_product(
        state.channels, state.kernel_size - 1U, "SSM convolution history");
    if (input.size() != activation_count || output.size() != activation_count
        || kernel_weights.size() != kernel_elements
        || state.values.size() != history_elements) {
        throw std::invalid_argument("SSM convolution prefill spans do not match its state.");
    }

    require_finite(input, "SSM convolution prefill input");
#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && state.channels >= 8U && state.kernel_size == 4U) {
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
        qwen35_ssm_conv_prefill_f32_avx2_unchecked(
            input, state.packed_kernel_weights, batch_size, state, output, apply_silu);
        return;
    }
#endif

    std::vector<float> input_token(state.channels), output_token(state.channels);
    for (std::size_t token = 0; token < batch_size; ++token) {
        for (std::size_t channel = 0; channel < state.channels; ++channel) {
            input_token[channel] = input[channel * batch_size + token];
        }
        qwen35_ssm_conv_step_f32(input_token, kernel_weights, state, output_token);
        if (apply_silu) silu_f32(output_token, output_token);
        for (std::size_t channel = 0; channel < state.channels; ++channel) {
            output[channel * batch_size + token] = output_token[channel];
        }
    }
}
void qwen35_ssm_conv_prefill_f32(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    std::size_t batch_size,
    Qwen35ConvState& state,
    std::span<float> output) {
    qwen35_ssm_conv_prefill_impl(input, kernel_weights, batch_size, state, output, false);
}

void qwen35_ssm_conv_prefill_silu_f32(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    std::size_t batch_size,
    Qwen35ConvState& state,
    std::span<float> output) {
    qwen35_ssm_conv_prefill_impl(input, kernel_weights, batch_size, state, output, true);
}


} // namespace inference
