#include "inference/cpu/qwen35_layer.hpp"

#include "inference/cpu/operators_f32.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef INFERENCE_ENABLE_Q6K_CONV_FUSION
#define INFERENCE_ENABLE_Q6K_CONV_FUSION 0
#endif

#ifndef INFERENCE_ENABLE_PARALLEL_CONV_SILU
#define INFERENCE_ENABLE_PARALLEL_CONV_SILU 0
#endif

namespace inference {
namespace {

std::string tensor_name(std::size_t layer, const char* base, const char* suffix = nullptr) {
    std::string name = "blk." + std::to_string(layer) + "." + base;
    if (suffix && *suffix) {
        name += ".";
        name += suffix;
    }
    return name;
}

void require_layer_config(const Qwen35Config& config, std::size_t layer_index) {
    if (layer_index >= config.block_count
        || layer_index >= config.recurrent_layers.size()
        || !config.recurrent_layers[layer_index]) {
        throw std::invalid_argument("Requested Qwen3.5 block is not a valid recurrent layer.");
    }
    if (config.embedding_length != 1024
        || config.ssm_inner_size != 2048
        || config.ssm_state_size != 128
        || config.ssm_time_step_rank != 16
        || config.ssm_group_count != 16
        || config.ssm_convolution_kernel != 4) {
        throw std::invalid_argument("Qwen3.5 recurrent block configuration is outside the supported 0.8B profile.");
    }
}


void prepare_conv_weights_for_fused_projection(
    std::span<const float> kernel_weights,
    Qwen35ConvState& state) {
    if (state.channels == 0U || state.kernel_size != 4U
        || state.channels > std::numeric_limits<std::size_t>::max()
            / state.kernel_size
        || kernel_weights.size() != state.channels * state.kernel_size
        || state.values.size() != state.channels * (state.kernel_size - 1U)) {
        throw std::invalid_argument(
            "Fused recurrent convolution weights/state dimensions are invalid.");
    }
    if (state.kernel_weights_cached) return;
    for (const float value : kernel_weights) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Fused recurrent convolution weights contain a non-finite value.");
        }
    }
    state.packed_kernel_weights.resize(kernel_weights.size());
    for (std::size_t tap = 0; tap < state.kernel_size; ++tap) {
        for (std::size_t channel = 0; channel < state.channels; ++channel) {
            state.packed_kernel_weights[tap * state.channels + channel] =
                kernel_weights[channel * state.kernel_size + tap];
        }
    }
    state.kernel_weights_cached = true;
}

void add_residual(
    std::span<const float> residual,
    std::span<const float> branch,
    std::span<float> output) {
    if (residual.size() != branch.size() || output.size() != residual.size()) {
        throw std::invalid_argument("Residual add spans have incompatible sizes.");
    }
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] = residual[i] + branch[i];
    }
}

void run_feed_forward(
    Qwen35WeightStore& weights,
    std::size_t layer_index,
    const Qwen35Config& config,
    std::span<const float> residual,
    std::span<float> output,
    Qwen35FeedForwardScratch& scratch) {
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    using FfnStepProfileClock = std::chrono::steady_clock;
    const auto ffn_total_started = FfnStepProfileClock::now();
    auto ffn_phase_started = ffn_total_started;
    double ffn_norm_ms = 0.0;
    double ffn_gate_up_ms = 0.0;
    double ffn_swiglu_ms = 0.0;
    double ffn_down_ms = 0.0;
#endif

    const auto norm_name = tensor_name(layer_index, "post_attention_norm", "weight");
    const auto gate_name = tensor_name(layer_index, "ffn_gate", "weight");
    const auto up_name = tensor_name(layer_index, "ffn_up", "weight");
    const auto down_name = tensor_name(layer_index, "ffn_down", "weight");

    const auto embedding = static_cast<std::size_t>(config.embedding_length);
    const auto feed_forward = static_cast<std::size_t>(config.feed_forward_length);
    if (residual.size() != embedding || output.size() != embedding) {
        throw std::invalid_argument("Feed-forward residual/output dimensions are invalid.");
    }
    scratch.resize(embedding, feed_forward);

    const auto& norm_weight = weights.tensor(norm_name).values;
    rms_norm_f32(residual, norm_weight, static_cast<float>(1.0e-6), scratch.normalized);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_norm_ms = std::chrono::duration<double, std::milli>(
        FfnStepProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnStepProfileClock::now();
#endif
    auto gate = std::span<float>(scratch.gate_up).first(feed_forward);
    auto up = std::span<float>(scratch.gate_up).subspan(feed_forward, feed_forward);
    weights.linear_concat(gate_name, up_name, scratch.normalized, 1, scratch.gate_up);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_gate_up_ms = std::chrono::duration<double, std::milli>(
        FfnStepProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnStepProfileClock::now();
#endif
    swiglu_f32(gate, up, scratch.activated);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_swiglu_ms = std::chrono::duration<double, std::milli>(
        FfnStepProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnStepProfileClock::now();
#endif
    weights.linear(down_name, scratch.activated, 1, scratch.down);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_down_ms = std::chrono::duration<double, std::milli>(
        FfnStepProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnStepProfileClock::now();
#endif
    add_residual(residual, scratch.down, output);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const double ffn_residual_ms = std::chrono::duration<double, std::milli>(
        FfnStepProfileClock::now() - ffn_phase_started).count();
    std::fprintf(stderr,
        "QWEN_FFN_STEP_PROFILE type=recurrent layer=%zu batch=1 "
        "norm_ms=%.3f gate_up_ms=%.3f swiglu_ms=%.3f down_ms=%.3f "
        "residual_ms=%.3f total_ms=%.3f\n",
        layer_index, ffn_norm_ms, ffn_gate_up_ms, ffn_swiglu_ms,
        ffn_down_ms, ffn_residual_ms,
        std::chrono::duration<double, std::milli>(
            FfnStepProfileClock::now() - ffn_total_started).count());
#endif
}

void run_feed_forward_batch(
    Qwen35WeightStore& weights,
    std::size_t layer_index,
    const Qwen35Config& config,
    std::span<const float> residual,
    std::size_t batch_size,
    std::span<float> output) {
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    using FfnProfileClock = std::chrono::steady_clock;
    const auto ffn_total_started = FfnProfileClock::now();
    auto ffn_phase_started = ffn_total_started;
    double ffn_norm_ms = 0.0;
    double ffn_gate_up_ms = 0.0;
    double ffn_swiglu_ms = 0.0;
    double ffn_down_ms = 0.0;
#endif
    const auto embedding = static_cast<std::size_t>(config.embedding_length);
    const auto ffn = static_cast<std::size_t>(config.feed_forward_length);
    if (batch_size == 0 || embedding > std::numeric_limits<std::size_t>::max() / batch_size
        || ffn > std::numeric_limits<std::size_t>::max() / batch_size
        || residual.size() != embedding * batch_size
        || output.size() != embedding * batch_size) {
        throw std::invalid_argument("Batched feed-forward spans have incompatible dimensions.");
    }

    const auto norm_name = tensor_name(layer_index, "post_attention_norm", "weight");
    const auto gate_name = tensor_name(layer_index, "ffn_gate", "weight");
    const auto up_name = tensor_name(layer_index, "ffn_up", "weight");
    const auto down_name = tensor_name(layer_index, "ffn_down", "weight");
    const auto& norm_weight = weights.tensor(norm_name).values;

    std::vector<float> normalized(embedding * batch_size);
    rms_norm_batch_feature_major_f32(
        residual, norm_weight, batch_size, 1.0e-6F, normalized);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_norm_ms = std::chrono::duration<double, std::milli>(
        FfnProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnProfileClock::now();
#endif

    std::vector<float> gate_up(2U * ffn * batch_size);
    const auto gate = std::span<float>(gate_up).first(ffn * batch_size);
    const auto up = std::span<float>(gate_up).subspan(ffn * batch_size, ffn * batch_size);
    weights.linear_concat(gate_name, up_name, normalized, batch_size, gate_up);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_gate_up_ms = std::chrono::duration<double, std::milli>(
        FfnProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnProfileClock::now();
#endif
    // Reuse the gate half as the SwiGLU output after its source values are consumed.
    swiglu_f32(gate, up, gate);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_swiglu_ms = std::chrono::duration<double, std::milli>(
        FfnProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnProfileClock::now();
#endif

    std::vector<float> down(embedding * batch_size);
    weights.linear(down_name, gate, batch_size, down);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_down_ms = std::chrono::duration<double, std::milli>(
        FfnProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnProfileClock::now();
#endif
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] = residual[i] + down[i];
    }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const double ffn_residual_ms = std::chrono::duration<double, std::milli>(
        FfnProfileClock::now() - ffn_phase_started).count();
    const double ffn_total_ms = std::chrono::duration<double, std::milli>(
        FfnProfileClock::now() - ffn_total_started).count();
    std::fprintf(stderr,
        "QWEN_FFN_PROFILE layer=%zu batch=%zu norm_ms=%.3f gate_up_ms=%.3f swiglu_ms=%.3f down_ms=%.3f residual_ms=%.3f total_ms=%.3f\n",
        layer_index, batch_size, ffn_norm_ms, ffn_gate_up_ms,
        ffn_swiglu_ms, ffn_down_ms, ffn_residual_ms, ffn_total_ms);
#endif
}

} // namespace

float qwen35_ssm_decay_gate_f32(float alpha, float dt_bias, float gguf_ssm_a) {
    if (!std::isfinite(alpha) || !std::isfinite(dt_bias)
        || !std::isfinite(gguf_ssm_a) || gguf_ssm_a >= 0.0F) {
        throw std::invalid_argument(
            "Qwen3.5 GGUF ssm_a must be a finite, negative -exp(A_log) value.");
    }

    const float shifted_alpha = alpha + dt_bias;
    if (!std::isfinite(shifted_alpha)) {
        throw std::invalid_argument("Qwen3.5 alpha + dt_bias is non-finite.");
    }

    const float softplus_alpha = shifted_alpha > 20.0F
        ? shifted_alpha
        : shifted_alpha < -20.0F
            ? std::exp(shifted_alpha)
            : std::log1p(std::exp(shifted_alpha));
    const float gate = gguf_ssm_a * softplus_alpha;
    if (!std::isfinite(gate)) {
        throw std::invalid_argument("Qwen3.5 Gated DeltaNet decay gate is non-finite.");
    }
    return gate;
}

Qwen35RecurrentLayerState::Qwen35RecurrentLayerState()
    : delta(16, 128), convolution(6144, 4),
      normalized(1024), qkv(6144), z(2048), fused(8192), convolved(6144),
      beta_alpha(32), beta_projection(16), alpha_projection(16), beta(16), gate(16),
      recurrent_output(2048), gated(2048), normalized_head(128), gated_head(128),
      projected(1024), after_attention(1024) {}

void Qwen35RecurrentLayerState::reset() noexcept {
    delta.reset();
    convolution.reset();
}

void qwen35_recurrent_block_step_f32(
    Qwen35WeightStore& weights,
    const Qwen35Config& config,
    std::size_t layer_index,
    std::span<const float> hidden,
    Qwen35RecurrentLayerState& state,
    std::span<float> output) {
    require_layer_config(config, layer_index);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    using StepProfileClock = std::chrono::steady_clock;
    const auto step_profile_total_started = StepProfileClock::now();
    auto step_profile_phase_started = step_profile_total_started;
    double step_profile_norm_ms = 0.0;
    double step_profile_projection_ms = 0.0;
    double step_profile_conv_ms = 0.0;
    double step_profile_beta_alpha_projection_ms = 0.0;
    double step_profile_prepare_ms = 0.0;
    double step_profile_gdn_ms = 0.0;
    double step_profile_post_gdn_ms = 0.0;
    double step_profile_output_projection_ms = 0.0;
#endif
    const auto embedding = static_cast<std::size_t>(config.embedding_length);
    constexpr std::size_t qkv_size = 6144;
    constexpr std::size_t gate_size = 2048;
    constexpr std::size_t heads = 16;
    constexpr std::size_t head_dimension = 128;
    if (hidden.size() != embedding || output.size() != embedding) {
        throw std::invalid_argument("Qwen3.5 recurrent block hidden/output must match embedding_length.");
    }
    if (state.delta.heads != heads || state.delta.dimension != head_dimension
        || state.convolution.channels != qkv_size || state.convolution.kernel_size != 4) {
        throw std::invalid_argument("Qwen3.5 recurrent block state has incompatible dimensions.");
    }

    const auto name = [&](const char* base, const char* suffix = nullptr) {
        return tensor_name(layer_index, base, suffix);
    };
    const auto attn_norm_name = name("attn_norm", "weight");
    const auto fused_projection_name = name("attn_qkv_gate", "weight");
    const auto qkv_projection_name = name("attn_qkv", "weight");
    const auto z_projection_name = name("attn_gate", "weight");
    const auto conv_name = name("ssm_conv1d", "weight");
    const auto beta_alpha_name = name("ssm_beta_alpha", "weight");
    const auto beta_name = name("ssm_beta", "weight");
    const auto alpha_name = name("ssm_alpha", "weight");
    const auto dt_bias_name = name("ssm_dt", "bias");
    const auto a_name = name("ssm_a");
    const auto norm_name = name("ssm_norm", "weight");
    const auto output_name = name("ssm_out", "weight");

    const auto& attention_norm = weights.tensor(attn_norm_name).values;
    auto& normalized = state.normalized;
    rms_norm_f32(hidden, attention_norm, static_cast<float>(1.0e-6), normalized);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_norm_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif

    auto& qkv = state.qkv;
    auto& z = state.z;
    auto& convolved = state.convolved;
    const auto& convolution = weights.tensor(conv_name).values;
    bool qkv_conv_fused = false;
#if INFERENCE_ENABLE_Q6K_CONV_FUSION
    if (!weights.has_tensor(fused_projection_name)) {
        prepare_conv_weights_for_fused_projection(
            convolution, state.convolution);
        qkv_conv_fused = weights.linear_q6k_conv_silu(
            qkv_projection_name, normalized,
            state.convolution.packed_kernel_weights,
            state.convolution.values, convolved);
        if (qkv_conv_fused) {
            // Keep the independent Q4_K attention-gate projection unchanged.
            weights.linear(z_projection_name, normalized, 1, z);
        }
    }
#endif
    if (!qkv_conv_fused) {
        if (weights.has_tensor(fused_projection_name)) {
            auto& fused = state.fused;
            weights.linear(fused_projection_name, normalized, 1, fused);
            std::copy_n(fused.begin(), qkv_size, qkv.begin());
            std::copy_n(fused.begin() + static_cast<std::ptrdiff_t>(qkv_size),
                        gate_size, z.begin());
        } else {
            // These projections consume the same normalized activation. Keep them
            // in one linear operation so the Vulkan path uploads the activation
            // once and submits one graph instead of two.
            weights.linear_concat(
                qkv_projection_name, z_projection_name,
                normalized, 1, state.fused);
            std::copy_n(state.fused.begin(), qkv_size, qkv.begin());
            std::copy_n(state.fused.begin() + static_cast<std::ptrdiff_t>(qkv_size),
                        gate_size, z.begin());
        }
    }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_projection_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif

    if (!qkv_conv_fused) {
#if INFERENCE_ENABLE_PARALLEL_CONV_SILU
        qwen35_ssm_conv_silu_step_f32(
            qkv, convolution, state.convolution, convolved);
#else
        qwen35_ssm_conv_step_f32(
            qkv, convolution, state.convolution, convolved);
        silu_f32(convolved, convolved);
#endif
    }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_conv_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif

    auto& beta_alpha = state.beta_alpha;
    if (weights.has_tensor(beta_alpha_name)) {
        weights.linear(beta_alpha_name, normalized, 1, beta_alpha);
    } else {
        // Beta and alpha are also independent projections of the same input.
        // Concatenating them avoids a second GPU graph submission and upload.
        weights.linear_concat(beta_name, alpha_name, normalized, 1, beta_alpha);
    }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_beta_alpha_projection_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif

    const auto& dt_bias = weights.tensor(dt_bias_name).values;
    const auto& a = weights.tensor(a_name).values;
    if (dt_bias.size() != heads || a.size() != heads) {
        throw GGUFError("Qwen3.5 recurrent dt/A tensors must contain one value per head.");
    }

    const auto head_vector_size = qkv_size / 3U;
    auto q = std::span<float>(convolved).first(head_vector_size);
    auto k = std::span<float>(convolved).subspan(head_vector_size, head_vector_size);
    auto v = std::span<float>(convolved).subspan(head_vector_size * 2U, head_vector_size);

    for (std::size_t head = 0; head < heads; ++head) {
        const auto offset = head * head_dimension;
        l2_normalize_f32(
            std::span<const float>(q).subspan(offset, head_dimension),
            static_cast<float>(1.0e-6),
            std::span<float>(q).subspan(offset, head_dimension));
        l2_normalize_f32(
            std::span<const float>(k).subspan(offset, head_dimension),
            static_cast<float>(1.0e-6),
            std::span<float>(k).subspan(offset, head_dimension));
    }

    auto& beta = state.beta;
    auto& gate = state.gate;
    for (std::size_t head = 0; head < heads; ++head) {
        beta[head] = 1.0F / (1.0F + std::exp(-beta_alpha[head]));
        // Qwen3.5 GGUF conversion already writes ssm_a = -exp(A_log).
        // Match the reference path: gate = ssm_a * softplus(alpha + dt_bias).
        gate[head] = qwen35_ssm_decay_gate_f32(
            beta_alpha[heads + head], dt_bias[head], a[head]);
    }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_prepare_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif

    auto& recurrent_output = state.recurrent_output;
    qwen35_gated_delta_step_f32(q, k, v, gate, beta, state.delta, recurrent_output);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_gdn_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif

    const auto& recurrent_norm = weights.tensor(norm_name).values;
    if (recurrent_norm.size() != head_dimension || z.size() != recurrent_output.size()) {
        throw GGUFError("Qwen3.5 recurrent gated norm tensors have incompatible dimensions.");
    }
    auto& gated = state.gated;
    auto& normalized_head = state.normalized_head;
    auto& gated_head = state.gated_head;
    for (std::size_t head = 0; head < heads; ++head) {
        const auto offset = head * head_dimension;
        const auto recurrent_head = std::span<const float>(recurrent_output).subspan(offset, head_dimension);
        rms_norm_f32(recurrent_head, recurrent_norm, static_cast<float>(1.0e-6), normalized_head);
        const auto z_head = std::span<const float>(z).subspan(offset, head_dimension);
        silu_f32(z_head, gated_head);
        for (std::size_t i = 0; i < head_dimension; ++i) {
            gated[offset + i] = normalized_head[i] * gated_head[i];
        }
    }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_post_gdn_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif

    auto& projected = state.projected;
    weights.linear(output_name, gated, 1, projected);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_output_projection_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif
    auto& after_attention = state.after_attention;
    add_residual(hidden, projected, after_attention);
    run_feed_forward(weights, layer_index, config, after_attention, output,
                     state.feed_forward);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const double step_profile_ffn_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    std::fprintf(stderr,
        "QWEN_LAYER_STEP_PROFILE type=recurrent layer=%zu batch=1 "
        "norm_ms=%.3f projection_ms=%.3f conv_ms=%.3f beta_alpha_projection_ms=%.3f "
        "prepare_ms=%.3f gdn_ms=%.3f post_gdn_ms=%.3f output_projection_ms=%.3f "
        "ffn_ms=%.3f total_ms=%.3f\n",
        layer_index, step_profile_norm_ms, step_profile_projection_ms,
        step_profile_conv_ms, step_profile_beta_alpha_projection_ms,
        step_profile_prepare_ms, step_profile_gdn_ms, step_profile_post_gdn_ms,
        step_profile_output_projection_ms, step_profile_ffn_ms,
        std::chrono::duration<double, std::milli>(
            StepProfileClock::now() - step_profile_total_started).count());
#endif
}


void qwen35_recurrent_block_prefill_f32(
    Qwen35WeightStore& weights,
    const Qwen35Config& config,
    std::size_t layer_index,
    std::span<const float> hidden,
    std::size_t batch_size,
    Qwen35RecurrentLayerState& state,
    std::span<float> output) {
    require_layer_config(config, layer_index);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    using ProfileClock = std::chrono::steady_clock;
    const auto profile_total_started = ProfileClock::now();
    auto profile_phase_started = profile_total_started;
    double profile_norm_ms = 0.0;
    double profile_projection_ms = 0.0;
    double profile_conv_ms = 0.0;
    double profile_conv_kernel_ms = 0.0;
    double profile_qk_prepare_ms = 0.0;
    double profile_gdn_ms = 0.0;
    double profile_post_gdn_ms = 0.0;
    double profile_output_projection_ms = 0.0;
#endif
    constexpr std::size_t qkv_size = 6144;
    constexpr std::size_t gate_size = 2048;
    constexpr std::size_t heads = 16;
    constexpr std::size_t head_dimension = 128;
    constexpr std::size_t beta_alpha_size = 32;
    const auto embedding = static_cast<std::size_t>(config.embedding_length);

    if (batch_size == 0 || embedding > std::numeric_limits<std::size_t>::max() / batch_size
        || (qkv_size + gate_size) > std::numeric_limits<std::size_t>::max() / batch_size
        || hidden.size() != embedding * batch_size
        || output.size() != embedding * batch_size) {
        throw std::invalid_argument("Qwen3.5 recurrent prefill spans have incompatible dimensions.");
    }
    if (state.delta.heads != heads || state.delta.dimension != head_dimension
        || state.convolution.channels != qkv_size || state.convolution.kernel_size != 4) {
        throw std::invalid_argument("Qwen3.5 recurrent prefill state has incompatible dimensions.");
    }

    const auto name = [&](const char* base, const char* suffix = nullptr) {
        return tensor_name(layer_index, base, suffix);
    };
    const auto& attention_norm = weights.tensor(name("attn_norm", "weight")).values;
    std::vector<float> normalized(embedding * batch_size);
    rms_norm_batch_feature_major_f32(
        hidden, attention_norm, batch_size, 1.0e-6F, normalized);

#if INFERENCE_ENABLE_WEIGHT_PROFILING
    profile_norm_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_phase_started).count();
    profile_phase_started = ProfileClock::now();
#endif
    const auto fused_projection_name = name("attn_qkv_gate", "weight");
    const auto qkv_projection_name = name("attn_qkv", "weight");
    const auto z_projection_name = name("attn_gate", "weight");
    std::vector<float> qkv_z_all((qkv_size + gate_size) * batch_size);
    auto qkv_all = std::span<float>(qkv_z_all).first(qkv_size * batch_size);
    auto z_all = std::span<float>(qkv_z_all).subspan(
        qkv_size * batch_size, gate_size * batch_size);
    if (weights.has_tensor(fused_projection_name)) {
        weights.linear(fused_projection_name, normalized, batch_size, qkv_z_all);
    } else {
        // QKV and gate projections share the normalized input. For the common
        // Q6_K + Q4_K combination, linear_concat quantizes that activation
        // once and feeds both format-specific tiled kernels.
        weights.linear_concat(
            qkv_projection_name, z_projection_name,
            normalized, batch_size, qkv_z_all);
    }

    std::vector<float> beta_alpha_all(beta_alpha_size * batch_size);
    const auto beta_alpha_name = name("ssm_beta_alpha", "weight");
    if (weights.has_tensor(beta_alpha_name)) {
        weights.linear(beta_alpha_name, normalized, batch_size, beta_alpha_all);
    } else {
        // Both projections share the same normalized prompt. The joined path
        // reuses one activation pack and one Vulkan graph submission.
        weights.linear_concat(
            name("ssm_beta", "weight"), name("ssm_alpha", "weight"),
            normalized, batch_size, beta_alpha_all);
    }

#if INFERENCE_ENABLE_WEIGHT_PROFILING
    profile_projection_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_phase_started).count();
    profile_phase_started = ProfileClock::now();
#endif
    const auto& convolution = weights.tensor(name("ssm_conv1d", "weight")).values;
    const auto& dt_bias = weights.tensor(name("ssm_dt", "bias")).values;
    const auto& a = weights.tensor(name("ssm_a")).values;
    const auto& recurrent_norm = weights.tensor(name("ssm_norm", "weight")).values;
    if (dt_bias.size() != heads || a.size() != heads
        || recurrent_norm.size() != head_dimension) {
        throw GGUFError("Qwen3.5 recurrent prefill state weights have incompatible dimensions.");
    }

    const std::size_t head_vector_size = heads * head_dimension;
    const std::size_t batch_vector_size = head_vector_size * batch_size;
    // Q/K/V are already contiguous feature-major slices of qkv_all.
    auto q_all = qkv_all.first(batch_vector_size);
    auto k_all = qkv_all.subspan(batch_vector_size, batch_vector_size);
    auto v_all = qkv_all.subspan(batch_vector_size * 2U, batch_vector_size);
    std::vector<float> recurrent_output_all(batch_vector_size);
    std::vector<float> beta_all(heads * batch_size), gate_all(heads * batch_size);
    std::vector<float> gated_all(gate_size * batch_size);

    // Causal convolution is independent across channels. Process the full
    // prompt in channel-parallel AVX2 tiles, then consume Q/K/V in token order.
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const auto profile_conv_kernel_started = ProfileClock::now();
#endif
    qwen35_ssm_conv_prefill_silu_f32(
        qkv_all, convolution, batch_size, state.convolution, qkv_all);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    profile_conv_kernel_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_conv_kernel_started).count();
    const auto profile_qk_prepare_started = ProfileClock::now();
#endif

    auto& pool = CpuThreadPool::instance();
    pool.parallel_for(heads * batch_size, 64U,
        [&](std::size_t task_begin, std::size_t task_end) {
            std::array<float, head_dimension> q_scratch{};
            std::array<float, head_dimension> k_scratch{};
            for (std::size_t task = task_begin; task < task_end; ++task) {
                const std::size_t token = task / heads;
                const std::size_t head = task % heads;
                const std::size_t offset = head * head_dimension;
                for (std::size_t i = 0; i < head_dimension; ++i) {
                    const std::size_t feature = offset + i;
                    q_scratch[i] = q_all[feature * batch_size + token];
                    k_scratch[i] = k_all[feature * batch_size + token];
                }
                l2_normalize_f32(q_scratch, 1.0e-6F, q_scratch);
                l2_normalize_f32(k_scratch, 1.0e-6F, k_scratch);
                for (std::size_t i = 0; i < head_dimension; ++i) {
                    const std::size_t feature = offset + i;
                    q_all[feature * batch_size + token] = q_scratch[i];
                    k_all[feature * batch_size + token] = k_scratch[i];
                }
                const std::size_t beta_index = head * batch_size + token;
                beta_all[beta_index] = 1.0F / (
                    1.0F + std::exp(-beta_alpha_all[head * batch_size + token]));
                gate_all[beta_index] = qwen35_ssm_decay_gate_f32(
                    beta_alpha_all[(heads + head) * batch_size + token],
                    dt_bias[head], a[head]);
            }
        });
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    profile_qk_prepare_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_qk_prepare_started).count();
    profile_conv_ms = profile_conv_kernel_ms + profile_qk_prepare_ms;
    profile_phase_started = ProfileClock::now();
#endif

    qwen35_gated_delta_prefill_f32(
        q_all, k_all, v_all, gate_all, beta_all,
        batch_size, state.delta, recurrent_output_all);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    profile_gdn_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_phase_started).count();
    profile_phase_started = ProfileClock::now();
#endif

    // Each token/head post-GDN norm and gate is independent; reuse the pool.
    pool.parallel_for(heads * batch_size, 64U,
        [&](std::size_t task_begin, std::size_t task_end) {
            std::array<float, head_dimension> recurrent_head{};
            std::array<float, head_dimension> z_head{};
            std::array<float, head_dimension> normalized_head{};
            std::array<float, head_dimension> gated_head{};
            for (std::size_t task = task_begin; task < task_end; ++task) {
                const std::size_t token = task / heads;
                const std::size_t head = task % heads;
                const std::size_t offset = head * head_dimension;
                for (std::size_t i = 0; i < head_dimension; ++i) {
                    const std::size_t feature = offset + i;
                    recurrent_head[i] = recurrent_output_all[feature * batch_size + token];
                    z_head[i] = z_all[feature * batch_size + token];
                }
                rms_norm_f32(recurrent_head, recurrent_norm, 1.0e-6F, normalized_head);
                silu_f32(z_head, gated_head);
                for (std::size_t i = 0; i < head_dimension; ++i) {
                    gated_all[(offset + i) * batch_size + token] =
                        normalized_head[i] * gated_head[i];
                }
            }
        });

#if INFERENCE_ENABLE_WEIGHT_PROFILING
    profile_post_gdn_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_phase_started).count();
    profile_phase_started = ProfileClock::now();
#endif
    std::vector<float> projected(embedding * batch_size);
    weights.linear(name("ssm_out", "weight"), gated_all, batch_size, projected);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    profile_output_projection_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_phase_started).count();
    profile_phase_started = ProfileClock::now();
#endif
    std::vector<float> after_attention(embedding * batch_size);
    for (std::size_t i = 0; i < after_attention.size(); ++i) {
        after_attention[i] = hidden[i] + projected[i];
    }
    run_feed_forward_batch(
        weights, layer_index, config, after_attention, batch_size, output);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const double profile_ffn_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_phase_started).count();
    std::fprintf(stderr,
        "QWEN_LAYER_PROFILE type=recurrent layer=%zu batch=%zu norm_ms=%.3f projection_ms=%.3f conv_ms=%.3f conv_kernel_ms=%.3f qk_prepare_ms=%.3f gdn_ms=%.3f post_gdn_ms=%.3f output_projection_ms=%.3f ffn_ms=%.3f total_ms=%.3f\n",
        layer_index, batch_size, profile_norm_ms, profile_projection_ms,
        profile_conv_ms, profile_conv_kernel_ms, profile_qk_prepare_ms,
        profile_gdn_ms, profile_post_gdn_ms,
        profile_output_projection_ms, profile_ffn_ms,
        std::chrono::duration<double, std::milli>(ProfileClock::now()-profile_total_started).count());
#endif
}

} // namespace inference
