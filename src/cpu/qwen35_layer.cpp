#include "inference/cpu/qwen35_layer.hpp"

#include "inference/cpu/operators_f32.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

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
    std::span<float> output) {
    const auto norm_name = tensor_name(layer_index, "post_attention_norm", "weight");
    const auto gate_name = tensor_name(layer_index, "ffn_gate", "weight");
    const auto up_name = tensor_name(layer_index, "ffn_up", "weight");
    const auto down_name = tensor_name(layer_index, "ffn_down", "weight");

    const auto& norm_weight = weights.tensor(norm_name).values;
    std::vector<float> normalized(static_cast<std::size_t>(config.embedding_length));
    rms_norm_f32(residual, norm_weight, static_cast<float>(1.0e-6), normalized);

    const auto feed_forward = static_cast<std::size_t>(config.feed_forward_length);
    std::vector<float> gate(feed_forward), up(feed_forward), activated(feed_forward);
    weights.linear(gate_name, normalized, 1, gate);
    weights.linear(up_name, normalized, 1, up);
    swiglu_f32(gate, up, activated);

    std::vector<float> down(static_cast<std::size_t>(config.embedding_length));
    weights.linear(down_name, activated, 1, down);
    add_residual(residual, down, output);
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
    : delta(16, 128), convolution(6144, 4) {}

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
    const auto embedding = static_cast<std::size_t>(config.embedding_length);
    constexpr std::size_t qkv_size = 6144;
    constexpr std::size_t gate_size = 2048;
    constexpr std::size_t heads = 16;
    constexpr std::size_t head_dimension = 128;
    constexpr std::size_t beta_alpha_size = 32;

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
    std::vector<float> normalized(embedding);
    rms_norm_f32(hidden, attention_norm, static_cast<float>(1.0e-6), normalized);

    std::vector<float> qkv(qkv_size), z(gate_size);
    if (weights.has_tensor(fused_projection_name)) {
        std::vector<float> fused(qkv_size + gate_size);
        weights.linear(fused_projection_name, normalized, 1, fused);
        std::copy_n(fused.begin(), qkv_size, qkv.begin());
        std::copy_n(fused.begin() + static_cast<std::ptrdiff_t>(qkv_size),
                    gate_size, z.begin());
    } else {
        weights.linear(qkv_projection_name, normalized, 1, qkv);
        weights.linear(z_projection_name, normalized, 1, z);
    }

    const auto& convolution = weights.tensor(conv_name).values;
    std::vector<float> convolved(qkv_size);
    qwen35_ssm_conv_step_f32(qkv, convolution, state.convolution, convolved);
    silu_f32(convolved, convolved);

    std::vector<float> beta_alpha(beta_alpha_size);
    if (weights.has_tensor(beta_alpha_name)) {
        weights.linear(beta_alpha_name, normalized, 1, beta_alpha);
    } else {
        std::vector<float> beta_projection(heads), alpha_projection(heads);
        weights.linear(beta_name, normalized, 1, beta_projection);
        weights.linear(alpha_name, normalized, 1, alpha_projection);
        std::copy(beta_projection.begin(), beta_projection.end(), beta_alpha.begin());
        std::copy(alpha_projection.begin(), alpha_projection.end(), beta_alpha.begin() + heads);
    }

    const auto& dt_bias = weights.tensor(dt_bias_name).values;
    const auto& a = weights.tensor(a_name).values;
    if (dt_bias.size() != heads || a.size() != heads) {
        throw GGUFError("Qwen3.5 recurrent dt/A tensors must contain one value per head.");
    }

    std::vector<float> q(qkv_size / 3), k(qkv_size / 3), v(qkv_size / 3);
    std::copy_n(convolved.begin(), q.size(), q.begin());
    std::copy_n(convolved.begin() + static_cast<std::ptrdiff_t>(q.size()), k.size(), k.begin());
    std::copy_n(convolved.begin() + static_cast<std::ptrdiff_t>(q.size() + k.size()), v.size(), v.begin());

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

    std::vector<float> beta(heads), gate(heads);
    for (std::size_t head = 0; head < heads; ++head) {
        beta[head] = 1.0F / (1.0F + std::exp(-beta_alpha[head]));
        // Qwen3.5 GGUF conversion already writes ssm_a = -exp(A_log).
        // Match the reference path: gate = ssm_a * softplus(alpha + dt_bias).
        gate[head] = qwen35_ssm_decay_gate_f32(
            beta_alpha[heads + head], dt_bias[head], a[head]);
    }

    std::vector<float> recurrent_output(q.size());
    qwen35_gated_delta_step_f32(q, k, v, gate, beta, state.delta, recurrent_output);

    const auto& recurrent_norm = weights.tensor(norm_name).values;
    if (recurrent_norm.size() != head_dimension || z.size() != recurrent_output.size()) {
        throw GGUFError("Qwen3.5 recurrent gated norm tensors have incompatible dimensions.");
    }
    std::vector<float> gated(heads * head_dimension);
    std::vector<float> normalized_head(head_dimension), gated_head(head_dimension);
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

    std::vector<float> projected(embedding);
    weights.linear(output_name, gated, 1, projected);
    std::vector<float> after_attention(embedding);
    add_residual(hidden, projected, after_attention);
    run_feed_forward(weights, layer_index, config, after_attention, output);
}

} // namespace inference
