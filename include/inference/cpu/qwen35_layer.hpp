#pragma once

#include "inference/cpu/qwen35_recurrent.hpp"
#include "inference/cpu/qwen35_scratch.hpp"
#include "inference/model/qwen35_config.hpp"
#include "inference/model/qwen35_weights.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace inference {

// GGUF stores Qwen3.5 ssm_a as the already transformed -exp(A_log) value.
// The Gated DeltaNet decay gate is ssm_a * softplus(alpha + dt_bias).
float qwen35_ssm_decay_gate_f32(float alpha, float dt_bias, float gguf_ssm_a);

struct Qwen35RecurrentLayerState {
    Qwen35GatedDeltaState delta;
    Qwen35ConvState convolution;

    std::vector<float> normalized;
    std::vector<float> qkv;
    std::vector<float> z;
    std::vector<float> fused;
    std::vector<float> convolved;
    std::vector<float> beta_alpha;
    std::vector<float> beta_projection;
    std::vector<float> alpha_projection;
    std::vector<float> beta;
    std::vector<float> gate;
    std::vector<float> recurrent_output;
    std::vector<float> gated;
    std::vector<float> normalized_head;
    std::vector<float> gated_head;
    std::vector<float> projected;
    std::vector<float> after_attention;
    Qwen35FeedForwardScratch feed_forward;

    Qwen35RecurrentLayerState();
    void reset() noexcept;
};

// Execute one complete Qwen3.5 Gated DeltaNet + SwiGLU FFN block for one token.
// hidden and output have embedding_length elements. State must be retained and
// reused for each subsequent token at the same layer.
void qwen35_recurrent_block_step_f32(
    Qwen35WeightStore& weights,
    const Qwen35Config& config,
    std::size_t layer_index,
    std::span<const float> hidden,
    Qwen35RecurrentLayerState& state,
    std::span<float> output);


void qwen35_recurrent_block_prefill_f32(
    Qwen35WeightStore& weights,
    const Qwen35Config& config,
    std::size_t layer_index,
    std::span<const float> hidden,
    std::size_t batch_size,
    Qwen35RecurrentLayerState& state,
    std::span<float> output);

} // namespace inference
