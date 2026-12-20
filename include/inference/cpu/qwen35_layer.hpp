#pragma once

#include "inference/cpu/qwen35_recurrent.hpp"
#include "inference/model/qwen35_config.hpp"
#include "inference/model/qwen35_weights.hpp"

#include <cstddef>
#include <span>
#include <string>

namespace inference {

struct Qwen35RecurrentLayerState {
    Qwen35GatedDeltaState delta;
    Qwen35ConvState convolution;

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

} // namespace inference
