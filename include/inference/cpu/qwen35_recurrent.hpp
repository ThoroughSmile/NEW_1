#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace inference {

// State layout: [head][value_column][key_row]. Each row is contiguous in key.
struct Qwen35GatedDeltaState {
    std::size_t heads{0};
    std::size_t dimension{0};
    std::vector<float> values;
    // Reused per-token scratch, sized once with the recurrent state.
    std::vector<float> delta_scratch;
    std::vector<float> decay_scratch;
    // Per-head reusable workspace for the Gated DeltaNet decayed key vector.
    std::vector<float> scaled_key_scratch;

    Qwen35GatedDeltaState(std::size_t head_count, std::size_t head_dimension);
    void reset() noexcept;
};

// One token at a time. q/k/v are [heads, dimension], while gate and beta
// contain one scalar per head. The recurrent state is updated in place.
void qwen35_gated_delta_step_f32(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> gate,
    std::span<const float> beta,
    Qwen35GatedDeltaState& state,
    std::span<float> output);

 // Process a complete feature-major prompt batch. Tokens remain sequential
 // within each head, while independent recurrent heads execute in parallel.
 // q/k/v/output are [head * dimension + feature, token]; gate/beta are [head, token].
 void qwen35_gated_delta_prefill_f32(
     std::span<const float> q,
     std::span<const float> k,
     std::span<const float> v,
     std::span<const float> gate,
     std::span<const float> beta,
     std::size_t batch_size,
     Qwen35GatedDeltaState& state,
     std::span<float> output);

struct Qwen35ConvState {
    std::size_t channels{0};
    std::size_t kernel_size{0};
    // Chronological history: [kernel_size - 1, channels].
    std::vector<float> values;
    // Immutable channel-major GGUF kernel weights are transposed once into
    // tap-major order for contiguous AVX2 loads.
    std::vector<float> packed_kernel_weights;
    bool kernel_weights_cached{false};

    Qwen35ConvState(std::size_t channel_count, std::size_t kernel);
    void reset() noexcept;
};

// kernel_weights are [channels, kernel_size], matching the contiguous GGUF
// layout of a tensor with dimensions [kernel_size, channels].
void qwen35_ssm_conv_step_f32(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    Qwen35ConvState& state,
    std::span<float> output);

// Optional single-token decode path: causal convolution + SiLU in one AVX2
// pass, parallelized across independent eight-channel groups.
void qwen35_ssm_conv_silu_step_f32(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    Qwen35ConvState& state,
    std::span<float> output);

// Process a complete feature-major prompt [channel, token] through causal
// depthwise convolution. Input/output may alias; state ends with the final
// kernel_size-1 raw input tokens.
void qwen35_ssm_conv_prefill_f32(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    std::size_t batch_size,
    Qwen35ConvState& state,
    std::span<float> output);

void qwen35_ssm_conv_prefill_silu_f32(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    std::size_t batch_size,
    Qwen35ConvState& state,
    std::span<float> output);

} // namespace inference
