#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <optional>
#include <random>

namespace inference {

struct Qwen35GatedDeltaState;
struct Qwen35ConvState;

enum class CpuBrickBackend {
    Native,
    LlamaCppCpu,
    Inherit,
};

enum class CpuBrick : std::size_t {
    Dequantize,
    Linear,
    LinearConcat,
    F32Matmul,
    RmsNorm,
    RmsNormGated,
    L2Normalize,
    SiLU,
    Sigmoid,
    Softplus,
    SwiGLU,
    Softmax,
    GatedDeltaStep,
    GatedDeltaPrefill,
    SsmConvolution,
    AttentionDot,
    AttentionWeightedAccumulate,
    AttentionDot4,
    AttentionWeightedAccumulate4,
    AttentionPrefill,
    Sampling,
    Count,
};

// The global selector is the fallback. Individual bricks can override it.
// Configure overrides before inference workers start.
void set_cpu_brick_backend(CpuBrickBackend backend) noexcept;
void set_cpu_brick_backend(CpuBrick brick, CpuBrickBackend backend) noexcept;
void set_cpu_brick_backend(
    CpuBrick brick, std::uint32_t ggml_type, CpuBrickBackend backend) noexcept;
[[nodiscard]] CpuBrickBackend cpu_brick_backend() noexcept;
[[nodiscard]] CpuBrickBackend cpu_brick_backend(CpuBrick brick) noexcept;
[[nodiscard]] CpuBrickBackend cpu_brick_backend(
    CpuBrick brick, std::uint32_t ggml_type) noexcept;

[[nodiscard]] bool llama_bricks_supports_dequantize(std::uint32_t ggml_type) noexcept;
[[nodiscard]] std::optional<std::size_t> llama_bricks_storage_size_bytes(
    std::uint32_t ggml_type, std::size_t element_count) noexcept;
[[nodiscard]] bool llama_bricks_supports_linear(std::uint32_t ggml_type) noexcept;

void llama_bricks_dequantize(
    std::uint32_t ggml_type,
    std::span<const std::byte> encoded,
    std::span<float> output);

void llama_bricks_linear(
    std::uint32_t ggml_type,
    std::span<const std::byte> encoded_weights,
    std::size_t input_features,
    std::size_t output_features,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output);

void llama_bricks_linear_concat(
    std::uint32_t first_type,
    std::span<const std::byte> first_weights,
    std::size_t first_rows,
    std::uint32_t second_type,
    std::span<const std::byte> second_weights,
    std::size_t second_rows,
    std::size_t input_features,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output);

void llama_bricks_gated_delta_step(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> gate,
    std::span<const float> beta,
    Qwen35GatedDeltaState& state,
    std::span<float> output);

void llama_bricks_gated_delta_prefill(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> gate,
    std::span<const float> beta,
    std::size_t batch_size,
    Qwen35GatedDeltaState& state,
    std::span<float> output);

void llama_bricks_ssm_conv_step(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    Qwen35ConvState& state,
    std::span<float> output);

[[nodiscard]] float llama_bricks_attention_dot_f32(
    std::span<const float> query,
    std::span<const float> key);

void llama_bricks_attention_weighted_accumulate_f32(
    std::span<float> output,
    std::span<const float> value,
    float probability);

[[nodiscard]] std::array<float, 4> llama_bricks_attention_dot4_f32(
    const std::array<std::span<const float>, 4>& queries,
    std::span<const float> key);

void llama_bricks_attention_weighted_accumulate4_f32(
    const std::array<std::span<float>, 4>& outputs,
    std::span<const float> value,
    const std::array<float, 4>& probabilities);

void llama_bricks_attention_prefill_f32(
    std::span<const float> queries,
    std::span<const float> keys,
    std::span<const float> values,
    std::size_t batch_size,
    std::size_t kv_tokens,
    std::size_t query_heads,
    std::size_t key_value_heads,
    std::size_t head_dimension,
    float score_scale,
    std::span<float> output);

void llama_bricks_rms_norm(
    std::span<const float> input,
    std::span<const float> weight,
    float epsilon,
    std::span<float> output);

void llama_bricks_rms_norm_gated(
    std::span<const float> input,
    std::span<const float> weight,
    std::span<const float> gate,
    float epsilon,
    std::span<float> output);

void llama_bricks_l2_normalize(
    std::span<const float> input,
    float epsilon,
    std::span<float> output);

void llama_bricks_silu(std::span<const float> input, std::span<float> output);
void llama_bricks_sigmoid(std::span<const float> input, std::span<float> output);
void llama_bricks_softplus(std::span<const float> input, std::span<float> output);

void llama_bricks_swiglu(
    std::span<const float> gate,
    std::span<const float> up,
    std::span<float> output);

void llama_bricks_softmax(
    std::span<const float> input,
    std::span<float> output);

[[nodiscard]] std::uint32_t llama_bricks_sample_logits_f32(
    std::span<const float> logits,
    float temperature,
    float top_p,
    std::size_t top_k,
    std::mt19937_64& random);

} // namespace inference
