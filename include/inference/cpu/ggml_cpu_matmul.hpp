#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace inference {

// Execute quantized GGUF projections through the pinned upstream ggml CPU
// graph executor. The input/output spans use NEW_1's [features, batch] layout.
bool ggml_cpu_matmul(
    std::span<const std::byte> weights,
    std::uint32_t ggml_type,
    std::size_t input_features,
    std::size_t output_features,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t threads);

// Execute the Qwen3.5 recurrent prompt operation through ggml's optimized
// CPU Gated DeltaNet kernel. State and activations use NEW_1's native layout.
bool ggml_cpu_gated_delta_prefill(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> gate,
    std::span<const float> beta,
    std::size_t heads,
    std::size_t head_dimension,
    std::size_t batch_size,
    std::span<float> state,
    std::span<float> output,
    std::size_t threads);

// Execute two projections from one activation in a single ggml graph.
bool ggml_cpu_matmul_concat(
    std::span<const std::byte> first_weights,
    std::uint32_t first_type,
    std::size_t first_rows,
    std::span<const std::byte> second_weights,
    std::uint32_t second_type,
    std::size_t second_rows,
    std::size_t input_features,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t first_output_count,
    std::size_t threads);


// Direct one-vector Q6_K x Q8_K AVX2 row-dot. Returns false when the shape or
// runtime ISA is unsupported so the caller can use NEW_1's native fallback.
bool ggml_cpu_q6k_matvec_direct(
    std::span<const std::byte> weights,
    std::size_t input_features,
    std::size_t output_features,
    std::span<const float> input,
    std::span<float> output);

} // namespace inference
