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

} // namespace inference
