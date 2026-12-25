#pragma once

#include <cstddef>
#include <span>

namespace inference {

// Repack regular GGUF Q4_K rows into IK llama's four-row R4 panel layout.
// Repacked storage is the same total size as the source GGUF tensor.
void ggml_q4_k_repack_rows_interleaved4_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<std::byte> repacked);

// Q4_K four-row R4 panel GEMM. Input and output use NEW_1's feature-major
// layout: input[feature * batch + token], output[row * batch + token].
void ggml_q4_k_matmul_interleaved4_f32_avx2(
    std::span<const std::byte> repacked,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output);

} // namespace inference
