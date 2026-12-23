#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace inference {

void dequantize_ggml_to_f32(
    std::uint32_t ggml_type,
    std::span<const std::byte> encoded,
    std::span<float> output);

[[nodiscard]] std::optional<std::size_t> ggml_storage_size_bytes(
    std::uint32_t ggml_type,
    std::size_t element_count) noexcept;

[[nodiscard]] bool supports_ggml_dequantization(std::uint32_t ggml_type) noexcept;

void ggml_q8_0_matvec_f32(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

void ggml_q8_0_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

// Q8_0 weights × a feature-major batch of Q8-quantized activation columns.
void ggml_q8_0_matmul_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output);

// Fused Q5_K matrix-vector projection over contiguous GGUF output rows.
void ggml_q5_k_matvec_f32(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);
void ggml_q5_k_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

// Q5_K weights × a feature-major batch of Q8_K-quantized activation columns.
void ggml_q5_k_matmul_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output);

// Fused Q4_K matrix-vector projection over contiguous GGUF output rows.
void ggml_q4_k_matvec_f32(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

void ggml_q4_k_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

void ggml_q4_k_repack_rows_interleaved8_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<std::byte> repacked);
void ggml_q4_k_matvec_interleaved8_f32_avx2(
    std::span<const std::byte> interleaved,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

// Four-output-row Q4_K AVX2 path adapted from ik_llama.cpp's MIT R4 layout.
// The repacked payload has the same size as the original Q4_K tensor.
void ggml_q4_k_repack_rows_interleaved4_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<std::byte> repacked);
void ggml_q4_k_matmul_interleaved4_tiled_avx2(
    std::span<const std::byte> interleaved,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output);

// Q4_K weights × a feature-major batch of Q8_K-quantized activation columns.
void ggml_q4_k_matmul_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output);

void ggml_q4_k_matmul_interleaved8_f32_avx2(
    std::span<const std::byte> interleaved,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output);

void ggml_q4_k_matmul_tiled_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output);

// Fused Q6_K matrix-vector projection over contiguous GGUF output rows.
void ggml_q6_k_matvec_f32(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

void ggml_q6_k_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

// Q6_K weights × a feature-major batch of Q8_K-quantized activation columns.
void ggml_q6_k_matmul_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output);

void ggml_q6_k_matmul_tiled_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output);

// Q4_K and Q6_K projections sharing one feature-major activation batch.
// Q8_K activations are quantized once, then packed into each kernel's view.
void ggml_q4_k_q6_k_matmul_concat_tiled_avx2(
    std::span<const std::byte> q4_encoded,
    std::size_t q4_rows,
    std::span<const std::byte> q6_encoded,
    std::size_t q6_rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> q4_output,
    std::span<float> q6_output);

} // namespace inference
