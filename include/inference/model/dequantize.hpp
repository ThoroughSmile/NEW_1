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
void ggml_q8_0_matvec_f32_avx2_fma(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

// Fused Q4_K matrix-vector projection. Rows are contiguous GGUF output rows.
// The AVX2 implementation is compiled only when an x86 AVX2 kernel is available.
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
void ggml_q4_k_matvec_f32_avx2_fma(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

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
void ggml_q6_k_matvec_f32_avx2_fma(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

} // namespace inference
