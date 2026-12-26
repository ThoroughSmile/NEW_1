#pragma once

#include <cstddef>
#include <span>

namespace inference {

// Return the byte count of the aligned R4 packed layout, or zero for invalid/overflowing dimensions.
[[nodiscard]] std::size_t ggml_q6_k_interleaved4_repacked_size(
    std::size_t rows,
    std::size_t columns) noexcept;

// Return the byte count of the padded, 32-byte-aligned R4 packed layout,
// or zero for invalid dimensions or size overflow.
[[nodiscard]] std::size_t ggml_q6_k_interleaved4_repacked_size(
    std::size_t rows,
    std::size_t columns) noexcept;

// Repack regular GGUF Q6_K rows into a padded four-row interleaved R4 layout.
// The destination span must have the size returned by the helper above and
// its base pointer must be 32-byte aligned.
void ggml_q6_k_repack_rows_interleaved4_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<std::byte> repacked);

// Compute a single-token Q6_K projection from an R4-packed tensor.
// Output rows are written in the standard NEW_1 row-major layout.
void ggml_q6_k_matvec_interleaved4_f32_avx2(
    std::span<const std::byte> repacked,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

} // namespace inference
