#pragma once

#include <cstddef>
#include <optional>
#include <span>

namespace inference {

// Return storage size for the 32-byte-aligned four-row R4 layout, including up to
// 31 bytes of leading alignment padding for the supplied vector's allocation.
[[nodiscard]] std::optional<std::size_t> ggml_q6_k_interleaved4_size_bytes(
    std::size_t rows,
    std::size_t columns) noexcept;

// Repack regular GGUF Q6_K rows into a 32-byte-aligned four-row R4 layout.
// The layout adds 24 padding bytes per four-row, 256-column block group.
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
