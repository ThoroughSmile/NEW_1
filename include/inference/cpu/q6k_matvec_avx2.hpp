#pragma once

#include <cstddef>
#include <span>

namespace inference {

// Repack regular GGUF Q6_K rows into IK's four-row interleaved R4 layout.
// The packed representation is the same total size as the source tensor.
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

// Q6_K R4 output epilogue: depthwise causal four-tap convolution + SiLU.
// convolution_state is [three previous raw input rows][channel]; packed kernel
// weights are [tap][channel]. Both are advanced/consumed in place.
void ggml_q6_k_matvec_interleaved4_conv_silu_f32_avx2(
    std::span<const std::byte> repacked,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<const float> packed_kernel_weights,
    std::span<float> convolution_state,
    std::span<float> output);

} // namespace inference
