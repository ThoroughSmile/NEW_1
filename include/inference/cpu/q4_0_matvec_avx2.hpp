#pragma once

#include <cstddef>
#include <span>

namespace inference {

// Direct AVX2 Q4_0 x Q8_0 projections. GGUF Q4_0 weights stay compressed;
// activations use the same blockwise Q8 quantization used by the Q8_0 kernels.
void ggml_q4_0_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

void ggml_q4_0_matmul_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output);

} // namespace inference
