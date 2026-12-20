#pragma once

#include <cstddef>

namespace inference {

struct ConstMatrixViewF32 {
    const float* data{nullptr};
    std::size_t rows{0};
    std::size_t columns{0};
    std::size_t row_stride{0};
};

struct MatrixViewF32 {
    float* data{nullptr};
    std::size_t rows{0};
    std::size_t columns{0};
    std::size_t row_stride{0};
};

// Portable correctness-first reference kernel. Inputs and output must not alias.
// Optimized SIMD implementations will be dispatched separately.
void matmul_f32_reference(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
);

} // namespace inference
