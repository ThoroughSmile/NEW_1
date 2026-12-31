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

void validate_matmul_f32(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
);

// Simple unoptimized implementation retained as the numerical correctness oracle.
void matmul_f32_reference(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
);

// Cache-blocked portable implementation used when no optimized ISA kernel is available.
void matmul_f32_blocked(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
);

// Runtime dispatches to an available optimized kernel and parallelizes sufficiently
// large workloads. Inputs and output must not alias.
void matmul_f32_optimized(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
);

} // namespace inference
