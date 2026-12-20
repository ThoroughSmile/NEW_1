#include "inference/cpu/matmul_f32.hpp"

#include <algorithm>
#include <immintrin.h>

namespace inference {

void matmul_f32_avx2(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
) {
    validate_matmul_f32(lhs, rhs, output);

    if (output.rows == 0 || output.columns == 0) {
        return;
    }
    for (std::size_t row = 0; row < output.rows; ++row) {
        std::fill_n(output.data + row * output.row_stride, output.columns, 0.0F);
    }

    constexpr std::size_t block_rows = 16;
    constexpr std::size_t block_reduction = 64;
    constexpr std::size_t block_columns = 128;
    constexpr std::size_t vector_width = 8;

    for (std::size_t row_base = 0; row_base < lhs.rows; row_base += block_rows) {
        const auto row_end = std::min(lhs.rows, row_base + block_rows);
        for (std::size_t reduction_base = 0;
             reduction_base < lhs.columns;
             reduction_base += block_reduction) {
            const auto reduction_end = std::min(lhs.columns, reduction_base + block_reduction);
            for (std::size_t column_base = 0;
                 column_base < rhs.columns;
                 column_base += block_columns) {
                const auto column_end = std::min(rhs.columns, column_base + block_columns);

                for (std::size_t row = row_base; row < row_end; ++row) {
                    float* output_row = output.data + row * output.row_stride;
                    for (std::size_t inner = reduction_base; inner < reduction_end; ++inner) {
                        const __m256 lhs_vector =
                            _mm256_set1_ps(lhs.data[row * lhs.row_stride + inner]);
                        const float* rhs_row = rhs.data + inner * rhs.row_stride;

                        std::size_t column = column_base;
                        for (; column + vector_width <= column_end; column += vector_width) {
                            const __m256 rhs_vector = _mm256_loadu_ps(rhs_row + column);
                            const __m256 output_vector = _mm256_loadu_ps(output_row + column);
                            const __m256 product = _mm256_mul_ps(lhs_vector, rhs_vector);
                            _mm256_storeu_ps(output_row + column,
                                _mm256_add_ps(output_vector, product));
                        }

                        for (; column < column_end; ++column) {
                            output_row[column] +=
                                lhs.data[row * lhs.row_stride + inner] * rhs_row[column];
                        }
                    }
                }
            }
        }
    }
}

} // namespace inference
