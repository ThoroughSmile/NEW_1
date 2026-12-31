#include "inference/cpu/matmul_f32.hpp"

#include <algorithm>
#include <stdexcept>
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


void matmul_f32_avx2_gemv(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
) {
    validate_matmul_f32(lhs, rhs, output);
    if (rhs.columns != 1 || rhs.row_stride != 1) {
        throw std::invalid_argument("AVX2 GEMV requires a contiguous single-column activation.");
    }

    constexpr std::size_t vector_width = 8;
    constexpr std::size_t unroll = 4;
    alignas(32) float lanes[vector_width];

    for (std::size_t row = 0; row < lhs.rows; ++row) {
        const float* weight = lhs.data + row * lhs.row_stride;
        const float* activation = rhs.data;
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();
        __m256 sum2 = _mm256_setzero_ps();
        __m256 sum3 = _mm256_setzero_ps();

        std::size_t inner = 0;
        for (; inner + vector_width * unroll <= lhs.columns;
             inner += vector_width * unroll) {
            const __m256 w0 = _mm256_loadu_ps(weight + inner);
            const __m256 w1 = _mm256_loadu_ps(weight + inner + vector_width);
            const __m256 w2 = _mm256_loadu_ps(weight + inner + vector_width * 2);
            const __m256 w3 = _mm256_loadu_ps(weight + inner + vector_width * 3);
            const __m256 x0 = _mm256_loadu_ps(activation + inner);
            const __m256 x1 = _mm256_loadu_ps(activation + inner + vector_width);
            const __m256 x2 = _mm256_loadu_ps(activation + inner + vector_width * 2);
            const __m256 x3 = _mm256_loadu_ps(activation + inner + vector_width * 3);
            sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(w0, x0));
            sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(w1, x1));
            sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(w2, x2));
            sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(w3, x3));
        }
        __m256 sum = _mm256_add_ps(_mm256_add_ps(sum0, sum1),
                                   _mm256_add_ps(sum2, sum3));
        for (; inner + vector_width <= lhs.columns; inner += vector_width) {
            const __m256 w = _mm256_loadu_ps(weight + inner);
            const __m256 x = _mm256_loadu_ps(activation + inner);
            sum = _mm256_add_ps(sum, _mm256_mul_ps(w, x));
        }
        _mm256_store_ps(lanes, sum);
        float total = lanes[0] + lanes[1] + lanes[2] + lanes[3]
                    + lanes[4] + lanes[5] + lanes[6] + lanes[7];
        for (; inner < lhs.columns; ++inner) {
            total += weight[inner] * activation[inner];
        }
        output.data[row * output.row_stride] = total;
    }
}

} // namespace inference
