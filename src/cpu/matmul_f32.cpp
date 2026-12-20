#include "inference/cpu/matmul_f32.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace inference {
namespace {

void validate_view(const float* data, std::size_t rows, std::size_t columns,
                   std::size_t row_stride, const char* name) {
    if (data == nullptr && rows != 0 && columns != 0) {
        throw std::invalid_argument(std::string(name) + " has a null data pointer");
    }
    if (row_stride < columns) {
        throw std::invalid_argument(std::string(name) + " row stride is smaller than its column count");
    }
}

void clear_output(MatrixViewF32 output) {
    if (output.rows == 0 || output.columns == 0) {
        return;
    }
    for (std::size_t row = 0; row < output.rows; ++row) {
        std::fill_n(output.data + row * output.row_stride, output.columns, 0.0F);
    }
}

} // namespace

void validate_matmul_f32(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
) {
    validate_view(lhs.data, lhs.rows, lhs.columns, lhs.row_stride, "lhs");
    validate_view(rhs.data, rhs.rows, rhs.columns, rhs.row_stride, "rhs");
    validate_view(output.data, output.rows, output.columns, output.row_stride, "output");

    if (lhs.columns != rhs.rows) {
        throw std::invalid_argument("matrix multiplication inner dimensions do not match");
    }
    if (output.rows != lhs.rows || output.columns != rhs.columns) {
        throw std::invalid_argument("output dimensions do not match matrix multiplication result");
    }
}

void matmul_f32_reference(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
) {
    validate_matmul_f32(lhs, rhs, output);
    clear_output(output);
    if (output.rows == 0 || output.columns == 0) {
        return;
    }

    for (std::size_t row = 0; row < output.rows; ++row) {
        for (std::size_t inner = 0; inner < lhs.columns; ++inner) {
            const float lhs_value = lhs.data[row * lhs.row_stride + inner];
            const float* rhs_row = rhs.data + inner * rhs.row_stride;
            float* output_row = output.data + row * output.row_stride;

            for (std::size_t column = 0; column < rhs.columns; ++column) {
                output_row[column] += lhs_value * rhs_row[column];
            }
        }
    }
}

void matmul_f32_blocked(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
) {
    validate_matmul_f32(lhs, rhs, output);
    clear_output(output);
    if (output.rows == 0 || output.columns == 0) {
        return;
    }

    constexpr std::size_t block_rows = 16;
    constexpr std::size_t block_reduction = 64;
    constexpr std::size_t block_columns = 128;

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
                        const float lhs_value = lhs.data[row * lhs.row_stride + inner];
                        const float* rhs_row = rhs.data + inner * rhs.row_stride;
                        for (std::size_t column = column_base; column < column_end; ++column) {
                            output_row[column] += lhs_value * rhs_row[column];
                        }
                    }
                }
            }
        }
    }
}

} // namespace inference
