#include "inference/cpu/matmul_f32.hpp"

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

} // namespace

void matmul_f32_reference(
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

    for (std::size_t row = 0; row < output.rows; ++row) {
        for (std::size_t column = 0; column < output.columns; ++column) {
            output.data[row * output.row_stride + column] = 0.0F;
        }
    }

    // i-k-j order reuses each lhs value and walks rhs/output rows contiguously.
    for (std::size_t row = 0; row < lhs.rows; ++row) {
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

} // namespace inference
