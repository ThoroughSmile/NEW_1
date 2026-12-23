#include "inference/cpu/matmul_f32.hpp"
#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"
#ifndef INFERENCE_ENABLE_LLAMA_BRICKS
#define INFERENCE_ENABLE_LLAMA_BRICKS 0
#endif
#if INFERENCE_ENABLE_LLAMA_BRICKS
#include "inference/cpu/llama_bricks.hpp"
#endif

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>


#ifndef INFERENCE_HAS_AVX2_KERNEL
#define INFERENCE_HAS_AVX2_KERNEL 0
#endif
#ifndef INFERENCE_HAS_AVX2_FMA_KERNEL
#define INFERENCE_HAS_AVX2_FMA_KERNEL 0
#endif

namespace inference {

#if INFERENCE_HAS_AVX2_KERNEL
void matmul_f32_avx2(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
);
void matmul_f32_avx2_gemv(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
);
#endif
#if INFERENCE_HAS_AVX2_FMA_KERNEL
void matmul_f32_avx2_fma(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
);
void matmul_f32_avx2_fma_gemv(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
);
#endif

namespace {

void execute_rows(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output,
    std::size_t row_begin,
    std::size_t row_end,
    bool use_avx2,
    bool use_fma
) {
    const auto row_count = row_end - row_begin;
    if (rhs.columns == 1 && rhs.row_stride == 1) {
#if INFERENCE_HAS_AVX2_FMA_KERNEL
        if (use_fma) {
            matmul_f32_avx2_fma_gemv(
                {lhs.data + row_begin * lhs.row_stride, row_count,
                 lhs.columns, lhs.row_stride},
                rhs,
                {output.data + row_begin * output.row_stride, row_count,
                 output.columns, output.row_stride});
            return;
        }
#endif
#if INFERENCE_HAS_AVX2_KERNEL
        if (use_avx2) {
            matmul_f32_avx2_gemv(
                {lhs.data + row_begin * lhs.row_stride, row_count,
                 lhs.columns, lhs.row_stride},
                rhs,
                {output.data + row_begin * output.row_stride, row_count,
                 output.columns, output.row_stride});
            return;
        }
#endif
    }
    ConstMatrixViewF32 lhs_part{
        lhs.data + row_begin * lhs.row_stride,
        row_count,
        lhs.columns,
        lhs.row_stride
    };
    MatrixViewF32 output_part{
        output.data + row_begin * output.row_stride,
        row_count,
        output.columns,
        output.row_stride
    };

#if INFERENCE_HAS_AVX2_FMA_KERNEL
    if (use_fma) {
        matmul_f32_avx2_fma(lhs_part, rhs, output_part);
        return;
    }
#else
    (void)use_fma;
#endif
#if INFERENCE_HAS_AVX2_KERNEL
    if (use_avx2) {
        matmul_f32_avx2(lhs_part, rhs, output_part);
        return;
    }
#else
    (void)use_avx2;
#endif
    matmul_f32_blocked(lhs_part, rhs, output_part);
}

} // namespace

void matmul_f32_optimized(
    ConstMatrixViewF32 lhs,
    ConstMatrixViewF32 rhs,
    MatrixViewF32 output
) {
    validate_matmul_f32(lhs, rhs, output);
    if (output.rows == 0 || output.columns == 0) {
        return;
    }
    if (lhs.columns == 0) {
        for (std::size_t row = 0; row < output.rows; ++row) {
            std::fill_n(output.data + row * output.row_stride, output.columns, 0.0F);
        }
        return;
    }

#if INFERENCE_ENABLE_LLAMA_BRICKS
    if (cpu_brick_backend(CpuBrick::F32Matmul) == CpuBrickBackend::LlamaCppCpu) {
        if (lhs.columns > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
            || lhs.rows > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
            || rhs.columns > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
            || lhs.rows > std::numeric_limits<std::size_t>::max() / lhs.columns
            || rhs.columns > std::numeric_limits<std::size_t>::max() / lhs.columns
            || rhs.columns > 0U
                && lhs.rows > std::numeric_limits<std::size_t>::max() / rhs.columns) {
            throw std::invalid_argument("GGML F32 matmul dimensions overflow supported sizes.");
        }
        std::vector<float> contiguous_weights(lhs.rows * lhs.columns);
        for (std::size_t row = 0; row < lhs.rows; ++row) {
            std::copy_n(
                lhs.data + row * lhs.row_stride,
                lhs.columns,
                contiguous_weights.data() + row * lhs.columns);
        }
        std::vector<float> contiguous_input(lhs.columns * rhs.columns);
        for (std::size_t feature = 0; feature < lhs.columns; ++feature) {
            std::copy_n(
                rhs.data + feature * rhs.row_stride,
                rhs.columns,
                contiguous_input.data() + feature * rhs.columns);
        }
        std::vector<float> contiguous_output(lhs.rows * rhs.columns);
        llama_bricks_linear(
            0U,
            std::as_bytes(std::span<const float>(contiguous_weights)),
            lhs.columns,
            lhs.rows,
            contiguous_input,
            rhs.columns,
            contiguous_output);
        for (std::size_t row = 0; row < output.rows; ++row) {
            std::copy_n(
                contiguous_output.data() + row * output.columns,
                output.columns,
                output.data + row * output.row_stride);
        }
        return;
    }
#endif

    static const CpuCapabilities capabilities = detect_cpu_capabilities();
#if INFERENCE_HAS_AVX2_KERNEL
    const bool use_avx2 = capabilities.avx2 == FeatureSupport::Supported;
#else
    const bool use_avx2 = false;
#endif
#if INFERENCE_HAS_AVX2_FMA_KERNEL
    const bool use_fma = use_avx2 && capabilities.fma == FeatureSupport::Supported;
#else
    const bool use_fma = false;
#endif

    const long double operations =
        2.0L * static_cast<long double>(lhs.rows)
        * static_cast<long double>(lhs.columns)
        * static_cast<long double>(rhs.columns);

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const bool parallel = lhs.rows >= available_threads * 2U
        && operations >= 8.0e6L;
    if (!parallel) {
        execute_rows(lhs, rhs, output, 0, lhs.rows, use_avx2, use_fma);
        return;
    }

    const auto grain = std::max<std::size_t>(
        1U, (lhs.rows + available_threads * 4U - 1U) / (available_threads * 4U));
    pool.parallel_for(lhs.rows, grain, [&](std::size_t begin, std::size_t end) {
        execute_rows(lhs, rhs, output, begin, end, use_avx2, use_fma);
    });
}

} // namespace inference
