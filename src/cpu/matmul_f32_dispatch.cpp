#include "inference/cpu/matmul_f32.hpp"
#include "inference/cpu/cpu_features.hpp"

#include <algorithm>
#include <cstddef>
#include <thread>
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

    const auto hardware_threads = std::max<std::uint32_t>(1, capabilities.logical_processors);
    const auto desired_threads = std::min<std::size_t>(
        8,
        std::min<std::size_t>(hardware_threads, lhs.rows)
    );

    // Thread startup cost outweighs the benefit for small or decode-sized matrices.
    const bool parallel = lhs.rows >= 4 && desired_threads > 1 && operations >= 8.0e6L;
    const std::size_t thread_count = parallel ? desired_threads : 1U;
    const auto rows_per_thread = (lhs.rows + thread_count - 1) / thread_count;

    if (thread_count == 1) {
        execute_rows(lhs, rhs, output, 0, lhs.rows, use_avx2, use_fma);
        return;
    }

    std::vector<std::jthread> workers;
    workers.reserve(thread_count - 1);
    for (std::size_t worker = 1; worker < thread_count; ++worker) {
        const auto begin = static_cast<std::size_t>(worker) * rows_per_thread;
        const auto end = std::min(lhs.rows, begin + rows_per_thread);
        if (begin < end) {
            workers.emplace_back([=, &lhs, &rhs, &output] {
                execute_rows(lhs, rhs, output, begin, end, use_avx2, use_fma);
            });
        }
    }

    execute_rows(lhs, rhs, output, 0, std::min(lhs.rows, rows_per_thread), use_avx2, use_fma);
    for (auto& worker : workers) {
        worker.join();
    }
}

} // namespace inference
