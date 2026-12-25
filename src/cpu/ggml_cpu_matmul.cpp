#include "inference/cpu/ggml_cpu_matmul.hpp"

#include <ggml-cpu.h>
#include <ggml.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <vector>

namespace inference {
namespace {

constexpr std::size_t kMetadataBytes = 1024U * 1024U;
constexpr std::size_t kGraphNodeCapacity = 32U;

struct ContextGuard {
    ggml_context* context{nullptr};
    ~ContextGuard() {
        if (context) ggml_free(context);
    }
};

bool supported_quant_type(std::uint32_t type) noexcept {
    return type == GGML_TYPE_Q8_0
        || type == GGML_TYPE_Q4_K
        || type == GGML_TYPE_Q5_K
        || type == GGML_TYPE_Q6_K;
}

bool valid_shape(
    std::uint32_t type,
    std::size_t input_features,
    std::size_t rows,
    std::span<const std::byte> payload) noexcept {
    if (!supported_quant_type(type)
        || input_features == 0 || rows == 0
        || input_features > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
        || rows > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
        return false;
    }
    const auto row_bytes = ggml_row_size(
        static_cast<enum ggml_type>(type), input_features);
    return row_bytes != 0
        && rows <= std::numeric_limits<std::size_t>::max() / row_bytes
        && payload.size() == row_bytes * rows;
}

ggml_context* create_metadata_context(ContextGuard& guard) {
    ggml_init_params params{};
    params.mem_size = kMetadataBytes;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    guard.context = ggml_init(params);
    return guard.context;
}

struct UpstreamCpuExecutor {
    ggml_threadpool* threadpool{nullptr};
    std::mutex dispatch_mutex;

    UpstreamCpuExecutor() {
        auto params = ggml_threadpool_params_default(4);
        threadpool = ggml_threadpool_new(&params);
    }

    ~UpstreamCpuExecutor() {
        if (threadpool) ggml_threadpool_free(threadpool);
    }
};

UpstreamCpuExecutor& upstream_cpu_executor() {
    static UpstreamCpuExecutor executor;
    return executor;
}

bool compute_graph(ggml_cgraph* graph, std::size_t threads) {
    if (!graph || threads != 4U) return false;
    auto& executor = upstream_cpu_executor();
    if (!executor.threadpool) return false;

    // ggml's CPU backend normally creates a disposable worker pool when no
    // threadpool is supplied. Reuse one persistent four-thread pool instead.
    std::lock_guard lock(executor.dispatch_mutex);
    auto plan = ggml_graph_plan(
        graph, static_cast<int>(threads), executor.threadpool);
    std::vector<std::uint8_t> work(plan.work_size);
    plan.work_data = work.empty() ? nullptr : work.data();
    return ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS;
}

void report_upstream_kernel_use() noexcept {
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set(std::memory_order_relaxed)) {
        std::fputs("NEW1_GGML_CPU_MATMUL=active\\n", stderr);
    }
}

} // namespace

bool ggml_cpu_matmul(
    std::span<const std::byte> weights,
    std::uint32_t ggml_type,
    std::size_t input_features,
    std::size_t output_features,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t threads) {
    if (!valid_shape(ggml_type, input_features, output_features, weights)
        || batch_size == 0 || threads == 0
        || threads > static_cast<std::size_t>(std::numeric_limits<int>::max())
        || batch_size > std::numeric_limits<std::size_t>::max() / input_features
        || batch_size > std::numeric_limits<std::size_t>::max() / output_features
        || input.size() != input_features * batch_size
        || output.size() != output_features * batch_size) {
        return false;
    }

    try {
        ContextGuard guard;
        auto* ctx = create_metadata_context(guard);
        if (!ctx) return false;

        auto* weight = ggml_new_tensor_2d(
            ctx, static_cast<enum ggml_type>(ggml_type),
            static_cast<std::int64_t>(input_features),
            static_cast<std::int64_t>(output_features));
        auto* activation = ggml_new_tensor_2d(
            ctx, GGML_TYPE_F32,
            static_cast<std::int64_t>(input_features),
            static_cast<std::int64_t>(batch_size));
        if (!weight || !activation) return false;

        // GGUF tensor payloads are already aligned and stored in ggml's native
        // block layout. Keep the quantized weights zero-copy.
        weight->data = const_cast<std::byte*>(weights.data());

        // NEW_1 stores activations feature-major/token-inner, while ggml's
        // [K, N] tensors store each token's K features contiguously.
        std::vector<float> ggml_input(input.size());
        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t feature = 0; feature < input_features; ++feature) {
                ggml_input[token * input_features + feature] =
                    input[feature * batch_size + token];
            }
        }
        activation->data = ggml_input.data();

        auto* projected = ggml_mul_mat(ctx, weight, activation);
        if (!projected) return false;
        std::vector<float> result(output.size());
        projected->data = result.data();

        auto* graph = ggml_new_graph_custom(ctx, kGraphNodeCapacity, false);
        if (!graph) return false;
        ggml_build_forward_expand(graph, projected);

        if (!compute_graph(graph, threads)) return false;

        // ggml output is token-major/row-inner; transpose back to NEW_1's
        // feature-major/token-inner activation layout.
        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t row = 0; row < output_features; ++row) {
                output[row * batch_size + token] =
                    result[token * output_features + row];
            }
        }
        report_upstream_kernel_use();
        return true;
    } catch (...) {
        return false;
    }
}

bool ggml_cpu_matmul_concat(
    std::span<const std::byte> first_weights,
    std::uint32_t first_type,
    std::size_t first_rows,
    std::span<const std::byte> second_weights,
    std::uint32_t second_type,
    std::size_t second_rows,
    std::size_t input_features,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output,
    std::size_t first_output_count,
    std::size_t threads) {
    if (!valid_shape(first_type, input_features, first_rows, first_weights)
        || !valid_shape(second_type, input_features, second_rows, second_weights)
        || batch_size == 0 || threads == 0
        || threads > static_cast<std::size_t>(std::numeric_limits<int>::max())
        || first_rows > std::numeric_limits<std::size_t>::max() / batch_size
        || second_rows > std::numeric_limits<std::size_t>::max() / batch_size
        || batch_size > std::numeric_limits<std::size_t>::max() / input_features
        || first_output_count != first_rows * batch_size
        || first_output_count > output.size()
        || second_rows * batch_size != output.size() - first_output_count
        || input.size() != input_features * batch_size) {
        return false;
    }

    try {
        ContextGuard guard;
        auto* ctx = create_metadata_context(guard);
        if (!ctx) return false;

        auto* activation = ggml_new_tensor_2d(
            ctx, GGML_TYPE_F32,
            static_cast<std::int64_t>(input_features),
            static_cast<std::int64_t>(batch_size));
        auto* first_weight = ggml_new_tensor_2d(
            ctx, static_cast<enum ggml_type>(first_type),
            static_cast<std::int64_t>(input_features),
            static_cast<std::int64_t>(first_rows));
        auto* second_weight = ggml_new_tensor_2d(
            ctx, static_cast<enum ggml_type>(second_type),
            static_cast<std::int64_t>(input_features),
            static_cast<std::int64_t>(second_rows));
        if (!activation || !first_weight || !second_weight) return false;

        std::vector<float> ggml_input(input.size());
        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t feature = 0; feature < input_features; ++feature) {
                ggml_input[token * input_features + feature] =
                    input[feature * batch_size + token];
            }
        }
        activation->data = ggml_input.data();
        first_weight->data = const_cast<std::byte*>(first_weights.data());
        second_weight->data = const_cast<std::byte*>(second_weights.data());

        auto* first_projected = ggml_mul_mat(ctx, first_weight, activation);
        auto* second_projected = ggml_mul_mat(ctx, second_weight, activation);
        if (!first_projected || !second_projected) return false;

        std::vector<float> first_result(first_output_count);
        std::vector<float> second_result(output.size() - first_output_count);
        first_projected->data = first_result.data();
        second_projected->data = second_result.data();

        auto* graph = ggml_new_graph_custom(ctx, kGraphNodeCapacity, false);
        if (!graph) return false;
        ggml_build_forward_expand(graph, first_projected);
        ggml_build_forward_expand(graph, second_projected);

        auto plan = ggml_graph_plan(
            graph, static_cast<int>(threads), nullptr);
        std::vector<std::uint8_t> work(plan.work_size);
        plan.work_data = work.empty() ? nullptr : work.data();
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
            return false;
        }

        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t row = 0; row < first_rows; ++row) {
                output[row * batch_size + token] =
                    first_result[token * first_rows + row];
            }
            for (std::size_t row = 0; row < second_rows; ++row) {
                output[first_output_count + row * batch_size + token] =
                    second_result[token * second_rows + row];
            }
        }
        report_upstream_kernel_use();
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace inference
