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

// NEW_1 stores activations as [feature][token], while ggml matrix operations
// consume [token][feature]. Tile both directions so each source and destination
// working set remains cache-local instead of performing full-matrix strided
// reads/writes for every projection.
constexpr std::size_t kTransposeTile = 32U;

void transpose_feature_major_to_token_major(
    std::span<const float> source,
    std::span<float> destination,
    std::size_t features,
    std::size_t tokens) {
    for (std::size_t feature_begin = 0; feature_begin < features;
         feature_begin += kTransposeTile) {
        const std::size_t feature_end =
            feature_begin + std::min(kTransposeTile, features - feature_begin);
        for (std::size_t token_begin = 0; token_begin < tokens;
             token_begin += kTransposeTile) {
            const std::size_t token_end =
                token_begin + std::min(kTransposeTile, tokens - token_begin);
            for (std::size_t feature = feature_begin; feature < feature_end; ++feature) {
                const float* input_row = source.data() + feature * tokens;
                for (std::size_t token = token_begin; token < token_end; ++token) {
                    destination[token * features + feature] = input_row[token];
                }
            }
        }
    }
}

void transpose_token_major_to_feature_major(
    std::span<const float> source,
    std::span<float> destination,
    std::size_t features,
    std::size_t tokens) {
    for (std::size_t token_begin = 0; token_begin < tokens;
         token_begin += kTransposeTile) {
        const std::size_t token_end =
            token_begin + std::min(kTransposeTile, tokens - token_begin);
        for (std::size_t feature_begin = 0; feature_begin < features;
             feature_begin += kTransposeTile) {
            const std::size_t feature_end =
                feature_begin + std::min(kTransposeTile, features - feature_begin);
            for (std::size_t token = token_begin; token < token_end; ++token) {
                const float* input_row = source.data() + token * features;
                for (std::size_t feature = feature_begin; feature < feature_end; ++feature) {
                    destination[feature * tokens + token] = input_row[feature];
                }
            }
        }
    }
}

struct UpstreamCpuExecutor {
    ggml_threadpool* threadpool{nullptr};
    ggml_context* context{nullptr};
    std::mutex dispatch_mutex;
    std::vector<std::uint8_t> work;
    std::vector<float> input_scratch;
    std::vector<float> result_scratch;
    std::vector<float> first_result_scratch;
    std::vector<float> second_result_scratch;
    std::vector<float> q_scratch;
    std::vector<float> k_scratch;
    std::vector<float> v_scratch;
    std::vector<float> gate_scratch;
    std::vector<float> beta_scratch;
    std::vector<float> gdn_result_scratch;

    UpstreamCpuExecutor() {
        auto params = ggml_threadpool_params_default(4);
        threadpool = ggml_threadpool_new(&params);
        ggml_init_params metadata{};
        metadata.mem_size = kMetadataBytes;
        metadata.mem_buffer = nullptr;
        metadata.no_alloc = true;
        context = ggml_init(metadata);
    }

    ~UpstreamCpuExecutor() {
        if (context) ggml_free(context);
        if (threadpool) ggml_threadpool_free(threadpool);
    }
};

UpstreamCpuExecutor& upstream_cpu_executor() {
    static UpstreamCpuExecutor executor;
    return executor;
}

bool compute_graph(UpstreamCpuExecutor& executor, ggml_cgraph* graph) {
    if (!graph || !executor.threadpool) return false;

    auto plan = ggml_graph_plan(graph, 4, executor.threadpool);
    if (executor.work.size() < plan.work_size) {
        executor.work.resize(plan.work_size);
    }
    plan.work_data = executor.work.empty() ? nullptr : executor.work.data();
    return ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS;
}

void report_upstream_kernel_use() noexcept {
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set(std::memory_order_relaxed)) {
        std::fputs("NEW1_GGML_CPU_MATMUL=active\n", stderr);
    }
}

} // namespace

bool ggml_cpu_gated_delta_prefill(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> gate,
    std::span<const float> beta,
    std::size_t heads,
    std::size_t head_dimension,
    std::size_t batch_size,
    std::span<float> state,
    std::span<float> output,
    std::size_t threads) {
    if (heads == 0 || head_dimension == 0 || batch_size == 0
        || threads != 4U
        || heads > std::numeric_limits<std::size_t>::max() / head_dimension) {
        return false;
    }

    const std::size_t head_vector = heads * head_dimension;
    if (batch_size > std::numeric_limits<std::size_t>::max() / head_vector
        || head_vector > std::numeric_limits<std::size_t>::max() / head_dimension) {
        return false;
    }
    const std::size_t activation_count = head_vector * batch_size;
    const std::size_t state_count = head_vector * head_dimension;
    if (q.size() != activation_count || k.size() != activation_count
        || v.size() != activation_count || output.size() != activation_count
        || gate.size() != heads * batch_size || beta.size() != heads * batch_size
        || state.size() != state_count) {
        return false;
    }

    try {
        auto& executor = upstream_cpu_executor();
        if (!executor.context || !executor.threadpool) return false;
        std::lock_guard lock(executor.dispatch_mutex);
        ggml_reset(executor.context);
        auto* ctx = executor.context;

        auto* q_tensor = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F32,
            static_cast<std::int64_t>(head_dimension),
            static_cast<std::int64_t>(heads),
            static_cast<std::int64_t>(batch_size), 1);
        auto* k_tensor = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F32,
            static_cast<std::int64_t>(head_dimension),
            static_cast<std::int64_t>(heads),
            static_cast<std::int64_t>(batch_size), 1);
        auto* v_tensor = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F32,
            static_cast<std::int64_t>(head_dimension),
            static_cast<std::int64_t>(heads),
            static_cast<std::int64_t>(batch_size), 1);
        auto* gate_tensor = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F32, 1,
            static_cast<std::int64_t>(heads),
            static_cast<std::int64_t>(batch_size), 1);
        auto* beta_tensor = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F32, 1,
            static_cast<std::int64_t>(heads),
            static_cast<std::int64_t>(batch_size), 1);
        auto* state_tensor = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F32,
            static_cast<std::int64_t>(head_dimension),
            static_cast<std::int64_t>(head_dimension),
            static_cast<std::int64_t>(heads), 1);
        if (!q_tensor || !k_tensor || !v_tensor || !gate_tensor
            || !beta_tensor || !state_tensor) {
            return false;
        }

        auto& q_packed = executor.q_scratch;
        auto& k_packed = executor.k_scratch;
        auto& v_packed = executor.v_scratch;
        const auto packed_size = activation_count;
        q_packed.resize(packed_size);
        k_packed.resize(packed_size);
        v_packed.resize(packed_size);
        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t head = 0; head < heads; ++head) {
                for (std::size_t feature = 0; feature < head_dimension; ++feature) {
                    const auto source = (head * head_dimension + feature) * batch_size + token;
                    const auto target = (token * heads + head) * head_dimension + feature;
                    q_packed[target] = q[source];
                    k_packed[target] = k[source];
                    v_packed[target] = v[source];
                }
            }
        }

        auto& gate_packed = executor.gate_scratch;
        auto& beta_packed = executor.beta_scratch;
        gate_packed.resize(gate.size());
        beta_packed.resize(beta.size());
        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t head = 0; head < heads; ++head) {
                const auto source = head * batch_size + token;
                const auto target = token * heads + head;
                gate_packed[target] = gate[source];
                beta_packed[target] = beta[source];
            }
        }

        q_tensor->data = q_packed.data();
        k_tensor->data = k_packed.data();
        v_tensor->data = v_packed.data();
        gate_tensor->data = gate_packed.data();
        beta_tensor->data = beta_packed.data();
        state_tensor->data = state.data();

        auto* recurrent = ggml_gated_delta_net_ext(
            ctx, q_tensor, k_tensor, v_tensor,
            gate_tensor, beta_tensor, state_tensor,
            nullptr, nullptr, nullptr, nullptr, false);
        if (!recurrent) return false;

        const std::size_t score_count = activation_count;
        if (state_count > std::numeric_limits<std::size_t>::max() - score_count) {
            return false;
        }
        auto& result = executor.gdn_result_scratch;
        result.resize(score_count + state_count);
        recurrent->data = result.data();

        auto* graph = ggml_new_graph_custom(ctx, kGraphNodeCapacity, false);
        if (!graph) return false;
        ggml_build_forward_expand(graph, recurrent);
        if (!compute_graph(executor, graph)) return false;

        // ggml emits scores as [token][head][feature]; NEW_1 stores
        // [head][feature][token]. The trailing result region is final state
        // in the same [head][value-column][key-row] order as state.values.
        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t head = 0; head < heads; ++head) {
                for (std::size_t feature = 0; feature < head_dimension; ++feature) {
                    const auto source = (token * heads + head) * head_dimension + feature;
                    const auto target = (head * head_dimension + feature) * batch_size + token;
                    output[target] = result[source];
                }
            }
        }
        std::copy_n(
            result.begin() + static_cast<std::ptrdiff_t>(score_count),
            state_count, state.begin());
        static std::atomic_flag reported = ATOMIC_FLAG_INIT;
        if (!reported.test_and_set(std::memory_order_relaxed)) {
            std::fputs("NEW1_GGML_GDN_PREFILL=active\n", stderr);
        }
        return true;
    } catch (...) {
        return false;
    }
}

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
        auto& executor = upstream_cpu_executor();
        if (!executor.context || !executor.threadpool) return false;
        std::lock_guard lock(executor.dispatch_mutex);
        ggml_reset(executor.context);
        auto* ctx = executor.context;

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
        auto& ggml_input = executor.input_scratch;
        ggml_input.resize(input.size());
        transpose_feature_major_to_token_major(
            input, ggml_input, input_features, batch_size);
        activation->data = ggml_input.data();

        auto* projected = ggml_mul_mat(ctx, weight, activation);
        if (!projected) return false;
        auto& result = executor.result_scratch;
        result.resize(output.size());
        projected->data = result.data();

        auto* graph = ggml_new_graph_custom(ctx, kGraphNodeCapacity, false);
        if (!graph) return false;
        ggml_build_forward_expand(graph, projected);

        if (threads != 4U || !compute_graph(executor, graph)) return false;

        // ggml output is token-major/row-inner; transpose back to NEW_1's
        // feature-major/token-inner activation layout.
        transpose_token_major_to_feature_major(
            result, output, output_features, batch_size);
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
        auto& executor = upstream_cpu_executor();
        if (!executor.context || !executor.threadpool || threads != 4U) return false;
        std::lock_guard lock(executor.dispatch_mutex);
        ggml_reset(executor.context);
        auto* ctx = executor.context;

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

        auto& ggml_input = executor.input_scratch;
        ggml_input.resize(input.size());
        transpose_feature_major_to_token_major(
            input, ggml_input, input_features, batch_size);
        activation->data = ggml_input.data();
        first_weight->data = const_cast<std::byte*>(first_weights.data());
        second_weight->data = const_cast<std::byte*>(second_weights.data());

        auto* first_projected = ggml_mul_mat(ctx, first_weight, activation);
        auto* second_projected = ggml_mul_mat(ctx, second_weight, activation);
        if (!first_projected || !second_projected) return false;

        auto& first_result = executor.first_result_scratch;
        first_result.resize(first_output_count);
        auto& second_result = executor.second_result_scratch;
        second_result.resize(output.size() - first_output_count);
        first_projected->data = first_result.data();
        second_projected->data = second_result.data();

        auto* graph = ggml_new_graph_custom(ctx, kGraphNodeCapacity, false);
        if (!graph) return false;
        ggml_build_forward_expand(graph, first_projected);
        ggml_build_forward_expand(graph, second_projected);

        if (!compute_graph(executor, graph)) return false;

        transpose_token_major_to_feature_major(
            first_result, output.first(first_output_count), first_rows, batch_size);
        transpose_token_major_to_feature_major(
            second_result, output.subspan(first_output_count),
            second_rows, batch_size);
        report_upstream_kernel_use();
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace inference
