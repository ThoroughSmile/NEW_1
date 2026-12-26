#include "inference/cpu/ggml_cpu_matmul.hpp"
#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"
#include "inference/model/dequantize.hpp"
#include "quants.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <memory>
#include <string_view>
#include <unordered_map>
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

struct RepackedWeight {
    ggml_context* context{nullptr};
    ggml_backend_buffer_t buffer{nullptr};
    ggml_tensor* tensor{nullptr};
    std::uint32_t type{0};
    std::size_t input_features{0};
    std::size_t rows{0};
    std::size_t bytes{0};

    ~RepackedWeight() {
        if (buffer) ggml_backend_buffer_free(buffer);
        if (context) ggml_free(context);
    }
};

struct UpstreamCpuExecutor {
    static constexpr std::size_t kRepackedWeightBudget = 384U * 1024U * 1024U;

    ggml_threadpool* threadpool{nullptr};
    ggml_backend_t backend{nullptr};
    ggml_context* context{nullptr};
    ggml_backend_buffer_type_t repack_buffer_type{nullptr};
    std::mutex dispatch_mutex;
    std::unordered_map<const void*, std::unique_ptr<RepackedWeight>> repacked_weights;
    std::size_t repacked_weight_bytes{0};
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
        backend = ggml_backend_cpu_init();
        if (backend && threadpool) {
            ggml_backend_cpu_set_threadpool(backend, threadpool);
        }

        // Ask the pinned CPU backend for its optional packed-weight buffers.
        // On AVX2 this includes Q4_K's native interleaved-8 repack layout.
        if (ggml_cpu_has_avx2()) {
            auto* device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            auto* registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
            auto get_extra = registry
                ? reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
                    ggml_backend_reg_get_proc_address(registry, "ggml_backend_dev_get_extra_bufts"))
                : nullptr;
            if (get_extra && device) {
                auto* extra_types = get_extra(device);
                if (extra_types) {
                    for (std::size_t i = 0; extra_types[i] != nullptr; ++i) {
                        const char* name = ggml_backend_buft_name(extra_types[i]);
                        if (name && std::string_view(name) == "CPU_REPACK") {
                            repack_buffer_type = extra_types[i];
                            break;
                        }
                    }
                }
            }
        }

        ggml_init_params metadata{};
        metadata.mem_size = kMetadataBytes;
        metadata.mem_buffer = nullptr;
        metadata.no_alloc = true;
        context = ggml_init(metadata);
    }

    ~UpstreamCpuExecutor() {
        repacked_weights.clear();
        if (context) ggml_free(context);
        if (backend) ggml_backend_free(backend);
        if (threadpool) ggml_threadpool_free(threadpool);
    }
};

ggml_tensor* get_repacked_q4k_weight(
    UpstreamCpuExecutor& executor,
    std::span<const std::byte> payload,
    std::uint32_t type,
    std::size_t input_features,
    std::size_t rows) {
    if (type != GGML_TYPE_Q4_K || !executor.repack_buffer_type
        || input_features == 0 || rows == 0 || rows % 8U != 0U
        || payload.size() > UpstreamCpuExecutor::kRepackedWeightBudget
        || executor.repacked_weight_bytes >
            UpstreamCpuExecutor::kRepackedWeightBudget - payload.size()) {
        return nullptr;
    }

    const auto found = executor.repacked_weights.find(payload.data());
    if (found != executor.repacked_weights.end()) {
        const auto& cached = *found->second;
        if (cached.type == type && cached.input_features == input_features && cached.rows == rows
            && cached.bytes == payload.size()) {
            return cached.tensor;
        }
        return nullptr;
    }

    auto packed = std::make_unique<RepackedWeight>();
    ggml_init_params metadata{};
    metadata.mem_size = ggml_tensor_overhead() * 4U;
    metadata.mem_buffer = nullptr;
    metadata.no_alloc = true;
    packed->context = ggml_init(metadata);
    if (!packed->context) return nullptr;

    packed->tensor = ggml_new_tensor_2d(
        packed->context, static_cast<enum ggml_type>(type),
        static_cast<std::int64_t>(input_features),
        static_cast<std::int64_t>(rows));
    if (!packed->tensor) return nullptr;

    packed->buffer = ggml_backend_alloc_ctx_tensors_from_buft(
        packed->context, executor.repack_buffer_type);
    if (!packed->buffer) return nullptr;
    ggml_backend_buffer_set_usage(packed->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(packed->tensor, payload.data(), 0, payload.size());

    packed->type = type;
    packed->input_features = input_features;
    packed->rows = rows;
    packed->bytes = payload.size();
    auto* result = packed->tensor;
    executor.repacked_weight_bytes += payload.size();
    executor.repacked_weights.emplace(payload.data(), std::move(packed));

    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set(std::memory_order_relaxed)) {
        std::fputs("NEW1_GGML_CPU_Q4_REPACK=active\n", stderr);
    }
    return result;
}
UpstreamCpuExecutor& upstream_cpu_executor() {
    static UpstreamCpuExecutor executor;
    return executor;
}

bool compute_graph(UpstreamCpuExecutor& executor, ggml_cgraph* graph) {
    return graph && executor.backend
        && ggml_backend_graph_compute(executor.backend, graph) == GGML_STATUS_SUCCESS;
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

        auto* weight = get_repacked_q4k_weight(
            executor, weights, ggml_type, input_features, output_features);
        if (!weight) {
            weight = ggml_new_tensor_2d(
                ctx, static_cast<enum ggml_type>(ggml_type),
                static_cast<std::int64_t>(input_features),
                static_cast<std::int64_t>(output_features));
            if (!weight) return false;
            // Non-repacked GGUF tensors remain zero-copy.
            weight->data = const_cast<std::byte*>(weights.data());
        }
        auto* activation = ggml_new_tensor_2d(
            ctx, GGML_TYPE_F32,
            static_cast<std::int64_t>(input_features),
            static_cast<std::int64_t>(batch_size));
        if (!activation) return false;

        // NEW_1 stores activations feature-major/token-inner, while ggml's
        // [K, N] tensors store each token's K features contiguously.
        auto& ggml_input = executor.input_scratch;
        ggml_input.resize(input.size());
        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t feature = 0; feature < input_features; ++feature) {
                ggml_input[token * input_features + feature] =
                    input[feature * batch_size + token];
            }
        }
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
        auto& executor = upstream_cpu_executor();
        if (!executor.context || !executor.threadpool || threads != 4U) return false;
        std::lock_guard lock(executor.dispatch_mutex);
        ggml_reset(executor.context);
        auto* ctx = executor.context;

        auto* activation = ggml_new_tensor_2d(
            ctx, GGML_TYPE_F32,
            static_cast<std::int64_t>(input_features),
            static_cast<std::int64_t>(batch_size));
        auto* first_weight = get_repacked_q4k_weight(
            executor, first_weights, first_type, input_features, first_rows);
        auto* second_weight = get_repacked_q4k_weight(
            executor, second_weights, second_type, input_features, second_rows);
        if (!first_weight) {
            first_weight = ggml_new_tensor_2d(
                ctx, static_cast<enum ggml_type>(first_type),
                static_cast<std::int64_t>(input_features),
                static_cast<std::int64_t>(first_rows));
            if (first_weight) first_weight->data = const_cast<std::byte*>(first_weights.data());
        }
        if (!second_weight) {
            second_weight = ggml_new_tensor_2d(
                ctx, static_cast<enum ggml_type>(second_type),
                static_cast<std::int64_t>(input_features),
                static_cast<std::int64_t>(second_rows));
            if (second_weight) second_weight->data = const_cast<std::byte*>(second_weights.data());
        }
        if (!activation || !first_weight || !second_weight) return false;

        auto& ggml_input = executor.input_scratch;
        ggml_input.resize(input.size());
        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t feature = 0; feature < input_features; ++feature) {
                ggml_input[token * input_features + feature] =
                    input[feature * batch_size + token];
            }
        }
        activation->data = ggml_input.data();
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


bool ggml_cpu_q6k_matvec_direct(
    std::span<const std::byte> weights,
    std::size_t input_features,
    std::size_t output_features,
    std::span<const float> input,
    std::span<float> output) {
    // The pinned ggml row-dot is compiled for the selected CPU ISA. Keep the
    // native NEW_1 Q6_K R4 implementation as the runtime fallback.
    static const auto capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 != FeatureSupport::Supported
        || capabilities.fma != FeatureSupport::Supported
        || capabilities.f16c != FeatureSupport::Supported) {
        return false;
    }

    constexpr std::size_t block_elements = 256U;
    if (input_features == 0U || input_features % block_elements != 0U
        || output_features == 0U
        || input_features > static_cast<std::size_t>(std::numeric_limits<int>::max())
        || input.size() != input_features || output.size() != output_features) {
        return false;
    }

    const auto row_bytes_optional = ggml_storage_size_bytes(14U, input_features);
    if (!row_bytes_optional
        || *row_bytes_optional != (input_features / block_elements) * sizeof(block_q6_K)
        || output_features > std::numeric_limits<std::size_t>::max() / *row_bytes_optional
        || weights.size() != output_features * *row_bytes_optional) {
        return false;
    }
    for (const float value : input) {
        if (!std::isfinite(value)) return false;
    }

    const std::size_t blocks_per_row = input_features / block_elements;
    if (blocks_per_row > std::numeric_limits<std::size_t>::max() / sizeof(block_q8_K)) {
        return false;
    }
    std::vector<block_q8_K> activation_blocks(blocks_per_row);
    quantize_row_q8_K(
        input.data(), activation_blocks.data(), static_cast<std::int64_t>(input_features));

    const auto* quantized_rows = reinterpret_cast<const block_q6_K*>(weights.data());
    const std::size_t activation_bytes = activation_blocks.size() * sizeof(block_q8_K);
    const std::size_t row_bytes = *row_bytes_optional;
    const auto run_rows = [&](std::size_t begin, std::size_t end) {
        for (std::size_t row = begin; row < end; ++row) {
            float result = 0.0F;
            ggml_vec_dot_q6_K_q8_K(
                static_cast<int>(input_features),
                &result,
                sizeof(result),
                quantized_rows + row * blocks_per_row,
                row_bytes,
                activation_blocks.data(),
                activation_bytes,
                1);
            output[row] = result;
        }
    };

    auto& pool = CpuThreadPool::instance();
    const std::size_t workers = pool.concurrency();
    if (workers > 1U && output_features >= workers * 2U) {
        const std::size_t target_chunks = workers * 8U;
        const std::size_t grain = std::max<std::size_t>(
            1U, (output_features + target_chunks - 1U) / target_chunks);
        pool.parallel_for(output_features, grain, run_rows);
    } else {
        run_rows(0U, output_features);
    }
    return true;
}

} // namespace inference
