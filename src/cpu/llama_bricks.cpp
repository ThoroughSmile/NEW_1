#include "inference/cpu/llama_bricks.hpp"

#include "inference/cpu/cpu_thread_pool.hpp"
#include "inference/cpu/qwen35_recurrent.hpp"

#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <llama.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <string_view>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef INFERENCE_USE_LLAMA_BRICKS
#define INFERENCE_USE_LLAMA_BRICKS 0
#endif

namespace inference {
namespace {

CpuBrickBackend parse_backend_setting(const char* value) noexcept {
    if (value == nullptr) return CpuBrickBackend::Inherit;
    if (std::strcmp(value, "llama") == 0 || std::strcmp(value, "ggml") == 0) {
        return CpuBrickBackend::LlamaCppCpu;
    }
    if (std::strcmp(value, "native") == 0) return CpuBrickBackend::Native;
    return CpuBrickBackend::Inherit;
}

CpuBrickBackend initial_backend() noexcept {
    const auto from_environment = parse_backend_setting(
        std::getenv("INFERENCE_CPU_BRICK_BACKEND"));
    if (from_environment != CpuBrickBackend::Inherit) return from_environment;
#if INFERENCE_USE_LLAMA_BRICKS
    return CpuBrickBackend::LlamaCppCpu;
#else
    return CpuBrickBackend::Native;
#endif
}

constexpr std::array<const char*, static_cast<std::size_t>(CpuBrick::Count)> brick_environment_names{
    "INFERENCE_CPU_BRICK_DEQUANTIZE",
    "INFERENCE_CPU_BRICK_LINEAR",
    "INFERENCE_CPU_BRICK_LINEAR_CONCAT",
    "INFERENCE_CPU_BRICK_F32_MATMUL",
    "INFERENCE_CPU_BRICK_RMS_NORM",
    "INFERENCE_CPU_BRICK_RMS_NORM_GATED",
    "INFERENCE_CPU_BRICK_L2_NORMALIZE",
    "INFERENCE_CPU_BRICK_SILU",
    "INFERENCE_CPU_BRICK_SIGMOID",
    "INFERENCE_CPU_BRICK_SOFTPLUS",
    "INFERENCE_CPU_BRICK_SWIGLU",
    "INFERENCE_CPU_BRICK_SOFTMAX",
    "INFERENCE_CPU_BRICK_GATED_DELTA_STEP",
    "INFERENCE_CPU_BRICK_GATED_DELTA_PREFILL",
    "INFERENCE_CPU_BRICK_SSM_CONVOLUTION",
    "INFERENCE_CPU_BRICK_ATTENTION_DOT",
    "INFERENCE_CPU_BRICK_ATTENTION_WEIGHTED_ACCUMULATE",
    "INFERENCE_CPU_BRICK_ATTENTION_DOT4",
    "INFERENCE_CPU_BRICK_ATTENTION_WEIGHTED_ACCUMULATE4",
    "INFERENCE_CPU_BRICK_ATTENTION_PREFILL",
    "INFERENCE_CPU_BRICK_SAMPLING"
};

std::array<CpuBrickBackend, static_cast<std::size_t>(CpuBrick::Count)>
initial_brick_overrides() noexcept {
    std::array<CpuBrickBackend, static_cast<std::size_t>(CpuBrick::Count)> values{};
    values.fill(CpuBrickBackend::Inherit);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = parse_backend_setting(std::getenv(brick_environment_names[i]));
    }
    return values;
}

std::atomic<CpuBrickBackend> selected_backend{initial_backend()};
std::array<CpuBrickBackend, static_cast<std::size_t>(CpuBrick::Count)> brick_overrides =
    initial_brick_overrides();

constexpr std::size_t max_ggml_type_overrides = 256U;
using GgmlTypeOverrides = std::array<CpuBrickBackend, max_ggml_type_overrides>;

GgmlTypeOverrides initial_type_overrides(const char* prefix) noexcept {
    GgmlTypeOverrides values{};
    values.fill(CpuBrickBackend::Inherit);
    for (std::size_t type = 0; type < values.size(); ++type) {
        char variable[96]{};
        const int written = std::snprintf(
            variable, sizeof(variable), "%s_TYPE_%zu", prefix, type);
        if (written > 0 && static_cast<std::size_t>(written) < sizeof(variable)) {
            values[type] = parse_backend_setting(std::getenv(variable));
        }
    }
    return values;
}

GgmlTypeOverrides dequantize_type_overrides =
    initial_type_overrides("INFERENCE_CPU_BRICK_DEQUANTIZE");
GgmlTypeOverrides linear_type_overrides =
    initial_type_overrides("INFERENCE_CPU_BRICK_LINEAR");
GgmlTypeOverrides linear_concat_type_overrides =
    initial_type_overrides("INFERENCE_CPU_BRICK_LINEAR_CONCAT");

struct BackendOwner {
    ggml_backend_t backend{ggml_backend_cpu_init()};

    BackendOwner() {
        if (backend == nullptr) {
            throw std::runtime_error("llama.cpp GGML CPU backend initialization failed.");
        }
    }

    ~BackendOwner() {
        if (backend != nullptr) {
            ggml_backend_free(backend);
        }
    }

    BackendOwner(const BackendOwner&) = delete;
    BackendOwner& operator=(const BackendOwner&) = delete;
};

ggml_backend_t backend() {
    static BackendOwner owner;
    const auto threads = CpuThreadPool::instance().concurrency();
    ggml_backend_cpu_set_n_threads(
        owner.backend,
        static_cast<int>(std::clamp<std::size_t>(threads, 1U, 64U)));
    return owner.backend;
}

class ContextOwner {
public:
    explicit ContextOwner(std::size_t memory_bytes, bool no_alloc = false) {
        ggml_init_params params{};
        params.mem_size = memory_bytes;
        params.mem_buffer = nullptr;
        params.no_alloc = no_alloc;
        context_ = ggml_init(params);
        if (context_ == nullptr) {
            throw std::bad_alloc();
        }
    }

    ~ContextOwner() {
        if (context_ != nullptr) {
            ggml_free(context_);
        }
    }

    ContextOwner(const ContextOwner&) = delete;
    ContextOwner& operator=(const ContextOwner&) = delete;

    [[nodiscard]] ggml_context* get() const noexcept { return context_; }

private:
    ggml_context* context_{nullptr};
};

std::size_t checked_multiply(std::size_t left, std::size_t right, const char* label) {
    if (right != 0U && left > std::numeric_limits<std::size_t>::max() / right) {
        throw std::invalid_argument(std::string(label) + " element count overflows size_t.");
    }
    return left * right;
}

std::size_t checked_add(std::size_t left, std::size_t right, const char* label) {
    if (left > std::numeric_limits<std::size_t>::max() - right) {
        throw std::invalid_argument(std::string(label) + " element count overflows size_t.");
    }
    return left + right;
}

std::size_t checked_bytes(std::size_t elements, std::size_t element_size, const char* label) {
    if (elements > std::numeric_limits<std::size_t>::max() / element_size) {
        throw std::invalid_argument(std::string(label) + " byte size overflows size_t.");
    }
    return elements * element_size;
}

std::size_t graph_memory(std::size_t float_elements) {
    const auto payload_bytes = checked_bytes(float_elements, sizeof(float), "GGML graph");
    constexpr std::size_t metadata_reserve = 4U * 1024U * 1024U;
    if (payload_bytes > std::numeric_limits<std::size_t>::max() - metadata_reserve) {
        throw std::invalid_argument("GGML graph memory size overflows size_t.");
    }
    return std::max<std::size_t>(16U * 1024U * 1024U, payload_bytes + metadata_reserve);
}

enum ggml_type convert_type(std::uint32_t type) {
    switch (type) {
    case 0: return GGML_TYPE_F32;
    case 1: return GGML_TYPE_F16;
    case 2: return GGML_TYPE_Q4_0;
    case 3: return GGML_TYPE_Q4_1;
    case 6: return GGML_TYPE_Q5_0;
    case 7: return GGML_TYPE_Q5_1;
    case 8: return GGML_TYPE_Q8_0;
    case 10: return GGML_TYPE_Q2_K;
    case 11: return GGML_TYPE_Q3_K;
    case 12: return GGML_TYPE_Q4_K;
    case 13: return GGML_TYPE_Q5_K;
    case 14: return GGML_TYPE_Q6_K;
    case 15: return GGML_TYPE_Q8_K;
    case 16: return GGML_TYPE_IQ2_XXS;
    case 17: return GGML_TYPE_IQ2_XS;
    case 18: return GGML_TYPE_IQ3_XXS;
    case 19: return GGML_TYPE_IQ1_S;
    case 20: return GGML_TYPE_IQ4_NL;
    case 21: return GGML_TYPE_IQ3_S;
    case 22: return GGML_TYPE_IQ2_S;
    case 23: return GGML_TYPE_IQ4_XS;
    case 29: return GGML_TYPE_IQ1_M;
    case 30: return GGML_TYPE_BF16;
    default:
        throw std::invalid_argument("This GGML type is not mapped by the experimental llama-brick adapter.");
    }
}

bool has_dequantizer(std::uint32_t type) noexcept {
    try {
        const auto ggml = convert_type(type);
        if (ggml == GGML_TYPE_F32 || ggml == GGML_TYPE_F16 || ggml == GGML_TYPE_BF16) {
            return true;
        }
        const auto* traits = ggml_get_type_traits(ggml);
        return traits != nullptr && traits->to_float != nullptr;
    } catch (...) {
        return false;
    }
}

bool has_linear_kernel(std::uint32_t type) noexcept {
    try {
        const auto ggml = convert_type(type);
        if (!ggml_is_quantized(ggml)) {
            return ggml == GGML_TYPE_F32 || ggml == GGML_TYPE_F16 || ggml == GGML_TYPE_BF16;
        }
        const auto* traits = ggml_get_type_traits_cpu(ggml);
        return traits != nullptr && traits->vec_dot != nullptr;
    } catch (...) {
        return false;
    }
}

void execute_graph(ggml_context* context, ggml_tensor* const* outputs, std::size_t output_count) {
    auto* graph = ggml_new_graph(context);
    if (graph == nullptr) {
        throw std::bad_alloc();
    }
    for (std::size_t i = 0; i < output_count; ++i) {
        if (outputs[i] == nullptr) {
            throw std::runtime_error("GGML graph contains a null output tensor.");
        }
        ggml_build_forward_expand(graph, outputs[i]);
    }
    const auto status = ggml_backend_graph_compute(backend(), graph);
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string("llama.cpp GGML CPU graph execution failed: ")
            + ggml_status_to_string(status));
    }
    ggml_backend_synchronize(backend());
}

void require_same_sizes(
    std::span<const float> input,
    std::span<float> output,
    const char* operation) {
    if (input.size() != output.size()) {
        throw std::invalid_argument(std::string(operation) + " input/output sizes do not match.");
    }
}

ggml_tensor* new_vector(ggml_context* context, std::span<const float> values) {
    if (values.size() > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::invalid_argument("GGML vector length exceeds int64.");
    }
    auto* tensor = ggml_new_tensor_1d(
        context, GGML_TYPE_F32, static_cast<std::int64_t>(values.size()));
    if (tensor == nullptr || tensor->data == nullptr) {
        throw std::bad_alloc();
    }
    if (!values.empty()) {
        std::memcpy(tensor->data, values.data(), values.size_bytes());
    }
    return tensor;
}

void copy_vector(const ggml_tensor* tensor, std::span<float> output, const char* label) {
    if (tensor == nullptr || tensor->data == nullptr || output.size() != ggml_nelements(tensor)) {
        throw std::runtime_error(std::string("llama.cpp GGML returned an invalid ") + label + ".");
    }
    if (!output.empty()) {
        std::memcpy(output.data(), tensor->data, output.size_bytes());
    }
}

void validate_matrix_dimensions(
    std::size_t input_features,
    std::size_t output_features,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    if (input_features == 0 || output_features == 0 || batch_size == 0
        || input_features > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
        || output_features > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
        || batch_size > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
        || batch_size > std::numeric_limits<std::size_t>::max() / input_features
        || batch_size > std::numeric_limits<std::size_t>::max() / output_features
        || input.size() != input_features * batch_size
        || output.size() != output_features * batch_size) {
        throw std::invalid_argument("llama.cpp GGML linear dimensions do not match the supplied spans.");
    }
}

ggml_tensor* make_borrowed_weight_tensor(
    ContextOwner& owner,
    std::uint32_t type,
    std::span<const std::byte> payload,
    std::size_t input_features,
    std::size_t output_features) {
    const auto ggml_type_value = convert_type(type);
    if (input_features > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
        || output_features > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::invalid_argument("llama.cpp GGML weight dimensions exceed int64.");
    }
    const auto expected_row_bytes = ggml_row_size(
        ggml_type_value, static_cast<std::int64_t>(input_features));
    if (expected_row_bytes <= 0
        || output_features > std::numeric_limits<std::size_t>::max()
            / static_cast<std::size_t>(expected_row_bytes)
        || payload.size() != output_features * static_cast<std::size_t>(expected_row_bytes)) {
        throw std::invalid_argument("llama.cpp GGML weight payload size does not match its tensor dimensions.");
    }
    auto* tensor = ggml_new_tensor_2d(
        owner.get(), ggml_type_value,
        static_cast<std::int64_t>(input_features),
        static_cast<std::int64_t>(output_features));
    if (tensor == nullptr) {
        throw std::bad_alloc();
    }
    tensor->data = const_cast<std::byte*>(payload.data());
    return tensor;
}

void fill_activation_matrix(
    ggml_tensor* tensor,
    std::span<const float> input,
    std::size_t input_features,
    std::size_t batch_size) {
    if (tensor == nullptr || tensor->data == nullptr
        || ggml_nelements(tensor) != static_cast<std::int64_t>(input.size())) {
        throw std::runtime_error("llama.cpp GGML activation tensor allocation failed.");
    }
    auto* destination = static_cast<float*>(tensor->data);
    // The engine exposes [feature, batch] with batch elements adjacent. GGML
    // stores dim-0 contiguously, so copy to [batch, feature] before matmul.
    for (std::size_t batch = 0; batch < batch_size; ++batch) {
        for (std::size_t feature = 0; feature < input_features; ++feature) {
            destination[batch * input_features + feature] =
                input[feature * batch_size + batch];
        }
    }
}

void copy_activation_matrix(
    const ggml_tensor* tensor,
    std::span<float> output,
    std::size_t output_features,
    std::size_t batch_size) {
    if (tensor == nullptr || tensor->data == nullptr
        || ggml_nelements(tensor) != static_cast<std::int64_t>(output.size())) {
        throw std::runtime_error("llama.cpp GGML output tensor allocation failed.");
    }
    const auto* source = static_cast<const float*>(tensor->data);
    for (std::size_t batch = 0; batch < batch_size; ++batch) {
        for (std::size_t feature = 0; feature < output_features; ++feature) {
            output[feature * batch_size + batch] =
                source[batch * output_features + feature];
        }
    }
}

} // namespace

void set_cpu_brick_backend(CpuBrickBackend backend_value) noexcept {
    if (backend_value == CpuBrickBackend::Inherit) return;
    selected_backend.store(backend_value, std::memory_order_release);
}

void set_cpu_brick_backend(CpuBrick brick, CpuBrickBackend backend_value) noexcept {
    const auto index = static_cast<std::size_t>(brick);
    if (index < brick_overrides.size()) {
        brick_overrides[index] = backend_value;
    }
}

CpuBrickBackend cpu_brick_backend() noexcept {
    return selected_backend.load(std::memory_order_acquire);
}

CpuBrickBackend cpu_brick_backend(CpuBrick brick) noexcept {
    const auto index = static_cast<std::size_t>(brick);
    if (index >= brick_overrides.size()) {
        return selected_backend.load(std::memory_order_acquire);
    }
    const auto override_backend = brick_overrides[index];
    return override_backend == CpuBrickBackend::Inherit
        ? selected_backend.load(std::memory_order_acquire)
        : override_backend;
}

void set_cpu_brick_backend(
    CpuBrick brick, std::uint32_t ggml_type, CpuBrickBackend backend_value) noexcept {
    if (ggml_type >= max_ggml_type_overrides) return;
    auto* overrides = brick == CpuBrick::Dequantize ? &dequantize_type_overrides
        : brick == CpuBrick::Linear ? &linear_type_overrides
        : brick == CpuBrick::LinearConcat ? &linear_concat_type_overrides
        : nullptr;
    if (overrides != nullptr) {
        (*overrides)[ggml_type] = backend_value;
    }
}

CpuBrickBackend cpu_brick_backend(CpuBrick brick, std::uint32_t ggml_type) noexcept {
    if (ggml_type < max_ggml_type_overrides) {
        const auto type = static_cast<std::size_t>(ggml_type);
        const auto* overrides = brick == CpuBrick::Dequantize ? &dequantize_type_overrides
            : brick == CpuBrick::Linear ? &linear_type_overrides
            : brick == CpuBrick::LinearConcat ? &linear_concat_type_overrides
            : nullptr;
        if (overrides != nullptr && (*overrides)[type] != CpuBrickBackend::Inherit) {
            return (*overrides)[type];
        }
    }
    return cpu_brick_backend(brick);
}

bool llama_bricks_supports_dequantize(std::uint32_t ggml_type) noexcept {
    return has_dequantizer(ggml_type);
}

bool llama_bricks_supports_linear(std::uint32_t ggml_type) noexcept {
    return has_linear_kernel(ggml_type);
}

std::optional<std::size_t> llama_bricks_storage_size_bytes(
    std::uint32_t ggml_type, std::size_t element_count) noexcept {
    try {
        const auto type = convert_type(ggml_type);
        const auto block = ggml_blck_size(type);
        const auto bytes = ggml_type_size(type);
        if (block <= 0 || bytes == 0
            || element_count % static_cast<std::size_t>(block) != 0) {
            return std::nullopt;
        }
        const auto blocks = element_count / static_cast<std::size_t>(block);
        if (blocks > std::numeric_limits<std::size_t>::max() / bytes) {
            return std::nullopt;
        }
        return blocks * bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void llama_bricks_dequantize(
    std::uint32_t ggml_type,
    std::span<const std::byte> encoded,
    std::span<float> output) {
    const auto type = convert_type(ggml_type);
    if (output.size() > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::invalid_argument("llama.cpp GGML dequantization length exceeds int64.");
    }
    if (output.empty()) return;

    if (type == GGML_TYPE_F32) {
        if (encoded.size() != output.size_bytes()) {
            throw std::invalid_argument("F32 GGML tensor byte count is invalid.");
        }
        std::memcpy(output.data(), encoded.data(), encoded.size());
        return;
    }
    if (type == GGML_TYPE_F16) {
        if (encoded.size() != output.size() * sizeof(ggml_fp16_t)) {
            throw std::invalid_argument("F16 GGML tensor byte count is invalid.");
        }
        ggml_cpu_fp16_to_fp32(
            reinterpret_cast<const ggml_fp16_t*>(encoded.data()),
            output.data(), static_cast<std::int64_t>(output.size()));
        return;
    }
    if (type == GGML_TYPE_BF16) {
        if (encoded.size() != output.size() * sizeof(ggml_bf16_t)) {
            throw std::invalid_argument("BF16 GGML tensor byte count is invalid.");
        }
        ggml_cpu_bf16_to_fp32(
            reinterpret_cast<const ggml_bf16_t*>(encoded.data()),
            output.data(), static_cast<std::int64_t>(output.size()));
        return;
    }

    const auto block = ggml_blck_size(type);
    const auto block_bytes = ggml_type_size(type);
    if (block <= 0 || block_bytes == 0
        || output.size() % static_cast<std::size_t>(block) != 0
        || encoded.size() != (output.size() / static_cast<std::size_t>(block)) * block_bytes) {
        throw std::invalid_argument("Quantized GGML tensor byte count is invalid.");
    }

    const auto* traits = ggml_get_type_traits(type);
    if (traits == nullptr || traits->to_float == nullptr) {
        throw std::invalid_argument("llama.cpp GGML has no dequantizer for this type.");
    }
    traits->to_float(encoded.data(), output.data(), static_cast<std::int64_t>(output.size()));
}

void llama_bricks_linear(
    std::uint32_t ggml_type,
    std::span<const std::byte> encoded_weights,
    std::size_t input_features,
    std::size_t output_features,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    validate_matrix_dimensions(
        input_features, output_features, input, batch_size, output);
    if (!has_linear_kernel(ggml_type)) {
        throw std::invalid_argument("The pinned llama.cpp GGML CPU backend does not expose a matmul kernel for this type.");
    }

    const auto input_count = input_features * batch_size;
    const auto output_count = output_features * batch_size;
    ContextOwner weights_context(1U * 1024U * 1024U, true);
    auto* weights = make_borrowed_weight_tensor(
        weights_context, ggml_type, encoded_weights, input_features, output_features);

    ContextOwner compute_context(graph_memory(input_count + output_count));
    auto* activations = ggml_new_tensor_2d(
        compute_context.get(), GGML_TYPE_F32,
        static_cast<std::int64_t>(input_features),
        static_cast<std::int64_t>(batch_size));
    if (activations == nullptr || activations->data == nullptr) {
        throw std::bad_alloc();
    }
    fill_activation_matrix(activations, input, input_features, batch_size);

    auto* result = ggml_mul_mat(compute_context.get(), weights, activations);
    ggml_tensor* outputs[] = {result};
    execute_graph(compute_context.get(), outputs, 1);
    copy_activation_matrix(result, output, output_features, batch_size);
}

void llama_bricks_linear_concat(
    std::uint32_t first_type,
    std::span<const std::byte> first_weights,
    std::size_t first_rows,
    std::uint32_t second_type,
    std::span<const std::byte> second_weights,
    std::size_t second_rows,
    std::size_t input_features,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    if (first_rows > std::numeric_limits<std::size_t>::max() - second_rows) {
        throw std::invalid_argument("Concatenated GGML output row count overflows size_t.");
    }
    const auto total_rows = first_rows + second_rows;
    validate_matrix_dimensions(
        input_features, total_rows, input, batch_size, output);
    if (!has_linear_kernel(first_type) || !has_linear_kernel(second_type)) {
        throw std::invalid_argument("llama.cpp GGML does not support one of the concatenated matmul types.");
    }

    ContextOwner weights_context(2U * 1024U * 1024U, true);
    auto* first = make_borrowed_weight_tensor(
        weights_context, first_type, first_weights, input_features, first_rows);
    auto* second = make_borrowed_weight_tensor(
        weights_context, second_type, second_weights, input_features, second_rows);

    const auto input_count = input_features * batch_size;
    const auto output_count = total_rows * batch_size;
    ContextOwner compute_context(graph_memory(input_count + output_count * 2U));
    auto* activations = ggml_new_tensor_2d(
        compute_context.get(), GGML_TYPE_F32,
        static_cast<std::int64_t>(input_features),
        static_cast<std::int64_t>(batch_size));
    if (activations == nullptr || activations->data == nullptr) {
        throw std::bad_alloc();
    }
    fill_activation_matrix(activations, input, input_features, batch_size);

    auto* first_result = ggml_mul_mat(compute_context.get(), first, activations);
    auto* second_result = ggml_mul_mat(compute_context.get(), second, activations);
    ggml_tensor* outputs[] = {first_result, second_result};
    execute_graph(compute_context.get(), outputs, 2);

    copy_activation_matrix(
        first_result, output.first(first_rows * batch_size), first_rows, batch_size);
    copy_activation_matrix(
        second_result, output.subspan(first_rows * batch_size), second_rows, batch_size);
}


void llama_bricks_gated_delta_prefill(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> gate,
    std::span<const float> beta,
    std::size_t batch_size,
    Qwen35GatedDeltaState& state,
    std::span<float> output) {
    if (batch_size == 0 || state.heads == 0 || state.dimension == 0
        || state.heads > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
        || state.dimension > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
        || batch_size > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::invalid_argument("llama.cpp GGML GDN dimensions are invalid.");
    }
    const auto vector_size = checked_multiply(state.heads, state.dimension, "GGML GDN vector");
    const auto activation_count = checked_multiply(vector_size, batch_size, "GGML GDN activations");
    const auto gate_count = checked_multiply(state.heads, batch_size, "GGML GDN gates");
    const auto state_count = checked_multiply(vector_size, state.dimension, "GGML GDN state");
    if (q.size() != activation_count || k.size() != activation_count
        || v.size() != activation_count || output.size() != activation_count
        || gate.size() != gate_count || beta.size() != gate_count
        || state.values.size() != state_count
        || batch_size > std::numeric_limits<std::size_t>::max() - state.dimension) {
        throw std::invalid_argument("llama.cpp GGML GDN spans or state have incompatible dimensions.");
    }

    const auto require_finite_values = [](std::span<const float> values, const char* label) {
        for (const float value : values) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument(std::string(label) + " contains a non-finite value.");
            }
        }
    };
    require_finite_values(q, "GDN query");
    require_finite_values(k, "GDN key");
    require_finite_values(v, "GDN value");
    require_finite_values(gate, "GDN gate");
    require_finite_values(beta, "GDN beta");
    for (const float value : gate) {
        if (!std::isfinite(std::exp(value))) {
            throw std::invalid_argument("GDN gate produces a non-finite state decay.");
        }
    }

    const auto qkv_elements = checked_multiply(activation_count, 3U, "GGML GDN QKV");
    const auto gate_beta_elements = checked_multiply(gate_count, 2U, "GGML GDN gates");
    const auto result_elements = checked_add(activation_count, state_count, "GGML GDN result");
    auto total_elements = checked_add(qkv_elements, gate_beta_elements, "GGML GDN graph");
    total_elements = checked_add(total_elements, state_count, "GGML GDN graph input state");
    total_elements = checked_add(total_elements, result_elements, "GGML GDN graph result");
    ContextOwner context{graph_memory(total_elements)};

    const auto make_qkv = [&](std::span<const float> source) {
        auto* tensor = ggml_new_tensor_4d(
            context.get(), GGML_TYPE_F32,
            static_cast<std::int64_t>(state.dimension),
            static_cast<std::int64_t>(state.heads),
            static_cast<std::int64_t>(batch_size), 1);
        if (tensor == nullptr || tensor->data == nullptr
            || ggml_nelements(tensor) != static_cast<std::int64_t>(activation_count)) {
            throw std::bad_alloc();
        }
        auto* destination = static_cast<float*>(tensor->data);
        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t head = 0; head < state.heads; ++head) {
                for (std::size_t feature = 0; feature < state.dimension; ++feature) {
                    destination[(token * state.heads + head) * state.dimension + feature] =
                        source[(head * state.dimension + feature) * batch_size + token];
                }
            }
        }
        return tensor;
    };

    auto* q_tensor = make_qkv(q);
    auto* k_tensor = make_qkv(k);
    auto* v_tensor = make_qkv(v);
    const auto make_gate = [&](std::span<const float> source) {
        auto* tensor = ggml_new_tensor_4d(
            context.get(), GGML_TYPE_F32, 1,
            static_cast<std::int64_t>(state.heads),
            static_cast<std::int64_t>(batch_size), 1);
        if (tensor == nullptr || tensor->data == nullptr
            || ggml_nelements(tensor) != static_cast<std::int64_t>(gate_count)) {
            throw std::bad_alloc();
        }
        auto* destination = static_cast<float*>(tensor->data);
        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t head = 0; head < state.heads; ++head) {
                destination[token * state.heads + head] = source[head * batch_size + token];
            }
        }
        return tensor;
    };
    auto* gate_tensor = make_gate(gate);
    auto* beta_tensor = make_gate(beta);

    auto* state_tensor = ggml_new_tensor_4d(
        context.get(), GGML_TYPE_F32,
        static_cast<std::int64_t>(state.dimension),
        static_cast<std::int64_t>(state.dimension),
        static_cast<std::int64_t>(state.heads), 1);
    if (state_tensor == nullptr || state_tensor->data == nullptr
        || ggml_nelements(state_tensor) != static_cast<std::int64_t>(state_count)) {
        throw std::bad_alloc();
    }
    std::memcpy(state_tensor->data, state.values.data(), state.values.size() * sizeof(float));

    auto* result = ggml_gated_delta_net_ext(
        context.get(), q_tensor, k_tensor, v_tensor,
        gate_tensor, beta_tensor, state_tensor,
        nullptr, nullptr, nullptr, nullptr, false);
    if (result == nullptr || result->data == nullptr
        || result->ne[0] != static_cast<std::int64_t>(vector_size)
        || result->ne[1] != static_cast<std::int64_t>(batch_size + state.dimension)
        || ggml_nelements(result) != static_cast<std::int64_t>(result_elements)) {
        throw std::runtime_error("llama.cpp GGML returned an invalid GDN output tensor.");
    }
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);

    const auto* result_data = static_cast<const float*>(result->data);
    for (std::size_t token = 0; token < batch_size; ++token) {
        for (std::size_t head = 0; head < state.heads; ++head) {
            for (std::size_t feature = 0; feature < state.dimension; ++feature) {
                output[(head * state.dimension + feature) * batch_size + token] =
                    result_data[(token * state.heads + head) * state.dimension + feature];
            }
        }
    }
    std::memcpy(
        state.values.data(),
        result_data + activation_count,
        state.values.size() * sizeof(float));
}

void llama_bricks_gated_delta_step(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> gate,
    std::span<const float> beta,
    Qwen35GatedDeltaState& state,
    std::span<float> output) {
    llama_bricks_gated_delta_prefill(q, k, v, gate, beta, 1U, state, output);
}

void llama_bricks_ssm_conv_step(
    std::span<const float> input,
    std::span<const float> kernel_weights,
    Qwen35ConvState& state,
    std::span<float> output) {
    if (state.channels == 0 || state.kernel_size < 2
        || state.channels > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
        || state.kernel_size > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::invalid_argument("llama.cpp GGML SSM convolution dimensions are invalid.");
    }
    const auto history_count = checked_multiply(
        state.channels, state.kernel_size - 1U, "GGML SSM convolution history");
    const auto kernel_count = checked_multiply(
        state.channels, state.kernel_size, "GGML SSM convolution kernel");
    if (input.size() != state.channels || output.size() != state.channels
        || state.values.size() != history_count || kernel_weights.size() != kernel_count) {
        throw std::invalid_argument("llama.cpp GGML SSM convolution spans have incompatible dimensions.");
    }
    const auto require_finite_values = [](std::span<const float> values, const char* label) {
        for (const float value : values) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument(std::string(label) + " contains a non-finite value.");
            }
        }
    };
    require_finite_values(input, "SSM convolution input");
    require_finite_values(kernel_weights, "SSM convolution kernel");

    const auto sx_elements = kernel_count;
    const auto total_elements = checked_add(
        checked_multiply(sx_elements, 2U, "GGML SSM convolution graph"),
        state.channels, "GGML SSM convolution graph");
    ContextOwner context{graph_memory(total_elements)};
    auto* sx = ggml_new_tensor_3d(
        context.get(), GGML_TYPE_F32,
        static_cast<std::int64_t>(state.kernel_size),
        static_cast<std::int64_t>(state.channels), 1);
    auto* kernel = ggml_new_tensor_2d(
        context.get(), GGML_TYPE_F32,
        static_cast<std::int64_t>(state.kernel_size),
        static_cast<std::int64_t>(state.channels));
    if (sx == nullptr || sx->data == nullptr || kernel == nullptr || kernel->data == nullptr
        || ggml_nelements(sx) != static_cast<std::int64_t>(kernel_count)
        || ggml_nelements(kernel) != static_cast<std::int64_t>(kernel_count)) {
        throw std::bad_alloc();
    }

    auto* sx_data = static_cast<float*>(sx->data);
    for (std::size_t channel = 0; channel < state.channels; ++channel) {
        for (std::size_t tap = 0; tap + 1U < state.kernel_size; ++tap) {
            sx_data[channel * state.kernel_size + tap] =
                state.values[tap * state.channels + channel];
        }
        sx_data[channel * state.kernel_size + state.kernel_size - 1U] = input[channel];
    }
    std::memcpy(kernel->data, kernel_weights.data(), kernel_weights.size_bytes());

    auto* result = ggml_ssm_conv(context.get(), sx, kernel);
    if (result == nullptr || result->data == nullptr
        || ggml_nelements(result) != static_cast<std::int64_t>(state.channels)) {
        throw std::runtime_error("llama.cpp GGML returned an invalid SSM convolution output.");
    }
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);
    copy_vector(result, output, "SSM convolution output");

    if (state.kernel_size > 2U) {
        std::move(
            state.values.begin() + static_cast<std::ptrdiff_t>(state.channels),
            state.values.end(), state.values.begin());
    }
    const auto last_offset = (state.kernel_size - 2U) * state.channels;
    std::copy(
        input.begin(), input.end(),
        state.values.begin() + static_cast<std::ptrdiff_t>(last_offset));
}


float llama_bricks_attention_dot_f32(
    std::span<const float> query,
    std::span<const float> key) {
    if (query.size() != key.size()) {
        throw std::invalid_argument("GGML attention query/key spans have different sizes.");
    }
    if (query.empty()) return 0.0F;
    const auto elements = checked_multiply(query.size(), 2U, "GGML attention dot");
    ContextOwner context{graph_memory(elements)};
    auto* q = new_vector(context.get(), query);
    auto* k = new_vector(context.get(), key);
    auto* result = ggml_sum(context.get(), ggml_mul(context.get(), q, k));
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);
    if (result == nullptr || result->data == nullptr || ggml_nelements(result) != 1) {
        throw std::runtime_error("llama.cpp GGML returned an invalid attention dot.");
    }
    return *static_cast<const float*>(result->data);
}

void llama_bricks_attention_weighted_accumulate_f32(
    std::span<float> output,
    std::span<const float> value,
    float probability) {
    if (output.size() != value.size() || !std::isfinite(probability)) {
        throw std::invalid_argument("GGML weighted-attention spans or probability are invalid.");
    }
    if (output.empty()) return;
    const auto elements = checked_add(
        checked_multiply(output.size(), 3U, "GGML attention accumulate"), 1U,
        "GGML attention accumulate");
    ContextOwner context{graph_memory(elements)};
    auto* out = new_vector(context.get(), std::span<const float>(output));
    auto* val = new_vector(context.get(), value);
    auto* scalar = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, 1);
    if (scalar == nullptr || scalar->data == nullptr) throw std::bad_alloc();
    *static_cast<float*>(scalar->data) = probability;
    auto* result = ggml_add(
        context.get(), out, ggml_mul(context.get(), val, scalar));
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);
    copy_vector(result, output, "weighted-attention output");
}

std::array<float, 4> llama_bricks_attention_dot4_f32(
    const std::array<std::span<const float>, 4>& queries,
    std::span<const float> key) {
    for (const auto query : queries) {
        if (query.size() != key.size()) {
            throw std::invalid_argument("GGML grouped attention query/key spans differ in size.");
        }
    }
    std::array<float, 4> result_values{};
    if (key.empty()) return result_values;
    const auto elements = checked_multiply(key.size(), 5U, "GGML grouped attention dot");
    ContextOwner context{graph_memory(elements)};
    auto* k = new_vector(context.get(), key);
    std::array<ggml_tensor*, 4> results{};
    for (std::size_t head = 0; head < 4U; ++head) {
        auto* q = new_vector(context.get(), queries[head]);
        results[head] = ggml_sum(context.get(), ggml_mul(context.get(), q, k));
    }
    execute_graph(context.get(), results.data(), results.size());
    for (std::size_t head = 0; head < 4U; ++head) {
        if (results[head] == nullptr || results[head]->data == nullptr
            || ggml_nelements(results[head]) != 1) {
            throw std::runtime_error("llama.cpp GGML returned an invalid grouped attention dot.");
        }
        result_values[head] = *static_cast<const float*>(results[head]->data);
    }
    return result_values;
}

void llama_bricks_attention_weighted_accumulate4_f32(
    const std::array<std::span<float>, 4>& outputs,
    std::span<const float> value,
    const std::array<float, 4>& probabilities) {
    for (std::size_t head = 0; head < 4U; ++head) {
        if (outputs[head].size() != value.size()
            || !std::isfinite(probabilities[head])) {
            throw std::invalid_argument("GGML grouped weighted-attention spans or probabilities are invalid.");
        }
    }
    if (value.empty()) return;
    const auto elements = checked_multiply(value.size(), 9U, "GGML grouped attention accumulate");
    ContextOwner context{graph_memory(checked_add(elements, 4U, "GGML grouped attention scalars"))};
    auto* val = new_vector(context.get(), value);
    std::array<ggml_tensor*, 4> results{};
    for (std::size_t head = 0; head < 4U; ++head) {
        auto* out = new_vector(context.get(), std::span<const float>(outputs[head]));
        auto* scalar = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, 1);
        if (scalar == nullptr || scalar->data == nullptr) throw std::bad_alloc();
        *static_cast<float*>(scalar->data) = probabilities[head];
        results[head] = ggml_add(
            context.get(), out, ggml_mul(context.get(), val, scalar));
    }
    execute_graph(context.get(), results.data(), results.size());
    for (std::size_t head = 0; head < 4U; ++head) {
        copy_vector(results[head], outputs[head], "grouped weighted-attention output");
    }
}

void llama_bricks_attention_prefill_f32(
    std::span<const float> queries,
    std::span<const float> keys,
    std::span<const float> values,
    std::size_t batch_size,
    std::size_t kv_tokens,
    std::size_t query_heads,
    std::size_t key_value_heads,
    std::size_t head_dimension,
    float score_scale,
    std::span<float> output) {
    if (batch_size == 0 || kv_tokens < batch_size
        || query_heads == 0 || key_value_heads == 0 || head_dimension == 0
        || query_heads % key_value_heads != 0
        || !std::isfinite(score_scale) || score_scale <= 0.0F) {
        throw std::invalid_argument("Fused attention prefill dimensions or scale are invalid.");
    }
    const auto query_row = checked_multiply(query_heads, head_dimension, "attention query");
    const auto query_elements = checked_multiply(batch_size, query_row, "attention query");
    const auto key_row = checked_multiply(key_value_heads, head_dimension, "attention KV");
    const auto kv_elements = checked_multiply(kv_tokens, key_row, "attention KV");
    if (queries.size() != query_elements || keys.size() != kv_elements
        || values.size() != kv_elements || output.size() != query_elements) {
        throw std::invalid_argument("Fused attention prefill spans do not match their dimensions.");
    }
    const auto int64_max = static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
    if (head_dimension > int64_max || query_heads > int64_max || key_value_heads > int64_max
        || batch_size > int64_max || kv_tokens > int64_max
        || query_elements > int64_max || kv_elements > int64_max) {
        throw std::invalid_argument("Fused attention prefill dimensions exceed GGML int64 limits.");
    }

    // Match llama.cpp's flash-attention padding. Masked padding is always -inf.
    constexpr std::size_t kv_alignment = 256U;
    if (kv_tokens > std::numeric_limits<std::size_t>::max() - (kv_alignment - 1U)) {
        throw std::invalid_argument("Fused attention KV padding overflows size_t.");
    }
    const auto padded_kv_tokens =
        ((kv_tokens + kv_alignment - 1U) / kv_alignment) * kv_alignment;
    if (padded_kv_tokens > int64_max) {
        throw std::invalid_argument("Fused attention padded KV length exceeds GGML int64 limits.");
    }
    const auto padded_kv_elements = checked_multiply(
        padded_kv_tokens, key_row, "padded attention KV");
    const auto mask_elements = checked_multiply(
        padded_kv_tokens, batch_size, "attention mask");
    auto graph_elements = checked_add(query_elements, query_elements, "attention graph");
    graph_elements = checked_add(
        graph_elements,
        checked_multiply(padded_kv_elements, 2U, "attention graph KV"),
        "attention graph");
    graph_elements = checked_add(graph_elements, mask_elements, "attention graph");

    ContextOwner context(graph_memory(graph_elements));
    auto* q_raw = ggml_new_tensor_3d(
        context.get(), GGML_TYPE_F32,
        static_cast<std::int64_t>(head_dimension),
        static_cast<std::int64_t>(query_heads),
        static_cast<std::int64_t>(batch_size));
    auto* k_raw = ggml_new_tensor_3d(
        context.get(), GGML_TYPE_F16,
        static_cast<std::int64_t>(head_dimension),
        static_cast<std::int64_t>(key_value_heads),
        static_cast<std::int64_t>(padded_kv_tokens));
    auto* v_raw = ggml_new_tensor_3d(
        context.get(), GGML_TYPE_F16,
        static_cast<std::int64_t>(head_dimension),
        static_cast<std::int64_t>(key_value_heads),
        static_cast<std::int64_t>(padded_kv_tokens));
    auto* mask = ggml_new_tensor_2d(
        context.get(), GGML_TYPE_F16,
        static_cast<std::int64_t>(padded_kv_tokens),
        static_cast<std::int64_t>(batch_size));
    if (q_raw == nullptr || q_raw->data == nullptr
        || k_raw == nullptr || k_raw->data == nullptr
        || v_raw == nullptr || v_raw->data == nullptr
        || mask == nullptr || mask->data == nullptr) {
        throw std::bad_alloc();
    }

    // Source spans are laid out [token][head][dimension]. These raw tensor
    // shapes preserve that storage; the views below produce the exact
    // [dimension][token][head] inputs expected by GGML flash attention.
    std::memcpy(q_raw->data, queries.data(), queries.size_bytes());
    std::memset(k_raw->data, 0, ggml_nbytes(k_raw));
    std::memset(v_raw->data, 0, ggml_nbytes(v_raw));
    ggml_cpu_fp32_to_fp16(
        keys.data(), static_cast<ggml_fp16_t*>(k_raw->data),
        static_cast<std::int64_t>(kv_elements));
    ggml_cpu_fp32_to_fp16(
        values.data(), static_cast<ggml_fp16_t*>(v_raw->data),
        static_cast<std::int64_t>(kv_elements));

    auto* q = ggml_permute(context.get(), q_raw, 0, 2, 1, 3);
    auto* k = ggml_permute(context.get(), k_raw, 0, 2, 1, 3);
    auto* v = ggml_permute(context.get(), v_raw, 0, 2, 1, 3);

    auto* mask_values = static_cast<ggml_fp16_t*>(mask->data);
    const auto allowed = ggml_fp32_to_fp16(0.0F);
    const auto blocked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    std::fill_n(mask_values, mask_elements, blocked);
    const auto first_query_position = kv_tokens - batch_size;
    for (std::size_t query = 0; query < batch_size; ++query) {
        const auto allowed_keys = first_query_position + query + 1U;
        std::fill_n(
            mask_values + query * padded_kv_tokens,
            allowed_keys,
            allowed);
    }

    auto* result = ggml_flash_attn_ext(
        context.get(), q, k, v, mask, score_scale, 0.0F, 0.0F);
    if (result == nullptr || result->data == nullptr) {
        throw std::runtime_error("GGML failed to construct the fused attention prefill operation.");
    }
    ggml_prec_set_acc(result, GGML_PREC_F32);
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);
    copy_vector(result, output, "fused attention prefill output");
}

void llama_bricks_rms_norm(
    std::span<const float> input,
    std::span<const float> weight,
    float epsilon,
    std::span<float> output) {
    require_same_sizes(input, output, "RMSNorm");
    if (input.size() != weight.size() || !(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("llama.cpp GGML RMSNorm dimensions or epsilon are invalid.");
    }
    if (output.empty()) return;
    ContextOwner context{graph_memory(input.size() * 4U + 8U)};
    auto* x = new_vector(context.get(), input);
    auto* w = new_vector(context.get(), weight);
    auto* normalized = ggml_rms_norm(context.get(), x, epsilon);
    auto* result = ggml_mul(context.get(), normalized, w);
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);
    copy_vector(result, output, "RMSNorm output");
}

void llama_bricks_rms_norm_gated(
    std::span<const float> input,
    std::span<const float> weight,
    std::span<const float> gate,
    float epsilon,
    std::span<float> output) {
    require_same_sizes(input, output, "gated RMSNorm");
    if (input.size() != weight.size() || input.size() != gate.size()
        || !(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("llama.cpp GGML gated RMSNorm dimensions or epsilon are invalid.");
    }
    if (output.empty()) return;
    ContextOwner context{graph_memory(input.size() * 7U + 8U)};
    auto* x = new_vector(context.get(), input);
    auto* w = new_vector(context.get(), weight);
    auto* g = new_vector(context.get(), gate);
    auto* normalized = ggml_rms_norm(context.get(), x, epsilon);
    auto* weighted = ggml_mul(context.get(), normalized, w);
    auto* gated = ggml_silu(context.get(), g);
    auto* result = ggml_mul(context.get(), weighted, gated);
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);
    copy_vector(result, output, "gated RMSNorm output");
}

void llama_bricks_l2_normalize(
    std::span<const float> input,
    float epsilon,
    std::span<float> output) {
    require_same_sizes(input, output, "L2 normalization");
    if (!(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("llama.cpp GGML L2 normalization epsilon is invalid.");
    }
    if (output.empty()) return;
    ContextOwner context{graph_memory(input.size() * 8U + 8U)};
    auto* x = new_vector(context.get(), input);
    auto* sum_squares = ggml_sum(context.get(), ggml_sqr(context.get(), x));
    auto* epsilon_tensor = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, 1);
    if (epsilon_tensor == nullptr || epsilon_tensor->data == nullptr) {
        throw std::bad_alloc();
    }
    *static_cast<float*>(epsilon_tensor->data) = epsilon;
    auto* denominator = ggml_sqrt(
        context.get(), ggml_add(context.get(), sum_squares, epsilon_tensor));
    auto* result = ggml_div(context.get(), x, denominator);
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);
    copy_vector(result, output, "L2 normalization output");
}

void llama_bricks_silu(std::span<const float> input, std::span<float> output) {
    require_same_sizes(input, output, "SiLU");
    if (input.empty()) return;
    ContextOwner context{graph_memory(input.size() * 2U + 8U)};
    auto* result = ggml_silu(context.get(), new_vector(context.get(), input));
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);
    copy_vector(result, output, "SiLU output");
}

void llama_bricks_sigmoid(std::span<const float> input, std::span<float> output) {
    require_same_sizes(input, output, "sigmoid");
    if (input.empty()) return;
    ContextOwner context{graph_memory(input.size() * 2U + 8U)};
    auto* result = ggml_sigmoid(context.get(), new_vector(context.get(), input));
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);
    copy_vector(result, output, "sigmoid output");
}

void llama_bricks_softplus(std::span<const float> input, std::span<float> output) {
    require_same_sizes(input, output, "softplus");
    if (input.empty()) return;
    ContextOwner context{graph_memory(input.size() * 2U + 8U)};
    auto* result = ggml_softplus(context.get(), new_vector(context.get(), input));
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);
    copy_vector(result, output, "softplus output");
}

void llama_bricks_swiglu(
    std::span<const float> gate,
    std::span<const float> up,
    std::span<float> output) {
    require_same_sizes(gate, output, "SwiGLU");
    if (gate.size() != up.size()) {
        throw std::invalid_argument("llama.cpp GGML SwiGLU input sizes do not match.");
    }
    if (output.empty()) return;
    ContextOwner context{graph_memory(gate.size() * 4U + 8U)};
    auto* g = new_vector(context.get(), gate);
    auto* u = new_vector(context.get(), up);
    auto* result = ggml_mul(context.get(), ggml_silu(context.get(), g), u);
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);
    copy_vector(result, output, "SwiGLU output");
}


std::uint32_t llama_bricks_sample_logits_f32(
    std::span<const float> logits,
    float temperature,
    float top_p,
    std::size_t top_k,
    std::mt19937_64& random) {
    if (logits.empty()) {
        throw std::invalid_argument("Cannot sample from an empty logit vector.");
    }
    if (!std::isfinite(temperature) || temperature < 0.0F
        || !std::isfinite(top_p) || top_p <= 0.0F || top_p > 1.0F
        || top_k > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Upstream sampler settings are invalid.");
    }

    std::vector<llama_token_data> candidates;
    candidates.reserve(logits.size());
    for (std::size_t index = 0; index < logits.size(); ++index) {
        const float value = logits[index];
        if (std::isnan(value) || value == std::numeric_limits<float>::infinity()) {
            throw std::invalid_argument("Logit vector contains NaN or positive infinity.");
        }
        if (value == -std::numeric_limits<float>::infinity()) {
            continue;
        }
        if (index > static_cast<std::size_t>(std::numeric_limits<llama_token>::max())) {
            throw std::invalid_argument("Vocabulary index exceeds the llama.cpp token range.");
        }
        candidates.push_back(llama_token_data{
            static_cast<llama_token>(index), value, 0.0F});
    }
    if (candidates.empty()) {
        throw std::invalid_argument("All logits are negative infinity.");
    }

    llama_sampler_chain_params params = llama_sampler_chain_default_params();
    llama_sampler* chain = llama_sampler_chain_init(params);
    if (chain == nullptr) {
        throw std::bad_alloc();
    }
    try {
        if (temperature == 0.0F) {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        } else {
            if (top_k != 0U) {
                llama_sampler_chain_add(
                    chain, llama_sampler_init_top_k(static_cast<std::int32_t>(top_k)));
            }
            if (top_p < 1.0F) {
                llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1U));
            }
            llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature));
            const auto seed = static_cast<std::uint32_t>(random());
            llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
        }
        llama_token_data_array distribution{
            candidates.data(), candidates.size(), -1, false
        };
        llama_sampler_apply(chain, &distribution);
        if (distribution.selected < 0
            || static_cast<std::size_t>(distribution.selected) >= distribution.size) {
            throw std::runtime_error("llama.cpp sampler did not select a valid candidate.");
        }
        const auto token = distribution.data[distribution.selected].id;
        llama_sampler_free(chain);
        chain = nullptr;
        if (token < 0) {
            throw std::runtime_error("llama.cpp sampler returned an invalid token ID.");
        }
        return static_cast<std::uint32_t>(token);
    } catch (...) {
        if (chain != nullptr) {
            llama_sampler_free(chain);
        }
        throw;
    }
}

void llama_bricks_softmax(
    std::span<const float> input,
    std::span<float> output) {
    require_same_sizes(input, output, "softmax");
    if (input.empty()) return;
    ContextOwner context{graph_memory(input.size() * 3U + 8U)};
    auto* result = ggml_soft_max(context.get(), new_vector(context.get(), input));
    ggml_tensor* outputs[] = {result};
    execute_graph(context.get(), outputs, 1);
    copy_vector(result, output, "softmax output");
}

} // namespace inference
