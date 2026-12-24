#include "inference/vulkan/ggml_vulkan_linear.hpp"
#include "inference/vulkan/device_policy.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifndef INFERENCE_HAS_GGML_VULKAN
#define INFERENCE_HAS_GGML_VULKAN 0
#endif

#if INFERENCE_HAS_GGML_VULKAN
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#endif

namespace inference {
namespace {

constexpr std::size_t kGraphContextBytes = 4ULL * 1024ULL * 1024ULL;
constexpr std::size_t kWeightContextBytes = 256ULL * 1024ULL;

bool is_supported_projection_type(std::uint32_t type) noexcept {
    // GGUF / ggml IDs: Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14.
    // The original packed tensor bytes are uploaded without dequantization.
    return type == 8U || type == 12U || type == 13U || type == 14U;
}


#if INFERENCE_HAS_GGML_VULKAN
using GgmlContext = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using GgmlBuffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

GgmlContext make_context(std::size_t bytes) {
    return GgmlContext(ggml_init(ggml_init_params{bytes, nullptr, true}), ggml_free);
}
#endif

} // namespace

struct GgmlVulkanLinearBackend::Impl {
    explicit Impl(const GGUFLoadedModel& source) : model(source) {
#if INFERENCE_HAS_GGML_VULKAN
        stats.compiled = true;
        try {
            initialize_device();
        } catch (const std::exception& error) {
            if (backend != nullptr) {
                ggml_backend_free(backend);
                backend = nullptr;
            }
            stats.available = false;
            stats.disabled_after_error = true;
            stats.diagnostic = std::string(
                "Vulkan initialization failed; CPU fallback remains available: ")
                + error.what();
        } catch (...) {
            if (backend != nullptr) {
                ggml_backend_free(backend);
                backend = nullptr;
            }
            stats.available = false;
            stats.disabled_after_error = true;
            stats.diagnostic =
                "Vulkan initialization failed unexpectedly; CPU fallback remains available.";
        }
#else
        stats.compiled = false;
        stats.diagnostic = "The build does not include the upstream ggml Vulkan backend.";
#endif
    }

    ~Impl() {
#if INFERENCE_HAS_GGML_VULKAN
        weights.clear();
        if (backend != nullptr) {
            ggml_backend_free(backend);
            backend = nullptr;
        }
#endif
    }

    const GGUFLoadedModel& model;
    mutable std::mutex mutex;
    GgmlVulkanLinearStats stats;
    VulkanDeviceClass device_class{VulkanDeviceClass::unsupported};
    std::size_t minimum_batch_size{32};

#if INFERENCE_HAS_GGML_VULKAN
    struct WeightEntry {
        ggml_context* context{nullptr};
        ggml_backend_buffer_t buffer{nullptr};
        ggml_tensor* tensor{nullptr};

        ~WeightEntry() {
            if (buffer != nullptr) ggml_backend_buffer_free(buffer);
            if (context != nullptr) ggml_free(context);
        }
    };

    ggml_backend_t backend{nullptr};
    std::map<std::string, std::unique_ptr<WeightEntry>, std::less<>> weights;

    void initialize_device() {
        const int count = ggml_backend_vk_get_device_count();
        if (count <= 0) {
            stats.diagnostic = "The upstream Vulkan backend found no compute devices.";
            return;
        }

        int selected_index = -1;
        int selected_score = -1;
        std::string selected_description;
        VulkanDeviceClass selected_class = VulkanDeviceClass::unsupported;

        for (int index = 0; index < count; ++index) {
            ggml_backend_t candidate = ggml_backend_vk_init(static_cast<std::size_t>(index));
            if (candidate == nullptr) continue;

            ggml_backend_dev_props props{};
            ggml_backend_dev_t device = ggml_backend_get_device(candidate);
            if (device != nullptr) ggml_backend_dev_get_props(device, &props);

            std::array<char, 512> description{};
            ggml_backend_vk_get_device_description(index, description.data(), description.size());
            std::string identity = props.name != nullptr ? props.name : "";
            if (props.description != nullptr) {
                identity += " ";
                identity += props.description;
            }
            identity += " ";
            identity += description.data();

            const VulkanDeviceCandidate candidate_info{
                identity,
                {},
                props.type == GGML_BACKEND_DEVICE_TYPE_GPU,
                props.type == GGML_BACKEND_DEVICE_TYPE_IGPU};
            const VulkanDeviceClass candidate_class =
                classify_vulkan_device(candidate_info);
            const int score = score_vulkan_device(candidate_info, candidate_class);

            if (candidate_class != VulkanDeviceClass::unsupported
                && score > selected_score) {
                if (backend != nullptr) ggml_backend_free(backend);
                backend = candidate;
                candidate = nullptr;
                selected_index = index;
                selected_score = score;
                selected_description = identity;
                selected_class = candidate_class;

                std::size_t free_bytes = 0;
                std::size_t total_bytes = 0;
                ggml_backend_vk_get_device_memory(index, &free_bytes, &total_bytes);
                stats.device_memory_free_bytes = static_cast<std::uint64_t>(free_bytes);
                stats.device_memory_total_bytes = static_cast<std::uint64_t>(total_bytes);
            }

            if (candidate != nullptr) ggml_backend_free(candidate);
        }

        if (backend == nullptr || selected_index < 0) {
            stats.diagnostic =
                "No supported AMD Radeon discrete GPU or Intel integrated GPU was found. Software Vulkan devices are ignored.";
            return;
        }

        device_class = selected_class;
        minimum_batch_size = vulkan_device_minimum_batch(device_class);
        stats.device_name = selected_description;
        stats.device_class = std::string(vulkan_device_class_name(device_class));
        stats.minimum_batch_size = static_cast<std::uint64_t>(minimum_batch_size);
        stats.weight_cache_limit_bytes = vulkan_device_weight_cache_limit(
            device_class,
            stats.device_memory_free_bytes,
            stats.device_memory_total_bytes);

        if (stats.weight_cache_limit_bytes < 128ULL * 1024ULL * 1024ULL) {
            stats.diagnostic =
                "The selected GPU reports less than 128 MiB of safe weight-cache capacity.";
            ggml_backend_free(backend);
            backend = nullptr;
            return;
        }

        stats.available = true;
        if (device_class == VulkanDeviceClass::amd_discrete) {
            stats.diagnostic =
                "AMD discrete GPU selected: quantized projection offload enabled for prefill and single-token decode.";
        } else {
            stats.diagnostic =
                "Intel integrated GPU selected: quantized projection offload enabled for prefill batches of 32 tokens or more.";
        }
    }

    ggml_tensor* get_weight(std::string_view name) {
        const auto found = weights.find(name);
        if (found != weights.end()) return found->second->tensor;

        const auto* descriptor = model.find_tensor(name);
        if (descriptor == nullptr || descriptor->dimensions.size() != 2
            || !is_supported_projection_type(descriptor->ggml_type)
            || !descriptor->byte_size.has_value()
            || descriptor->dimensions[0] == 0 || descriptor->dimensions[1] == 0
            || descriptor->dimensions[0] > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
            || descriptor->dimensions[1] > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            ++stats.unsupported_or_skipped_calls;
            return nullptr;
        }

        const auto payload = model.tensor_payload(*descriptor);
        if (payload.empty() || payload.size() != *descriptor->byte_size
            || payload.size() > stats.weight_cache_limit_bytes
            || stats.cached_weight_bytes > stats.weight_cache_limit_bytes - payload.size()) {
            ++stats.unsupported_or_skipped_calls;
            return nullptr;
        }

        auto entry = std::make_unique<WeightEntry>();
        entry->context = ggml_init(ggml_init_params{kWeightContextBytes, nullptr, true});
        if (entry->context == nullptr) {
            ++stats.failed_calls;
            stats.diagnostic = "ggml_init failed while preparing a persistent Vulkan weight.";
            return nullptr;
        }

        entry->tensor = ggml_new_tensor_2d(
            entry->context,
            static_cast<ggml_type>(descriptor->ggml_type),
            static_cast<std::int64_t>(descriptor->dimensions[0]),
            static_cast<std::int64_t>(descriptor->dimensions[1]));
        if (entry->tensor == nullptr || ggml_nbytes(entry->tensor) != payload.size()) {
            ++stats.failed_calls;
            stats.diagnostic = "GGUF tensor payload size differs from the pinned ggml tensor layout.";
            return nullptr;
        }
        ggml_set_name(entry->tensor, descriptor->name.c_str());

        entry->buffer = ggml_backend_alloc_ctx_tensors(entry->context, backend);
        if (entry->buffer == nullptr) {
            ++stats.failed_calls;
            stats.diagnostic = "Vulkan backend could not allocate a persistent model-weight buffer.";
            return nullptr;
        }
        ggml_backend_buffer_set_usage(entry->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        const auto started = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(entry->tensor, payload.data(), 0, payload.size());
        ggml_backend_synchronize(backend);
        const auto finished = std::chrono::steady_clock::now();

        stats.weight_upload_bytes += static_cast<std::uint64_t>(payload.size());
        stats.weight_upload_nanoseconds += static_cast<std::uint64_t>(
            std::max<std::int64_t>(0,
                std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count()));
        stats.cached_weight_bytes += static_cast<std::uint64_t>(payload.size());

        ggml_tensor* tensor = entry->tensor;
        weights.emplace(std::string(name), std::move(entry));
        return tensor;
    }

    static std::vector<float> transpose_input(
        std::span<const float> input, std::size_t input_features, std::size_t batch_size) {
        std::vector<float> transposed(input.size());
        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t feature = 0; feature < input_features; ++feature) {
                transposed[token * input_features + feature] =
                    input[feature * batch_size + token];
            }
        }
        return transposed;
    }

    static bool transpose_output(
        std::span<const float> ggml_output,
        std::size_t output_features,
        std::size_t batch_size,
        std::span<float> new1_output) {
        if (output_features == 0 || batch_size == 0
            || output_features > std::numeric_limits<std::size_t>::max() / batch_size
            || ggml_output.size() != output_features * batch_size
            || new1_output.size() != ggml_output.size()) return false;

        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t feature = 0; feature < output_features; ++feature) {
                new1_output[feature * batch_size + token] =
                    ggml_output[token * output_features + feature];
            }
        }
        return std::all_of(new1_output.begin(), new1_output.end(),
            [](float value) { return std::isfinite(value); });
    }

    bool run_one(
        ggml_tensor* weight,
        std::span<const float> input,
        std::size_t input_features,
        std::size_t output_features,
        std::size_t batch_size,
        std::span<float> output) {
        auto context = make_context(kGraphContextBytes);
        if (!context) {
            ++stats.failed_calls;
            stats.diagnostic = "Could not allocate ggml graph metadata for a Vulkan projection.";
            return false;
        }

        ggml_tensor* input_tensor = ggml_new_tensor_2d(
            context.get(), GGML_TYPE_F32,
            static_cast<std::int64_t>(input_features),
            static_cast<std::int64_t>(batch_size));
        if (input_tensor == nullptr) {
            ++stats.failed_calls;
            stats.diagnostic = "Could not allocate the Vulkan activation tensor descriptor.";
            return false;
        }

        ggml_tensor* result = ggml_mul_mat(context.get(), weight, input_tensor);
        if (result == nullptr || !ggml_backend_supports_op(backend, result)) {
            ++stats.unsupported_or_skipped_calls;
            return false;
        }
        ggml_cgraph* graph = ggml_new_graph_custom(context.get(), 16, false);
        ggml_build_forward_expand(graph, result);

        GgmlBuffer buffer(ggml_backend_alloc_ctx_tensors(context.get(), backend),
                          ggml_backend_buffer_free);
        if (!buffer) {
            ++stats.failed_calls;
            stats.diagnostic = "Could not allocate Vulkan backend activation/output buffers.";
            return false;
        }
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);

        const auto transposed_input = transpose_input(input, input_features, batch_size);
        const auto upload_started = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(input_tensor, transposed_input.data(), 0,
                                transposed_input.size() * sizeof(float));
        const auto upload_finished = std::chrono::steady_clock::now();

        const auto compute_started = std::chrono::steady_clock::now();
        const ggml_status status = ggml_backend_graph_compute(backend, graph);
        const auto compute_finished = std::chrono::steady_clock::now();
        if (status != GGML_STATUS_SUCCESS) {
            ++stats.failed_calls;
            stats.disabled_after_error = true;
            stats.available = false;
            stats.diagnostic = "Vulkan backend returned a failed status for a quantized MUL_MAT.";
            return false;
        }

        std::vector<float> ggml_output(output.size());
        const auto read_started = std::chrono::steady_clock::now();
        ggml_backend_tensor_get(result, ggml_output.data(), 0,
                                ggml_output.size() * sizeof(float));
        const auto read_finished = std::chrono::steady_clock::now();

        const bool valid = transpose_output(ggml_output, output_features, batch_size, output);
        stats.activation_upload_bytes += static_cast<std::uint64_t>(transposed_input.size() * sizeof(float));
        stats.activation_upload_nanoseconds += static_cast<std::uint64_t>(
            std::max<std::int64_t>(0,
                std::chrono::duration_cast<std::chrono::nanoseconds>(upload_finished - upload_started).count()));
        stats.output_readback_bytes += static_cast<std::uint64_t>(ggml_output.size() * sizeof(float));
        stats.matrix_compute_nanoseconds += static_cast<std::uint64_t>(
            std::max<std::int64_t>(0,
                std::chrono::duration_cast<std::chrono::nanoseconds>(compute_finished - compute_started).count()));
        stats.matrix_readback_nanoseconds += static_cast<std::uint64_t>(
            std::max<std::int64_t>(0,
                std::chrono::duration_cast<std::chrono::nanoseconds>(read_finished - read_started).count()));
        stats.graph_submissions += 1;
        stats.matrix_calls += 1;

        if (!valid) {
            ++stats.failed_calls;
            stats.disabled_after_error = true;
            stats.available = false;
            stats.diagnostic = "Vulkan backend returned a non-finite projection result.";
            return false;
        }
        return true;
    }

    bool run_two(
        ggml_tensor* first_weight, std::size_t first_rows,
        ggml_tensor* second_weight, std::size_t second_rows,
        std::span<const float> input, std::size_t input_features,
        std::size_t batch_size, std::span<float> output) {
        auto context = make_context(kGraphContextBytes);
        if (!context) {
            ++stats.failed_calls;
            stats.diagnostic = "Could not allocate ggml graph metadata for paired Vulkan projections.";
            return false;
        }

        ggml_tensor* input_tensor = ggml_new_tensor_2d(
            context.get(), GGML_TYPE_F32,
            static_cast<std::int64_t>(input_features),
            static_cast<std::int64_t>(batch_size));
        if (input_tensor == nullptr) {
            ++stats.failed_calls;
            stats.diagnostic = "Could not allocate the paired Vulkan activation descriptor.";
            return false;
        }

        ggml_tensor* first_result = ggml_mul_mat(context.get(), first_weight, input_tensor);
        ggml_tensor* second_result = ggml_mul_mat(context.get(), second_weight, input_tensor);
        if (first_result == nullptr || second_result == nullptr
            || !ggml_backend_supports_op(backend, first_result)
            || !ggml_backend_supports_op(backend, second_result)) {
            ++stats.unsupported_or_skipped_calls;
            return false;
        }

        ggml_cgraph* graph = ggml_new_graph_custom(context.get(), 24, false);
        ggml_build_forward_expand(graph, first_result);
        ggml_build_forward_expand(graph, second_result);

        GgmlBuffer buffer(ggml_backend_alloc_ctx_tensors(context.get(), backend),
                          ggml_backend_buffer_free);
        if (!buffer) {
            ++stats.failed_calls;
            stats.diagnostic = "Could not allocate paired Vulkan backend buffers.";
            return false;
        }
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);

        const auto transposed_input = transpose_input(input, input_features, batch_size);
        const auto upload_started = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(input_tensor, transposed_input.data(), 0,
                                transposed_input.size() * sizeof(float));
        const auto upload_finished = std::chrono::steady_clock::now();

        const auto compute_started = std::chrono::steady_clock::now();
        const ggml_status status = ggml_backend_graph_compute(backend, graph);
        const auto compute_finished = std::chrono::steady_clock::now();
        if (status != GGML_STATUS_SUCCESS) {
            ++stats.failed_calls;
            stats.disabled_after_error = true;
            stats.available = false;
            stats.diagnostic = "Vulkan backend failed a two-projection graph.";
            return false;
        }

        std::vector<float> first_ggml(first_rows * batch_size);
        std::vector<float> second_ggml(second_rows * batch_size);
        const auto read_started = std::chrono::steady_clock::now();
        ggml_backend_tensor_get(first_result, first_ggml.data(), 0,
                                first_ggml.size() * sizeof(float));
        ggml_backend_tensor_get(second_result, second_ggml.data(), 0,
                                second_ggml.size() * sizeof(float));
        const auto read_finished = std::chrono::steady_clock::now();

        const bool first_valid = transpose_output(
            first_ggml, first_rows, batch_size, output.first(first_rows * batch_size));
        const bool second_valid = transpose_output(
            second_ggml, second_rows, batch_size,
            output.subspan(first_rows * batch_size, second_rows * batch_size));

        stats.activation_upload_bytes += static_cast<std::uint64_t>(transposed_input.size() * sizeof(float));
        stats.activation_upload_nanoseconds += static_cast<std::uint64_t>(
            std::max<std::int64_t>(0,
                std::chrono::duration_cast<std::chrono::nanoseconds>(upload_finished - upload_started).count()));
        stats.output_readback_bytes +=
            static_cast<std::uint64_t>((first_ggml.size() + second_ggml.size()) * sizeof(float));
        stats.matrix_compute_nanoseconds += static_cast<std::uint64_t>(
            std::max<std::int64_t>(0,
                std::chrono::duration_cast<std::chrono::nanoseconds>(compute_finished - compute_started).count()));
        stats.matrix_readback_nanoseconds += static_cast<std::uint64_t>(
            std::max<std::int64_t>(0,
                std::chrono::duration_cast<std::chrono::nanoseconds>(read_finished - read_started).count()));
        stats.graph_submissions += 1;
        stats.matrix_calls += 2;

        if (!first_valid || !second_valid) {
            ++stats.failed_calls;
            stats.disabled_after_error = true;
            stats.available = false;
            stats.diagnostic = "Vulkan backend returned a non-finite paired projection result.";
            return false;
        }
        return true;
    }
#endif // INFERENCE_HAS_GGML_VULKAN
};

GgmlVulkanLinearBackend::GgmlVulkanLinearBackend(const GGUFLoadedModel& model)
    : impl_(std::make_unique<Impl>(model)) {}

GgmlVulkanLinearBackend::~GgmlVulkanLinearBackend() = default;

bool GgmlVulkanLinearBackend::try_linear(
    std::string_view weight_name, std::span<const float> input,
    std::size_t batch_size, std::span<float> output) noexcept {
#if INFERENCE_HAS_GGML_VULKAN
    if (impl_ == nullptr) return false;
    std::lock_guard lock(impl_->mutex);
    if (!impl_->stats.available || impl_->backend == nullptr
        || batch_size < impl_->minimum_batch_size) return false;

    try {
        const auto* descriptor = impl_->model.find_tensor(weight_name);
        if (descriptor == nullptr || descriptor->dimensions.size() != 2
            || !is_supported_projection_type(descriptor->ggml_type)
            || descriptor->dimensions[0] > std::numeric_limits<std::size_t>::max()
            || descriptor->dimensions[1] > std::numeric_limits<std::size_t>::max()) {
            ++impl_->stats.unsupported_or_skipped_calls;
            return false;
        }

        const auto input_features = static_cast<std::size_t>(descriptor->dimensions[0]);
        const auto output_features = static_cast<std::size_t>(descriptor->dimensions[1]);
        if (input_features == 0 || output_features == 0
            || input_features > std::numeric_limits<std::size_t>::max() / batch_size
            || output_features > std::numeric_limits<std::size_t>::max() / batch_size
            || input.size() != input_features * batch_size
            || output.size() != output_features * batch_size) {
            ++impl_->stats.unsupported_or_skipped_calls;
            return false;
        }

        ggml_tensor* weight = impl_->get_weight(weight_name);
        return weight != nullptr && impl_->run_one(
            weight, input, input_features, output_features, batch_size, output);
    } catch (...) {
        ++impl_->stats.failed_calls;
        impl_->stats.diagnostic = "Unexpected exception before Vulkan projection dispatch.";
        return false;
    }
#else
    (void) weight_name; (void) input; (void) batch_size; (void) output;
    return false;
#endif
}

bool GgmlVulkanLinearBackend::try_linear_concat(
    std::string_view first_weight_name, std::string_view second_weight_name,
    std::span<const float> input, std::size_t batch_size,
    std::span<float> output) noexcept {
#if INFERENCE_HAS_GGML_VULKAN
    if (impl_ == nullptr) return false;
    std::lock_guard lock(impl_->mutex);
    if (!impl_->stats.available || impl_->backend == nullptr
        || batch_size < impl_->minimum_batch_size) return false;

    try {
        const auto* first = impl_->model.find_tensor(first_weight_name);
        const auto* second = impl_->model.find_tensor(second_weight_name);
        if (first == nullptr || second == nullptr
            || first->dimensions.size() != 2 || second->dimensions.size() != 2
            || !is_supported_projection_type(first->ggml_type)
            || !is_supported_projection_type(second->ggml_type)
            || first->dimensions[0] != second->dimensions[0]
            || first->dimensions[0] > std::numeric_limits<std::size_t>::max()
            || first->dimensions[1] > std::numeric_limits<std::size_t>::max()
            || second->dimensions[1] > std::numeric_limits<std::size_t>::max()) {
            ++impl_->stats.unsupported_or_skipped_calls;
            return false;
        }
        const auto input_features = static_cast<std::size_t>(first->dimensions[0]);
        const auto first_rows = static_cast<std::size_t>(first->dimensions[1]);
        const auto second_rows = static_cast<std::size_t>(second->dimensions[1]);
        if (input_features == 0 || first_rows == 0 || second_rows == 0
            || input_features > std::numeric_limits<std::size_t>::max() / batch_size
            || first_rows > std::numeric_limits<std::size_t>::max() / batch_size
            || second_rows > std::numeric_limits<std::size_t>::max() / batch_size
            || first_rows > std::numeric_limits<std::size_t>::max() - second_rows
            || input.size() != input_features * batch_size
            || first_rows + second_rows > std::numeric_limits<std::size_t>::max() / batch_size
            || output.size() != (first_rows + second_rows) * batch_size) {
            ++impl_->stats.unsupported_or_skipped_calls;
            return false;
        }

        ggml_tensor* first_weight = impl_->get_weight(first_weight_name);
        ggml_tensor* second_weight = impl_->get_weight(second_weight_name);
        return first_weight != nullptr && second_weight != nullptr
            && impl_->run_two(first_weight, first_rows, second_weight, second_rows,
                              input, input_features, batch_size, output);
    } catch (...) {
        ++impl_->stats.failed_calls;
        impl_->stats.diagnostic = "Unexpected exception before Vulkan paired projection dispatch.";
        return false;
    }
#else
    (void) first_weight_name; (void) second_weight_name;
    (void) input; (void) batch_size; (void) output;
    return false;
#endif
}

std::size_t GgmlVulkanLinearBackend::minimum_batch_size() const noexcept {
    return impl_ != nullptr ? impl_->minimum_batch_size : 32U;
}

GgmlVulkanLinearStats GgmlVulkanLinearBackend::stats() const {
    if (impl_ == nullptr) return {};
    std::lock_guard lock(impl_->mutex);
    return impl_->stats;
}

} // namespace inference
