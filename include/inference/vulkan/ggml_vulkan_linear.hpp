#pragma once

#include "inference/model/gguf_model.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace inference {

struct GgmlVulkanLinearStats {
    bool compiled{false};
    bool available{false};
    bool disabled_after_error{false};
    std::string device_name;
    std::string device_class;
    std::string diagnostic;
    std::uint64_t minimum_batch_size{32};
    std::uint64_t device_memory_free_bytes{0};
    std::uint64_t device_memory_total_bytes{0};
    std::uint64_t weight_cache_limit_bytes{0};
    std::uint64_t cached_weight_bytes{0};
    std::uint64_t weight_upload_bytes{0};
    std::uint64_t weight_upload_nanoseconds{0};
    std::uint64_t activation_upload_bytes{0};
    std::uint64_t activation_upload_nanoseconds{0};
    std::uint64_t output_readback_bytes{0};
    std::uint64_t matrix_calls{0};
    std::uint64_t graph_submissions{0};
    // Host wall-clock around the synchronous ggml Vulkan graph call. Includes
    // backend dispatch and queue completion; it is not a hardware timestamp.
    std::uint64_t matrix_compute_nanoseconds{0};
    std::uint64_t matrix_readback_nanoseconds{0};
    std::uint64_t unsupported_or_skipped_calls{0};
    std::uint64_t failed_calls{0};
};

// Hardware-aware Vulkan projection backend. It prioritizes AMD discrete
// Radeon GPUs (including the Radeon 530) for prefill and batch-one decode,
// with Intel integrated graphics as a batched-prefill fallback. GDN, attention,
// normalization and sampling remain on the CPU.
class GgmlVulkanLinearBackend {
public:
    explicit GgmlVulkanLinearBackend(const GGUFLoadedModel& model);
    ~GgmlVulkanLinearBackend();

    GgmlVulkanLinearBackend(const GgmlVulkanLinearBackend&) = delete;
    GgmlVulkanLinearBackend& operator=(const GgmlVulkanLinearBackend&) = delete;

    // Device policy is selected at initialization: AMD discrete GPUs accept
    // batch-one decode; Intel integrated GPUs use the larger prefill threshold.
    [[nodiscard]] std::size_t minimum_batch_size() const noexcept;

    [[nodiscard]] bool try_linear(
        std::string_view weight_name,
        std::span<const float> input,
        std::size_t batch_size,
        std::span<float> output) noexcept;

    [[nodiscard]] bool try_linear_concat(
        std::string_view first_weight_name,
        std::string_view second_weight_name,
        std::span<const float> input,
        std::size_t batch_size,
        std::span<float> output) noexcept;

    [[nodiscard]] GgmlVulkanLinearStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace inference
