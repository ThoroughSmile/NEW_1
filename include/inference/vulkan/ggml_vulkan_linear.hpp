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
    std::string diagnostic;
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

// Hardware-specific, selective Vulkan projection backend. It sends only
// batched quantized projections to an Intel integrated GPU. GDN, attention,
// normalization, sampling and single-token decode remain on the CPU.
class GgmlVulkanLinearBackend {
public:
    explicit GgmlVulkanLinearBackend(const GGUFLoadedModel& model);
    ~GgmlVulkanLinearBackend();

    GgmlVulkanLinearBackend(const GgmlVulkanLinearBackend&) = delete;
    GgmlVulkanLinearBackend& operator=(const GgmlVulkanLinearBackend&) = delete;

    [[nodiscard]] static constexpr std::size_t minimum_prefill_batch() noexcept {
        return 32;
    }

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
