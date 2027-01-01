#include "inference/vulkan/ggml_vulkan_linear.hpp"

#include <memory>
#include <utility>

namespace inference {

struct GgmlVulkanLinearBackend::Impl {};

GgmlVulkanLinearBackend::GgmlVulkanLinearBackend(const GGUFLoadedModel&)
    : impl_(std::make_unique<Impl>()) {}

GgmlVulkanLinearBackend::~GgmlVulkanLinearBackend() = default;

std::size_t GgmlVulkanLinearBackend::minimum_batch_size() const noexcept {
    return 32;
}

bool GgmlVulkanLinearBackend::try_linear(
    std::string_view, std::span<const float>, std::size_t,
    std::span<float>) noexcept {
    return false;
}

bool GgmlVulkanLinearBackend::try_linear_concat(
    std::string_view, std::string_view, std::span<const float>,
    std::size_t, std::span<float>) noexcept {
    return false;
}

GgmlVulkanLinearStats GgmlVulkanLinearBackend::stats() const {
    GgmlVulkanLinearStats result;
    result.compiled = false;
    result.available = false;
    result.minimum_batch_size = 32;
    result.diagnostic =
        "ggml Vulkan linear execution is not enabled in this NEW_1 runtime build.";
    return result;
}

} // namespace inference
