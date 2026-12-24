#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace inference {

enum class VulkanDeviceClass {
    unsupported,
    amd_discrete,
    intel_integrated,
};

struct VulkanDeviceCandidate {
    std::string_view name;
    std::string_view description;
    bool discrete_gpu{false};
    bool integrated_gpu{false};
};

[[nodiscard]] VulkanDeviceClass classify_vulkan_device(
    const VulkanDeviceCandidate& candidate);

[[nodiscard]] int score_vulkan_device(
    const VulkanDeviceCandidate& candidate,
    VulkanDeviceClass device_class);

[[nodiscard]] std::size_t vulkan_device_minimum_batch(
    VulkanDeviceClass device_class) noexcept;

[[nodiscard]] std::uint64_t vulkan_device_weight_cache_limit(
    VulkanDeviceClass device_class,
    std::uint64_t free_bytes,
    std::uint64_t total_bytes) noexcept;

[[nodiscard]] std::string_view vulkan_device_class_name(
    VulkanDeviceClass device_class) noexcept;

} // namespace inference
