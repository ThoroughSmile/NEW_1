#include "inference/vulkan/device_policy.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <string>

namespace inference {
namespace {

std::string lowercase(std::string_view value) {
    std::string result;
    result.reserve(value.size());
    for (const unsigned char character : value) {
        result.push_back(static_cast<char>(std::tolower(character)));
    }
    return result;
}

bool contains_any(const std::string& value,
                  std::initializer_list<std::string_view> needles) {
    for (const auto needle : needles) {
        if (value.find(needle) != std::string::npos) return true;
    }
    return false;
}

constexpr std::uint64_t mib = 1024ULL * 1024ULL;

} // namespace

VulkanDeviceClass classify_vulkan_device(const VulkanDeviceCandidate& candidate) {
    const auto name = lowercase(candidate.name);
    const auto description = lowercase(candidate.description);
    const auto identity = name + " " + description;

    if (contains_any(identity, {"llvmpipe", "lavapipe", "swiftshader",
                                 "software rasterizer", "warp", "microsoft basic"})) {
        return VulkanDeviceClass::unsupported;
    }

    const bool amd = contains_any(identity, {"amd", "advanced micro devices", "radeon"});
    const bool intel = contains_any(identity, {"intel", "uhd graphics", "iris"});
    if (amd && candidate.discrete_gpu) return VulkanDeviceClass::amd_discrete;
    if (intel && candidate.integrated_gpu) return VulkanDeviceClass::intel_integrated;
    return VulkanDeviceClass::unsupported;
}

int score_vulkan_device(const VulkanDeviceCandidate&,
                        VulkanDeviceClass device_class) {
    switch (device_class) {
    case VulkanDeviceClass::amd_discrete: return 1000;
    case VulkanDeviceClass::intel_integrated: return 100;
    case VulkanDeviceClass::unsupported: return 0;
    }
    return 0;
}

std::size_t vulkan_device_minimum_batch(VulkanDeviceClass device_class) noexcept {
    switch (device_class) {
    case VulkanDeviceClass::amd_discrete: return 1;
    case VulkanDeviceClass::intel_integrated: return 32;
    case VulkanDeviceClass::unsupported: return std::numeric_limits<std::size_t>::max();
    }
    return std::numeric_limits<std::size_t>::max();
}

std::uint64_t vulkan_device_weight_cache_limit(
    VulkanDeviceClass device_class,
    std::uint64_t free_bytes,
    std::uint64_t total_bytes) noexcept {
    if (free_bytes == 0 || total_bytes == 0
        || device_class == VulkanDeviceClass::unsupported) {
        return 0;
    }
    free_bytes = std::min(free_bytes, total_bytes);

    switch (device_class) {
    case VulkanDeviceClass::amd_discrete: {
        // Keep the larger of 512 MiB or 25% of currently free memory for
        // the driver, command buffers, activations, and display use.
        const auto reserve = std::max(512ULL * mib, free_bytes / 4ULL);
        const auto available = free_bytes > reserve ? free_bytes - reserve : 0ULL;
        const auto total_cap = total_bytes - total_bytes / 4ULL;
        return std::min(available, total_cap);
    }
    case VulkanDeviceClass::intel_integrated:
        // Integrated graphics shares system RAM. Keep the resident model cache
        // deliberately small and independent of the reported shared heap size.
        return std::min(free_bytes / 8ULL, 768ULL * mib);
    case VulkanDeviceClass::unsupported:
        return 0;
    }
    return 0;
}

std::string_view vulkan_device_class_name(VulkanDeviceClass device_class) noexcept {
    switch (device_class) {
    case VulkanDeviceClass::unsupported: return "unsupported";
    case VulkanDeviceClass::amd_discrete: return "amd_discrete";
    case VulkanDeviceClass::intel_integrated: return "intel_integrated";
    }
    return "unsupported";
}

} // namespace inference
