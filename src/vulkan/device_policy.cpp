#include "inference/vulkan/device_policy.hpp"

#include <algorithm>
#include <cctype>
#include <string>

namespace inference {
namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kGiB = 1024ULL * kMiB;
constexpr std::uint64_t kAmdMaxCacheBytes = 3ULL * kGiB;
constexpr std::uint64_t kAmdReservedBytes = 512ULL * kMiB;
constexpr std::uint64_t kIntelMaxCacheBytes = 768ULL * kMiB;

std::string normalized_identity(const VulkanDeviceCandidate& candidate) {
    std::string result;
    result.reserve(candidate.name.size() + candidate.description.size() + 1U);
    result.append(candidate.name);
    result.push_back(' ');
    result.append(candidate.description);
    std::transform(result.begin(), result.end(), result.begin(),
        [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    return result;
}

} // namespace

VulkanDeviceClass classify_vulkan_device(const VulkanDeviceCandidate& candidate) {
    const std::string identity = normalized_identity(candidate);

    if (candidate.discrete_gpu
        && (identity.find("radeon") != std::string::npos
            || identity.find("amd") != std::string::npos
            || identity.find("iceland") != std::string::npos)) {
        return VulkanDeviceClass::amd_discrete;
    }

    if (candidate.integrated_gpu
        && (identity.find("intel") != std::string::npos
            || identity.find("uhd") != std::string::npos
            || identity.find("iris") != std::string::npos
            || identity.find("hd graphics") != std::string::npos)) {
        return VulkanDeviceClass::intel_integrated;
    }

    return VulkanDeviceClass::unsupported;
}

int score_vulkan_device(
    const VulkanDeviceCandidate& candidate,
    VulkanDeviceClass device_class) {
    const std::string identity = normalized_identity(candidate);

    switch (device_class) {
    case VulkanDeviceClass::amd_discrete:
        // Prefer the target Radeon 530 over any other enumerated adapter.
        return identity.find("530") != std::string::npos ? 3000 : 2000;
    case VulkanDeviceClass::intel_integrated:
        return identity.find("uhd graphics 620") != std::string::npos
            || identity.find("uhd 620") != std::string::npos ? 1000 : 500;
    case VulkanDeviceClass::unsupported:
    default:
        return -1;
    }
}

std::size_t vulkan_device_minimum_batch(
    VulkanDeviceClass device_class) noexcept {
    switch (device_class) {
    case VulkanDeviceClass::amd_discrete:
        // Dedicated Radeon VRAM keeps packed weights resident, so decode
        // projections can be submitted without re-uploading model weights.
        return 1;
    case VulkanDeviceClass::intel_integrated:
        // The Intel iGPU remains on the larger-batch prefill path.
        return 32;
    case VulkanDeviceClass::unsupported:
    default:
        return static_cast<std::size_t>(-1);
    }
}

std::uint64_t vulkan_device_weight_cache_limit(
    VulkanDeviceClass device_class,
    std::uint64_t free_bytes,
    std::uint64_t total_bytes) noexcept {
    // The upstream Vulkan query reports the total heap as free when the
    // driver has no memory-budget extension. A real zero-free result must
    // never be replaced with total VRAM.
    const std::uint64_t available = total_bytes != 0
        ? std::min(free_bytes, total_bytes)
        : free_bytes;

    switch (device_class) {
    case VulkanDeviceClass::amd_discrete: {
        if (available == 0) return 0;
        const std::uint64_t usable = available > kAmdReservedBytes
            ? available - kAmdReservedBytes
            : available / 2U;
        return std::min(kAmdMaxCacheBytes, usable);
    }
    case VulkanDeviceClass::intel_integrated:
        if (available == 0) return 0;
        return std::min(kIntelMaxCacheBytes, available / 3U);
    case VulkanDeviceClass::unsupported:
    default:
        return 0;
    }
}

std::string_view vulkan_device_class_name(
    VulkanDeviceClass device_class) noexcept {
    switch (device_class) {
    case VulkanDeviceClass::amd_discrete: return "AMD_DISCRETE";
    case VulkanDeviceClass::intel_integrated: return "INTEL_INTEGRATED";
    case VulkanDeviceClass::unsupported:
    default: return "UNSUPPORTED";
    }
}

} // namespace inference
