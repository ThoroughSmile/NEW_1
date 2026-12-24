#include "inference/vulkan/device_policy.hpp"

#include <cstdint>
#include <iostream>
#include <string_view>

namespace {

bool require(bool condition, std::string_view message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

} // namespace

int main() {
    using inference::VulkanDeviceCandidate;
    using inference::VulkanDeviceClass;

    const VulkanDeviceCandidate radeon530{
        "Radeon (TM) 530", "AMD Radeon (TM) 530", true, false};
    const VulkanDeviceCandidate intel620{
        "Intel(R) UHD Graphics 620", "Intel UHD Graphics 620", false, true};
    const VulkanDeviceCandidate software{
        "llvmpipe (LLVM 17.0.6, 256 bits)", "Mesa software rasterizer", true, false};

    bool ok = true;
    const auto amd_class = inference::classify_vulkan_device(radeon530);
    const auto intel_class = inference::classify_vulkan_device(intel620);

    ok &= require(amd_class == VulkanDeviceClass::amd_discrete,
                  "Radeon 530 must be classified as the discrete AMD target.");
    ok &= require(intel_class == VulkanDeviceClass::intel_integrated,
                  "UHD 620 must be classified as the Intel integrated fallback.");
    ok &= require(inference::classify_vulkan_device(software) == VulkanDeviceClass::unsupported,
                  "Software Vulkan devices must never be selected.");
    ok &= require(inference::score_vulkan_device(radeon530, amd_class)
                      > inference::score_vulkan_device(intel620, intel_class),
                  "Radeon 530 must be preferred when both GPUs are available.");
    ok &= require(inference::vulkan_device_minimum_batch(amd_class) == 1,
                  "Radeon path must be eligible for single-token decode.");
    ok &= require(inference::vulkan_device_minimum_batch(intel_class) == 32,
                  "Intel integrated path must retain the prefill batch threshold.");

    constexpr std::uint64_t mib = 1024ULL * 1024ULL;
    constexpr std::uint64_t gib = 1024ULL * mib;
    ok &= require(inference::vulkan_device_weight_cache_limit(
                      amd_class, 4ULL * gib, 4ULL * gib) == 3ULL * gib,
                  "4 GiB Radeon memory must permit a 3 GiB resident-weight budget.");
    ok &= require(inference::vulkan_device_weight_cache_limit(
                      amd_class, 1536ULL * mib, 4ULL * gib) == 1024ULL * mib,
                  "Radeon cache must track reported free memory and preserve reserve.");
    ok &= require(inference::vulkan_device_weight_cache_limit(
                      intel_class, 6ULL * gib, 16ULL * gib) == 768ULL * mib,
                  "Intel integrated cache must stay bounded.");
    ok &= require(inference::vulkan_device_weight_cache_limit(
                      amd_class, 0, 4ULL * gib) == 0,
                  "A genuine zero-free-VRAM report must disable AMD weight caching.");
    ok &= require(inference::vulkan_device_weight_cache_limit(
                      intel_class, 0, 16ULL * gib) == 0,
                  "A genuine zero-free-memory report must disable Intel weight caching.");
    ok &= require(inference::vulkan_device_weight_cache_limit(
                      VulkanDeviceClass::unsupported, 4ULL * gib, 4ULL * gib) == 0,
                  "Unsupported devices must receive no GPU weight cache.");

    if (!ok) return 1;
    std::cout << "Vulkan hardware policy tests passed.\n";
    return 0;
}
