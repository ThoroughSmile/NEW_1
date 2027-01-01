#include "inference/vulkan/vulkan_backend.hpp"

#include <string>

namespace inference {

std::string_view VulkanBackend::name() const noexcept {
    return "Vulkan (not enabled)";
}

DeviceKind VulkanBackend::kind() const noexcept {
    return DeviceKind::Vulkan;
}

std::vector<DeviceInfo> VulkanBackend::enumerate_devices() const {
    return discover_devices().devices;
}

bool VulkanBackend::supports(const KernelRequest& request) const noexcept {
    (void)request;
    return false;
}

bool VulkanBackend::compiled_with_vulkan() noexcept {
    return false;
}

bool VulkanBackend::matmul_shader_available() noexcept {
    return false;
}

VulkanDiscoveryResult VulkanBackend::discover_devices() const {
    VulkanDiscoveryResult result;
    result.compiled_with_vulkan = false;
    result.loader_available = false;
    result.diagnostic =
        "Vulkan execution is not implemented in this runtime build; NEW_1 uses its native CPU engine.";
    return result;
}

} // namespace inference
