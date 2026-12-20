#pragma once

#include "inference/backend/compute_backend.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace inference {

struct VulkanDiscoveryResult {
    bool compiled_with_vulkan{false};
    bool loader_available{false};
    std::uint32_t loader_api_version{0};
    std::string diagnostic;
    std::vector<DeviceInfo> devices;
};

class VulkanBackend final : public ComputeBackend {
public:
    [[nodiscard]] std::string_view name() const noexcept override;
    [[nodiscard]] DeviceKind kind() const noexcept override;
    [[nodiscard]] std::vector<DeviceInfo> enumerate_devices() const override;

    // No Vulkan inference kernels are advertised until a real implementation exists.
    [[nodiscard]] bool supports(const KernelRequest& request) const noexcept override;

    [[nodiscard]] static bool compiled_with_vulkan() noexcept;
    [[nodiscard]] VulkanDiscoveryResult discover_devices() const;
};

} // namespace inference
