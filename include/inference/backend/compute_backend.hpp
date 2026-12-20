#pragma once

#include "inference/core/device.hpp"
#include "inference/core/kernel_request.hpp"

#include <string_view>
#include <vector>

namespace inference {

class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual DeviceKind kind() const noexcept = 0;
    [[nodiscard]] virtual std::vector<DeviceInfo> enumerate_devices() const = 0;

    // This is implemented-kernel coverage, not just reported hardware features.
    [[nodiscard]] virtual bool supports(const KernelRequest& request) const noexcept = 0;
};

} // namespace inference
