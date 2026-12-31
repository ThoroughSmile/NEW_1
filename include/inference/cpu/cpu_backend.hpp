#pragma once

#include "inference/backend/compute_backend.hpp"

namespace inference {

class CpuBackend final : public ComputeBackend {
public:
    [[nodiscard]] std::string_view name() const noexcept override;
    [[nodiscard]] DeviceKind kind() const noexcept override;
    [[nodiscard]] std::vector<DeviceInfo> enumerate_devices() const override;
    [[nodiscard]] bool supports(const KernelRequest& request) const noexcept override;
};

} // namespace inference
