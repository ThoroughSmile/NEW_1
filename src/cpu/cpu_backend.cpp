#include "inference/cpu/cpu_backend.hpp"

#include <thread>
#include <utility>

namespace inference {

std::string_view CpuBackend::name() const noexcept {
    return "Native CPU";
}

DeviceKind CpuBackend::kind() const noexcept {
    return DeviceKind::Cpu;
}

std::vector<DeviceInfo> CpuBackend::enumerate_devices() const {
    DeviceInfo device;
    device.id = "cpu:host";
    device.name = "Host CPU";
    device.vendor = "Unknown";
    device.kind = DeviceKind::Cpu;

    const auto logical_processors = std::thread::hardware_concurrency();
    device.logical_processors = logical_processors == 0 ? 1 : logical_processors;
    return {std::move(device)};
}

bool CpuBackend::supports(const KernelRequest& request) const noexcept {
    // Initial support is intentionally limited to the reference F32 matmul.
    // SIMD and quantized variants are added only after separate validation.
    return request.operation == OperationKind::MatrixMultiply
        && request.activation_type == ScalarType::F32
        && request.weight_type == ScalarType::F32;
}

} // namespace inference
