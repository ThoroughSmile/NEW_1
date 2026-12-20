#include "inference/cpu/cpu_backend.hpp"
#include "inference/cpu/cpu_features.hpp"

#include <utility>

namespace inference {

std::string_view CpuBackend::name() const noexcept {
    return "Native CPU";
}

DeviceKind CpuBackend::kind() const noexcept {
    return DeviceKind::Cpu;
}

std::vector<DeviceInfo> CpuBackend::enumerate_devices() const {
    const auto capabilities = detect_cpu_capabilities();

    DeviceInfo device;
    device.id = "cpu:host";
    device.name = "Host CPU";
    device.vendor = capabilities.vendor;
    device.architecture = capabilities.architecture;
    device.physical_device_type = "Host CPU";
    device.kind = DeviceKind::Cpu;
    device.logical_processors = capabilities.logical_processors;
    device.features.cpu_avx2 = capabilities.avx2;
    device.features.cpu_fma = capabilities.fma;
    device.features.cpu_avx512f = capabilities.avx512f;
    device.features.cpu_neon = capabilities.neon;
    device.features.cpu_sve = capabilities.sve;

    return {std::move(device)};
}

bool CpuBackend::supports(const KernelRequest& request) const noexcept {
    return request.operation == OperationKind::MatrixMultiply
        && request.activation_type == ScalarType::F32
        && request.weight_type == ScalarType::F32;
}

} // namespace inference
