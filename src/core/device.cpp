#include "inference/core/device.hpp"

namespace inference {

const char* to_string(DeviceKind kind) noexcept {
    switch (kind) {
    case DeviceKind::Cpu: return "CPU";
    case DeviceKind::Vulkan: return "Vulkan";
    case DeviceKind::Cuda: return "CUDA";
    case DeviceKind::Metal: return "Metal";
    }
    return "Unknown";
}

} // namespace inference
