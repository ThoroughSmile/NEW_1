#pragma once

#include <cstdint>
#include <string>

namespace inference {

enum class DeviceKind { Cpu, Vulkan, Cuda, Metal };

struct DeviceMemoryInfo {
    // Zero means that the backend could not obtain a reliable value.
    std::uint64_t capacity_bytes{0};
    std::uint64_t available_bytes{0};
    bool unified_with_system_memory{false};
};

struct DeviceFeatures {
    bool fp16_arithmetic{false};
    bool bf16_arithmetic{false};
    bool int8_dot_product{false};
    bool subgroup_operations{false};
    bool cooperative_matrix{false};
    std::uint32_t min_subgroup_size{0};
    std::uint32_t max_subgroup_size{0};
};

struct DeviceInfo {
    // Stable only during one enumeration session; do not persist as hardware identity.
    std::string id;
    std::string name;
    std::string vendor;
    std::string architecture;
    DeviceKind kind{DeviceKind::Cpu};
    DeviceMemoryInfo memory;
    DeviceFeatures features;
    std::uint32_t logical_processors{0};
};

[[nodiscard]] const char* to_string(DeviceKind kind) noexcept;

} // namespace inference
