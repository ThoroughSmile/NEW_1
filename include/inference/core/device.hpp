#pragma once

#include <cstdint>
#include <string>

namespace inference {

enum class DeviceKind { Cpu, Vulkan, Cuda, Metal };

enum class FeatureSupport : std::uint8_t {
    Unknown,
    Unsupported,
    Supported
};

[[nodiscard]] const char* to_string(DeviceKind kind) noexcept;
[[nodiscard]] const char* to_string(FeatureSupport support) noexcept;

struct DeviceMemoryInfo {
    std::uint64_t capacity_bytes{0};
    std::uint64_t available_bytes{0};
    bool unified_with_system_memory{false};
    bool available_is_budget_estimate{false};
};

struct DeviceFeatures {
    // Hardware features are independent of whether this build contains a matching kernel.
    FeatureSupport fp16_arithmetic{FeatureSupport::Unknown};
    FeatureSupport bf16_arithmetic{FeatureSupport::Unknown};
    FeatureSupport int8_dot_product{FeatureSupport::Unknown};
    FeatureSupport subgroup_operations{FeatureSupport::Unknown};
    FeatureSupport cooperative_matrix{FeatureSupport::Unknown};

    FeatureSupport cpu_avx2{FeatureSupport::Unknown};
    FeatureSupport cpu_fma{FeatureSupport::Unknown};
    FeatureSupport cpu_avx512f{FeatureSupport::Unknown};
    FeatureSupport cpu_neon{FeatureSupport::Unknown};
    FeatureSupport cpu_sve{FeatureSupport::Unknown};

    std::uint32_t subgroup_size{0};
};

struct DeviceInfo {
    std::string id;
    std::string name;
    std::string vendor;
    std::string architecture;
    std::string physical_device_type;
    DeviceKind kind{DeviceKind::Cpu};
    DeviceMemoryInfo memory;
    DeviceFeatures features;
    std::uint32_t logical_processors{0};

    std::uint32_t api_version{0};
    std::uint32_t driver_version{0};
    std::uint32_t vendor_id{0};
    std::uint32_t device_id{0};
    std::uint32_t compute_queue_family_index{0xFFFFFFFFU};
    std::uint32_t compute_queue_count{0};
    bool has_compute_queue{false};
    bool integrated_device{false};
    bool discrete_device{false};
};

} // namespace inference
