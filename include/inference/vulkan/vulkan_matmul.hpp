#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace inference {

struct VulkanMatmulTimings {
    bool buffers_reallocated{false};
    double allocation_us{0.0};
    double upload_us{0.0};
    double dispatch_wait_us{0.0};
    double readback_us{0.0};
    double total_us{0.0};
};

struct VulkanMatmulResult {
    bool success{false};
    std::string diagnostic;
    VulkanMatmulTimings timings;
};

// Persistent Vulkan device/pipeline session. The first implementation is a
// contiguous row-major F32 correctness path; optimized tiled kernels follow.
// dispatch_wait_us measures host submit-to-fence completion, not a GPU timestamp.
class VulkanMatmulExecutor {
public:
    VulkanMatmulExecutor();
    ~VulkanMatmulExecutor();

    VulkanMatmulExecutor(const VulkanMatmulExecutor&) = delete;
    VulkanMatmulExecutor& operator=(const VulkanMatmulExecutor&) = delete;
    VulkanMatmulExecutor(VulkanMatmulExecutor&&) noexcept;
    VulkanMatmulExecutor& operator=(VulkanMatmulExecutor&&) noexcept;

    [[nodiscard]] bool initialize(const std::string& device_id, std::string& diagnostic);
    [[nodiscard]] bool ready() const noexcept;

    [[nodiscard]] VulkanMatmulResult multiply(
        std::span<const float> lhs,
        std::span<const float> rhs,
        std::span<float> output,
        std::uint32_t rows,
        std::uint32_t reduction,
        std::uint32_t columns
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace inference
