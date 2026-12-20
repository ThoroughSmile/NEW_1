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

struct VulkanBufferUploadResult {
    bool success{false};
    bool buffers_reallocated{false};
    std::string diagnostic;
    double allocation_us{0.0};
    double upload_us{0.0};
    double total_us{0.0};
};

// Opaque executor-local identifier. Zero is reserved as invalid.
using VulkanWeightHandle = std::uint64_t;

struct VulkanWeightPoolStats {
    std::uint64_t capacity_bytes{0};
    std::uint64_t live_bytes{0};
    std::uint64_t free_bytes{0};
    std::uint64_t largest_free_block_bytes{0};
    std::uint64_t estimated_budget_available_bytes{0};
    std::uint64_t resident_weight_count{0};
    bool has_memory_budget_estimate{false};
};

struct VulkanWeightUploadResult {
    bool success{false};
    VulkanWeightHandle handle{0};
    bool buffers_reallocated{false};
    std::string diagnostic;
    double allocation_us{0.0};
    double upload_us{0.0};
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

    // Begin a device-resident activation chain with a row-major MxK matrix.
    [[nodiscard]] VulkanBufferUploadResult upload_lhs(
        std::span<const float> lhs,
        std::uint32_t rows,
        std::uint32_t columns
    );

    // Upload a weight matrix into a persistent, independently addressable device slot.
    // The returned handle remains valid until release_weight() or executor destruction.
    [[nodiscard]] VulkanWeightUploadResult upload_weight(
        std::span<const float> weights,
        std::uint32_t reduction,
        std::uint32_t columns
    );

    // Multiply the current activation using a selected persistent weight slot.
    [[nodiscard]] VulkanMatmulResult multiply_resident(
        VulkanWeightHandle weight,
        std::uint32_t columns
    );

    // Release a previously uploaded weight slot. Unknown or already released handles fail.
    [[nodiscard]] bool release_weight(VulkanWeightHandle weight, std::string& diagnostic);

    // Shared weight-pool usage and optional estimated GPU budget headroom.
    [[nodiscard]] VulkanWeightPoolStats weight_pool_stats() const noexcept;

    // Multiply the current activation by the legacy single resident RHS slot.
    // The result stays on the GPU and becomes the activation for the next operation.
    [[nodiscard]] VulkanMatmulResult multiply_resident(std::uint32_t columns);

    // Copy the current device-resident activation to host memory.
    [[nodiscard]] VulkanMatmulResult download_lhs(std::span<float> output);

    // Upload a fixed RHS matrix (typically model weights) once.
    [[nodiscard]] VulkanBufferUploadResult upload_rhs(
        std::span<const float> rhs,
        std::uint32_t reduction,
        std::uint32_t columns
    );

    // Uploads only changing LHS activations and executes against resident RHS weights.
    [[nodiscard]] VulkanMatmulResult multiply_with_resident_rhs(
        std::span<const float> lhs,
        std::span<float> output,
        std::uint32_t rows,
        std::uint32_t reduction,
        std::uint32_t columns
    );

    // Convenience path that uploads both matrices before executing.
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
