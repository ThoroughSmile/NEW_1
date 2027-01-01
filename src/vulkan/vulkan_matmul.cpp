#include "inference/vulkan/vulkan_matmul.hpp"

#include <utility>

namespace inference {

struct VulkanMatmulExecutor::Impl {};

namespace {

constexpr const char* unavailable =
    "Vulkan matmul is unavailable: this NEW_1 runtime build contains no Vulkan execution backend.";

VulkanBufferUploadResult upload_failure() {
    VulkanBufferUploadResult result;
    result.diagnostic = unavailable;
    return result;
}

VulkanTensorUploadResult tensor_upload_failure() {
    VulkanTensorUploadResult result;
    result.diagnostic = unavailable;
    return result;
}

VulkanWeightUploadResult weight_upload_failure() {
    VulkanWeightUploadResult result;
    result.diagnostic = unavailable;
    return result;
}

VulkanMatmulResult matmul_failure() {
    VulkanMatmulResult result;
    result.diagnostic = unavailable;
    return result;
}

} // namespace

VulkanMatmulExecutor::VulkanMatmulExecutor() : impl_(std::make_unique<Impl>()) {}
VulkanMatmulExecutor::~VulkanMatmulExecutor() = default;
VulkanMatmulExecutor::VulkanMatmulExecutor(VulkanMatmulExecutor&&) noexcept = default;
VulkanMatmulExecutor& VulkanMatmulExecutor::operator=(VulkanMatmulExecutor&&) noexcept = default;

bool VulkanMatmulExecutor::initialize(const std::string&, std::string& diagnostic) {
    diagnostic = unavailable;
    return false;
}

bool VulkanMatmulExecutor::ready() const noexcept {
    return false;
}

VulkanBufferUploadResult VulkanMatmulExecutor::upload_lhs(
    std::span<const float>, std::uint32_t, std::uint32_t) {
    return upload_failure();
}

VulkanTensorUploadResult VulkanMatmulExecutor::upload_tensor_f32(
    std::span<const float>, std::span<const std::uint32_t>) {
    return tensor_upload_failure();
}

bool VulkanMatmulExecutor::tensor_info(
    VulkanTensorHandle, VulkanTensorInfo&) const {
    return false;
}

bool VulkanMatmulExecutor::release_tensor(VulkanTensorHandle, std::string& diagnostic) {
    diagnostic = unavailable;
    return false;
}

VulkanWeightUploadResult VulkanMatmulExecutor::upload_weight(
    std::span<const float>, std::uint32_t, std::uint32_t) {
    return weight_upload_failure();
}

VulkanMatmulResult VulkanMatmulExecutor::multiply_resident(
    VulkanWeightHandle, std::uint32_t) {
    return matmul_failure();
}

bool VulkanMatmulExecutor::release_weight(VulkanWeightHandle, std::string& diagnostic) {
    diagnostic = unavailable;
    return false;
}

VulkanTensorPoolStats VulkanMatmulExecutor::tensor_pool_stats() const noexcept {
    return {};
}

VulkanWeightPoolStats VulkanMatmulExecutor::weight_pool_stats() const noexcept {
    return {};
}

VulkanMatmulResult VulkanMatmulExecutor::multiply_resident(std::uint32_t) {
    return matmul_failure();
}

VulkanMatmulResult VulkanMatmulExecutor::download_lhs(std::span<float>) {
    return matmul_failure();
}

VulkanBufferUploadResult VulkanMatmulExecutor::upload_rhs(
    std::span<const float>, std::uint32_t, std::uint32_t) {
    return upload_failure();
}

VulkanMatmulResult VulkanMatmulExecutor::multiply_with_resident_rhs(
    std::span<const float>, std::span<float>,
    std::uint32_t, std::uint32_t, std::uint32_t) {
    return matmul_failure();
}

VulkanMatmulResult VulkanMatmulExecutor::multiply(
    std::span<const float>, std::span<const float>, std::span<float>,
    std::uint32_t, std::uint32_t, std::uint32_t) {
    return matmul_failure();
}

} // namespace inference
