#pragma once

#include "inference/model/gguf_model.hpp"
#include "inference/vulkan/ggml_vulkan_linear.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace inference {

struct DecodedF32Tensor {
    std::vector<std::uint64_t> dimensions;
    std::vector<float> values;
};

struct LinearKernelProfile {
    std::uint32_t ggml_type{0};
    std::uint64_t calls{0};
    std::uint64_t elapsed_nanoseconds{0};
    // Logical encoded tensor bytes visited across calls, not measured DRAM traffic.
    std::uint64_t logical_encoded_bytes{0};
};

using LinearKernelProfileMap =
    std::map<std::string, LinearKernelProfile, std::less<>>;

// Lazy, bounded F32 materialization for the reference CPU graph. Encoded GGUF
// tensors remain resident in the source model; only tensors requested by the
// graph are expanded and cached.
class Qwen35WeightStore {
public:
    explicit Qwen35WeightStore(
        const GGUFLoadedModel& model,
        std::uint64_t max_decoded_bytes = 6ULL * 1024ULL * 1024ULL * 1024ULL);
    ~Qwen35WeightStore();

    [[nodiscard]] const DecodedF32Tensor& tensor(std::string_view name);
    [[nodiscard]] bool has_tensor(std::string_view name) const noexcept;
    [[nodiscard]] std::span<const float> embedding_row(std::uint32_t token_id);
    [[nodiscard]] std::span<const float> embedding_row(
        std::string_view tensor_name, std::uint32_t token_id);
    // Decode a batch of GGUF embedding rows in parallel and write the
    // feature-major [feature][token] layout consumed by the prompt graph.
    void embedding_rows(std::span<const std::uint32_t> token_ids, std::span<float> output);
    void embedding_rows(
        std::string_view tensor_name,
        std::span<const std::uint32_t> token_ids,
        std::span<float> output);

    // Weight layout follows GGUF/ggml: dimensions [input, output], with input
    // contiguous for each output row. Activations are [input_features, batch].
    void linear(
        std::string_view weight_name,
        std::span<const float> input,
        std::size_t batch_size,
        std::span<float> output);

    // Concatenate two projections of the same activation batch. Q4_K pairs
    // use one tiled GEMM; mixed Q4_K/Q6_K pairs share one Q8_K activation pack.
    // output stores [first projection rows, then second projection rows].
    void linear_concat(
        std::string_view first_weight_name,
        std::string_view second_weight_name,
        std::span<const float> input,
        std::size_t batch_size,
        std::span<float> output);

    // Returns false unless the opt-in AVX2 Q6_K recurrent fusion applies.
    [[nodiscard]] bool linear_q6k_conv_silu(
        std::string_view weight_name,
        std::span<const float> input,
        std::span<const float> packed_kernel_weights,
        std::span<float> convolution_state,
        std::span<float> output);

    [[nodiscard]] std::uint64_t decoded_bytes() const noexcept { return decoded_bytes_; }
    [[nodiscard]] bool upstream_ggml_cpu_matmul_enabled() const noexcept;
    [[nodiscard]] std::uint64_t q4k_interleaved8_cached_bytes() const noexcept {
        return q4k_interleaved8_cached_bytes_;
    }
    [[nodiscard]] std::uint64_t q4k_tiled_pair_cached_bytes() const noexcept {
        return q4k_tiled_pair_cached_bytes_;
    }
    [[nodiscard]] std::uint64_t q6k_interleaved4_cached_bytes() const noexcept {
        return q6k_interleaved4_cached_bytes_;
    }
    [[nodiscard]] std::map<std::uint32_t, std::pair<std::uint64_t, std::uint64_t>>
        decoded_cache_by_ggml_type() const;
    [[nodiscard]] std::size_t cached_tensor_count() const noexcept { return tensors_.size(); }

    // Profiling is enabled only in builds configured with
    // -DINFERENCE_ENABLE_WEIGHT_PROFILING=ON. Normal builds collect no timings.
    void reset_kernel_profile() noexcept;
    [[nodiscard]] LinearKernelProfileMap kernel_profile() const;
    [[nodiscard]] GgmlVulkanLinearStats vulkan_linear_stats() const;

private:
    const GGUFLoadedModel& model_;
    std::unique_ptr<GgmlVulkanLinearBackend> vulkan_linear_backend_;
    std::uint64_t max_decoded_bytes_{0};
    std::uint64_t decoded_bytes_{0};
    std::map<std::string, DecodedF32Tensor, std::less<>> tensors_;
    // Lazy packed rows for the AVX2 8x8 Q4_K single-token decode kernel.
    std::map<std::string, std::vector<std::byte>, std::less<>> q4k_interleaved8_cache_;
    std::uint64_t q4k_interleaved8_cached_bytes_{0};
    // Lazy IK-style four-row packed Q6_K matrices used by the AVX2 decode kernel.
    std::map<std::string, std::vector<std::byte>, std::less<>> q6k_interleaved4_cache_;
    std::uint64_t q6k_interleaved4_cached_bytes_{0};
    // Joined Q4_K row sets for pairs that consume the same activation batch.
    std::map<std::pair<std::string, std::string>, std::vector<std::byte>>
        q4k_interleaved8_pair_cache_;
    // Joined raw Q4_K payloads for the 256-token tiled FFN path.
    std::map<std::pair<std::string, std::string>, std::vector<std::byte>>
        q4k_tiled_pair_cache_;
    std::uint64_t q4k_tiled_pair_cached_bytes_{0};
    // Scratch storage for a single quantized embedding row. The returned span
    // remains valid until the next embedding lookup on this weight store.
    std::vector<float> embedding_scratch_;
    mutable std::mutex kernel_profile_mutex_;
    LinearKernelProfileMap kernel_profile_;
};

} // namespace inference
