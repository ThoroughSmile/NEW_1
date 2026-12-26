#include "inference/model/qwen35_weights.hpp"

#include "inference/cpu/matmul_f32.hpp"
#include "inference/cpu/q6k_matvec_avx2.hpp"
#include "inference/cpu/q4k_matvec_avx2.hpp"

#ifndef INFERENCE_HAS_GGML_CPU_MATMUL
#define INFERENCE_HAS_GGML_CPU_MATMUL 0
#endif
#if INFERENCE_HAS_GGML_CPU_MATMUL
#include "inference/cpu/ggml_cpu_matmul.hpp"
#endif
#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"
#include "inference/model/dequantize.hpp"
#include "inference/vulkan/ggml_vulkan_linear.hpp"

#include <limits>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>

#ifndef INFERENCE_HAS_GGML_VULKAN
#define INFERENCE_HAS_GGML_VULKAN 0
#endif

#ifndef INFERENCE_ENABLE_WEIGHT_PROFILING
#define INFERENCE_ENABLE_WEIGHT_PROFILING 0
#endif

namespace inference {

Qwen35WeightStore::Qwen35WeightStore(
    const GGUFLoadedModel& model, std::uint64_t max_decoded_bytes)
    : model_(model), max_decoded_bytes_(max_decoded_bytes) {
    if (max_decoded_bytes_ == 0) {
        throw std::invalid_argument("Decoded model weight memory limit must be non-zero.");
    }
    if (!model_.file.tensor_ranges_validated) {
        throw GGUFError("Cannot create CPU weights from a GGUF file with unvalidated tensor ranges.");
    }
#if INFERENCE_HAS_GGML_VULKAN
    vulkan_linear_backend_ = std::make_unique<GgmlVulkanLinearBackend>(model_);
#endif
}

bool Qwen35WeightStore::upstream_ggml_cpu_matmul_enabled() const noexcept {
#if INFERENCE_HAS_GGML_CPU_MATMUL
    return true;
#else
    return false;
#endif
}

Qwen35WeightStore::~Qwen35WeightStore() = default;

bool Qwen35WeightStore::has_tensor(std::string_view name) const noexcept {
    return model_.find_tensor(name) != nullptr;
}

const DecodedF32Tensor& Qwen35WeightStore::tensor(std::string_view name) {
    const auto cached = tensors_.find(name);
    if (cached != tensors_.end()) return cached->second;

    const auto* descriptor = model_.find_tensor(name);
    if (!descriptor) {
        throw GGUFError("Required model weight tensor was not found: " + std::string(name));
    }
    if (!descriptor->byte_size || descriptor->element_count == 0) {
        throw GGUFError("Model weight tensor has no validated size: " + descriptor->name);
    }
    if (!supports_ggml_dequantization(descriptor->ggml_type)) {
        throw GGUFError("No CPU decoder is available for model tensor: " + descriptor->name);
    }
    if (descriptor->element_count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())
        || descriptor->element_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw GGUFError("Decoded model tensor is too large for this process: " + descriptor->name);
    }

    const auto decoded_size = descriptor->element_count * sizeof(float);
    if (decoded_size > max_decoded_bytes_ - decoded_bytes_) {
        throw GGUFError("Decoded model weight memory limit would be exceeded by: " + descriptor->name);
    }

    DecodedF32Tensor decoded;
    decoded.dimensions = descriptor->dimensions;
    decoded.values.resize(static_cast<std::size_t>(descriptor->element_count));
    dequantize_ggml_to_f32(
        descriptor->ggml_type,
        model_.tensor_payload(*descriptor),
        decoded.values);

    const auto [inserted, success] = tensors_.emplace(std::string(name), std::move(decoded));
    if (success) decoded_bytes_ += decoded_size;
    return inserted->second;
}


void Qwen35WeightStore::reset_kernel_profile() noexcept {
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    std::lock_guard lock(kernel_profile_mutex_);
    kernel_profile_.clear();
#endif
}

LinearKernelProfileMap Qwen35WeightStore::kernel_profile() const {
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    std::lock_guard lock(kernel_profile_mutex_);
    return kernel_profile_;
#else
    return {};
#endif
}

GgmlVulkanLinearStats Qwen35WeightStore::vulkan_linear_stats() const {
#if INFERENCE_HAS_GGML_VULKAN
    if (vulkan_linear_backend_) return vulkan_linear_backend_->stats();
#endif
    GgmlVulkanLinearStats result;
    result.compiled = false;
    result.diagnostic = "The upstream ggml Vulkan path is not enabled in this build.";
    return result;
}

std::map<std::uint32_t, std::pair<std::uint64_t, std::uint64_t>>
Qwen35WeightStore::decoded_cache_by_ggml_type() const {
    std::map<std::uint32_t, std::pair<std::uint64_t, std::uint64_t>> result;
    for (const auto& [name, tensor] : tensors_) {
        const auto* descriptor = model_.find_tensor(name);
        if (!descriptor) continue;
        auto& totals = result[descriptor->ggml_type];
        ++totals.first;
        totals.second += static_cast<std::uint64_t>(tensor.values.size()) * sizeof(float);
    }
    return result;
}

std::span<const float> Qwen35WeightStore::embedding_row(std::uint32_t token_id) {
    const auto* descriptor = model_.find_tensor("token_embd.weight");
    if (descriptor && descriptor->dimensions.size() == 2
        && (descriptor->ggml_type == 8 || descriptor->ggml_type == 12
            || descriptor->ggml_type == 13 || descriptor->ggml_type == 14)) {
        const auto embedding_length_u64 = descriptor->dimensions[0];
        const auto vocabulary_size_u64 = descriptor->dimensions[1];
        if (embedding_length_u64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())
            || vocabulary_size_u64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            throw GGUFError("Embedding dimensions exceed this process's address space.");
        }
        const auto embedding_length = static_cast<std::size_t>(embedding_length_u64);
        const auto vocabulary_size = static_cast<std::size_t>(vocabulary_size_u64);
        if (token_id >= vocabulary_size) {
            throw std::out_of_range("Token ID is outside the model vocabulary.");
        }
        const auto row_bytes = ggml_storage_size_bytes(descriptor->ggml_type, embedding_length);
        if (!row_bytes || *row_bytes == 0
            || static_cast<std::uint64_t>(token_id) > std::numeric_limits<std::size_t>::max() / *row_bytes) {
            throw GGUFError("Quantized embedding row has an invalid storage size.");
        }
        const auto offset = static_cast<std::size_t>(token_id) * *row_bytes;
        const auto payload = model_.tensor_payload(*descriptor);
        if (offset > payload.size() || *row_bytes > payload.size() - offset) {
            throw GGUFError("Quantized embedding row falls outside the tensor payload.");
        }
        embedding_scratch_.resize(embedding_length);
        dequantize_ggml_to_f32(
            descriptor->ggml_type, payload.subspan(offset, *row_bytes), embedding_scratch_);
        return embedding_scratch_;
    }

    const auto& embedding = tensor("token_embd.weight");
    if (embedding.dimensions.size() != 2) {
        throw GGUFError("token_embd.weight must be a rank-two tensor.");
    }
    const auto embedding_length = embedding.dimensions[0];
    const auto vocabulary_size = embedding.dimensions[1];
    if (token_id >= vocabulary_size) {
        throw std::out_of_range("Token ID is outside the model vocabulary.");
    }
    if (embedding_length > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw GGUFError("Embedding row is too large for this process.");
    }
    const auto offset = static_cast<std::size_t>(
        static_cast<std::uint64_t>(token_id) * embedding_length);
    return std::span<const float>(
        embedding.values.data() + offset, static_cast<std::size_t>(embedding_length));
}

void Qwen35WeightStore::linear_concat(
    std::string_view first_weight_name,
    std::string_view second_weight_name,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    const auto fallback = [&]() {
        const auto* first = model_.find_tensor(first_weight_name);
        if (!first || first->dimensions.size() != 2
            || first->dimensions[1] > std::numeric_limits<std::size_t>::max()) {
            // Delegate missing/malformed descriptor errors to the established
            // linear() implementation so callers receive its normal diagnostics.
            linear(first_weight_name, input, batch_size, output);
            return;
        }
        const std::size_t first_rows = static_cast<std::size_t>(first->dimensions[1]);
        if (batch_size == 0
            || first_rows > std::numeric_limits<std::size_t>::max() / batch_size
            || first_rows * batch_size > output.size()) {
            throw std::invalid_argument("Concatenated linear output dimensions are invalid.");
        }
        const std::size_t first_output_count = first_rows * batch_size;
        const auto* second = model_.find_tensor(second_weight_name);
        if (!second || second->dimensions.size() != 2
            || second->dimensions[1] > std::numeric_limits<std::size_t>::max()) {
            linear(second_weight_name, input, batch_size,
                   output.subspan(first_output_count));
            return;
        }
        const std::size_t second_rows = static_cast<std::size_t>(second->dimensions[1]);
        if (second_rows > std::numeric_limits<std::size_t>::max() / batch_size
            || second_rows * batch_size > output.size() - first_output_count) {
            throw std::invalid_argument("Concatenated linear output dimensions are invalid.");
        }
        linear(first_weight_name, input, batch_size,
               output.first(first_output_count));
        linear(second_weight_name, input, batch_size,
               output.subspan(first_output_count, second_rows * batch_size));
    };

    if (batch_size == 0) {
        if (!input.empty() || !output.empty()) {
            throw std::invalid_argument("A zero-sized concatenated linear batch must be empty.");
        }
        return;
    }

    const auto* first = model_.find_tensor(first_weight_name);
    const auto* second = model_.find_tensor(second_weight_name);
    if (!first || !second || first->dimensions.size() != 2
        || second->dimensions.size() != 2
        || first->dimensions[0] != second->dimensions[0]
        || first->dimensions[0] > std::numeric_limits<std::size_t>::max()
        || first->dimensions[1] > std::numeric_limits<std::size_t>::max()
        || second->dimensions[1] > std::numeric_limits<std::size_t>::max()) {
        fallback();
        return;
    }

    const std::size_t input_features = static_cast<std::size_t>(first->dimensions[0]);
    const std::size_t first_rows = static_cast<std::size_t>(first->dimensions[1]);
    const std::size_t second_rows = static_cast<std::size_t>(second->dimensions[1]);
    if (input_features == 0 || first_rows == 0 || second_rows == 0
        || batch_size > std::numeric_limits<std::size_t>::max() / input_features
        || first_rows > std::numeric_limits<std::size_t>::max() / batch_size
        || second_rows > std::numeric_limits<std::size_t>::max() / batch_size
        || first_rows > std::numeric_limits<std::size_t>::max() - second_rows) {
        fallback();
        return;
    }

    const std::size_t total_rows = first_rows + second_rows;
    if (total_rows > std::numeric_limits<std::size_t>::max() / batch_size) {
        throw std::invalid_argument("Concatenated linear output dimensions overflow size_t.");
    }
    const std::size_t first_output_count = first_rows * batch_size;
    const std::size_t second_output_count = second_rows * batch_size;
    if (input.size() != input_features * batch_size
        || output.size() != first_output_count + second_output_count) {
        throw std::invalid_argument(
            "Concatenated linear input/output spans do not match the two weight dimensions.");
    }

    // Try the Vulkan graph before applying the narrower CPU-kernel format and
    // tiling rules. ggml Vulkan supports Q8_0/Q4_K/Q5_K/Q6_K pairs, including
    // same-type pairs such as Q6_K + Q6_K that the custom CPU fusion does not.
#if INFERENCE_HAS_GGML_VULKAN
    if (vulkan_linear_backend_
        && batch_size >= vulkan_linear_backend_->minimum_batch_size()
        && vulkan_linear_backend_->try_linear_concat(
            first_weight_name, second_weight_name, input, batch_size, output)) {
        return;
    }
#endif

// Q4_K+Q4_K shares the same activation matrix. Keep NEW_1's fused
    // interleaved-8 pair kernel here: it quantizes the activation batch once
    // and reuses it for both gate/up projections. Standalone Q4_K projections
    // still use the upstream CPU_REPACK path in linear().

    const bool supported_cpu_pair_types =
        (first->ggml_type == 12U && second->ggml_type == 12U)
        || (first->ggml_type == 12U && second->ggml_type == 14U)
        || (first->ggml_type == 14U && second->ggml_type == 12U);
    if (!supported_cpu_pair_types) {
        fallback();
        return;
    }

    if (first->ggml_type == 12U && second->ggml_type == 12U) {
        static std::atomic_flag reported_q4_pair = ATOMIC_FLAG_INIT;
        if (!reported_q4_pair.test_and_set(std::memory_order_relaxed)) {
            std::fputs("NEW1_NATIVE_Q4K_FUSED_PAIR=active\\n", stderr);
        }
    }

    const bool use_tiled_batch = batch_size >= 64U;
    if (input_features % 256U != 0U
        || (!use_tiled_batch && (first_rows % 8U != 0U || second_rows % 8U != 0U))) {
        fallback();
        return;
    }

    if (!use_tiled_batch
        && (total_rows > static_cast<std::size_t>(std::numeric_limits<int>::max())
            || input_features > static_cast<std::size_t>(std::numeric_limits<int>::max())
            || batch_size > static_cast<std::size_t>(std::numeric_limits<int>::max())
            || (batch_size != 1U && (batch_size < 4U || batch_size % 4U != 0U)))) {
        fallback();
        return;
    }

#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 != FeatureSupport::Supported
        || capabilities.fma != FeatureSupport::Supported
        || capabilities.f16c != FeatureSupport::Supported) {
        fallback();
        return;
    }
#else
    fallback();
    return;
#endif

    // Mixed Q6_K/Q4_K recurrent-attention projections consume the same
    // normalized activation batch. Prepare Q8_K activations once and share
    // the result between the two format-specific tiled GEMMs.
    if (first->ggml_type != second->ggml_type) {
        if (!use_tiled_batch) {
            const bool first_is_q4 = first->ggml_type == 12U;
            const bool second_is_q4 = second->ggml_type == 12U;
            const bool pair_is_q4k_q6k =
                (first_is_q4 && second->ggml_type == 14U)
                || (second_is_q4 && first->ggml_type == 14U);
            const std::size_t q4_rows = first_is_q4
                ? first_rows : (second_is_q4 ? second_rows : 0U);
            const std::size_t q6_rows = first->ggml_type == 14U
                ? first_rows : (second->ggml_type == 14U ? second_rows : 0U);
            const std::size_t q4_groups = q4_rows / 8U;

            // The recurrent Qwen3.5 decode pair has one Q4_K group for every
            // six Q6_K groups. This path schedules those groups together.
            if (batch_size == 1U && pair_is_q4k_q6k
                && q4_rows % 8U == 0U && q6_rows % 4U == 0U
                && q4_groups > 0U && q4_groups <= std::numeric_limits<std::size_t>::max() / 6U
                && q6_rows / 4U == q4_groups * 6U
                && input_features % 256U == 0U) {
                constexpr std::uint64_t max_interleaved_cache_bytes =
                    2ULL * 1024ULL * 1024ULL * 1024ULL;
                const auto q4_name = first_is_q4 ? first_weight_name : second_weight_name;
                const auto q6_name = first->ggml_type == 14U
                    ? first_weight_name : second_weight_name;
                const auto q4_descriptor = first_is_q4 ? first : second;
                const auto q6_descriptor = first->ggml_type == 14U ? first : second;
                const auto q4_payload = model_.tensor_payload(*q4_descriptor);
                const auto q6_payload = model_.tensor_payload(*q6_descriptor);

                auto q4_cached = q4k_interleaved8_cache_.find(q4_name);
                auto q6_cached = q6k_interleaved4_cache_.find(q6_name);
                const std::uint64_t q4_additional = q4_cached == q4k_interleaved8_cache_.end()
                    ? static_cast<std::uint64_t>(q4_payload.size()) : 0U;
                const std::uint64_t q6_additional = q6_cached == q6k_interleaved4_cache_.end()
                    ? static_cast<std::uint64_t>(q6_payload.size()) : 0U;
                if (q4_additional <= max_interleaved_cache_bytes
                        - std::min(q4k_interleaved8_cached_bytes_, max_interleaved_cache_bytes)
                    && q6_additional <= max_interleaved_cache_bytes
                        - std::min(q6k_interleaved4_cached_bytes_, max_interleaved_cache_bytes)) {
                    if (q4_cached == q4k_interleaved8_cache_.end()) {
                        std::vector<std::byte> repacked(q4_payload.size());
                        ggml_q4_k_repack_rows_interleaved8_avx2(
                            q4_payload, q4_rows, input_features, repacked);
                        auto inserted = q4k_interleaved8_cache_.emplace(
                            std::string(q4_name), std::move(repacked));
                        q4_cached = inserted.first;
                        if (inserted.second) q4k_interleaved8_cached_bytes_ += q4_cached->second.size();
                    }
                    if (q6_cached == q6k_interleaved4_cache_.end()) {
                        std::vector<std::byte> repacked(q6_payload.size());
                        ggml_q6_k_repack_rows_interleaved4_avx2(
                            q6_payload, q6_rows, input_features, repacked);
                        auto inserted = q6k_interleaved4_cache_.emplace(
                            std::string(q6_name), std::move(repacked));
                        q6_cached = inserted.first;
                        if (inserted.second) q6k_interleaved4_cached_bytes_ += q6_cached->second.size();
                    }

                    const auto activations =
                        ggml_q6_k_prepare_q8k_activations_avx2(input);
                    const std::span<float> first_output = output.first(first_output_count);
                    const std::span<float> second_output = output.subspan(
                        first_output_count, second_rows * batch_size);
                    const std::span<float> q4_output =
                        first_is_q4 ? first_output : second_output;
                    const std::span<float> q6_output =
                        first->ggml_type == 14U ? first_output : second_output;

#if INFERENCE_ENABLE_WEIGHT_PROFILING
                    const auto mixed_started = std::chrono::steady_clock::now();
#endif
                    auto& pool = CpuThreadPool::instance();
                    pool.parallel_for(q4_groups, 1U,
                        [&](std::size_t group_begin, std::size_t group_end) {
                            for (std::size_t group = group_begin; group < group_end; ++group) {
                                ggml_q4_k_matvec_interleaved8_run_groups_avx2(
                                    q4_cached->second, q4_rows, input_features,
                                    activations, q4_output, group, group + 1U);
                                ggml_q6_k_matvec_interleaved4_run_groups_avx2(
                                    q6_cached->second, q6_rows, input_features,
                                    activations, q6_output, group * 6U, (group + 1U) * 6U);
                            }
                        });
#if INFERENCE_ENABLE_WEIGHT_PROFILING
                    const auto mixed_elapsed = static_cast<std::uint64_t>(
                        std::max<std::int64_t>(
                            0, std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - mixed_started).count()));
                    {
                        const std::string first_profile_name(first_weight_name);
                        const std::string second_profile_name(second_weight_name);
                        std::lock_guard lock(kernel_profile_mutex_);
                        const auto first_share = mixed_elapsed / 2U;
                        auto& first_profile = kernel_profile_[first_profile_name];
                        first_profile.ggml_type = first->ggml_type;
                        ++first_profile.calls;
                        first_profile.elapsed_nanoseconds += first_share;
                        first_profile.logical_encoded_bytes += first->byte_size.value_or(0U);
                        auto& second_profile = kernel_profile_[second_profile_name];
                        second_profile.ggml_type = second->ggml_type;
                        ++second_profile.calls;
                        second_profile.elapsed_nanoseconds += mixed_elapsed - first_share;
                        second_profile.logical_encoded_bytes += second->byte_size.value_or(0U);
                    }
#endif
                    return;
                }
            }
            fallback();
            return;
        }

        const std::span<float> first_output = output.first(first_output_count);
        const std::span<float> second_output = output.subspan(
            first_output_count, second_rows * batch_size);
        const auto first_payload = model_.tensor_payload(*first);
        const auto second_payload = model_.tensor_payload(*second);

#if INFERENCE_ENABLE_WEIGHT_PROFILING
        const auto mixed_started = std::chrono::steady_clock::now();
#endif
        if (first->ggml_type == 12U) {
            ggml_q4_k_q6_k_matmul_concat_tiled_avx2(
                first_payload, first_rows,
                second_payload, second_rows,
                input_features, input, batch_size,
                first_output, second_output);
        } else {
            ggml_q4_k_q6_k_matmul_concat_tiled_avx2(
                second_payload, second_rows,
                first_payload, first_rows,
                input_features, input, batch_size,
                second_output, first_output);
        }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
        const auto mixed_elapsed = static_cast<std::uint64_t>(
            std::max<std::int64_t>(
                0, std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now() - mixed_started).count()));
        {
            const std::string first_profile_name(first_weight_name);
            const std::string second_profile_name(second_weight_name);
            std::lock_guard lock(kernel_profile_mutex_);
            const auto first_share = mixed_elapsed / 2U;
            auto& first_profile = kernel_profile_[first_profile_name];
            first_profile.ggml_type = first->ggml_type;
            ++first_profile.calls;
            first_profile.elapsed_nanoseconds += first_share;
            first_profile.logical_encoded_bytes += first->byte_size.value_or(0U);
            auto& second_profile = kernel_profile_[second_profile_name];
            second_profile.ggml_type = second->ggml_type;
            ++second_profile.calls;
            second_profile.elapsed_nanoseconds += mixed_elapsed - first_share;
            second_profile.logical_encoded_bytes += second->byte_size.value_or(0U);
        }
#endif
        return;
    }

    const auto key = std::make_pair(
        std::string(first_weight_name), std::string(second_weight_name));

    if (batch_size >= 64U) {
        constexpr std::uint64_t max_tiled_pair_cache_bytes =
            2ULL * 1024ULL * 1024ULL * 1024ULL;
        auto tiled_cached = q4k_tiled_pair_cache_.find(key);
        if (tiled_cached == q4k_tiled_pair_cache_.end()) {
            const auto first_payload = model_.tensor_payload(*first);
            const auto second_payload = model_.tensor_payload(*second);
            if (first_payload.size() > std::numeric_limits<std::size_t>::max()
                    - second_payload.size()
                || q4k_interleaved8_cached_bytes_ > max_tiled_pair_cache_bytes
                || q4k_tiled_pair_cached_bytes_
                    > max_tiled_pair_cache_bytes - q4k_interleaved8_cached_bytes_
                || first_payload.size() + second_payload.size()
                    > max_tiled_pair_cache_bytes - q4k_interleaved8_cached_bytes_
                        - q4k_tiled_pair_cached_bytes_) {
                fallback();
                return;
            }
            std::vector<std::byte> joined(first_payload.size() + second_payload.size());
            std::copy(first_payload.begin(), first_payload.end(), joined.begin());
            std::copy(second_payload.begin(), second_payload.end(),
                      joined.begin() + static_cast<std::ptrdiff_t>(first_payload.size()));
            auto inserted = q4k_tiled_pair_cache_.emplace(key, std::move(joined));
            tiled_cached = inserted.first;
            if (inserted.second) q4k_tiled_pair_cached_bytes_ += tiled_cached->second.size();
        }

#if INFERENCE_ENABLE_WEIGHT_PROFILING
        const auto tiled_started = std::chrono::steady_clock::now();
#endif
        ggml_q4_k_matmul_tiled_avx2(
            tiled_cached->second, total_rows, input_features,
            input, batch_size, output);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
        const auto tiled_elapsed = static_cast<std::uint64_t>(
            std::max<std::int64_t>(
                0, std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now() - tiled_started).count()));
        {
            const std::string first_profile_name(first_weight_name);
            const std::string second_profile_name(second_weight_name);
            std::lock_guard lock(kernel_profile_mutex_);
            const auto first_share = tiled_elapsed / 2U;
            auto& first_profile = kernel_profile_[first_profile_name];
            first_profile.ggml_type = first->ggml_type;
            ++first_profile.calls;
            first_profile.elapsed_nanoseconds += first_share;
            first_profile.logical_encoded_bytes += first->byte_size.value_or(0U);
            auto& second_profile = kernel_profile_[second_profile_name];
            second_profile.ggml_type = second->ggml_type;
            ++second_profile.calls;
            second_profile.elapsed_nanoseconds += tiled_elapsed - first_share;
            second_profile.logical_encoded_bytes += second->byte_size.value_or(0U);
        }
#endif
        return;
    }

    constexpr std::uint64_t max_interleaved_cache_bytes =
        2ULL * 1024ULL * 1024ULL * 1024ULL;
    auto cached = q4k_interleaved8_pair_cache_.find(key);
    if (cached == q4k_interleaved8_pair_cache_.end()) {
        const auto first_payload = model_.tensor_payload(*first);
        const auto second_payload = model_.tensor_payload(*second);
        if (first_payload.size() > std::numeric_limits<std::size_t>::max()
                - second_payload.size()
            || q4k_interleaved8_cached_bytes_ > max_interleaved_cache_bytes
            || first_payload.size() + second_payload.size()
                > max_interleaved_cache_bytes - q4k_interleaved8_cached_bytes_) {
            fallback();
            return;
        }
        std::vector<std::byte> joined(first_payload.size() + second_payload.size());
        ggml_q4_k_repack_rows_interleaved8_avx2(
            first_payload, first_rows, input_features,
            std::span<std::byte>(joined).first(first_payload.size()));
        ggml_q4_k_repack_rows_interleaved8_avx2(
            second_payload, second_rows, input_features,
            std::span<std::byte>(joined).subspan(first_payload.size()));
        auto inserted = q4k_interleaved8_pair_cache_.emplace(key, std::move(joined));
        cached = inserted.first;
        if (inserted.second) q4k_interleaved8_cached_bytes_ += cached->second.size();
    }

#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const auto started = std::chrono::steady_clock::now();
#endif
    if (batch_size == 1U) {
        ggml_q4_k_matvec_interleaved8_f32_avx2(
            cached->second, total_rows, input_features, input, output);
    } else {
        ggml_q4_k_matmul_interleaved8_f32_avx2(
            cached->second, total_rows, input_features, input, batch_size, output);
    }

#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const auto elapsed = static_cast<std::uint64_t>(
        std::max<std::int64_t>(
            0, std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now() - started).count()));
    {
        const std::string first_profile_name(first_weight_name);
        const std::string second_profile_name(second_weight_name);
        std::lock_guard lock(kernel_profile_mutex_);
        const auto first_share = elapsed / 2U;
        auto& first_profile = kernel_profile_[first_profile_name];
        first_profile.ggml_type = first->ggml_type;
        ++first_profile.calls;
        first_profile.elapsed_nanoseconds += first_share;
        first_profile.logical_encoded_bytes += first->byte_size.value_or(0U);
        auto& second_profile = kernel_profile_[second_profile_name];
        second_profile.ggml_type = second->ggml_type;
        ++second_profile.calls;
        second_profile.elapsed_nanoseconds += elapsed - first_share;
        second_profile.logical_encoded_bytes += second->byte_size.value_or(0U);
    }
#endif
}

void Qwen35WeightStore::linear(
    std::string_view weight_name,
    std::span<const float> input,
    std::size_t batch_size,
    std::span<float> output) {
    if (batch_size == 0) {
        if (!input.empty() || !output.empty()) {
            throw std::invalid_argument("A zero-sized linear batch must have empty input and output spans.");
        }
        return;
    }

#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const auto* profile_descriptor = model_.find_tensor(weight_name);
    const auto profile_type = profile_descriptor
        ? profile_descriptor->ggml_type
        : std::numeric_limits<std::uint32_t>::max();
    const auto profile_bytes = profile_descriptor && profile_descriptor->byte_size
        ? *profile_descriptor->byte_size
        : 0ULL;
    const auto profile_name = std::string(weight_name);
    const auto profile_started = std::chrono::steady_clock::now();
    struct ProfileFinalizer {
        std::function<void()> record;
        ~ProfileFinalizer() noexcept {
            try { record(); } catch (...) {}
        }
    } profile{
        [this, profile_started, profile_type, profile_bytes, profile_name]() {
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - profile_started).count();
            std::lock_guard lock(kernel_profile_mutex_);
            auto& totals = kernel_profile_[profile_name];
            totals.ggml_type = profile_type;
            ++totals.calls;
            totals.elapsed_nanoseconds += static_cast<std::uint64_t>(std::max<std::int64_t>(0, elapsed));
            totals.logical_encoded_bytes += profile_bytes;
        }
    };
#endif

    const auto* descriptor = model_.find_tensor(weight_name);
    if (descriptor && descriptor->dimensions.size() == 2
        && (descriptor->ggml_type == 8 || descriptor->ggml_type == 12
            || descriptor->ggml_type == 13 || descriptor->ggml_type == 14)) {
        if (descriptor->dimensions[0] > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())
            || descriptor->dimensions[1] > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            throw GGUFError("Quantized linear dimensions exceed this process's address space.");
        }
        const auto input_features = static_cast<std::size_t>(descriptor->dimensions[0]);
        const auto output_features = static_cast<std::size_t>(descriptor->dimensions[1]);
        if (input_features == 0 || output_features == 0
            || batch_size > std::numeric_limits<std::size_t>::max() / input_features
            || batch_size > std::numeric_limits<std::size_t>::max() / output_features
            || input.size() != input_features * batch_size
            || output.size() != output_features * batch_size) {
            throw std::invalid_argument("Quantized linear input/output spans do not match the weight dimensions.");
        }

        const auto payload = model_.tensor_payload(*descriptor);

#if INFERENCE_HAS_GGML_VULKAN
        if (vulkan_linear_backend_
            && batch_size >= vulkan_linear_backend_->minimum_batch_size()
            && vulkan_linear_backend_->try_linear(
                weight_name, input, batch_size, output)) {
            return;
        }
#endif

#if INFERENCE_HAS_GGML_CPU_MATMUL
        // For batched prompt projections, use the mature ggml CPU GEMM path.
        // Keep NEW_1's measured AVX2 matvec kernels for single-token decode.
        if (batch_size >= 8U && batch_size < 64U && descriptor->ggml_type == 12U
            && ggml_cpu_matmul(
                payload, descriptor->ggml_type,
                input_features, output_features,
                input, batch_size, output, 4)) {
            return;
        }

        // Long-prompt Q6_K projections use ggml's AVX2 Q6_K x Q8_K path.
        // Keep NEW_1's cached Q6_K R4 AVX2 matvec for batch_size == 1.
        if (batch_size >= 64U && descriptor->ggml_type == 14U
            && ggml_cpu_matmul(
                payload, descriptor->ggml_type,
                input_features, output_features,
                input, batch_size, output, 4)) {
            static std::atomic_flag reported_q6_prefill = ATOMIC_FLAG_INIT;
            if (!reported_q6_prefill.test_and_set(std::memory_order_relaxed)) {
                std::fputs("NEW1_GGML_Q6K_PREFILL=active\\n", stderr);
            }
            return;
        }

        if (batch_size >= 64U && descriptor->ggml_type == 13U
            && ggml_cpu_matmul(
                payload, descriptor->ggml_type,
                input_features, output_features,
                input, batch_size, output, 4)) {
            static std::atomic_flag reported_q5_prefill = ATOMIC_FLAG_INIT;
            if (!reported_q5_prefill.test_and_set(std::memory_order_relaxed)) {
                std::fputs("NEW1_GGML_Q5K_PREFILL=active\\n", stderr);
            }
            return;
        }

        if (batch_size >= 64U && descriptor->ggml_type == 8U
            && ggml_cpu_matmul(
                payload, descriptor->ggml_type,
                input_features, output_features,
                input, batch_size, output, 4)) {
            static std::atomic_flag reported_q8_prefill = ATOMIC_FLAG_INIT;
            if (!reported_q8_prefill.test_and_set(std::memory_order_relaxed)) {
                std::fputs("NEW1_GGML_Q8_0_PREFILL=active\\n", stderr);
            }
            return;
        }
#endif

        if (descriptor->ggml_type == 8) {
#if INFERENCE_HAS_AVX2_KERNEL
            static const CpuCapabilities capabilities = detect_cpu_capabilities();
            if (capabilities.avx2 == FeatureSupport::Supported
                && capabilities.fma == FeatureSupport::Supported
                && capabilities.f16c == FeatureSupport::Supported) {
                if (batch_size == 1) {
                    ggml_q8_0_matvec_f32_avx2(
                        payload, output_features, input_features, input, output);
                } else {
                    ggml_q8_0_matmul_f32_avx2(
                        payload, output_features, input_features, input, batch_size, output);
                }
                return;
            }
#endif
            if (batch_size == 1) {
                ggml_q8_0_matvec_f32(
                    payload, output_features, input_features, input, output);
                return;
            }
        }

        if (descriptor->ggml_type == 12) {
#if INFERENCE_HAS_AVX2_KERNEL
            static const CpuCapabilities capabilities = detect_cpu_capabilities();
            if (capabilities.avx2 == FeatureSupport::Supported
                && capabilities.fma == FeatureSupport::Supported
                && capabilities.f16c == FeatureSupport::Supported) {
                // Long prefill batches retain the faster measured 2x8 paired-row
                // tiled Q4_K path. The packed-row batched kernel remains available
                // for smaller batches, where it avoids the expanded weight panel.
                // Benchmark gate: test the upstream 8-token tiled minimum on individual Q4_K/Q6_K projections.
                if (batch_size >= 64U) {
                    // Long prompts use the native 2x8 paired-row tiled kernel:
                    // previous end-to-end tests showed it outperforming the
                    // generic repacked GEMM at these batch sizes.
                    static std::atomic_flag reported_q4_tiled = ATOMIC_FLAG_INIT;
                    if (!reported_q4_tiled.test_and_set(std::memory_order_relaxed)) {
                        std::fputs("NEW1_NATIVE_Q4K_TILED=active\\n", stderr);
                    }
                    ggml_q4_k_matmul_tiled_avx2(
                        payload, output_features, input_features, input, batch_size, output);
                    return;
                }
                const bool interleaved_rows_supported = output_features % 8U == 0U;
                const bool batch_supported =
                    batch_size == 1U || (batch_size >= 4U && batch_size % 4U == 0U);
                if (interleaved_rows_supported && batch_supported) {
                    constexpr std::uint64_t max_interleaved_cache_bytes =
                        2ULL * 1024ULL * 1024ULL * 1024ULL;
                    auto cached = q4k_interleaved8_cache_.find(weight_name);
                    if (cached == q4k_interleaved8_cache_.end()
                        && q4k_interleaved8_cached_bytes_ <= max_interleaved_cache_bytes
                        && payload.size() <= max_interleaved_cache_bytes
                            - q4k_interleaved8_cached_bytes_) {
                        std::vector<std::byte> repacked(payload.size());
                        ggml_q4_k_repack_rows_interleaved8_avx2(
                            payload, output_features, input_features, repacked);
                        auto inserted = q4k_interleaved8_cache_.emplace(
                            std::string(weight_name), std::move(repacked));
                        cached = inserted.first;
                        if (inserted.second) {
                            q4k_interleaved8_cached_bytes_ += cached->second.size();
                        }
                    }
                    if (cached != q4k_interleaved8_cache_.end()) {
                        if (batch_size == 1U) {
                            ggml_q4_k_matvec_interleaved8_f32_avx2(
                                cached->second, output_features, input_features,
                                input, output);
                        } else {
                            ggml_q4_k_matmul_interleaved8_f32_avx2(
                                cached->second, output_features, input_features,
                                input, batch_size, output);
                        }
                        return;
                    }
                }

                ggml_q4_k_matmul_f32_avx2(
                    payload, output_features, input_features, input, batch_size, output);
                return;
            }
#endif
            if (batch_size == 1) {
                ggml_q4_k_matvec_f32(
                    payload, output_features, input_features, input, output);
                return;
            }
        }


        if (descriptor->ggml_type == 13) {
#if INFERENCE_HAS_AVX2_KERNEL
            static const CpuCapabilities capabilities = detect_cpu_capabilities();
            if (capabilities.avx2 == FeatureSupport::Supported
                && capabilities.fma == FeatureSupport::Supported
                && capabilities.f16c == FeatureSupport::Supported) {
                ggml_q5_k_matmul_f32_avx2(
                    payload, output_features, input_features, input, batch_size, output);
                return;
            }
#endif
            if (batch_size == 1) {
                ggml_q5_k_matvec_f32(
                    payload, output_features, input_features, input, output);
                return;
            }
        }

        if (batch_size == 1 && descriptor->ggml_type == 14) {
#if INFERENCE_HAS_AVX2_KERNEL
            static const CpuCapabilities capabilities = detect_cpu_capabilities();
            if (capabilities.avx2 == FeatureSupport::Supported
                && capabilities.fma == FeatureSupport::Supported
                && capabilities.f16c == FeatureSupport::Supported) {
                // The tied embedding/output projection is repeatedly read at
                // decode. Repack Q6_K four rows together once, then compute
                // four logits per AVX2 vector while sharing each Q8_K input.
                constexpr std::uint64_t max_q6k_r4_cache_bytes =
                    2ULL * 1024ULL * 1024ULL * 1024ULL;
                if (output_features % 4U == 0U) {
                    auto cached = q6k_interleaved4_cache_.find(weight_name);
                    if (cached == q6k_interleaved4_cache_.end()
                        && q6k_interleaved4_cached_bytes_ <= max_q6k_r4_cache_bytes
                        && payload.size() <= max_q6k_r4_cache_bytes
                            - q6k_interleaved4_cached_bytes_) {
                        std::vector<std::byte> repacked(payload.size());
                        ggml_q6_k_repack_rows_interleaved4_avx2(
                            payload, output_features, input_features, repacked);
                        auto inserted = q6k_interleaved4_cache_.emplace(
                            std::string(weight_name), std::move(repacked));
                        cached = inserted.first;
                        if (inserted.second) {
                            q6k_interleaved4_cached_bytes_ += cached->second.size();
                        }
                    }
                    if (cached != q6k_interleaved4_cache_.end()) {
                        ggml_q6_k_matvec_interleaved4_f32_avx2(
                            cached->second, output_features, input_features,
                            input, output);
                        return;
                    }
                }
                // Non-multiple-of-four tensors or a full repack cache retain
                // the established single-row AVX2 path.
                ggml_q6_k_matvec_f32_avx2(
                    payload, output_features, input_features, input, output);
                return;
            }
#endif
            ggml_q6_k_matvec_f32(
                payload, output_features, input_features, input, output);
            return;
        }

        if (descriptor->ggml_type == 14 && batch_size > 1) {
#if INFERENCE_HAS_AVX2_KERNEL
            static const CpuCapabilities capabilities = detect_cpu_capabilities();
            if (capabilities.avx2 == FeatureSupport::Supported
                && capabilities.fma == FeatureSupport::Supported
                && capabilities.f16c == FeatureSupport::Supported) {
                if (batch_size >= 8U) {
                    ggml_q6_k_matmul_tiled_avx2(
                        payload, output_features, input_features, input, batch_size, output);
                    return;
                }
                ggml_q6_k_matmul_f32_avx2(
                    payload, output_features, input_features, input, batch_size, output);
                return;
            }
#endif
        }

        // Quantized matrices stay compressed. Decode only a bounded row tile,
        // then multiply that tile against one or more activation columns.
        constexpr std::size_t tile_rows = 16;
        const auto row_storage_bytes =
            ggml_storage_size_bytes(descriptor->ggml_type, input_features);
        if (!row_storage_bytes) {
            throw GGUFError("Quantized linear row dimensions are not aligned to the GGML block size.");
        }
        std::vector<float> decoded(tile_rows * input_features);
        for (std::size_t row_begin = 0; row_begin < output_features; row_begin += tile_rows) {
            const auto rows = std::min(tile_rows, output_features - row_begin);
            if (rows > std::numeric_limits<std::size_t>::max() / input_features
                || rows > std::numeric_limits<std::size_t>::max() / *row_storage_bytes) {
                throw GGUFError("Quantized linear tile dimensions overflow size_t.");
            }
            const auto element_count = rows * input_features;
            const auto tile_bytes = ggml_storage_size_bytes(descriptor->ggml_type, element_count);
            if (!tile_bytes) {
                throw GGUFError("Quantized linear tile storage dimensions are invalid.");
            }
            const auto byte_offset = row_begin * *row_storage_bytes;
            if (byte_offset > payload.size() || *tile_bytes > payload.size() - byte_offset) {
                throw GGUFError("Quantized linear tile falls outside the tensor payload.");
            }
            auto tile = std::span<float>(decoded).first(element_count);
            dequantize_ggml_to_f32(
                descriptor->ggml_type, payload.subspan(byte_offset, *tile_bytes), tile);
            matmul_f32_optimized(
                {tile.data(), rows, input_features, input_features},
                {input.data(), input_features, batch_size, batch_size},
                {output.data() + row_begin * batch_size, rows, batch_size, batch_size});
        }
        return;
    }

    const auto& weight = tensor(weight_name);
    if (weight.dimensions.size() != 2) {
        throw GGUFError("Linear projection weight must be rank two: " + std::string(weight_name));
    }
    if (weight.dimensions[0] > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())
        || weight.dimensions[1] > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw GGUFError("Linear projection dimensions exceed this process's address space.");
    }
    const auto input_features = static_cast<std::size_t>(weight.dimensions[0]);
    const auto output_features = static_cast<std::size_t>(weight.dimensions[1]);
    if (input_features == 0 || output_features == 0
        || batch_size > std::numeric_limits<std::size_t>::max() / input_features
        || batch_size > std::numeric_limits<std::size_t>::max() / output_features) {
        throw std::invalid_argument("Linear projection batch dimensions are invalid or overflow size_t.");
    }
    if (input.size() != input_features * batch_size
        || output.size() != output_features * batch_size) {
        throw std::invalid_argument("Linear projection input/output span sizes do not match the weight and batch.");
    }

    const ConstMatrixViewF32 lhs{
        weight.values.data(), output_features, input_features, input_features};
    const ConstMatrixViewF32 rhs{
        input.data(), input_features, batch_size, batch_size};
    const MatrixViewF32 result{
        output.data(), output_features, batch_size, batch_size};
    matmul_f32_optimized(lhs, rhs, result);
}

void Qwen35WeightStore::embedding_rows(
    std::span<const std::uint32_t> token_ids,
    std::span<float> output) {
    if (token_ids.empty()) {
        if (!output.empty()) {
            throw std::invalid_argument("Empty embedding batch must have an empty output span.");
        }
        return;
    }

    const auto* descriptor = model_.find_tensor("token_embd.weight");
    if (!descriptor || descriptor->dimensions.size() != 2
        || (descriptor->ggml_type != 8U && descriptor->ggml_type != 12U
            && descriptor->ggml_type != 13U && descriptor->ggml_type != 14U)) {
        if (!descriptor) {
            throw GGUFError("Required model embedding tensor was not found: token_embd.weight");
        }
        if (descriptor->dimensions.size() != 2) {
            throw GGUFError("token_embd.weight must be a rank-two tensor.");
        }
        const auto& decoded = tensor("token_embd.weight");
        const auto features = static_cast<std::size_t>(decoded.dimensions[0]);
        const auto vocabulary = decoded.dimensions[1];
        if (features == 0U || features > std::numeric_limits<std::size_t>::max() / token_ids.size()
            || output.size() != features * token_ids.size()) {
            throw std::invalid_argument("Embedding batch dimensions are invalid.");
        }
        for (std::size_t token = 0; token < token_ids.size(); ++token) {
            const auto id = token_ids[token];
            if (id >= vocabulary) {
                throw std::out_of_range("Token ID is outside the model vocabulary.");
            }
            const auto offset = static_cast<std::size_t>(id) * features;
            for (std::size_t feature = 0; feature < features; ++feature) {
                output[feature * token_ids.size() + token] = decoded.values[offset + feature];
            }
        }
        return;
    }

    if (descriptor->dimensions[0] > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())
        || descriptor->dimensions[1] > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw GGUFError("Embedding dimensions exceed this process's address space.");
    }
    const auto features = static_cast<std::size_t>(descriptor->dimensions[0]);
    const auto vocabulary = static_cast<std::size_t>(descriptor->dimensions[1]);
    const auto batch_size = token_ids.size();
    if (features == 0U || batch_size > std::numeric_limits<std::size_t>::max() / features
        || output.size() != features * batch_size) {
        throw std::invalid_argument("Embedding batch dimensions are invalid.");
    }
    const auto row_bytes = ggml_storage_size_bytes(descriptor->ggml_type, features);
    if (!row_bytes || *row_bytes == 0U
        || vocabulary > std::numeric_limits<std::size_t>::max() / *row_bytes) {
        throw GGUFError("Embedding tensor has invalid quantized row dimensions.");
    }
    const auto payload = model_.tensor_payload(*descriptor);
    const auto required_bytes = vocabulary * *row_bytes;
    if (payload.size() != required_bytes) {
        throw GGUFError("Embedding tensor payload does not match its declared row dimensions.");
    }

    // Validate every ID before starting parallel writes, so failure cannot
    // leave a partially updated prompt activation matrix.
    for (const auto id : token_ids) {
        if (id >= vocabulary) {
            throw std::out_of_range("Token ID is outside the model vocabulary.");
        }
    }

    // GGUF stores each token's embedding contiguously. Decode rows into a
    // token-major scratch matrix in parallel, then transpose it in cache-sized
    // tiles into NEW_1's feature-major activation layout.
    std::vector<float> token_major(features * batch_size);
    auto& pool = CpuThreadPool::instance();
    pool.parallel_for(batch_size, 16U, [&](std::size_t begin, std::size_t end) {
        std::vector<float> decoded_row(features);
        for (std::size_t token = begin; token < end; ++token) {
            const auto offset = static_cast<std::size_t>(token_ids[token]) * *row_bytes;
            dequantize_ggml_to_f32(
                descriptor->ggml_type,
                payload.subspan(offset, *row_bytes),
                decoded_row);
            std::copy(
                decoded_row.begin(), decoded_row.end(),
                token_major.begin() + static_cast<std::ptrdiff_t>(token * features));
        }
    });

    constexpr std::size_t tile = 32U;
    for (std::size_t feature_base = 0; feature_base < features; feature_base += tile) {
        const auto feature_end = std::min(features, feature_base + tile);
        for (std::size_t token_base = 0; token_base < batch_size; token_base += tile) {
            const auto token_end = std::min(batch_size, token_base + tile);
            for (std::size_t feature = feature_base; feature < feature_end; ++feature) {
                float* destination = output.data() + feature * batch_size + token_base;
                for (std::size_t token = token_base; token < token_end; ++token) {
                    destination[token - token_base] =
                        token_major[token * features + feature];
                }
            }
        }
    }
}


} // namespace inference
