#pragma once

#include "inference/model/gguf_model.hpp"
#include "inference/model/qwen35_config.hpp"
#include "inference/model/qwen35_tensor_schema.hpp"
#include "inference/model/qwen35_tokenizer.hpp"
#include "inference/model/qwen35_weights.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace inference {

// Owns the source file, model metadata, tokenizer and lazy CPU weight cache.
// It is intentionally non-copyable and non-movable because the weight store
// retains a reference to the GGUFLoadedModel member.
class Qwen35Model final {
public:
    [[nodiscard]] static std::unique_ptr<Qwen35Model> load(
        const std::filesystem::path& path,
        GGUFReadLimits read_limits = {},
        GGUFModelLoadLimits load_limits = {},
        std::uint64_t max_decoded_weight_bytes = 6ULL * 1024ULL * 1024ULL * 1024ULL);

    // Metadata/tokenizer-only view for inference delegated to the upstream
    // llama.cpp model. This avoids holding a second full copy of GGUF weights.
    [[nodiscard]] static std::unique_ptr<Qwen35Model> load_metadata(
        const std::filesystem::path& path,
        GGUFReadLimits read_limits = {},
        GGUFModelLoadLimits load_limits = {},
        std::uint64_t max_decoded_weight_bytes = 6ULL * 1024ULL * 1024ULL * 1024ULL);

    [[nodiscard]] static std::unique_ptr<Qwen35Model> from_loaded_model(
        GGUFLoadedModel&& model,
        std::uint64_t max_decoded_weight_bytes = 6ULL * 1024ULL * 1024ULL * 1024ULL);

    Qwen35Model(const Qwen35Model&) = delete;
    Qwen35Model& operator=(const Qwen35Model&) = delete;
    Qwen35Model(Qwen35Model&&) = delete;
    Qwen35Model& operator=(Qwen35Model&&) = delete;

    [[nodiscard]] const GGUFLoadedModel& gguf() const noexcept { return model_; }
    [[nodiscard]] const Qwen35Config& config() const noexcept { return config_; }
    [[nodiscard]] const Qwen35Tokenizer& tokenizer() const noexcept { return tokenizer_; }
    [[nodiscard]] const Qwen35ModelValidation& validation() const noexcept { return validation_; }
    [[nodiscard]] Qwen35WeightStore& weights() noexcept { return weights_; }
    [[nodiscard]] const Qwen35WeightStore& weights() const noexcept { return weights_; }

private:
    Qwen35Model(
        GGUFLoadedModel&& model,
        std::uint64_t max_decoded_weight_bytes);

    GGUFLoadedModel model_;
    Qwen35Config config_;
    Qwen35Tokenizer tokenizer_;
    Qwen35ModelValidation validation_;
    Qwen35WeightStore weights_;
};

} // namespace inference
