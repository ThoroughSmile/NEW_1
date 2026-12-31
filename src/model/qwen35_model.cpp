#include "inference/model/qwen35_model.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace inference {

std::unique_ptr<Qwen35Model> Qwen35Model::load(
    const std::filesystem::path& path,
    GGUFReadLimits read_limits,
    GGUFModelLoadLimits load_limits,
    std::uint64_t max_decoded_weight_bytes) {
    GGUFLoadedModel loaded = GGUFModelLoader(read_limits, load_limits).load(path);
    return from_loaded_model(std::move(loaded), max_decoded_weight_bytes);
}

std::unique_ptr<Qwen35Model> Qwen35Model::load_metadata(
    const std::filesystem::path& path,
    GGUFReadLimits read_limits,
    GGUFModelLoadLimits load_limits,
    std::uint64_t max_decoded_weight_bytes) {
    GGUFLoadedModel loaded =
        GGUFModelLoader(read_limits, load_limits).load_metadata(path);
    return from_loaded_model(std::move(loaded), max_decoded_weight_bytes);
}

std::unique_ptr<Qwen35Model> Qwen35Model::from_loaded_model(
    GGUFLoadedModel&& model,
    std::uint64_t max_decoded_weight_bytes) {
    return std::unique_ptr<Qwen35Model>(
        new Qwen35Model(std::move(model), max_decoded_weight_bytes));
}

Qwen35Model::Qwen35Model(
    GGUFLoadedModel&& model,
    std::uint64_t max_decoded_weight_bytes)
    : model_(std::move(model)),
      config_(Qwen35Config::from_gguf(model_.file)),
      tokenizer_(Qwen35Tokenizer::from_gguf(model_.file)),
      validation_(Qwen35TensorSchema::validate(model_.file, config_)),
      weights_(model_, max_decoded_weight_bytes) {
    if (!validation_.ok()) {
        std::string message = "GGUF file does not satisfy the Qwen3.5-0.8B tensor schema.";
        for (const auto& error : validation_.errors) {
            message += "\n - " + error;
        }
        throw GGUFError(std::move(message));
    }
}

} // namespace inference
