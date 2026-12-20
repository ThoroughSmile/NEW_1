#include "inference/model/qwen35_weights.hpp"

#include "inference/cpu/matmul_f32.hpp"
#include "inference/model/dequantize.hpp"

#include <limits>
#include <stdexcept>
#include <string>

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
}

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

std::span<const float> Qwen35WeightStore::embedding_row(std::uint32_t token_id) {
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

} // namespace inference
