#include "inference/model/qwen35_tensor_schema.hpp"

#include "inference/model/dequantize.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace inference {
namespace {

struct ExpectedTensor {
    std::string name;
    std::vector<std::uint64_t> dimensions;
};

std::string layer_name(std::uint64_t layer, std::string_view base,
                       std::string_view suffix) {
    return "blk." + std::to_string(layer) + "." + std::string(base)
        + (suffix.empty() ? "" : "." + std::string(suffix));
}

void add_expected(std::vector<ExpectedTensor>& tensors,
                  std::string name,
                  std::vector<std::uint64_t> dimensions) {
    tensors.push_back({std::move(name), std::move(dimensions)});
}

std::string shape_string(const std::vector<std::uint64_t>& dimensions) {
    std::string shape = "[";
    for (std::size_t i = 0; i < dimensions.size(); ++i) {
        if (i) shape += ", ";
        shape += std::to_string(dimensions[i]);
    }
    shape += "]";
    return shape;
}

void validate_expected(const GGUFFile& file,
                       const ExpectedTensor& expected,
                       Qwen35ModelValidation& result) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [&](const GGUFTensorInfo& tensor) { return tensor.name == expected.name; });
    if (found == file.tensors.end()) {
        result.errors.push_back("Missing tensor: " + expected.name);
        return;
    }

    if (found->dimensions != expected.dimensions) {
        result.errors.push_back(
            "Tensor " + expected.name + " has shape " + shape_string(found->dimensions)
            + "; expected " + shape_string(expected.dimensions));
        return;
    }

    if (!found->byte_size) {
        result.errors.push_back("Tensor has no validated encoded size: " + expected.name);
        return;
    }
    if (!supports_ggml_dequantization(found->ggml_type)) {
        result.errors.push_back(
            "Tensor uses a storage type without a CPU decoder: " + expected.name
            + " (" + std::string(get_ggml_type_name(found->ggml_type)) + ")");
    }
}

bool present(const GGUFFile& file, std::string_view name) {
    return std::any_of(file.tensors.begin(), file.tensors.end(),
        [&](const GGUFTensorInfo& tensor) { return tensor.name == name; });
}

} // namespace

Qwen35ModelValidation Qwen35TensorSchema::validate(
    const GGUFFile& file, const Qwen35Config& config) {
    Qwen35ModelValidation result;
    if (!file.tensor_ranges_validated) {
        result.errors.push_back("GGUF file contains tensor types whose byte ranges were not validated.");
        return result;
    }

    if (config.embedding_length != 1024 || config.block_count != 24
        || config.feed_forward_length != 3584 || config.vocabulary_size != 248320
        || config.recurrent_layers.size() != 24) {
        result.errors.push_back("Qwen3.5 tensor schema received a config outside the supported 0.8B profile.");
        return result;
    }

    std::vector<ExpectedTensor> expected;
    expected.reserve(24U * 14U + 4U);

    add_expected(expected, "token_embd.weight",
                 {config.embedding_length, config.vocabulary_size});
    add_expected(expected, "output_norm.weight", {config.embedding_length});
    const bool separate_output = present(file, "output.weight");
    if (separate_output) {
        add_expected(expected, "output.weight",
                     {config.embedding_length, config.vocabulary_size});
    }

    for (std::uint64_t layer = 0; layer < config.block_count; ++layer) {
        add_expected(expected, layer_name(layer, "attn_norm", "weight"),
                     {config.embedding_length});
        add_expected(expected, layer_name(layer, "post_attention_norm", "weight"),
                     {config.embedding_length});

        if (config.recurrent_layers[static_cast<std::size_t>(layer)]) {
            const std::uint64_t key_dim =
                config.ssm_state_size * config.ssm_group_count;
            const std::uint64_t value_dim =
                config.ssm_state_size * config.ssm_time_step_rank;
            const std::uint64_t conv_dim = key_dim * 2U + value_dim;
            const std::uint64_t fused_qkvz = key_dim * 2U + value_dim * 2U;

            const auto fused_name = layer_name(layer, "attn_qkv_gate", "weight");
            if (present(file, fused_name)) {
                add_expected(expected, fused_name,
                             {config.embedding_length, fused_qkvz});
            } else {
                add_expected(expected, layer_name(layer, "attn_qkv", "weight"),
                             {config.embedding_length, conv_dim});
                add_expected(expected, layer_name(layer, "attn_gate", "weight"),
                             {config.embedding_length, value_dim});
            }

            add_expected(expected, layer_name(layer, "ssm_conv1d", "weight"),
                         {config.ssm_convolution_kernel, conv_dim});
            add_expected(expected, layer_name(layer, "ssm_dt", "bias"),
                         {config.ssm_time_step_rank});
            add_expected(expected, layer_name(layer, "ssm_a", ""),
                         {config.ssm_time_step_rank});

            const auto fused_beta_alpha = layer_name(layer, "ssm_beta_alpha", "weight");
            if (present(file, fused_beta_alpha)) {
                add_expected(expected, fused_beta_alpha,
                             {config.embedding_length, config.ssm_time_step_rank * 2U});
            } else {
                add_expected(expected, layer_name(layer, "ssm_beta", "weight"),
                             {config.embedding_length, config.ssm_time_step_rank});
                add_expected(expected, layer_name(layer, "ssm_alpha", "weight"),
                             {config.embedding_length, config.ssm_time_step_rank});
            }

            add_expected(expected, layer_name(layer, "ssm_norm", "weight"),
                         {config.ssm_state_size});
            add_expected(expected, layer_name(layer, "ssm_out", "weight"),
                         {value_dim, config.embedding_length});
        } else {
            const std::uint64_t q_dimension =
                config.attention_key_length * config.attention_head_count * 2U;
            const std::uint64_t kv_dimension =
                config.attention_key_length * config.attention_head_count_kv;
            const auto fused_qkv = layer_name(layer, "attn_qkv", "weight");
            if (present(file, fused_qkv)) {
                add_expected(expected, fused_qkv,
                             {config.embedding_length, q_dimension + kv_dimension * 2U});
            } else {
                add_expected(expected, layer_name(layer, "attn_q", "weight"),
                             {config.embedding_length, q_dimension});
                add_expected(expected, layer_name(layer, "attn_k", "weight"),
                             {config.embedding_length, kv_dimension});
                add_expected(expected, layer_name(layer, "attn_v", "weight"),
                             {config.embedding_length, kv_dimension});
            }

            add_expected(expected, layer_name(layer, "attn_q_norm", "weight"),
                         {config.attention_key_length});
            add_expected(expected, layer_name(layer, "attn_k_norm", "weight"),
                         {config.attention_key_length});
            add_expected(expected, layer_name(layer, "attn_output", "weight"),
                         {config.attention_key_length * config.attention_head_count,
                          config.embedding_length});
        }

        add_expected(expected, layer_name(layer, "ffn_gate", "weight"),
                     {config.embedding_length, config.feed_forward_length});
        add_expected(expected, layer_name(layer, "ffn_up", "weight"),
                     {config.embedding_length, config.feed_forward_length});
        add_expected(expected, layer_name(layer, "ffn_down", "weight"),
                     {config.feed_forward_length, config.embedding_length});
    }

    for (const auto& item : expected) {
        validate_expected(file, item, result);
    }

    if (!separate_output) {
        result.warnings.push_back("output.weight is absent; inference will use the tied token_embd.weight matrix.");
    }
    return result;
}

} // namespace inference
