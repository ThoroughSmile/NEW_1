#include "inference/model/qwen35_tensor_schema.hpp"

#include "inference/model/dequantize.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace inference {
namespace {

using Shape = std::vector<std::uint64_t>;

bool multiply_checked(std::uint64_t left, std::uint64_t right,
                      std::uint64_t& result) noexcept {
    if (right != 0 && left > std::numeric_limits<std::uint64_t>::max() / right) {
        return false;
    }
    result = left * right;
    return true;
}

std::string tensor_name(std::size_t layer, std::string_view stem) {
    return "blk." + std::to_string(layer) + "." + std::string(stem);
}

class Validator {
public:
    Validator(const GGUFFile& file, const Qwen35Config& config)
        : file_(file), config_(config) {
        tensors_.reserve(file.tensors.size());
        for (const auto& tensor : file.tensors) {
            const auto [_, inserted] = tensors_.emplace(tensor.name, &tensor);
            if (!inserted) {
                error("Duplicate GGUF tensor name: " + tensor.name);
            }
        }
    }

    Qwen35ModelValidation run() {
        if (config_.embedding_length == 0 || config_.vocabulary_size == 0
            || config_.block_count == 0
            || config_.block_count > std::numeric_limits<std::size_t>::max()) {
            error("Qwen3.5 model configuration contains invalid tensor dimensions.");
            return std::move(result_);
        }

        const auto hidden = config_.embedding_length;
        const auto vocab = config_.vocabulary_size;
        require("token_embd.weight", {hidden, vocab});
        require("output_norm.weight", {hidden});

        if (find("output.weight")) {
            require("output.weight", {hidden, vocab});
        } else {
            result_.warnings.emplace_back(
                "output.weight is absent; the model uses its tied token_embd.weight projection.");
        }

        for (std::size_t layer = 0;
             layer < static_cast<std::size_t>(config_.block_count); ++layer) {
            validate_layer(layer, config_.recurrent_layers.size() > layer
                && config_.recurrent_layers[layer]);
        }

        validate_mtp();
        return std::move(result_);
    }

private:
    void error(std::string message) {
        result_.errors.push_back(std::move(message));
    }

    const GGUFTensorInfo* find(std::string_view name) const {
        const auto found = tensors_.find(std::string(name));
        return found == tensors_.end() ? nullptr : found->second;
    }

    bool validate_storage(const GGUFTensorInfo& tensor) {
        if (tensor.dimensions.empty()) {
            error("Tensor has no dimensions: " + tensor.name);
            return false;
        }

        std::uint64_t elements = 1;
        for (const auto dimension : tensor.dimensions) {
            if (dimension == 0 || !multiply_checked(elements, dimension, elements)) {
                error("Tensor has a zero or overflowing dimension: " + tensor.name);
                return false;
            }
        }

        const auto type_info = get_ggml_type_info(tensor.ggml_type);
        if (!type_info) {
            error("Tensor uses an unknown GGML storage type: " + tensor.name);
            return false;
        }
        if (!supports_ggml_dequantization(tensor.ggml_type)) {
            error("Tensor uses a GGML type with no available NEW_1 CPU decoder: "
                  + tensor.name + " (" + std::string(get_ggml_type_name(tensor.ggml_type)) + ").");
            return false;
        }
        if (type_info->block_elements == 0
            || elements % type_info->block_elements != 0) {
            error("Tensor dimensions are not aligned to the GGML storage block: "
                  + tensor.name);
            return false;
        }

        const auto blocks = elements / type_info->block_elements;
        std::uint64_t expected_bytes = 0;
        if (!multiply_checked(blocks, type_info->bytes_per_block, expected_bytes)) {
            error("Tensor storage size overflows: " + tensor.name);
            return false;
        }
        if (tensor.byte_size && *tensor.byte_size != expected_bytes) {
            error("Tensor byte size does not match its declared shape and GGML type: "
                  + tensor.name);
            return false;
        }
        if (tensor.element_count != 0 && tensor.element_count != elements) {
            error("Tensor element count does not match its declared shape: "
                  + tensor.name);
            return false;
        }
        return true;
    }

    bool require(std::string_view name, const Shape& expected) {
        const auto* tensor = find(name);
        if (!tensor) {
            error("Required Qwen3.5 tensor is missing: " + std::string(name));
            return false;
        }
        bool valid = validate_storage(*tensor);
        if (tensor->dimensions != expected) {
            error("Tensor has an unsupported shape: " + tensor->name);
            valid = false;
        }
        return valid;
    }

    bool require_one_of(
        const std::vector<std::pair<std::string, Shape>>& alternatives,
        std::string_view description) {
        for (const auto& [name, shape] : alternatives) {
            if (find(name)) return require(name, shape);
        }
        error("Required Qwen3.5 projection is missing: " + std::string(description));
        return false;
    }

    void validate_layer(std::size_t layer, bool recurrent) {
        const auto hidden = config_.embedding_length;
        const auto ff = config_.feed_forward_length;
        const auto n = [layer](std::string_view stem) {
            return tensor_name(layer, stem);
        };

        require(n("attn_norm.weight"), {hidden});
        require(n("post_attention_norm.weight"), {hidden});
        require(n("ffn_gate.weight"), {hidden, ff});
        require(n("ffn_up.weight"), {hidden, ff});
        require(n("ffn_down.weight"), {ff, hidden});

        if (recurrent) {
            const auto qkv_gate = n("attn_qkv_gate.weight");
            if (find(qkv_gate)) {
                require(qkv_gate, {hidden, hidden * 8U});
            } else {
                require(n("attn_qkv.weight"), {hidden, hidden * 6U});
                require(n("attn_gate.weight"), {hidden, hidden * 2U});
            }

            const auto beta_alpha = n("ssm_beta_alpha.weight");
            if (find(beta_alpha)) {
                require(beta_alpha, {hidden, config_.ssm_group_count * 2U});
            } else {
                require(n("ssm_beta.weight"), {hidden, config_.ssm_group_count});
                require(n("ssm_alpha.weight"), {hidden, config_.ssm_group_count});
            }

            require(n("ssm_conv1d.weight"),
                    {config_.ssm_convolution_kernel,
                     config_.ssm_inner_size * 3U});
            require(n("ssm_dt.bias"), {config_.ssm_time_step_rank});
            require(n("ssm_a"), {config_.ssm_group_count});
            require(n("ssm_norm.weight"), {config_.ssm_state_size});
            require(n("ssm_out.weight"),
                    {config_.ssm_inner_size, hidden});
        } else {
            const auto qkv = n("attn_qkv.weight");
            if (find(qkv)) {
                require(qkv, {hidden, hidden * 5U});
            } else {
                const auto query_width = config_.attention_head_count
                    * config_.attention_key_length * 2U;
                const auto kv_width = config_.attention_head_count_kv
                    * config_.attention_key_length;
                require(n("attn_q.weight"), {hidden, query_width});
                require(n("attn_k.weight"), {hidden, kv_width});
                require(n("attn_v.weight"),
                        {hidden, config_.attention_head_count_kv
                            * config_.attention_value_length});
            }

            const auto head_width = config_.attention_key_length;
            require(n("attn_q_norm.weight"), {head_width});
            require(n("attn_k_norm.weight"), {head_width});
            require(n("attn_output.weight"),
                    {config_.attention_head_count
                        * config_.attention_value_length, hidden});
        }
    }

    bool any_mtp_tensor(std::size_t layer) const {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        for (const auto& [name, _] : tensors_) {
            if (name.starts_with(prefix)) return true;
        }
        return false;
    }

    void validate_mtp() {
        if (config_.nextn_predict_layers == 0) return;
        if (config_.total_block_count < config_.block_count
            || config_.total_block_count - config_.block_count
                != config_.nextn_predict_layers) {
            error("Qwen3.5 NextN/MTP layer count is inconsistent with the model configuration.");
            return;
        }

        bool present = false;
        for (std::uint64_t index = 0; index < config_.nextn_predict_layers; ++index) {
            const auto layer_u64 = config_.block_count + index;
            if (layer_u64 > std::numeric_limits<std::size_t>::max()) {
                error("Qwen3.5 MTP layer index exceeds the supported range.");
                return;
            }
            const auto layer = static_cast<std::size_t>(layer_u64);
            present = present || any_mtp_tensor(layer);
            if (present) validate_mtp_layer(layer);
        }
        result_.mtp_available = present && result_.errors.empty();
    }

    void validate_mtp_layer(std::size_t layer) {
        const auto hidden = config_.embedding_length;
        const auto ff = config_.feed_forward_length;
        const auto n = [layer](std::string_view stem) {
            return tensor_name(layer, stem);
        };

        require(n("attn_norm.weight"), {hidden});
        require(n("post_attention_norm.weight"), {hidden});
        const auto query_width = config_.attention_head_count
            * config_.attention_key_length * 2U;
        const auto kv_key_width = config_.attention_head_count_kv
            * config_.attention_key_length;
        const auto kv_value_width = config_.attention_head_count_kv
            * config_.attention_value_length;

        const auto qkv = n("attn_qkv.weight");
        if (find(qkv)) {
            require(qkv, {hidden, query_width + kv_key_width + kv_value_width});
        } else {
            require(n("attn_q.weight"), {hidden, query_width});
            require(n("attn_k.weight"), {hidden, kv_key_width});
            require(n("attn_v.weight"), {hidden, kv_value_width});
        }
        require(n("attn_q_norm.weight"), {config_.attention_key_length});
        require(n("attn_k_norm.weight"), {config_.attention_key_length});
        require(n("attn_output.weight"),
                {config_.attention_head_count * config_.attention_value_length, hidden});

        require(n("ffn_gate.weight"), {hidden, ff});
        require(n("ffn_up.weight"), {hidden, ff});
        require(n("ffn_down.weight"), {ff, hidden});
        require(n("nextn.eh_proj.weight"), {hidden * 2U, hidden});
        require(n("nextn.enorm.weight"), {hidden});
        require(n("nextn.hnorm.weight"), {hidden});
    }

    const GGUFFile& file_;
    const Qwen35Config& config_;
    std::unordered_map<std::string, const GGUFTensorInfo*> tensors_;
    Qwen35ModelValidation result_;
};

} // namespace

Qwen35ModelValidation Qwen35TensorSchema::validate(
    const GGUFFile& file, const Qwen35Config& config) {
    return Validator(file, config).run();
}

} // namespace inference
