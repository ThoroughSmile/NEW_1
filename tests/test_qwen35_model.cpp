#include "inference/model/qwen35_model.hpp"
#include "inference/cpu/qwen35_executor.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

static_assert(!std::is_copy_constructible_v<inference::Qwen35Model>);
static_assert(!std::is_move_constructible_v<inference::Qwen35Model>);

void add_scalar(inference::GGUFFile& file, const std::string& key,
                std::uint32_t type, inference::GGUFScalar value) {
    inference::GGUFMetadataValue item;
    item.type = type;
    item.value.emplace<inference::GGUFScalar>(std::move(value));
    file.metadata.emplace(key, std::move(item));
}

void add_string(inference::GGUFFile& file, const std::string& key, std::string value) {
    add_scalar(file, key, 8, inference::GGUFScalar{std::move(value)});
}

void add_unsigned(inference::GGUFFile& file, const std::string& key, std::uint64_t value) {
    add_scalar(file, key, 4, inference::GGUFScalar{value});
}

void add_number(inference::GGUFFile& file, const std::string& key, double value) {
    add_scalar(file, key, 12, inference::GGUFScalar{value});
}

void add_string_array(inference::GGUFFile& file, const std::string& key,
                      std::vector<std::string> values) {
    inference::GGUFMetadataValue item;
    item.type = 9;
    item.array_element_type = 8;
    std::vector<inference::GGUFScalar> array;
    array.reserve(values.size());
    for (auto& value : values) array.emplace_back(std::move(value));
    item.value = std::move(array);
    file.metadata.emplace(key, std::move(item));
}

void add_signed_array(inference::GGUFFile& file, const std::string& key,
                      const std::vector<std::int64_t>& values) {
    inference::GGUFMetadataValue item;
    item.type = 9;
    item.array_element_type = 5;
    std::vector<inference::GGUFScalar> array;
    array.reserve(values.size());
    for (const std::int64_t value : values) array.emplace_back(value);
    item.value = std::move(array);
    file.metadata.emplace(key, std::move(item));
}

void add_unsigned_array(inference::GGUFFile& file, const std::string& key,
                        const std::vector<std::uint64_t>& values) {
    inference::GGUFMetadataValue item;
    item.type = 9;
    item.array_element_type = 4;
    std::vector<inference::GGUFScalar> array;
    array.reserve(values.size());
    for (const auto value : values) array.emplace_back(value);
    item.value = std::move(array);
    file.metadata.emplace(key, std::move(item));
}

void add_boolean_array(inference::GGUFFile& file, const std::string& key,
                       const std::vector<bool>& values) {
    inference::GGUFMetadataValue item;
    item.type = 9;
    item.array_element_type = 7;
    std::vector<inference::GGUFScalar> array;
    array.reserve(values.size());
    for (const bool value : values) array.emplace_back(value);
    item.value = std::move(array);
    file.metadata.emplace(key, std::move(item));
}

std::string byte_symbol(std::uint8_t value) {
    std::uint32_t codepoint = 0;
    const bool printable = (value >= 33 && value <= 126)
        || (value >= 161 && value <= 172)
        || (value >= 174);
    if (printable) {
        codepoint = value;
    } else {
        std::uint32_t extra = 0;
        for (std::uint32_t byte = 0; byte < value; ++byte) {
            const bool used = (byte >= 33 && byte <= 126)
                || (byte >= 161 && byte <= 172)
                || (byte >= 174 && byte <= 255);
            if (!used) ++extra;
        }
        codepoint = 256U + extra;
    }

    std::string result;
    if (codepoint <= 0x7fU) {
        result.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7ffU) {
        result.push_back(static_cast<char>(0xc0U | (codepoint >> 6U)));
        result.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else {
        result.push_back(static_cast<char>(0xe0U | (codepoint >> 12U)));
        result.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
        result.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    }
    return result;
}

void add_qwen35_config_metadata(inference::GGUFFile& file) {
    add_string(file, "general.architecture", "qwen35");
    add_unsigned(file, "qwen35.context_length", 262144);
    add_unsigned(file, "qwen35.embedding_length", 1024);
    add_unsigned(file, "qwen35.block_count", 24);
    add_unsigned(file, "qwen35.feed_forward_length", 3584);
    add_unsigned(file, "qwen35.attention.head_count", 8);
    add_unsigned(file, "qwen35.attention.head_count_kv", 2);
    add_unsigned(file, "qwen35.attention.key_length", 256);
    add_unsigned(file, "qwen35.attention.value_length", 256);
    add_unsigned(file, "qwen35.rope.dimension_count", 64);
    add_unsigned_array(file, "qwen35.rope.dimension_sections", {11, 11, 10, 0});
    add_number(file, "qwen35.rope.freq_base", 1.0e7);
    add_number(file, "qwen35.attention.layer_norm_rms_epsilon", 1.0e-6);
    add_unsigned(file, "qwen35.ssm.conv_kernel", 4);
    add_unsigned(file, "qwen35.ssm.inner_size", 2048);
    add_unsigned(file, "qwen35.ssm.state_size", 128);
    add_unsigned(file, "qwen35.ssm.time_step_rank", 16);
    add_unsigned(file, "qwen35.ssm.group_count", 16);
    std::vector<bool> recurrent;
    recurrent.reserve(24);
    for (std::size_t layer = 0; layer < 24; ++layer) recurrent.push_back(layer % 4 != 3);
    add_boolean_array(file, "qwen35.attention.recurrent_layers", recurrent);
}

void add_tokenizer_metadata(inference::GGUFFile& file) {
    add_string(file, "tokenizer.ggml.model", "gpt2");
    add_string(file, "tokenizer.ggml.pre", "qwen35");

    std::vector<std::string> vocabulary;
    vocabulary.reserve(248320);
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        vocabulary.push_back(byte_symbol(static_cast<std::uint8_t>(byte)));
    }
    vocabulary.emplace_back("<|im_start|>");
    vocabulary.emplace_back("<|im_end|>");
    for (std::size_t index = vocabulary.size(); index < 248320; ++index) {
        vocabulary.push_back("<extra_" + std::to_string(index) + ">");
    }
    add_string_array(file, "tokenizer.ggml.tokens", std::move(vocabulary));

    add_string_array(file, "tokenizer.ggml.merges", {
        byte_symbol(static_cast<std::uint8_t>('h')) + " "
            + byte_symbol(static_cast<std::uint8_t>('e'))
    });
    std::vector<std::int64_t> token_types(248320, 2);
    token_types[256] = 3;
    token_types[257] = 3;
    add_signed_array(file, "tokenizer.ggml.token_type", token_types);
    add_unsigned(file, "tokenizer.ggml.bos_token_id", 256);
    add_unsigned(file, "tokenizer.ggml.eos_token_id", 257);
    add_scalar(file, "tokenizer.ggml.add_bos_token", 7, inference::GGUFScalar{false});
}

std::uint64_t encoded_bytes(std::uint32_t type, const std::vector<std::uint64_t>& dimensions) {
    std::uint64_t elements = 1;
    for (const auto dimension : dimensions) {
        require(dimension != 0 && elements <= std::numeric_limits<std::uint64_t>::max() / dimension,
                "fixture tensor dimensions fit in uint64");
        elements *= dimension;
    }
    const auto info = inference::get_ggml_type_info(type);
    require(info.has_value() && elements % info->block_elements == 0,
            "fixture tensor has a supported complete storage block");
    return (elements / info->block_elements) * info->bytes_per_block;
}

void add_tensor(inference::GGUFFile& file, std::string name,
                std::vector<std::uint64_t> dimensions, std::uint32_t type = 1) {
    inference::GGUFTensorInfo tensor;
    tensor.name = std::move(name);
    tensor.dimensions = std::move(dimensions);
    tensor.ggml_type = type;
    tensor.element_count = 1;
    for (const auto dimension : tensor.dimensions) tensor.element_count *= dimension;
    tensor.byte_size = encoded_bytes(type, tensor.dimensions);
    // This fixture validates model metadata/schema only; assign contiguous synthetic
    // offsets without pretending GGUFFile owns the separately loaded tensor bytes.
    tensor.offset = file.tensors.empty()
        ? 0
        : file.tensors.back().offset + file.tensors.back().byte_size.value_or(0);
    tensor.absolute_file_offset = tensor.offset;
    file.tensors.push_back(std::move(tensor));
}

void add_expected_model_tensors(inference::GGUFFile& file) {
    add_tensor(file, "token_embd.weight", {1024, 248320}, 12);
    add_tensor(file, "output_norm.weight", {1024}, 1);
    std::uint64_t recurrent_index = 0;
    std::uint64_t attention_index = 0;
    for (std::uint64_t layer = 0; layer < 24; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        add_tensor(file, prefix + "attn_norm.weight", {1024});
        add_tensor(file, prefix + "post_attention_norm.weight", {1024});
        if (layer % 4 != 3) {
            add_tensor(file, prefix + "attn_qkv_gate.weight", {1024, 8192}, 12);
            add_tensor(file, prefix + "ssm_conv1d.weight", {4, 6144});
            add_tensor(file, prefix + "ssm_dt.bias", {16}, 0);
            add_tensor(file, prefix + "ssm_a", {16}, 0);
            add_tensor(file, prefix + "ssm_beta_alpha.weight", {1024, 32}, 12);
            add_tensor(file, prefix + "ssm_norm.weight", {128});
            add_tensor(file, prefix + "ssm_out.weight", {2048, 1024}, 12);
            ++recurrent_index;
        } else {
            add_tensor(file, prefix + "attn_qkv.weight", {1024, 5120}, 12);
            add_tensor(file, prefix + "attn_q_norm.weight", {256});
            add_tensor(file, prefix + "attn_k_norm.weight", {256});
            add_tensor(file, prefix + "attn_output.weight", {2048, 1024}, 12);
            ++attention_index;
        }
        add_tensor(file, prefix + "ffn_gate.weight", {1024, 3584}, 12);
        add_tensor(file, prefix + "ffn_up.weight", {1024, 3584}, 12);
        add_tensor(file, prefix + "ffn_down.weight", {3584, 1024}, 12);
    }
    (void)recurrent_index;
    (void)attention_index;
}

inference::GGUFLoadedModel make_loaded_model() {
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.alignment = 32;
    add_qwen35_config_metadata(model.file);
    add_tokenizer_metadata(model.file);
    add_expected_model_tensors(model.file);
    return model;
}

void test_execution_context_checkpoint_and_verifier_contract() {
    auto model = inference::Qwen35Model::from_loaded_model(make_loaded_model());
    inference::Qwen35ExecutionContext context(*model, 16);
    const auto saved = context.checkpoint();
    require(saved.position() == 0, "initial verifier checkpoint records sequence frontier");
    context.reset();
    context.restore(saved);
    require(context.position() == 0, "verifier checkpoint restores target frontier");
    const std::vector<std::uint32_t> token_ids{42};
    std::vector<float> bad_hidden(1), bad_logits(1);
    bool rejected = false;
    try {
        context.forward_tokens_with_outputs(token_ids, bad_hidden, bad_logits);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "all-position verifier rejects invalid output matrix dimensions");
    context.restore(saved);
    require(context.position() == 0, "checkpoint can be reused after validation failure");
}

void test_model_owner_constructs_complete_components() {
    auto model = make_loaded_model();
    auto owned = inference::Qwen35Model::from_loaded_model(std::move(model));
    require(owned->config().block_count == 24, "validated model config is retained");
    require(owned->tokenizer().vocabulary_size() == 248320, "tokenizer is retained");
    require(owned->validation().ok(), "tensor schema validation succeeded");
    require(owned->weights().cached_tensor_count() == 0, "weights remain lazy until requested");
    require(owned->weights().decoded_bytes() == 0, "no F32 materialization happened during load");
}

void test_model_owner_rejects_incomplete_tensor_schema() {
    auto model = make_loaded_model();
    model.file.tensors.erase(
        std::remove_if(model.file.tensors.begin(), model.file.tensors.end(),
            [](const auto& tensor) { return tensor.name == "blk.0.ssm_out.weight"; }),
        model.file.tensors.end());
    bool rejected = false;
    try {
        (void)inference::Qwen35Model::from_loaded_model(std::move(model));
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    require(rejected, "model owner rejects a missing required tensor before execution");
}

void test_model_owner_rejects_unvalidated_storage() {
    auto model = make_loaded_model();
    model.file.tensor_ranges_validated = false;
    bool rejected = false;
    try {
        (void)inference::Qwen35Model::from_loaded_model(std::move(model));
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    require(rejected, "model owner rejects storage that was not fully range-validated");
}

} // namespace

int main() {
    try {
        test_model_owner_constructs_complete_components();
        test_execution_context_checkpoint_and_verifier_contract();
        test_model_owner_rejects_incomplete_tensor_schema();
        test_model_owner_rejects_unvalidated_storage();
        std::cout << "Qwen3.5 model owner tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen3.5 model owner test failure: " << error.what() << '\n';
        return 1;
    }
}
