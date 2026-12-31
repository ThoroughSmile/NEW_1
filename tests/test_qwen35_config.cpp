#include "inference/model/qwen35_config.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void add_string(inference::GGUFFile& file, const std::string& key, std::string value) {
    inference::GGUFMetadataValue item;
    item.type = 8;
    item.value = inference::GGUFScalar{std::move(value)};
    file.metadata.emplace(key, std::move(item));
}

void add_unsigned(inference::GGUFFile& file, const std::string& key, std::uint64_t value) {
    inference::GGUFMetadataValue item;
    item.type = 4;
    item.value = inference::GGUFScalar{value};
    file.metadata.emplace(key, std::move(item));
}

void add_number(inference::GGUFFile& file, const std::string& key, double value) {
    inference::GGUFMetadataValue item;
    item.type = 12;
    item.value = inference::GGUFScalar{value};
    file.metadata.emplace(key, std::move(item));
}

void add_unsigned_array(inference::GGUFFile& file, const std::string& key,
                        const std::vector<std::uint64_t>& values) {
    inference::GGUFMetadataValue item;
    item.type = 9;
    item.array_element_type = 4;
    std::vector<inference::GGUFScalar> array;
    for (const std::uint64_t value : values) array.emplace_back(value);
    item.value = std::move(array);
    file.metadata.emplace(key, std::move(item));
}

void add_boolean_array(inference::GGUFFile& file, const std::string& key,
                       const std::vector<bool>& values) {
    inference::GGUFMetadataValue item;
    item.type = 9;
    item.array_element_type = 7;
    std::vector<inference::GGUFScalar> array;
    for (const bool value : values) array.emplace_back(value);
    item.value = std::move(array);
    file.metadata.emplace(key, std::move(item));
}

inference::GGUFFile make_qwen35_08b_metadata() {
    inference::GGUFFile file;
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
    for (std::size_t layer = 0; layer < 24; ++layer) recurrent.push_back(layer % 4 != 3);
    add_boolean_array(file, "qwen35.attention.recurrent_layers", recurrent);

    inference::GGUFMetadataValue tokens;
    tokens.type = 9;
    tokens.array_element_type = 8;
    std::vector<inference::GGUFScalar> vocabulary;
    vocabulary.emplace_back(std::string("<|endoftext|>"));
    vocabulary.resize(248320, std::string("token"));
    tokens.value = std::move(vocabulary);
    file.metadata.emplace("tokenizer.ggml.tokens", std::move(tokens));
    return file;
}

void test_parses_first_release_profile() {
    const auto file = make_qwen35_08b_metadata();
    const auto config = inference::Qwen35Config::from_gguf(file);
    require(config.embedding_length == 1024 && config.block_count == 24,
            "Qwen3.5-0.8B core dimensions");
    require(config.vocabulary_size == 248320, "tokenizer vocabulary size");
    require(config.recurrent_layers.size() == 24
                && config.recurrent_layers[0]
                && !config.recurrent_layers[3]
                && config.recurrent_layers[22]
                && !config.recurrent_layers[23],
            "hybrid attention schedule");
}

void test_parses_upstream_gguf_without_recurrent_array_and_with_mtp_layer() {
    auto file = make_qwen35_08b_metadata();
    file.metadata.erase("qwen35.attention.recurrent_layers");

    auto& block_count = file.metadata.find("qwen35.block_count")->second.value;
    auto* stored_count = std::get_if<inference::GGUFScalar>(&block_count);
    require(stored_count != nullptr, "block count fixture is a scalar");
    *stored_count = std::uint64_t{25};
    add_unsigned(file, "qwen35.nextn_predict_layers", 1);
    add_unsigned(file, "qwen35.full_attention_interval", 4);

    const auto config = inference::Qwen35Config::from_gguf(file);
    require(config.total_block_count == 25 && config.block_count == 24
                && config.nextn_predict_layers == 1,
            "MTP decoder block is excluded from the executable trunk");
    require(config.recurrent_layers.size() == 24
                && config.recurrent_layers[0]
                && config.recurrent_layers[1]
                && config.recurrent_layers[2]
                && !config.recurrent_layers[3]
                && config.recurrent_layers[22]
                && !config.recurrent_layers[23],
            "missing recurrent-layer array is reconstructed from full-attention interval");
}

void test_rejects_zero_full_attention_interval() {
    auto file = make_qwen35_08b_metadata();
    file.metadata.erase("qwen35.attention.recurrent_layers");
    add_unsigned(file, "qwen35.full_attention_interval", 0);
    bool rejected = false;
    try {
        (void)inference::Qwen35Config::from_gguf(file);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    require(rejected, "zero full-attention interval rejected");
}

void test_rejects_wrong_layer_schedule() {
    auto file = make_qwen35_08b_metadata();
    auto& metadata = file.metadata.find("qwen35.attention.recurrent_layers")->second;
    auto* values = std::get_if<std::vector<inference::GGUFScalar>>(&metadata.value);
    require(values != nullptr, "recurrent-layer test fixture is a typed array");
    (*values)[3] = inference::GGUFScalar{true};
    bool rejected = false;
    try {
        (void)inference::Qwen35Config::from_gguf(file);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    require(rejected, "invalid recurrent/full-attention schedule rejected");
}

void test_rejects_other_architectures_and_missing_fields() {
    auto file = make_qwen35_08b_metadata();
    auto* architecture = std::get_if<inference::GGUFScalar>(
        &file.metadata.find("general.architecture")->second.value);
    require(architecture != nullptr, "architecture test fixture is a scalar");
    *architecture = std::string("llama");
    bool rejected = false;
    try {
        (void)inference::Qwen35Config::from_gguf(file);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    require(rejected, "other GGUF architectures rejected");

    file = make_qwen35_08b_metadata();
    file.metadata.erase("qwen35.ssm.inner_size");
    rejected = false;
    try {
        (void)inference::Qwen35Config::from_gguf(file);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    require(rejected, "missing required architecture metadata rejected");
}

} // namespace

int main() {
    try {
        test_parses_first_release_profile();
        test_parses_upstream_gguf_without_recurrent_array_and_with_mtp_layer();
        test_rejects_zero_full_attention_interval();
        test_rejects_wrong_layer_schedule();
        test_rejects_other_architectures_and_missing_fields();
        std::cout << "All Qwen3.5 config tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen3.5 config test failure: " << error.what() << '\n';
        return 1;
    }
}
