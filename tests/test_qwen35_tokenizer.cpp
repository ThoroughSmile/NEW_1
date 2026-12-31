#include "inference/model/qwen35_tokenizer.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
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

void add_string_array(inference::GGUFFile& file, const std::string& key,
                      std::vector<std::string> values) {
    inference::GGUFMetadataValue item;
    item.type = 9;
    item.array_element_type = 8;
    std::vector<inference::GGUFScalar> array;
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
    for (const auto value : values) array.emplace_back(value);
    item.value = std::move(array);
    file.metadata.emplace(key, std::move(item));
}

void add_unsigned(inference::GGUFFile& file, const std::string& key, std::uint64_t value) {
    inference::GGUFMetadataValue item;
    item.type = 4;
    item.value = inference::GGUFScalar{value};
    file.metadata.emplace(key, std::move(item));
}

void add_boolean(inference::GGUFFile& file, const std::string& key, bool value) {
    inference::GGUFMetadataValue item;
    item.type = 7;
    item.value = inference::GGUFScalar{value};
    file.metadata.emplace(key, std::move(item));
}

std::string byte_symbol(std::uint8_t value) {
    std::uint32_t codepoint = 0;
    if ((value >= 33 && value <= 126) || (value >= 161 && value <= 172)
        || (value >= 174)) {
        codepoint = value;
    } else {
        std::uint32_t extra = 0;
        for (std::uint32_t byte = 0; byte < value; ++byte) {
            if (!((byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172)
                || (byte >= 174 && byte <= 255))) ++extra;
        }
        codepoint = 256U + extra;
    }
    std::string result;
    if (codepoint <= 0x7fU) result.push_back(static_cast<char>(codepoint));
    else if (codepoint <= 0x7ffU) {
        result.push_back(static_cast<char>(0xc0U | (codepoint >> 6U)));
        result.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else {
        result.push_back(static_cast<char>(0xe0U | (codepoint >> 12U)));
        result.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
        result.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    }
    return result;
}

inference::GGUFFile make_tokenizer_fixture() {
    inference::GGUFFile file;
    add_string(file, "tokenizer.ggml.model", "gpt2");
    add_string(file, "tokenizer.ggml.pre", "qwen35");

    std::vector<std::string> vocabulary;
    vocabulary.reserve(261);
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        vocabulary.push_back(byte_symbol(static_cast<std::uint8_t>(byte)));
    }
    vocabulary.emplace_back("he");             // ID 256
    vocabulary.emplace_back("<|im_start|>");   // ID 257
    vocabulary.emplace_back("<|im_end|>");     // ID 258
    vocabulary.emplace_back("<|fim_suffix|>"); // ID 259: special, but not chat EOS
    vocabulary.emplace_back("<|endoftext|>");  // ID 260: chat EOS
    add_string_array(file, "tokenizer.ggml.tokens", std::move(vocabulary));

    add_string_array(file, "tokenizer.ggml.merges",
                     {byte_symbol('h') + " " + byte_symbol('e')});
    std::vector<std::int64_t> token_types(257, 2);
    token_types.push_back(3);
    token_types.push_back(3);
    token_types.push_back(3);
    token_types.push_back(3);
    add_signed_array(file, "tokenizer.ggml.token_type", token_types);
    add_unsigned(file, "tokenizer.ggml.bos_token_id", 257);
    add_unsigned(file, "tokenizer.ggml.eos_token_id", 258);
    add_boolean(file, "tokenizer.ggml.add_bos_token", false);
    return file;
}

void test_bpe_encode_decode_and_merge_priority() {
    const auto tokenizer = inference::Qwen35Tokenizer::from_gguf(make_tokenizer_fixture());
    const auto tokens = tokenizer.encode("hello world");
    require(!tokens.empty() && tokens.front() == 256,
            "the configured h+e BPE merge is applied");
    require(tokenizer.decode(tokens) == "hello world",
            "ASCII text round-trips through byte-level BPE");
}

void test_special_tokens_and_bos_metadata() {
    const auto tokenizer = inference::Qwen35Tokenizer::from_gguf(make_tokenizer_fixture());
    const auto tokens = tokenizer.encode("<|im_start|>hello<|im_end|>");
    require(tokens.front() == 257 && tokens.back() == 258,
            "control tokens are recognized as atomic vocabulary entries");
    require(tokenizer.decode(tokens) == "hello",
            "special tokens are omitted from normal decoded content");
    require(tokenizer.decode(tokens, false) == "<|im_start|>hello<|im_end|>",
            "special tokens can be retained when explicitly requested");
    const auto with_bos = tokenizer.encode("hello", true);
    require(with_bos.front() == 257, "explicit BOS insertion uses the GGUF token ID");
}

void test_chat_stop_tokens_match_qwen_semantics() {
    const auto tokenizer = inference::Qwen35Tokenizer::from_gguf(make_tokenizer_fixture());
    require(tokenizer.is_end_of_turn(258), "Qwen im_end/EOS terminates an assistant turn");
    require(!tokenizer.is_end_of_turn(259),
            "fim_suffix is a special token but not an ordinary chat end-of-turn marker");
    require(tokenizer.is_end_of_turn(260), "endoftext terminates an assistant turn");
}

void test_chat_template_uses_real_newline_separators() {
    const auto tokenizer = inference::Qwen35Tokenizer::from_gguf(make_tokenizer_fixture());
    const std::string expected =
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    require(tokenizer.format_user_prompt("hello") == expected,
            "Qwen chat template uses newline characters, not literal backslash-n text");
}

void test_unicode_and_qwen35_pretokenization() {
    const auto tokenizer = inference::Qwen35Tokenizer::from_gguf(make_tokenizer_fixture());
    for (const std::string& input : {
            std::string("café"),
            std::string("你好，世界"),
            std::string("hello\n\nworld"),
            std::string("don't stop"),
            std::string("🙂")}) {
        require(tokenizer.decode(tokenizer.encode(input)) == input,
                "Unicode and whitespace text round-trip");
    }
}

void test_invalid_utf8_and_invalid_metadata_are_rejected() {
    const auto tokenizer = inference::Qwen35Tokenizer::from_gguf(make_tokenizer_fixture());
    bool rejected = false;
    try {
        (void)tokenizer.encode(std::string("\xc3", 1));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "malformed UTF-8 is rejected");

    auto bad = make_tokenizer_fixture();
    bad.metadata.find("tokenizer.ggml.pre")->second.value =
        inference::GGUFScalar{std::string("qwen2")};
    rejected = false;
    try {
        (void)inference::Qwen35Tokenizer::from_gguf(bad);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    require(rejected, "wrong pre-tokenizer metadata is rejected");
}

} // namespace

int main() {
    try {
        test_bpe_encode_decode_and_merge_priority();
        test_special_tokens_and_bos_metadata();
        test_chat_stop_tokens_match_qwen_semantics();
        test_chat_template_uses_real_newline_separators();
        test_unicode_and_qwen35_pretokenization();
        test_invalid_utf8_and_invalid_metadata_are_rejected();
        std::cout << "All Qwen3.5 tokenizer tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen3.5 tokenizer test failure: " << error.what() << '\n';
        return 1;
    }
}
