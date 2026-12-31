#pragma once

#include "inference/model/gguf_reader.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace inference {

struct Qwen35ChatMessage {
    std::string role;
    std::string content;
};

class Qwen35Tokenizer {
public:
    [[nodiscard]] static Qwen35Tokenizer from_gguf(const GGUFFile& file);

    [[nodiscard]] std::optional<std::uint32_t> token_id(std::string_view token) const;
    [[nodiscard]] bool is_end_of_turn(std::uint32_t token) const;
    [[nodiscard]] std::string format_user_prompt(std::string_view prompt) const;
    [[nodiscard]] std::string format_messages(
        std::span<const Qwen35ChatMessage> messages) const;

    [[nodiscard]] std::vector<std::uint32_t> encode(
        std::string_view text,
        bool add_bos = false,
        bool parse_special_tokens = true) const;

    [[nodiscard]] std::string decode(
        const std::vector<std::uint32_t>& tokens,
        bool skip_special_tokens = true) const;

    [[nodiscard]] std::optional<std::string_view> token_text(std::size_t id) const noexcept {
        if (id >= vocabulary_.size()) return std::nullopt;
        return vocabulary_[id];
    }
    [[nodiscard]] std::optional<std::int32_t> token_type(std::size_t id) const noexcept {
        if (id >= token_types_.size()) return std::nullopt;
        return token_types_[id];
    }
    // True only for canonical GGUF converter placeholders for missing HF IDs.
    // These rows are metadata padding, not tokens in the native tokenizer.
    [[nodiscard]] bool is_unused_padding_token(std::size_t id) const;
    [[nodiscard]] std::size_t vocabulary_size() const noexcept { return vocabulary_.size(); }
    [[nodiscard]] bool metadata_adds_bos() const noexcept { return add_bos_token_; }
    [[nodiscard]] const std::optional<std::uint32_t>& bos_token_id() const noexcept { return bos_token_id_; }
    [[nodiscard]] const std::optional<std::uint32_t>& eos_token_id() const noexcept { return eos_token_id_; }

private:
    struct SpecialToken {
        std::string text;
        std::uint32_t id{0};
    };

    [[nodiscard]] std::vector<std::uint32_t> encode_normal(std::string_view text) const;

    std::vector<std::string> vocabulary_;
    std::vector<std::int32_t> token_types_;
    std::unordered_map<std::string, std::uint32_t> token_to_id_;
    std::unordered_map<std::string, std::uint32_t> merge_ranks_;
    std::vector<SpecialToken> special_tokens_;
    std::array<std::string, 256> byte_symbols_{};
    std::unordered_map<std::uint32_t, std::uint8_t> unicode_to_byte_;
    std::optional<std::uint32_t> bos_token_id_;
    std::optional<std::uint32_t> eos_token_id_;
    bool add_bos_token_{false};
};

} // namespace inference
