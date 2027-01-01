#include "inference/model/qwen35_tokenizer.hpp"

#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace inference {
namespace {

struct Utf8Span {
    std::uint32_t codepoint{0};
    std::size_t begin{0};
    std::size_t end{0};
};

std::string encode_codepoint(std::uint32_t codepoint) {
    std::string result;
    if (codepoint <= 0x7fU) {
        result.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7ffU) {
        result.push_back(static_cast<char>(0xc0U | (codepoint >> 6U)));
        result.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else if (codepoint <= 0xffffU) {
        result.push_back(static_cast<char>(0xe0U | (codepoint >> 12U)));
        result.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
        result.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else {
        result.push_back(static_cast<char>(0xf0U | (codepoint >> 18U)));
        result.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3fU)));
        result.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
        result.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    }
    return result;
}

std::vector<Utf8Span> decode_utf8(std::string_view text) {
    std::vector<Utf8Span> spans;
    spans.reserve(text.size());
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        utf8proc_int32_t codepoint = 0;
        const auto remaining = static_cast<utf8proc_ssize_t>(text.size() - cursor);
        const auto consumed = utf8proc_iterate(
            reinterpret_cast<const utf8proc_uint8_t*>(text.data() + cursor),
            remaining, &codepoint);
        if (consumed < 1) {
            throw std::invalid_argument("Tokenizer input contains malformed UTF-8.");
        }
        const auto end = cursor + static_cast<std::size_t>(consumed);
        spans.push_back({static_cast<std::uint32_t>(codepoint), cursor, end});
        cursor = end;
    }
    return spans;
}

std::string normalize_nfc(std::string_view text) {
    if (text.empty()) return {};
    if (text.size() > static_cast<std::size_t>(
            std::numeric_limits<utf8proc_ssize_t>::max())) {
        throw std::length_error("Tokenizer input exceeds the supported UTF-8 length.");
    }

    utf8proc_uint8_t* buffer = nullptr;
    const auto length = utf8proc_map(
        reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
        static_cast<utf8proc_ssize_t>(text.size()), &buffer,
        static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
    std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> normalized(buffer, &std::free);
    if (length < 0) {
        const char* message = utf8proc_errmsg(length);
        throw std::invalid_argument(
            std::string("Tokenizer input contains malformed UTF-8: ")
            + (message ? message : "Unicode normalization failed."));
    }
    if (length == 0) return {};
    return std::string(reinterpret_cast<const char*>(normalized.get()),
                       static_cast<std::size_t>(length));
}

bool is_newline(std::uint32_t codepoint) {
    return codepoint == static_cast<std::uint32_t>('\n')
        || codepoint == static_cast<std::uint32_t>('\r');
}

bool is_space_no_newline(std::uint32_t codepoint) {
    if (is_newline(codepoint)) return false;
    if (codepoint < 128U) {
        return std::isspace(static_cast<unsigned char>(codepoint)) != 0;
    }
    switch (codepoint) {
    case 0x0085U: case 0x2028U: case 0x2029U: case 0x00a0U: case 0x1680U:
    case 0x2000U: case 0x2001U: case 0x2002U: case 0x2003U: case 0x2004U:
    case 0x2005U: case 0x2006U: case 0x2007U: case 0x2008U: case 0x2009U:
    case 0x200aU: case 0x202fU: case 0x205fU: case 0x3000U:
        return true;
    default:
        return false;
    }
}

bool is_space_any(std::uint32_t codepoint) {
    return is_newline(codepoint) || is_space_no_newline(codepoint);
}

bool is_mark(std::uint32_t codepoint) {
    const auto category = utf8proc_category(static_cast<utf8proc_int32_t>(codepoint));
    return category >= UTF8PROC_CATEGORY_MN && category <= UTF8PROC_CATEGORY_ME;
}

bool is_digit(std::uint32_t codepoint) {
    const auto category = utf8proc_category(static_cast<utf8proc_int32_t>(codepoint));
    return category >= UTF8PROC_CATEGORY_ND && category <= UTF8PROC_CATEGORY_NO;
}

bool is_letter(std::uint32_t codepoint) {
    if (codepoint < 128U) {
        return std::isalpha(static_cast<unsigned char>(codepoint)) != 0;
    }
    const auto category = utf8proc_category(static_cast<utf8proc_int32_t>(codepoint));
    return category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO;
}

std::string merge_key(std::string_view left, std::string_view right) {
    std::string key;
    key.reserve(left.size() + right.size() + 1U);
    key.append(left);
    key.push_back(' ');
    key.append(right);
    return key;
}

std::optional<std::uint32_t> read_optional_token_id(
    const GGUFFile& file, std::string_view key) {
    const auto* metadata = file.find_metadata(key);
    if (!metadata) return std::nullopt;
    const auto* scalar = metadata->scalar();
    if (!scalar) {
        throw GGUFError("Tokenizer token ID metadata must be a scalar integer: "
                        + std::string(key));
    }

    std::uint64_t value = 0;
    if (const auto* unsigned_value = std::get_if<std::uint64_t>(scalar)) {
        value = *unsigned_value;
    } else if (const auto* signed_value = std::get_if<std::int64_t>(scalar);
               signed_value && *signed_value >= 0) {
        value = static_cast<std::uint64_t>(*signed_value);
    } else {
        throw GGUFError("Tokenizer token ID metadata must be a non-negative integer: "
                        + std::string(key));
    }
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw GGUFError("Tokenizer token ID is outside the supported 32-bit range: "
                        + std::string(key));
    }
    return static_cast<std::uint32_t>(value);
}

} // namespace

Qwen35Tokenizer Qwen35Tokenizer::from_gguf(const GGUFFile& file) {
    const auto model = file.get_string("tokenizer.ggml.model");
    if (!model || *model != "gpt2") {
        throw GGUFError("Qwen3.5 tokenizer requires tokenizer.ggml.model='gpt2'.");
    }
    const auto pre_tokenizer = file.get_string("tokenizer.ggml.pre");
    if (!pre_tokenizer || *pre_tokenizer != "qwen35") {
        throw GGUFError("Qwen3.5 tokenizer requires tokenizer.ggml.pre='qwen35'.");
    }

    const auto* vocabulary_metadata = file.find_metadata("tokenizer.ggml.tokens");
    if (!vocabulary_metadata || !vocabulary_metadata->is_array()
        || vocabulary_metadata->array_element_type != 8) {
        throw GGUFError("Qwen3.5 GGUF is missing its string tokenizer vocabulary.");
    }
    auto vocabulary = file.get_string_array("tokenizer.ggml.tokens");
    if (!vocabulary || vocabulary->empty()) {
        throw GGUFError("Qwen3.5 GGUF tokenizer vocabulary is empty or malformed.");
    }
    if (vocabulary->size() > std::numeric_limits<std::uint32_t>::max()) {
        throw GGUFError("Qwen3.5 GGUF tokenizer vocabulary exceeds the supported token ID range.");
    }

    Qwen35Tokenizer tokenizer;
    tokenizer.vocabulary_ = std::move(*vocabulary);
    tokenizer.token_to_id_.reserve(tokenizer.vocabulary_.size());

    const auto* token_types_metadata = file.find_metadata("tokenizer.ggml.token_type");
    if (token_types_metadata) {
        auto token_types = file.get_signed_array("tokenizer.ggml.token_type");
        if (!token_types || token_types->size() != tokenizer.vocabulary_.size()) {
            throw GGUFError("Qwen3.5 tokenizer token_type array is missing, malformed, or has the wrong length.");
        }
        tokenizer.token_types_.reserve(token_types->size());
        for (const auto type : *token_types) {
            if (type < std::numeric_limits<std::int32_t>::min()
                || type > std::numeric_limits<std::int32_t>::max()) {
                throw GGUFError("Qwen3.5 tokenizer token type is outside the supported range.");
            }
            tokenizer.token_types_.push_back(static_cast<std::int32_t>(type));
        }
    } else {
        tokenizer.token_types_.assign(tokenizer.vocabulary_.size(), 1);
    }

    for (std::size_t id = 0; id < tokenizer.vocabulary_.size(); ++id) {
        const auto& token = tokenizer.vocabulary_[id];
        if (token.empty()) {
            throw GGUFError("Qwen3.5 tokenizer vocabulary contains an empty token at ID "
                            + std::to_string(id) + ".");
        }
        const auto [iterator, inserted] = tokenizer.token_to_id_.emplace(
            token, static_cast<std::uint32_t>(id));
        if (!inserted) {
            throw GGUFError("Qwen3.5 tokenizer vocabulary contains duplicate token text at IDs "
                            + std::to_string(iterator->second) + " and "
                            + std::to_string(id) + ".");
        }

        const auto token_type = tokenizer.token_types_[id];
        const bool explicit_special_type = token_type == 3 || token_type == 4;
        const bool special_spelling = token.size() >= 4
            && token.starts_with("<|") && token.ends_with("|>");
        if (explicit_special_type || special_spelling) {
            tokenizer.special_tokens_.push_back(
                SpecialToken{token, static_cast<std::uint32_t>(id)});
        }
    }

    std::sort(tokenizer.special_tokens_.begin(), tokenizer.special_tokens_.end(),
        [](const SpecialToken& left, const SpecialToken& right) {
            if (left.text.size() != right.text.size()) {
                return left.text.size() > right.text.size();
            }
            return left.text < right.text;
        });

    const auto* merges_metadata = file.find_metadata("tokenizer.ggml.merges");
    if (!merges_metadata || !merges_metadata->is_array()
        || merges_metadata->array_element_type != 8) {
        throw GGUFError("Qwen3.5 GGUF is missing its string BPE merges array.");
    }
    const auto merges = file.get_string_array("tokenizer.ggml.merges");
    if (!merges) {
        throw GGUFError("Qwen3.5 GGUF BPE merges array is malformed.");
    }
    if (merges->size() > std::numeric_limits<std::uint32_t>::max()) {
        throw GGUFError("Qwen3.5 GGUF BPE merge count exceeds the supported rank range.");
    }
    tokenizer.merge_ranks_.reserve(merges->size());
    std::uint32_t rank = 0;
    for (const auto& merge : *merges) {
        const auto separator = merge.find(' ');
        if (separator == std::string::npos || separator == 0
            || separator + 1U >= merge.size()
            || merge.find(' ', separator + 1U) != std::string::npos) {
            throw GGUFError("Qwen3.5 GGUF contains an invalid BPE merge entry: " + merge);
        }
        const auto key = merge_key(
            std::string_view(merge).substr(0, separator),
            std::string_view(merge).substr(separator + 1U));
        if (!tokenizer.merge_ranks_.emplace(key, rank).second) {
            throw GGUFError("Qwen3.5 GGUF contains a duplicate BPE merge entry: " + merge);
        }
        ++rank;
    }

    // GPT-2 byte-level BPE maps visible bytes directly and remaps whitespace
    // and control bytes into the U+0100..U+01FF range.
    std::array<bool, 256> used{};
    for (std::uint32_t byte = 33; byte <= 126; ++byte) used[byte] = true;
    for (std::uint32_t byte = 161; byte <= 172; ++byte) used[byte] = true;
    for (std::uint32_t byte = 174; byte <= 255; ++byte) used[byte] = true;

    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        std::uint32_t codepoint = byte;
        if (!used[byte]) {
            std::uint32_t extra = 0;
            for (std::uint32_t prior = 0; prior < byte; ++prior) {
                if (!used[prior]) ++extra;
            }
            codepoint = 256U + extra;
        }
        tokenizer.byte_symbols_[byte] = encode_codepoint(codepoint);
        tokenizer.unicode_to_byte_.emplace(codepoint, static_cast<std::uint8_t>(byte));
    }

    tokenizer.bos_token_id_ = read_optional_token_id(file, "tokenizer.ggml.bos_token_id");
    tokenizer.eos_token_id_ = read_optional_token_id(file, "tokenizer.ggml.eos_token_id");
    for (const auto token_id : {tokenizer.bos_token_id_, tokenizer.eos_token_id_}) {
        if (token_id && *token_id >= tokenizer.vocabulary_.size()) {
            throw GGUFError("Qwen3.5 tokenizer BOS/EOS token ID is outside the vocabulary.");
        }
    }

    if (file.find_metadata("tokenizer.ggml.add_bos_token")) {
        const auto add_bos = file.get_boolean("tokenizer.ggml.add_bos_token");
        if (!add_bos) {
            throw GGUFError("Qwen3.5 tokenizer add_bos_token metadata must be boolean.");
        }
        tokenizer.add_bos_token_ = *add_bos;
    }

    return tokenizer;
}

std::optional<std::uint32_t> Qwen35Tokenizer::token_id(std::string_view token) const {
    const auto found = token_to_id_.find(std::string(token));
    if (found == token_to_id_.end()) return std::nullopt;
    return found->second;
}

bool Qwen35Tokenizer::is_end_of_turn(std::uint32_t token) const {
    if (eos_token_id_ && token == *eos_token_id_) return true;
    if (token >= vocabulary_.size()) return false;
    const auto& text = vocabulary_[token];
    return text == "<|im_end|>" || text == "<|endoftext|>";
}

bool Qwen35Tokenizer::is_unused_padding_token(std::size_t id) const {
    if (id >= vocabulary_.size()) return false;
    return vocabulary_[id] == "<extra_" + std::to_string(id) + ">";
}

std::string Qwen35Tokenizer::format_user_prompt(std::string_view prompt) const {
    const Qwen35ChatMessage message{"user", std::string(prompt)};
    return format_messages(std::span<const Qwen35ChatMessage>(&message, 1));
}

std::string Qwen35Tokenizer::format_messages(
    std::span<const Qwen35ChatMessage> messages) const {
    std::string formatted;
    std::size_t reserve_size = 64;
    for (const auto& message : messages) {
        reserve_size += message.role.size() + message.content.size() + 32U;
    }
    formatted.reserve(reserve_size);

    for (const auto& message : messages) {
        if (message.role.empty()) {
            throw std::invalid_argument("Qwen3.5 chat message role cannot be empty.");
        }
        formatted += "<|im_start|>";
        formatted += message.role;
        formatted.push_back('\n');
        formatted += message.content;
        formatted += "<|im_end|>\n";
    }
    formatted += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    return formatted;
}

std::vector<std::uint32_t> Qwen35Tokenizer::encode_normal(std::string_view text) const {
    std::vector<std::uint32_t> output;
    if (text.empty()) return output;

    const auto normalized = normalize_nfc(text);
    const auto spans = decode_utf8(normalized);
    if (spans.empty()) return output;

    std::vector<std::string> pieces;
    const auto emit_piece = [&](std::size_t begin, std::size_t end) {
        if (begin >= end || end > spans.size()) return;
        const auto byte_begin = spans[begin].begin;
        const auto byte_end = spans[end - 1U].end;
        pieces.emplace_back(normalized.substr(byte_begin, byte_end - byte_begin));
    };

    std::size_t i = 0;
    while (i < spans.size()) {
        if (spans[i].codepoint == static_cast<std::uint32_t>('\'')
            && i + 1U < spans.size()) {
            static constexpr std::array<std::string_view, 7> contractions{
                "re", "ve", "ll", "s", "t", "m", "d"
            };
            bool matched = false;
            for (const auto suffix : contractions) {
                if (i + 1U + suffix.size() > spans.size()) continue;
                bool equal = true;
                for (std::size_t j = 0; j < suffix.size(); ++j) {
                    const auto codepoint = spans[i + 1U + j].codepoint;
                    if (codepoint > 0x7fU
                        || static_cast<char>(std::tolower(
                            static_cast<unsigned char>(codepoint))) != suffix[j]) {
                        equal = false;
                        break;
                    }
                }
                if (equal) {
                    emit_piece(i, i + 1U + suffix.size());
                    i += 1U + suffix.size();
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }

        std::size_t j = i;
        if (!is_newline(spans[i].codepoint)
            && !is_letter(spans[i].codepoint)
            && !is_digit(spans[i].codepoint)) {
            j = i + 1U;
        }
        std::size_t k = j;
        while (k < spans.size()
            && (is_letter(spans[k].codepoint) || is_mark(spans[k].codepoint))) {
            ++k;
        }
        if (k > j) {
            emit_piece(i, k);
            i = k;
            continue;
        }

        if (is_digit(spans[i].codepoint)) {
            emit_piece(i, i + 1U);
            ++i;
            continue;
        }

        j = i;
        if (spans[j].codepoint == static_cast<std::uint32_t>(' ')) ++j;
        k = j;
        while (k < spans.size()
            && !is_space_any(spans[k].codepoint)
            && !is_letter(spans[k].codepoint)
            && !is_mark(spans[k].codepoint)
            && !is_digit(spans[k].codepoint)) {
            ++k;
        }
        if (k > j) {
            while (k < spans.size() && is_newline(spans[k].codepoint)) ++k;
            emit_piece(i, k);
            i = k;
            continue;
        }

        // Match the Qwen GPT-2 pre-tokenizer's whitespace/newline alternatives.
        j = i;
        k = i;
        while (j < spans.size() && is_space_any(spans[j].codepoint)) {
            if (is_newline(spans[j].codepoint)) k = j + 1U;
            ++j;
        }
        if (k > i) {
            emit_piece(i, k);
            i = k;
            continue;
        }

        if (is_space_any(spans[i].codepoint)) {
            j = i;
            while (j < spans.size() && is_space_any(spans[j].codepoint)) ++j;
            if (j < spans.size() && j - i > 1U) --j;
            emit_piece(i, j);
            i = j;
            continue;
        }

        emit_piece(i, i + 1U);
        ++i;
    }

    for (const auto& piece : pieces) {
        std::string transformed;
        transformed.reserve(piece.size() * 2U);
        for (const unsigned char byte : piece) {
            transformed += byte_symbols_[byte];
        }

        const auto transformed_spans = decode_utf8(transformed);
        std::vector<std::string> symbols;
        symbols.reserve(transformed_spans.size());
        for (const auto& span : transformed_spans) {
            symbols.emplace_back(transformed.substr(
                span.begin, span.end - span.begin));
        }

        while (symbols.size() > 1U) {
            std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
            std::string best_left;
            std::string best_right;
            for (std::size_t index = 0; index + 1U < symbols.size(); ++index) {
                const auto found = merge_ranks_.find(
                    merge_key(symbols[index], symbols[index + 1U]));
                if (found != merge_ranks_.end() && found->second < best_rank) {
                    best_rank = found->second;
                    best_left = symbols[index];
                    best_right = symbols[index + 1U];
                }
            }
            if (best_left.empty()) break;

            std::vector<std::string> merged;
            merged.reserve(symbols.size());
            for (std::size_t index = 0; index < symbols.size();) {
                if (index + 1U < symbols.size()
                    && symbols[index] == best_left
                    && symbols[index + 1U] == best_right) {
                    merged.push_back(symbols[index] + symbols[index + 1U]);
                    index += 2U;
                } else {
                    merged.push_back(std::move(symbols[index]));
                    ++index;
                }
            }
            symbols.swap(merged);
        }

        for (const auto& symbol : symbols) {
            const auto found = token_to_id_.find(symbol);
            if (found == token_to_id_.end()) {
                throw GGUFError("Qwen3.5 tokenizer vocabulary is missing merged token text.");
            }
            output.push_back(found->second);
        }
    }

    return output;
}

std::vector<std::uint32_t> Qwen35Tokenizer::encode(
    std::string_view text, bool add_bos, bool parse_special_tokens) const {
    std::vector<std::uint32_t> output;
    if (add_bos) {
        if (!bos_token_id_) {
            throw GGUFError("BOS insertion was requested but the GGUF has no bos_token_id.");
        }
        output.push_back(*bos_token_id_);
    }

    if (!parse_special_tokens || special_tokens_.empty()) {
        auto normal = encode_normal(text);
        output.insert(output.end(), normal.begin(), normal.end());
        return output;
    }

    std::size_t segment_begin = 0;
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        const SpecialToken* match = nullptr;
        for (const auto& special : special_tokens_) {
            if (special.text.size() <= text.size() - cursor
                && text.compare(cursor, special.text.size(), special.text) == 0) {
                match = &special;
                break;
            }
        }
        if (!match) {
            ++cursor;
            continue;
        }

        if (cursor > segment_begin) {
            auto normal = encode_normal(text.substr(segment_begin, cursor - segment_begin));
            output.insert(output.end(), normal.begin(), normal.end());
        }
        output.push_back(match->id);
        cursor += match->text.size();
        segment_begin = cursor;
    }

    if (segment_begin < text.size()) {
        auto normal = encode_normal(text.substr(segment_begin));
        output.insert(output.end(), normal.begin(), normal.end());
    }
    return output;
}

std::string Qwen35Tokenizer::decode(
    const std::vector<std::uint32_t>& tokens, bool skip_special_tokens) const {
    std::string output;
    for (const auto token : tokens) {
        if (token >= vocabulary_.size()) {
            throw std::out_of_range("Qwen3.5 tokenizer token ID is outside the vocabulary.");
        }

        const bool special = std::any_of(
            special_tokens_.begin(), special_tokens_.end(),
            [token](const SpecialToken& item) { return item.id == token; });
        if (special) {
            if (!skip_special_tokens) output += vocabulary_[token];
            continue;
        }

        const auto& encoded = vocabulary_[token];
        const auto spans = decode_utf8(encoded);
        for (const auto& span : spans) {
            const auto found = unicode_to_byte_.find(span.codepoint);
            if (found != unicode_to_byte_.end()) {
                output.push_back(static_cast<char>(found->second));
            } else {
                output.append(encoded, span.begin, span.end - span.begin);
            }
        }
    }
    return output;
}

} // namespace inference
