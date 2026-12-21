#include "inference/model/qwen35_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace inference {
namespace {

constexpr std::uint8_t kLetter = 1U;
constexpr std::uint8_t kMark = 2U;
constexpr std::uint8_t kNumber = 4U;
constexpr std::uint8_t kWhitespace = 8U;
constexpr std::uint8_t kWordFlags = kLetter | kMark | kNumber;
constexpr std::string_view kBase64Alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

// Unicode Character Database 15.1.0 category ranges. Entries are delta/length
// varints plus one flag byte, generated from Unicode L/M/N categories and
// Python's Unicode White_Space classification.
constexpr std::string_view kUnicodeCategoryData = R"UCD(CQQIDgQIDwkEBxkBBhkBCgAIGgAICQABBwEEAQABAwAEAAABAQIEARYBAR4BAckDAQQLAQ4EAQcAAQEAARFvAgAEAQEBAQIDAQEAAQYAAQECAQEAAQETAQFSAQGKAQEBBgIApQEBASUBAgABBigBCCwCAQACAQECAQECAQACCBoBBAMBHQoCBSoBABQCAAkEBAEBAAACAGIBAQABAAYCAgUCAAEBAAECAQMCAAEBAAkEAAIBAgABEAABAAACAB0BABoCAlgBAAoCAAABDgkEACABAAgCAAEBBAABAgACAhUBAAMCAAABAAgCAAABAAICAAABAAQCEhgBAAICBAoBBRcBAQUBCQcCACkBABcCASACADUBAAICAAABABECAAABAAYCAAkBAAECAgkEAQ8BAAICAQcBAgEBAhUBAQYBAQABAwMBAgACAAABAAYCAgECAgICAAABCAACBAEBAQIBAAECAgkEAAEBAgUEAgABAQACAgICAQUBBAEBAhUBAQYBAQEBAQEBAQEBAgACAQQCBAECAgICAwACBwMBAQABBwkEAAECAAIBAAACCwICAQgBAQIBARUBAQYBAQEBAQQBAgACAAABAAcCAQICAQICAgABDwEBAAECAgkECQABAAUCAQICAQcBAgEBAhUBAQYBAQEBAQQBAgACAAABAAYCAgECAgICBwICBAEBAQIBAAECAgkEAQABAAUECgACAAABAQUBAwIBAQMBAwEBAQABAQEBAwEBAwIBAwsBBAQCAwICAQMCAgABBgACDgwEDQQCAAcBAQIBARYBAQ8BAgACAAABAAYCAQICAQMCBwECAQIBAgABAgEBAAECAgkECAYEAQABAAICAQcBAQIBARYBAQkBAQQBAgACAAABAAYCAQICAQMCBwECBgEBAQEBAAECAgkEAQEBAAACDAMCAAgBAQIBASgBAAECAAABAAYCAQICAQMCAAABBQIBAAACAAYEAAIBAAECAhIEAQUBAQICAREBAxcBAQgBAQABAgYBAwACBAUCAQACAQcCBgkEAgECDS8BAAACAAEBAAYCBQYBAAcCAQkEJwEBAQABAQQBARcBAQABAQkBAAACAAEBAAgCAAABAgQBAQABAQYCAQkEAgMBIAABFwECBhMEAQACAQACAQACBAECAAcBASMBBBMCAQECAAQBAAoCASMCCQACOSoBABMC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)UCD";

struct UnicodeRange {
    std::uint32_t first{0};
    std::uint32_t last{0};
    std::uint8_t flags{0};
};

struct CodePoint {
    std::uint32_t value{0};
    std::size_t byte_start{0};
    std::size_t byte_end{0};
    std::uint8_t flags{0};
};

std::vector<std::uint8_t> decode_base64(std::string_view encoded) {
    std::vector<std::uint8_t> output;
    output.reserve(encoded.size() * 3U / 4U);
    std::uint32_t accumulator = 0;
    unsigned bit_count = 0;
    for (const char character : encoded) {
        if (character == '=') break;
        const auto value = kBase64Alphabet.find(character);
        if (value == std::string_view::npos) {
            throw std::runtime_error("Corrupt embedded Unicode category table.");
        }
        accumulator = (accumulator << 6U) | static_cast<std::uint32_t>(value);
        bit_count += 6U;
        if (bit_count >= 8U) {
            bit_count -= 8U;
            output.push_back(static_cast<std::uint8_t>((accumulator >> bit_count) & 0xffU));
        }
    }
    return output;
}

std::uint32_t read_varint(const std::vector<std::uint8_t>& data, std::size_t& offset) {
    std::uint32_t result = 0;
    unsigned shift = 0;
    while (offset < data.size() && shift <= 28U) {
        const auto byte = data[offset++];
        result |= static_cast<std::uint32_t>(byte & 0x7fU) << shift;
        if ((byte & 0x80U) == 0U) return result;
        shift += 7U;
    }
    throw std::runtime_error("Corrupt embedded Unicode category range data.");
}

const std::vector<UnicodeRange>& unicode_ranges() {
    static const auto ranges = [] {
        const auto bytes = decode_base64(kUnicodeCategoryData);
        std::vector<UnicodeRange> result;
        std::size_t offset = 0;
        std::uint32_t previous_end = 0;
        bool first = true;
        while (offset < bytes.size()) {
            const auto delta = read_varint(bytes, offset);
            const auto length = read_varint(bytes, offset);
            if (offset >= bytes.size()) {
                throw std::runtime_error("Truncated embedded Unicode category range.");
            }
            const auto start_base = first ? 0U : previous_end + 1U;
            if (delta > std::numeric_limits<std::uint32_t>::max() - start_base) {
                throw std::runtime_error("Unicode category range start overflow.");
            }
            const auto start = start_base + delta;
            if (length > std::numeric_limits<std::uint32_t>::max() - start) {
                throw std::runtime_error("Unicode category range end overflow.");
            }
            const auto end = start + length;
            const auto flags = bytes[offset++];
            if (flags == 0U || end > 0x10ffffU) {
                throw std::runtime_error("Invalid embedded Unicode category range.");
            }
            result.push_back({start, end, flags});
            previous_end = end;
            first = false;
        }
        return result;
    }();
    return ranges;
}

std::uint8_t unicode_flags(std::uint32_t codepoint) {
    const auto& ranges = unicode_ranges();
    const auto found = std::lower_bound(
        ranges.begin(), ranges.end(), codepoint,
        [](const UnicodeRange& range, std::uint32_t value) { return range.last < value; });
    if (found == ranges.end() || codepoint < found->first) return 0U;
    return found->flags;
}

std::vector<CodePoint> decode_utf8(std::string_view text) {
    std::vector<CodePoint> result;
    result.reserve(text.size());
    std::size_t offset = 0;
    while (offset < text.size()) {
        const auto first = static_cast<std::uint8_t>(text[offset]);
        std::uint32_t value = 0;
        std::size_t count = 0;
        if (first <= 0x7fU) {
            value = first;
            count = 1;
        } else if (first >= 0xc2U && first <= 0xdfU) {
            value = first & 0x1fU;
            count = 2;
        } else if (first >= 0xe0U && first <= 0xefU) {
            value = first & 0x0fU;
            count = 3;
        } else if (first >= 0xf0U && first <= 0xf4U) {
            value = first & 0x07U;
            count = 4;
        } else {
            throw std::invalid_argument("Tokenizer input contains invalid UTF-8.");
        }
        if (count > text.size() - offset) {
            throw std::invalid_argument("Tokenizer input ends inside a UTF-8 sequence.");
        }
        for (std::size_t i = 1; i < count; ++i) {
            const auto continuation = static_cast<std::uint8_t>(text[offset + i]);
            if ((continuation & 0xc0U) != 0x80U) {
                throw std::invalid_argument("Tokenizer input contains an invalid UTF-8 continuation byte.");
            }
            value = (value << 6U) | (continuation & 0x3fU);
        }
        if ((count == 2 && value < 0x80U)
            || (count == 3 && value < 0x800U)
            || (count == 4 && value < 0x10000U)
            || (value >= 0xd800U && value <= 0xdfffU)
            || value > 0x10ffffU) {
            throw std::invalid_argument("Tokenizer input contains a non-canonical UTF-8 sequence.");
        }
        result.push_back({value, offset, offset + count, unicode_flags(value)});
        offset += count;
    }
    return result;
}

void append_utf8(std::string& output, std::uint32_t value) {
    if (value <= 0x7fU) {
        output.push_back(static_cast<char>(value));
    } else if (value <= 0x7ffU) {
        output.push_back(static_cast<char>(0xc0U | (value >> 6U)));
        output.push_back(static_cast<char>(0x80U | (value & 0x3fU)));
    } else if (value <= 0xffffU) {
        output.push_back(static_cast<char>(0xe0U | (value >> 12U)));
        output.push_back(static_cast<char>(0x80U | ((value >> 6U) & 0x3fU)));
        output.push_back(static_cast<char>(0x80U | (value & 0x3fU)));
    } else {
        output.push_back(static_cast<char>(0xf0U | (value >> 18U)));
        output.push_back(static_cast<char>(0x80U | ((value >> 12U) & 0x3fU)));
        output.push_back(static_cast<char>(0x80U | ((value >> 6U) & 0x3fU)));
        output.push_back(static_cast<char>(0x80U | (value & 0x3fU)));
    }
}

std::string pair_key(std::string_view left, std::string_view right) {
    std::string key;
    key.reserve(left.size() + right.size() + 1U);
    key.append(left);
    key.push_back('\0');
    key.append(right);
    return key;
}

std::array<std::uint32_t, 256> make_byte_to_unicode() {
    std::array<std::uint32_t, 256> result{};
    std::array<bool, 256> used{};
    std::vector<std::uint32_t> bytes;
    std::vector<std::uint32_t> codepoints;
    for (std::uint32_t value = 33; value <= 126; ++value) {
        bytes.push_back(value);
        codepoints.push_back(value);
        used[value] = true;
    }
    for (std::uint32_t value = 161; value <= 172; ++value) {
        bytes.push_back(value);
        codepoints.push_back(value);
        used[value] = true;
    }
    for (std::uint32_t value = 174; value <= 255; ++value) {
        bytes.push_back(value);
        codepoints.push_back(value);
        used[value] = true;
    }
    std::uint32_t extra = 0;
    for (std::uint32_t value = 0; value < 256; ++value) {
        if (used[value]) continue;
        bytes.push_back(value);
        codepoints.push_back(256U + extra++);
    }
    for (std::size_t i = 0; i < bytes.size(); ++i) result[bytes[i]] = codepoints[i];
    return result;
}

std::vector<std::pair<std::size_t, std::size_t>> qwen35_pretokenize(std::string_view text) {
    const auto codepoints = decode_utf8(text);
    std::vector<std::pair<std::size_t, std::size_t>> segments;
    std::size_t position = 0;
    std::size_t token_start = 0;

    const auto emit = [&](std::size_t end, auto& output, std::size_t& start) {
        if (end > start) {
            output.emplace_back(codepoints[start].byte_start, codepoints[end - 1].byte_end);
            start = end;
        }
    };
    const auto flags_at = [&](std::size_t index) -> std::uint8_t {
        return index < codepoints.size() ? codepoints[index].flags : 0U;
    };
    const auto value_at = [&](std::size_t index) -> std::uint32_t {
        return index < codepoints.size() ? codepoints[index].value : 0xffffffffU;
    };

    while (position < codepoints.size()) {
        const auto value = value_at(position);

        if (value == static_cast<std::uint32_t>('\'')
            && position + 1 < codepoints.size()) {
            const auto fold = [](std::uint32_t codepoint) {
                return codepoint >= 'A' && codepoint <= 'Z' ? codepoint + ('a' - 'A') : codepoint;
            };
            const auto next = fold(value_at(position + 1));
            std::size_t contraction_length = 0;
            if (next == 's' || next == 't' || next == 'm' || next == 'd') {
                contraction_length = 2;
            } else if (position + 2 < codepoints.size()) {
                const auto after = fold(value_at(position + 2));
                if ((next == 'r' && after == 'e')
                    || (next == 'v' && after == 'e')
                    || (next == 'l' && after == 'l')) {
                    contraction_length = 3;
                }
            }
            if (contraction_length != 0) {
                position += contraction_length;
                emit(position, segments, token_start);
                continue;
            }
        }

        const auto flags = flags_at(position);
        if (value != '\r' && value != '\n' && (flags & kNumber) == 0U) {
            if ((flags & (kLetter | kMark)) != 0U
                || (flags_at(position + 1) & (kLetter | kMark)) != 0U) {
                ++position;
                while (position < codepoints.size()
                    && (flags_at(position) & (kLetter | kMark)) != 0U) {
                    ++position;
                }
                emit(position, segments, token_start);
                continue;
            }
        }

        if ((flags & kNumber) != 0U) {
            ++position;
            emit(position, segments, token_start);
            continue;
        }

        const auto next_flags = value == ' ' ? flags_at(position + 1) : flags;
        if ((next_flags & (kWhitespace | kWordFlags)) == 0U
            && (value != ' ' || position + 1 < codepoints.size())) {
            if (value == ' ') ++position;
            while (position < codepoints.size()
                && (flags_at(position) & (kWhitespace | kWordFlags)) == 0U) {
                ++position;
            }
            while (position < codepoints.size()
                && (value_at(position) == '\r' || value_at(position) == '\n')) {
                ++position;
            }
            emit(position, segments, token_start);
            continue;
        }

        std::size_t whitespace_count = 0;
        std::size_t last_newline_end = 0;
        while ((flags_at(position + whitespace_count) & kWhitespace) != 0U) {
            const auto current = value_at(position + whitespace_count);
            if (current == '\r' || current == '\n') {
                last_newline_end = position + whitespace_count + 1;
            }
            ++whitespace_count;
        }

        if (last_newline_end != 0) {
            position = last_newline_end;
            emit(position, segments, token_start);
            continue;
        }
        if (whitespace_count > 1 && position + whitespace_count < codepoints.size()) {
            position += whitespace_count - 1;
            emit(position, segments, token_start);
            continue;
        }
        if (whitespace_count > 0) {
            position += whitespace_count;
            emit(position, segments, token_start);
            continue;
        }

        ++position;
        emit(position, segments, token_start);
    }

    return segments;
}

std::string byte_pair_key_from_merge(std::string_view merge) {
    const auto separator = merge.find(' ');
    if (separator == std::string_view::npos || separator == 0 || separator + 1 >= merge.size()) {
        throw GGUFError("Qwen3.5 tokenizer merge entry is not a two-piece BPE merge.");
    }
    return pair_key(merge.substr(0, separator), merge.substr(separator + 1));
}

} // namespace

Qwen35Tokenizer Qwen35Tokenizer::from_gguf(const GGUFFile& file) {
    const auto model = file.get_string("tokenizer.ggml.model");
    const auto pre = file.get_string("tokenizer.ggml.pre");
    if (!model || *model != "gpt2" || !pre || *pre != "qwen35") {
        throw GGUFError("Qwen3.5 tokenizer requires tokenizer.ggml.model='gpt2' and tokenizer.ggml.pre='qwen35'.");
    }

    const auto vocabulary = file.get_string_array("tokenizer.ggml.tokens");
    const auto merges = file.get_string_array("tokenizer.ggml.merges");
    if (!vocabulary || vocabulary->empty() || !merges) {
        throw GGUFError("Qwen3.5 GGUF is missing its BPE vocabulary or merge table.");
    }
    if (vocabulary->size() > std::numeric_limits<std::uint32_t>::max()
        || vocabulary->size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw GGUFError("Qwen3.5 tokenizer vocabulary exceeds supported token ID limits.");
    }

    Qwen35Tokenizer tokenizer;
    tokenizer.vocabulary_ = *vocabulary;
    tokenizer.token_types_.assign(vocabulary->size(), 2);

    if (const auto* token_type_metadata = file.find_metadata("tokenizer.ggml.token_type")) {
        if (!token_type_metadata->is_array() || token_type_metadata->array_element_type != 5) {
            throw GGUFError("tokenizer.ggml.token_type must be an INT32 array.");
        }
        const auto token_types = file.get_signed_array("tokenizer.ggml.token_type");
        if (!token_types || token_types->size() != vocabulary->size()) {
            throw GGUFError("tokenizer.ggml.token_type length must match the vocabulary.");
        }
        for (std::size_t i = 0; i < token_types->size(); ++i) {
            if ((*token_types)[i] < 0 || (*token_types)[i] > 6) {
                throw GGUFError("Qwen3.5 tokenizer contains an unknown token type.");
            }
            tokenizer.token_types_[i] = static_cast<std::int32_t>((*token_types)[i]);
        }
    }

    tokenizer.token_to_id_.reserve(vocabulary->size());
    for (std::size_t i = 0; i < vocabulary->size(); ++i) {
        const auto& token = (*vocabulary)[i];
        if (token.empty()) {
            throw GGUFError("Qwen3.5 tokenizer vocabulary contains an empty token.");
        }
        if (!tokenizer.token_to_id_.emplace(token, static_cast<std::uint32_t>(i)).second) {
            throw GGUFError("Qwen3.5 tokenizer vocabulary contains duplicate token strings.");
        }
        if (tokenizer.token_types_[i] == 3 || tokenizer.token_types_[i] == 4) {
            tokenizer.special_tokens_.push_back({token, static_cast<std::uint32_t>(i)});
        }
    }

    if (tokenizer.special_tokens_.empty()) {
        throw GGUFError("Qwen3.5 tokenizer has no control or user-defined special tokens.");
    }
    std::sort(tokenizer.special_tokens_.begin(), tokenizer.special_tokens_.end(),
        [](const SpecialToken& left, const SpecialToken& right) {
            return left.text.size() > right.text.size();
        });

    tokenizer.merge_ranks_.reserve(merges->size());
    for (std::size_t rank = 0; rank < merges->size(); ++rank) {
        auto key = byte_pair_key_from_merge((*merges)[rank]);
        if (!tokenizer.merge_ranks_.emplace(std::move(key), static_cast<std::uint32_t>(rank)).second) {
            throw GGUFError("Qwen3.5 tokenizer merge table contains a duplicate pair.");
        }
    }

    const auto byte_to_unicode = make_byte_to_unicode();
    tokenizer.unicode_to_byte_.reserve(256);
    for (std::size_t value = 0; value < byte_to_unicode.size(); ++value) {
        std::string symbol;
        append_utf8(symbol, byte_to_unicode[value]);
        tokenizer.byte_symbols_[value] = std::move(symbol);
        tokenizer.unicode_to_byte_.emplace(byte_to_unicode[value], static_cast<std::uint8_t>(value));
    }

    for (const auto& symbol : tokenizer.byte_symbols_) {
        if (tokenizer.token_to_id_.find(symbol) == tokenizer.token_to_id_.end()) {
            throw GGUFError("Qwen3.5 tokenizer vocabulary is missing a required byte-level base token.");
        }
    }

    const auto read_optional_id = [&](std::string_view key) -> std::optional<std::uint32_t> {
        const auto value = file.get_unsigned(key);
        if (!value) return std::nullopt;
        if (*value >= tokenizer.vocabulary_.size()) {
            throw GGUFError(std::string(key) + " points outside the tokenizer vocabulary.");
        }
        return static_cast<std::uint32_t>(*value);
    };
    tokenizer.bos_token_id_ = read_optional_id("tokenizer.ggml.bos_token_id");
    tokenizer.eos_token_id_ = read_optional_id("tokenizer.ggml.eos_token_id");
    if (const auto add_bos = file.get_boolean("tokenizer.ggml.add_bos_token")) {
        tokenizer.add_bos_token_ = *add_bos;
    }
    if (tokenizer.add_bos_token_ && !tokenizer.bos_token_id_) {
        throw GGUFError("Tokenizer metadata requests automatic BOS insertion but has no BOS token ID.");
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
    const auto is_id = [&](std::string_view spelling) {
        const auto found = token_to_id_.find(std::string(spelling));
        return found != token_to_id_.end() && found->second == token;
    };
    return is_id("<|im_end|>") || is_id("<|fim_suffix|>") || is_id("<|endoftext|>");
}

std::string Qwen35Tokenizer::format_user_prompt(std::string_view prompt) const {
    const Qwen35ChatMessage message{"user", std::string(prompt)};
    return format_messages(std::span<const Qwen35ChatMessage>(&message, 1));
}

std::string Qwen35Tokenizer::format_messages(
    std::span<const Qwen35ChatMessage> messages) const {
    if (!token_id("<|im_start|>") || !token_id("<|im_end|>")) {
        throw GGUFError("Qwen3.5 chat tokenizer is missing its im_start/im_end control tokens.");
    }
    if (messages.empty()) {
        throw std::invalid_argument("At least one chat message is required.");
    }
    std::size_t reserve_size = 32;
    for (const auto& message : messages) {
        if (message.role != "system" && message.role != "user" && message.role != "assistant") {
            throw std::invalid_argument("Only system, user and assistant chat roles are supported.");
        }
        if (message.content.size() > std::string{}.max_size() - reserve_size - 64U) {
            throw std::length_error("Chat prompt is too large to format.");
        }
        reserve_size += message.content.size() + message.role.size() + 32U;
    }

    std::string formatted;
    formatted.reserve(reserve_size);
    bool has_user = false;
    for (const auto& message : messages) {
        formatted += "<|im_start|>";
        formatted += message.role;
        formatted += "\n";
        formatted += message.content;
        formatted += "<|im_end|>\n";
        has_user = has_user || message.role == "user";
    }
    if (!has_user) {
        throw std::invalid_argument("Chat prompt must contain at least one user message.");
    }
    // Match the published Qwen3.5 GGUF chat template: begin an explicit
    // empty thinking block so the model starts its user-facing answer.
    formatted += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    return formatted;
}

std::vector<std::uint32_t> Qwen35Tokenizer::encode_normal(std::string_view text) const {
    std::vector<std::uint32_t> result;
    for (const auto& [byte_start, byte_end] : qwen35_pretokenize(text)) {
        std::vector<std::string> symbols;
        symbols.reserve(byte_end - byte_start);
        for (std::size_t i = byte_start; i < byte_end; ++i) {
            symbols.push_back(byte_symbols_[static_cast<std::uint8_t>(text[i])]);
        }

        while (symbols.size() > 1) {
            std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
            std::string best_left;
            std::string best_right;
            for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
                const auto found = merge_ranks_.find(pair_key(symbols[i], symbols[i + 1]));
                if (found != merge_ranks_.end() && found->second < best_rank) {
                    best_rank = found->second;
                    best_left = symbols[i];
                    best_right = symbols[i + 1];
                }
            }
            if (best_rank == std::numeric_limits<std::uint32_t>::max()) break;

            std::vector<std::string> merged;
            merged.reserve(symbols.size());
            for (std::size_t i = 0; i < symbols.size();) {
                if (i + 1 < symbols.size()
                    && symbols[i] == best_left && symbols[i + 1] == best_right) {
                    merged.push_back(symbols[i] + symbols[i + 1]);
                    i += 2;
                } else {
                    merged.push_back(std::move(symbols[i]));
                    ++i;
                }
            }
            symbols = std::move(merged);
        }

        for (const auto& symbol : symbols) {
            const auto found = token_to_id_.find(symbol);
            if (found == token_to_id_.end()) {
                throw GGUFError("Qwen3.5 tokenizer produced a BPE piece missing from the vocabulary.");
            }
            result.push_back(found->second);
        }
    }
    return result;
}

std::vector<std::uint32_t> Qwen35Tokenizer::encode(
    std::string_view text, bool add_bos, bool parse_special_tokens) const {
    std::vector<std::uint32_t> result;
    if (add_bos) {
        if (!bos_token_id_) throw GGUFError("BOS insertion requested but the tokenizer has no BOS token.");
        result.push_back(*bos_token_id_);
    }

    if (!parse_special_tokens) {
        auto normal = encode_normal(text);
        result.insert(result.end(), normal.begin(), normal.end());
        return result;
    }

    std::size_t position = 0;
    while (position < text.size()) {
        std::size_t best_position = std::string_view::npos;
        const SpecialToken* best_token = nullptr;
        for (const auto& special : special_tokens_) {
            const auto found = text.find(special.text, position);
            if (found == std::string_view::npos) continue;
            if (found < best_position
                || (found == best_position && best_token
                    && special.text.size() > best_token->text.size())) {
                best_position = found;
                best_token = &special;
            }
        }
        if (!best_token) {
            auto normal = encode_normal(text.substr(position));
            result.insert(result.end(), normal.begin(), normal.end());
            break;
        }
        if (best_position > position) {
            auto normal = encode_normal(text.substr(position, best_position - position));
            result.insert(result.end(), normal.begin(), normal.end());
        }
        result.push_back(best_token->id);
        position = best_position + best_token->text.size();
    }
    return result;
}

std::string Qwen35Tokenizer::decode(
    const std::vector<std::uint32_t>& tokens, bool skip_special_tokens) const {
    std::string output;
    for (const auto token_id : tokens) {
        if (token_id >= vocabulary_.size()) {
            throw std::out_of_range("Tokenizer decode received an out-of-range token ID.");
        }
        const auto& token = vocabulary_[token_id];
        const auto token_type = token_types_[token_id];
        if (token_type == 3 || token_type == 4) {
            if (!skip_special_tokens) output += token;
            continue;
        }
        if (token_type == 6 && token.size() == 6 && token.starts_with("<0x") && token.back() == '>') {
            unsigned value = 0;
            for (std::size_t i = 3; i < 5; ++i) {
                const char c = token[i];
                const unsigned digit = c >= '0' && c <= '9' ? static_cast<unsigned>(c - '0')
                    : c >= 'a' && c <= 'f' ? static_cast<unsigned>(c - 'a' + 10)
                    : c >= 'A' && c <= 'F' ? static_cast<unsigned>(c - 'A' + 10) : 16U;
                if (digit > 15U) throw GGUFError("Invalid tokenizer byte-fallback token.");
                value = value * 16U + digit;
            }
            output.push_back(static_cast<char>(value));
            continue;
        }

        const auto codepoints = decode_utf8(token);
        for (const auto& codepoint : codepoints) {
            const auto byte = unicode_to_byte_.find(codepoint.value);
            if (byte == unicode_to_byte_.end()) {
                throw GGUFError("Tokenizer vocabulary contains a token outside the GPT-2 byte alphabet.");
            }
            output.push_back(static_cast<char>(byte->second));
        }
    }
    return output;
}

} // namespace inference
