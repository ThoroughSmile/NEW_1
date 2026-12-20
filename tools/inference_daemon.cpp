#include "inference/cpu/qwen35_executor.hpp"
#include "inference/cpu/sampling.hpp"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::string_view kBase64 =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string encode_base64(std::string_view input) {
    std::string output;
    output.reserve(((input.size() + 2U) / 3U) * 4U);
    std::uint32_t accumulator = 0;
    unsigned bits = 0;
    for (const unsigned char byte : input) {
        accumulator = (accumulator << 8U) | byte;
        bits += 8U;
        while (bits >= 6U) {
            bits -= 6U;
            output.push_back(kBase64[(accumulator >> bits) & 0x3fU]);
        }
    }
    if (bits != 0U) output.push_back(kBase64[(accumulator << (6U - bits)) & 0x3fU]);
    while ((output.size() % 4U) != 0U) output.push_back('=');
    return output;
}

std::string decode_base64(std::string_view input) {
    std::string output;
    output.reserve(input.size() * 3U / 4U);
    std::uint32_t accumulator = 0;
    unsigned bits = 0;
    bool padding = false;
    for (const char character : input) {
        if (character == '=') {
            padding = true;
            continue;
        }
        if (padding) throw std::invalid_argument("Invalid base64 padding in daemon request.");
        const auto value = kBase64.find(character);
        if (value == std::string_view::npos) {
            throw std::invalid_argument("Invalid base64 character in daemon request.");
        }
        accumulator = (accumulator << 6U) | static_cast<std::uint32_t>(value);
        bits += 6U;
        if (bits >= 8U) {
            bits -= 8U;
            output.push_back(static_cast<char>((accumulator >> bits) & 0xffU));
        }
    }
    return output;
}

template <typename T>
bool parse_integer(std::string_view value, T& output) {
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), output);
    return error == std::errc{} && end == value.data() + value.size();
}

float parse_float(std::string_view value) {
    std::string owned(value);
    std::size_t consumed = 0;
    const float parsed = std::stof(owned, &consumed);
    if (consumed != owned.size() || !std::isfinite(parsed)) {
        throw std::invalid_argument("Invalid finite floating-point daemon parameter.");
    }
    return parsed;
}

std::vector<std::string_view> split_tabs(std::string_view line) {
    std::vector<std::string_view> fields;
    std::size_t start = 0;
    for (;;) {
        const auto separator = line.find('\t', start);
        if (separator == std::string_view::npos) {
            fields.push_back(line.substr(start));
            break;
        }
        fields.push_back(line.substr(start, separator - start));
        start = separator + 1U;
    }
    return fields;
}

std::string error_record(std::string_view message) {
    return "ERROR\t" + encode_base64(message) + "\n";
}

void process_request(
    inference::Qwen35Model& model,
    std::size_t max_context,
    const std::vector<std::string>& request_lines) {
    if (request_lines.empty()) throw std::invalid_argument("Daemon request contained no messages.");

    const auto fields = split_tabs(request_lines.front());
    if (fields.size() != 6 || fields[0] != "BEGIN") {
        throw std::invalid_argument("Daemon request must begin with BEGIN and five parameters.");
    }

    std::size_t max_new_tokens = 0;
    std::size_t top_k = 0;
    std::uint64_t seed = 0;
    if (!parse_integer(fields[1], max_new_tokens)
        || !parse_integer(fields[4], top_k)
        || !parse_integer(fields[5], seed)
        || max_new_tokens == 0 || max_new_tokens > max_context) {
        throw std::invalid_argument("Daemon generation limits or seed are invalid.");
    }
    const inference::SamplingConfig sampling{
        parse_float(fields[2]), parse_float(fields[3]), top_k
    };

    std::vector<inference::Qwen35ChatMessage> messages;
    for (std::size_t i = 1; i < request_lines.size(); ++i) {
        const auto message = split_tabs(request_lines[i]);
        if (message.size() != 3 || message[0] != "MSG") {
            throw std::invalid_argument("Daemon request message record is malformed.");
        }
        messages.push_back({std::string(message[1]), decode_base64(message[2])});
    }
    if (messages.empty()) throw std::invalid_argument("Daemon request contained no chat messages.");

    inference::Qwen35ExecutionContext context(model, max_context);
    const auto formatted = model.tokenizer().format_messages(messages);
    const auto prompt_tokens = model.tokenizer().encode(
        formatted, model.tokenizer().metadata_adds_bos(), true);
    if (prompt_tokens.empty()) throw std::runtime_error("Chat prompt tokenized to an empty sequence.");
    if (max_new_tokens > max_context
        || prompt_tokens.size() > max_context - max_new_tokens) {
        throw std::length_error("Prompt plus requested completion exceeds the daemon context limit.");
    }

    std::vector<float> logits;
    for (const auto token : prompt_tokens) logits = context.forward_token(token);

    std::mt19937_64 random(seed);
    std::size_t generated = 0;
    std::string finish_reason = "length";
    for (; generated < max_new_tokens;) {
        const auto next = inference::sample_logits_f32(logits, sampling, random);
        ++generated;
        if (model.tokenizer().is_end_of_turn(next)) {
            finish_reason = "stop";
            break;
        }

        const auto decoded = model.tokenizer().decode(
            std::vector<std::uint32_t>{next}, true);
        if (!decoded.empty()) {
            std::cout << "CHUNK\t" << encode_base64(decoded) << '\n' << std::flush;
        }
        if (generated >= max_new_tokens) {
            finish_reason = "length";
            break;
        }
        logits = context.forward_token(next);
    }

    std::cout << "DONE\t" << finish_reason << '\t' << generated << '\t'
              << prompt_tokens.size() << '\n' << std::flush;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: inference_daemon <model.gguf> [max_context=4096]\n";
        return 2;
    }

    std::size_t max_context = 4096;
    if (argc == 3 && (!parse_integer(std::string_view(argv[2]), max_context)
                      || max_context == 0 || max_context > 262144)) {
        std::cerr << "max_context must be between 1 and 262144.\n";
        return 2;
    }

    try {
        auto model = inference::Qwen35Model::load(argv[1]);
        if (max_context > model->config().context_length) {
            throw std::invalid_argument("Requested daemon context exceeds model metadata context length.");
        }
        std::cout << "READY\n" << std::flush;

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            try {
                auto first = split_tabs(line);
                if (first.size() != 6 || first[0] != "BEGIN") {
                    throw std::invalid_argument("Expected BEGIN record.");
                }

                std::vector<std::string> records;
                records.push_back(std::move(line));
                bool ended = false;
                while (std::getline(std::cin, line)) {
                    if (line == "END") {
                        ended = true;
                        break;
                    }
                    if (line.size() > 2U * 1024U * 1024U) {
                        throw std::length_error("Daemon request line exceeds the 2 MiB limit.");
                    }
                    records.push_back(line);
                }
                if (!ended) throw std::invalid_argument("Daemon input closed before END record.");

                try {
                    process_request(*model, max_context, records);
                } catch (const std::exception& error) {
                    std::cout << error_record(error.what()) << std::flush;
                }
            } catch (const std::exception& error) {
                std::cout << error_record(error.what()) << std::flush;
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Inference daemon startup failed: " << error.what() << '\n';
        return 1;
    }
}
