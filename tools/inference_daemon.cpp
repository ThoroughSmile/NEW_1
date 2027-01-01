#include "inference/cpu/qwen35_executor.hpp"
#include "inference/model/qwen35_model.hpp"
#include "inference/cpu/sampling.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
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
    inference::Qwen35ExecutionContext& execution,
    std::size_t max_context,
    const std::vector<std::string>& request_lines) {
    if (request_lines.empty()) throw std::invalid_argument("Daemon request contained no messages.");

    const auto fields = split_tabs(request_lines.front());
    if (fields.size() != 8 || fields[0] != "BEGIN") {
        throw std::invalid_argument("Daemon request must begin with BEGIN and seven generation parameters.");
    }

    std::size_t max_new_tokens = 0;
    std::size_t top_k = 0;
    std::uint64_t seed = 0;
    if (!parse_integer(fields[1], max_new_tokens)
        || !parse_integer(fields[4], top_k)
        || !parse_integer(fields[5], seed)
        || max_new_tokens == 0) {
        throw std::invalid_argument("Daemon generation limits or seed are invalid.");
    }
    const inference::SamplingConfig sampling{
        parse_float(fields[2]), parse_float(fields[3]), top_k
    };
    const float presence_penalty = parse_float(fields[6]);
    const float repetition_penalty = parse_float(fields[7]);
    if (presence_penalty < 0.0F || presence_penalty > 2.0F
        || repetition_penalty < 1.0F || repetition_penalty > 2.0F) {
        throw std::invalid_argument("Presence penalty must be 0..2 and repetition penalty must be 1..2.");
    }

    std::vector<inference::Qwen35ChatMessage> messages;
    for (std::size_t i = 1; i < request_lines.size(); ++i) {
        const auto message = split_tabs(request_lines[i]);
        if (message.size() != 3 || message[0] != "MSG") {
            throw std::invalid_argument("Daemon request message record is malformed.");
        }
        messages.push_back({std::string(message[1]), decode_base64(message[2])});
    }
    if (messages.empty()) throw std::invalid_argument("Daemon request contained no chat messages.");

    // When a conversation exceeds the context window, discard complete oldest
    // turns only. Keep leading system instructions and the newest user question.
    auto context_messages = messages;
    std::string formatted;
    std::vector<std::uint32_t> prompt_tokens;
    for (;;) {
        formatted = model.tokenizer().format_messages(context_messages);
        prompt_tokens = model.tokenizer().encode(
            formatted, model.tokenizer().metadata_adds_bos(), true);
        if (prompt_tokens.empty()) {
            throw std::runtime_error("Chat prompt tokenized to an empty sequence.");
        }
        if (prompt_tokens.size() <= max_context) break;

        const auto first_user = std::find_if(
            context_messages.begin(), context_messages.end(),
            [](const inference::Qwen35ChatMessage& message) {
                return message.role == "user";
            });
        if (first_user == context_messages.end()) {
            throw std::length_error(
                "The conversation instructions exceed the daemon context limit.");
        }
        const auto next_user = std::find_if(
            first_user + 1, context_messages.end(),
            [](const inference::Qwen35ChatMessage& message) {
                return message.role == "user";
            });
        if (next_user == context_messages.end()) {
            throw std::length_error(
                "The latest user turn and system instructions exceed the configured context window.");
        }
        context_messages.erase(first_user, next_user);
    }
    if (prompt_tokens.size() > max_context) {
        throw std::length_error("The formatted conversation exceeds the daemon context limit.");
    }
    // The last generated token is not forwarded into another model step, so it
    // does not require a KV-cache slot. Keep the full prompt and clamp only
    // the requested completion to the actual remaining context.
    const std::size_t context_generation_limit =
        max_context - prompt_tokens.size() + 1U;
    const std::size_t effective_max_new_tokens =
        std::min(max_new_tokens, context_generation_limit);
    if (effective_max_new_tokens == 0U) {
        throw std::length_error("No context space remains for a generated response.");
    }

    const auto vocabulary = static_cast<std::size_t>(model.tokenizer().vocabulary_size());
    if (vocabulary == 0U) throw std::runtime_error("The GGUF tokenizer declares an empty vocabulary.");
    std::vector<std::uint8_t> repetition_history(vocabulary, 0U);
    std::vector<std::uint8_t> generated_history(vocabulary, 0U);
    for (const auto token : prompt_tokens) {
        if (token >= vocabulary) throw std::runtime_error("The prompt tokenizer emitted an out-of-range token ID.");
        repetition_history[token] = 1U;
    }

    std::vector<std::uint32_t> stop_ids;
    const auto add_stop_id = [&](std::uint32_t token) {
        if (std::find(stop_ids.begin(), stop_ids.end(), token) == stop_ids.end()) stop_ids.push_back(token);
    };
    if (const auto eos = model.tokenizer().eos_token_id()) add_stop_id(*eos);
    for (const auto stop_text : {"<|im_end|>", "<|endoftext|>"}) {
        if (const auto id = model.tokenizer().token_id(stop_text)) add_stop_id(*id);
    }

    using Clock = std::chrono::steady_clock;
    const auto request_started = Clock::now();
    execution.reset();
    auto logits = execution.forward_tokens(prompt_tokens);
    const auto prefill_finished = Clock::now();
    std::cout << "PREFILL_DONE\n" << std::flush;

    std::mt19937_64 random(seed);
    std::string visible_output;
    std::size_t generated_tokens = 0U;
    bool stopped = false;
    for (; generated_tokens < effective_max_new_tokens; ) {
        if (logits.size() != vocabulary) throw std::runtime_error("The GGUF output projection returned an unexpected vocabulary size.");
        for (std::size_t token = 0; token < vocabulary; ++token) {
            float& value = logits[token];
            if (repetition_history[token] != 0U && repetition_penalty != 1.0F)
                value = value < 0.0F ? value * repetition_penalty : value / repetition_penalty;
            if (generated_history[token] != 0U && presence_penalty != 0.0F)
                value -= presence_penalty;
        }
        const std::uint32_t token = inference::sample_logits_f32(logits, sampling, random);
        if (token >= vocabulary) throw std::runtime_error("The sampler emitted an out-of-range token ID.");
        ++generated_tokens;
        if (std::find(stop_ids.begin(), stop_ids.end(), token) != stop_ids.end()) {
            stopped = true;
            break;
        }
        repetition_history[token] = 1U;
        generated_history[token] = 1U;
        const std::string piece = model.tokenizer().decode(std::vector<std::uint32_t>{token}, true);
        if (!piece.empty()) {
            visible_output += piece;
            std::cout << "CHUNK\t" << encode_base64(piece) << '\n' << std::flush;
        }
        if (generated_tokens < effective_max_new_tokens) logits = execution.forward_token(token);
    }

    if (visible_output.find_first_not_of(" \t\r\n") == std::string::npos)
        throw std::runtime_error("The selected GGUF generated tokens but produced no visible assistant text.");
    const auto request_finished = Clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(prefill_finished - request_started).count();
    const double decode_ms = std::chrono::duration<double, std::milli>(request_finished - prefill_finished).count();
    std::cout << "DONE\t" << (stopped ? "stop" : "length") << '\t' << generated_tokens
              << '\t' << prompt_tokens.size() << '\t' << prefill_ms << '\t' << decode_ms << '\n' << std::flush;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: inference_daemon <model.gguf> [max_context=4096]\n";
        return 2;
    }
    std::size_t max_context = 4096;
    if (argc == 3 && (!parse_integer(std::string_view(argv[2]), max_context)
        || max_context < 256U || max_context > 32768U)) {
        std::cerr << "max_context must be between 256 and 32768.\n";
        return 2;
    }
    try {
        // Load and execute the selected GGUF itself.
        auto model = inference::Qwen35Model::load(argv[1]);
        if (max_context > model->config().context_length)
            throw std::invalid_argument("Requested daemon context exceeds the selected GGUF model context length.");
        inference::Qwen35ExecutionContext execution(*model, max_context);
        std::cout << "READY\n" << std::flush;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            try {
                auto first = split_tabs(line);
                if (first.size() != 8 || first[0] != "BEGIN") throw std::invalid_argument("Expected BEGIN record.");
                std::vector<std::string> records;
                records.push_back(std::move(line));
                bool ended = false;
                while (std::getline(std::cin, line)) {
                    if (line == "END") { ended = true; break; }
                    if (line.size() > 2U * 1024U * 1024U) throw std::length_error("Daemon request line exceeds the 2 MiB limit.");
                    records.push_back(line);
                }
                if (!ended) throw std::invalid_argument("Daemon input closed before END record.");
                try { process_request(*model, execution, max_context, records); }
                catch (const std::exception& error) { std::cout << error_record(error.what()) << std::flush; }
            } catch (const std::exception& error) { std::cout << error_record(error.what()) << std::flush; }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Inference daemon startup failed: " << error.what() << '\n';
        return 1;
    }
}
