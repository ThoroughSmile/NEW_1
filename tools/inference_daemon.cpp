#include "inference/cpu/llama_cpp_runtime.hpp"
#include "inference/cpu/native_q4_runtime.hpp"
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
    inference::LlamaCppModel* upstream_model,
    inference::NativeQ4Runtime* native_q4_model,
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

    if (native_q4_model) {
        std::vector<std::uint32_t> stop_ids;
        const auto add_stop_id = [&](std::uint32_t token) {
            if (std::find(stop_ids.begin(), stop_ids.end(), token) == stop_ids.end()) {
                stop_ids.push_back(token);
            }
        };
        if (const auto eos = model.tokenizer().eos_token_id()) add_stop_id(*eos);
        for (const auto token_text : {"<|im_end|>", "<|endoftext|>"}) {
            if (const auto id = model.tokenizer().token_id(token_text)) add_stop_id(*id);
        }
        inference::NativeQ4SamplingOptions native_sampling;
        native_sampling.temperature = sampling.temperature;
        native_sampling.top_p = sampling.top_p;
        native_sampling.top_k = static_cast<int>(std::min<std::size_t>(
            top_k, static_cast<std::size_t>(model.tokenizer().vocabulary_size())));
        native_sampling.presence_penalty = presence_penalty;
        native_sampling.repetition_penalty = repetition_penalty;

        using Clock = std::chrono::steady_clock;
        const auto request_started = Clock::now();
        Clock::time_point prefill_finished{};
        bool prefill_reported = false;
        std::string visible_output;
        std::vector<std::uint32_t> diagnostic_token_ids;
        const auto native_result = native_q4_model->generate(
            prompt_tokens, effective_max_new_tokens, native_sampling, seed, stop_ids, {},
            [&](std::uint32_t token) {
                if (diagnostic_token_ids.size() < 32U) diagnostic_token_ids.push_back(token);
                const auto decoded = model.tokenizer().decode(
                    std::vector<std::uint32_t>{token}, true);
                if (!decoded.empty()) {
                    visible_output += decoded;
                    std::cout << "CHUNK\t" << encode_base64(decoded) << '\n' << std::flush;
                }
            },
            [&]() {
                if (prefill_reported) return;
                prefill_finished = Clock::now();
                prefill_reported = true;
                std::cout << "PREFILL_DONE\n" << std::flush;
            });
        const auto request_finished = Clock::now();
        if (!prefill_reported) {
            throw std::runtime_error("Native Q4 completed without reporting its prompt-processing boundary.");
        }
        if (visible_output.find_first_not_of(" \t\r\n") == std::string::npos) {
            std::cerr << "NATIVE_Q4_EMPTY_VISIBLE_OUTPUT generated=" << native_result.generated_tokens
                      << " prompt=" << prompt_tokens.size() << " first_token_ids/types=";
            for (std::size_t i = 0; i < diagnostic_token_ids.size(); ++i) {
                if (i) std::cerr << ',';
                const auto token = diagnostic_token_ids[i];
                const auto type = model.tokenizer().token_type(token);
                std::cerr << token << '/' << (type ? *type : -1);
            }
            std::cerr << '\n';
            throw std::runtime_error(
                "Native Q4 generated tokens but decoded no visible text; token IDs and GGUF token types were written to the runtime log.");
        }
        // CpuEngine withholds sampled stop IDs from output_tokens while still
        // counting them in generated_tokens, including EOS at the output limit.
        const std::string finish_reason =
            native_result.generated_tokens > native_result.output_tokens.size()
                ? "stop" : "length";
        const double prefill_ms = std::chrono::duration<double, std::milli>(
            prefill_finished - request_started).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(
            request_finished - prefill_finished).count();
        std::cout << "DONE\t" << finish_reason << '\t'
                  << native_result.generated_tokens << '\t'
                  << prompt_tokens.size() << '\t'
                  << prefill_ms << '\t' << decode_ms << '\n' << std::flush;
        return;
    }
    if (upstream_model == nullptr) {
        throw std::logic_error("The selected daemon backend has no loaded execution model.");
    }
    using Clock = std::chrono::steady_clock;
    inference::LlamaCppExecutionContext context(*upstream_model, max_context);
    const auto request_started = Clock::now();
    std::span<const float> logits = context.forward_tokens_view(prompt_tokens);
    const auto prefill_finished = Clock::now();
    std::cout << "PREFILL_DONE\n" << std::flush;

    std::mt19937_64 random(seed);
    std::size_t generated = 0;
    std::string visible_output;
    std::vector<std::uint32_t> diagnostic_token_ids;
    std::string finish_reason = "length";
    for (; generated < effective_max_new_tokens;) {
        const auto next = inference::sample_logits_f32(logits, sampling, random);
        ++generated;
        if (model.tokenizer().is_end_of_turn(next)) {
            finish_reason = "stop";
            break;
        }

        if (diagnostic_token_ids.size() < 32U) diagnostic_token_ids.push_back(next);
        const auto decoded = model.tokenizer().decode(
            std::vector<std::uint32_t>{next}, true);
        if (!decoded.empty()) {
            visible_output += decoded;
            std::cout << "CHUNK\t" << encode_base64(decoded) << '\n' << std::flush;
        }
        if (generated >= effective_max_new_tokens) {
            finish_reason = "length";
            break;
        }
        logits = context.forward_token_view(next);
    }

    const auto request_finished = Clock::now();
    if (visible_output.find_first_not_of(" \t\r\n") == std::string::npos) {
        std::cerr << "LLAMA_CPP_EMPTY_VISIBLE_OUTPUT generated=" << generated
                  << " prompt=" << prompt_tokens.size() << " first_token_ids/types=";
        for (std::size_t i = 0; i < diagnostic_token_ids.size(); ++i) {
            if (i) std::cerr << ',';
            const auto token = diagnostic_token_ids[i];
            const auto type = model.tokenizer().token_type(token);
            std::cerr << token << '/' << (type ? *type : -1);
        }
        std::cerr << '\n';
        throw std::runtime_error("Inference generated tokens but decoded no visible text.");
    }
    const double prefill_ms = std::chrono::duration<double, std::milli>(
        prefill_finished - request_started).count();
    const double decode_ms = std::chrono::duration<double, std::milli>(
        request_finished - prefill_finished).count();
    std::cout << "DONE\t" << finish_reason << '\t' << generated << '\t'
              << prompt_tokens.size() << '\t' << prefill_ms << '\t'
              << decode_ms << '\n' << std::flush;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: inference_daemon <model.gguf> [max_context=4096] [--native-q4-model-dir DIR --native-q4-weights FILE] [--threads N]\n";
        return 2;
    }

    std::size_t max_context = 4096;
    std::size_t cpu_threads = 4;
    std::string native_model_directory;
    std::string native_weights_path;
    int argument = 2;
    if (argument < argc && std::string_view(argv[argument]).rfind("--", 0) != 0) {
        if (!parse_integer(std::string_view(argv[argument]), max_context)
            || max_context == 0 || max_context > 262144) {
            std::cerr << "max_context must be between 1 and 262144.\n";
            return 2;
        }
        ++argument;
    }
    while (argument < argc) {
        const std::string_view option(argv[argument++]);
        if (argument >= argc) {
            std::cerr << "Missing value for daemon option " << option << ".\n";
            return 2;
        }
        const std::string value(argv[argument++]);
        if (option == "--native-q4-model-dir") native_model_directory = value;
        else if (option == "--native-q4-weights") native_weights_path = value;
        else if (option == "--threads") {
            if (!parse_integer(std::string_view(value), cpu_threads) || cpu_threads == 0 || cpu_threads > 64) {
                std::cerr << "--threads must be between 1 and 64.\n";
                return 2;
            }
        } else {
            std::cerr << "Unknown daemon option " << option << ".\n";
            return 2;
        }
    }
    if (native_model_directory.empty() != native_weights_path.empty()) {
        std::cerr << "Native Q4 requires both --native-q4-model-dir and --native-q4-weights.\n";
        return 2;
    }

    try {
        auto model = inference::Qwen35Model::load_metadata(argv[1]);
        std::unique_ptr<inference::LlamaCppModel> upstream_model;
        std::unique_ptr<inference::NativeQ4Runtime> native_q4_model;
        if (!native_model_directory.empty()) {
            native_q4_model = inference::NativeQ4Runtime::load(
                native_model_directory, native_weights_path, cpu_threads, max_context);
            std::string tokenizer_diagnostic;
            if (!native_q4_model->tokenizer_matches(model->tokenizer(), &tokenizer_diagnostic)) {
                throw std::invalid_argument(
                    "Native Q4 and GGUF token ID-to-token mappings do not match exactly: "
                    + tokenizer_diagnostic);
            }
        } else {
            upstream_model = inference::LlamaCppModel::load(argv[1]);
        }
        if (max_context > model->config().context_length) {
            throw std::invalid_argument("Requested daemon context exceeds model metadata context length.");
        }
        std::cout << "READY\n" << std::flush;

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            try {
                auto first = split_tabs(line);
                if (first.size() != 8 || first[0] != "BEGIN") {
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
                    process_request(*model, upstream_model.get(), native_q4_model.get(), max_context, records);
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
