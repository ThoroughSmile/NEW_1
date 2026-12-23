#include "llama.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

bool parse_size(std::string_view text, std::size_t& value) {
    std::uint64_t parsed = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (error != std::errc{} || end != text.data() + text.size()
        || parsed == 0 || parsed > std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    value = static_cast<std::size_t>(parsed);
    return true;
}

std::vector<llama_token> load_token_ids(const char* path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open prompt token-ID file.");
    std::ostringstream buffer;
    buffer << file.rdbuf();
    std::string content = buffer.str();
    for (char& ch : content) {
        if (ch == ',' || ch == ';') ch = ' ';
    }

    std::istringstream input(content);
    std::vector<llama_token> tokens;
    std::string item;
    while (input >> item) {
        std::int64_t parsed = 0;
        const auto [end, error] = std::from_chars(item.data(), item.data() + item.size(), parsed);
        if (error != std::errc{} || end != item.data() + item.size()
            || parsed < 0 || parsed > std::numeric_limits<llama_token>::max()) {
            throw std::runtime_error("Prompt token-ID file contains an invalid token.");
        }
        tokens.push_back(static_cast<llama_token>(parsed));
    }
    if (tokens.empty()) throw std::runtime_error("Prompt token-ID file is empty.");
    return tokens;
}

double elapsed_ms(Clock::time_point start, Clock::time_point finish) {
    return std::chrono::duration<double, std::milli>(finish - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2U];
}

void clear_state(llama_context* context) {
    llama_kv_cache_clear(context);
}

void evaluate_prompt(
    llama_context* context,
    llama_batch& batch,
    const std::vector<llama_token>& tokens) {
    batch.n_tokens = static_cast<std::int32_t>(tokens.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        batch.token[index] = tokens[index];
        batch.pos[index] = static_cast<llama_pos>(index);
        batch.n_seq_id[index] = 1;
        batch.seq_id[index][0] = 0;
        batch.logits[index] = static_cast<std::int8_t>(index + 1U == tokens.size());
    }
    if (llama_decode(context, batch) != 0) {
        throw std::runtime_error("ik_llama.cpp failed to evaluate the matched prompt.");
    }
    llama_synchronize(context);
}

double measure_prefill(
    llama_context* context,
    llama_batch& batch,
    const std::vector<llama_token>& tokens) {
    clear_state(context);
    const auto start = Clock::now();
    evaluate_prompt(context, batch, tokens);
    return elapsed_ms(start, Clock::now());
}

double measure_decode(
    llama_context* context,
    llama_batch& batch,
    const std::vector<llama_token>& tokens,
    std::size_t steps) {
    clear_state(context);
    evaluate_prompt(context, batch, tokens);

    const auto start = Clock::now();
    for (std::size_t index = 0; index < steps; ++index) {
        batch.n_tokens = 1;
        batch.token[0] = tokens[index % tokens.size()];
        batch.pos[0] = static_cast<llama_pos>(tokens.size() + index);
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        if (llama_decode(context, batch) != 0) {
            throw std::runtime_error("ik_llama.cpp failed during a decode step.");
        }
        llama_synchronize(context);
    }
    return elapsed_ms(start, Clock::now());
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "Usage: inference-ik-matched-bench model.gguf token_ids.txt threads steps repetitions\n";
        return 2;
    }

    std::size_t thread_count = 0;
    std::size_t generation_steps = 0;
    std::size_t repetitions = 0;
    if (!parse_size(argv[3], thread_count) || thread_count > 64
        || !parse_size(argv[4], generation_steps) || generation_steps > 4096
        || !parse_size(argv[5], repetitions) || repetitions < 3 || repetitions > 20) {
        std::cerr << "Invalid benchmark parameters.\n";
        return 2;
    }

    llama_model* model = nullptr;
    llama_context* context = nullptr;
    llama_batch batch{};
    bool backend_initialized = false;
    bool batch_initialized = false;

    try {
        const auto tokens = load_token_ids(argv[2]);
        if (tokens.size() + generation_steps > 4096) {
            throw std::runtime_error("Matched prompt plus decode steps exceeds the 4096-token test context.");
        }

        llama_backend_init();
        backend_initialized = true;

        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = 0;
        model = llama_model_load_from_file(argv[1], model_params);
        if (!model) throw std::runtime_error("ik_llama.cpp could not load the Qwen3.5 GGUF.");

        const auto* vocab = llama_model_get_vocab(model);
        for (const auto token : tokens) {
            if (token < 0 || token >= llama_vocab_n_tokens(vocab)) {
                throw std::runtime_error("Matched prompt token ID is outside the ik_llama.cpp vocabulary.");
            }
        }

        auto context_params = llama_context_default_params();
        context_params.n_ctx = 4096;
        context_params.n_batch = 2048;
        context_params.n_ubatch = 512;
        context_params.n_threads = static_cast<std::uint32_t>(thread_count);
        context_params.n_threads_batch = static_cast<std::uint32_t>(thread_count);
        context = llama_init_from_model(model, context_params);
        if (!context) throw std::runtime_error("ik_llama.cpp context creation failed.");

        batch = llama_batch_init(static_cast<std::int32_t>(tokens.size()), 0, 1);
        if (!batch.token || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits) {
            throw std::runtime_error("ik_llama.cpp batch allocation failed.");
        }
        batch_initialized = true;

        // One warmup for each phase, matching the custom-engine and llama.cpp tests.
        (void)measure_prefill(context, batch, tokens);
        (void)measure_decode(context, batch, tokens, generation_steps);

        std::vector<double> prefill_samples;
        std::vector<double> decode_samples;
        prefill_samples.reserve(repetitions);
        decode_samples.reserve(repetitions);
        for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
            prefill_samples.push_back(measure_prefill(context, batch, tokens));
            decode_samples.push_back(measure_decode(context, batch, tokens, generation_steps));
        }

        const auto prefill_bounds = std::minmax_element(prefill_samples.begin(), prefill_samples.end());
        const auto decode_bounds = std::minmax_element(decode_samples.begin(), decode_samples.end());
        const double prefill_ms = median(prefill_samples);
        const double decode_ms = median(decode_samples);

        std::cout << std::fixed << std::setprecision(3)
                  << "IK_LLAMA_MATCHED_PROMPT_TOKENS=" << tokens.size() << '\n'
                  << "IK_LLAMA_MATCHED_FORWARD_STEPS=" << generation_steps << '\n'
                  << "IK_LLAMA_MATCHED_REPETITIONS=" << repetitions << '\n'
                  << "IK_LLAMA_MATCHED_PREFILL_MS=" << prefill_ms << '\n'
                  << "IK_LLAMA_MATCHED_PREFILL_MIN_MS=" << *prefill_bounds.first << '\n'
                  << "IK_LLAMA_MATCHED_PREFILL_MAX_MS=" << *prefill_bounds.second << '\n'
                  << "IK_LLAMA_MATCHED_PREFILL_TOKENS_PER_SECOND="
                  << (static_cast<double>(tokens.size()) * 1000.0 / prefill_ms) << '\n'
                  << "IK_LLAMA_MATCHED_DECODE_MS=" << decode_ms << '\n'
                  << "IK_LLAMA_MATCHED_DECODE_MIN_MS=" << *decode_bounds.first << '\n'
                  << "IK_LLAMA_MATCHED_DECODE_MAX_MS=" << *decode_bounds.second << '\n'
                  << "IK_LLAMA_MATCHED_DECODE_TOKENS_PER_SECOND="
                  << (static_cast<double>(generation_steps) * 1000.0 / decode_ms) << '\n';
    } catch (const std::exception& error) {
        std::cerr << "ik_llama.cpp matched benchmark failed: " << error.what() << '\n';
        if (batch_initialized) llama_batch_free(batch);
        if (context) llama_free(context);
        if (model) llama_free_model(model);
        if (backend_initialized) llama_backend_free();
        return 1;
    }

    llama_batch_free(batch);
    llama_free(context);
    llama_free_model(model);
    llama_backend_free();
    return 0;
}
