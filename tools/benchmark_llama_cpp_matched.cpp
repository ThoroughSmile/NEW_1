#include "llama.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

bool parse_positive(std::string_view text, std::size_t& value) {
    std::uint64_t parsed = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (error != std::errc{} || end != text.data() + text.size()
        || parsed == 0 || parsed > std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    value = static_cast<std::size_t>(parsed);
    return true;
}

std::vector<llama_token> tokenize_prompt(
    const llama_model* model,
    std::size_t requested_tokens) {
    constexpr std::string_view paragraph =
        "The purpose of this benchmark is to compare two CPU inference engines using "
        "the same model architecture, quantized weights, tokenizer, prompt length, "
        "context size, thread count, and generation steps. Efficient inference "
        "depends on quantized matrix multiplication, recurrent-state updates, "
        "attention, memory layout, cache behavior, and thread scheduling. "
        "The engine must process every layer correctly and produce finite logits. "
        "A useful performance comparison measures prompt processing separately "
        "from single-token generation and repeats each measurement after warmup. ";

    std::string text;
    std::vector<llama_token> tokens(8192);
    std::int32_t count = 0;

    while (static_cast<std::size_t>(std::max(count, 0)) < requested_tokens) {
        if (text.size() > 2U * 1024U * 1024U) {
            throw std::runtime_error("Unable to construct the requested benchmark prompt.");
        }
        text.append(paragraph);
#if defined(INFERENCE_IK_LLAMA_API)
        count = llama_tokenize(
            model, text.data(), static_cast<std::int32_t>(text.size()),
            tokens.data(), static_cast<std::int32_t>(tokens.size()), true, false);
#else
        count = llama_tokenize(
            llama_model_get_vocab(model), text.data(),
            static_cast<std::int32_t>(text.size()),
            tokens.data(), static_cast<std::int32_t>(tokens.size()), true, false);
#endif
        if (count < 0) {
            throw std::runtime_error("Tokenizer output exceeded the benchmark token buffer.");
        }
    }

    tokens.resize(requested_tokens);
    return tokens;
}

std::uint64_t token_hash(const std::vector<llama_token>& tokens) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const llama_token token : tokens) {
        const std::uint32_t value = static_cast<std::uint32_t>(token);
        for (unsigned shift = 0; shift < 32; shift += 8) {
            hash ^= (value >> shift) & 0xffU;
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

double milliseconds(Clock::time_point start, Clock::time_point finish) {
    return std::chrono::duration<double, std::milli>(finish - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2U];
}

void configure_batch(
    llama_batch& batch,
    const std::vector<llama_token>& tokens,
    llama_pos position_offset,
    bool last_token_logits) {
    batch.n_tokens = static_cast<std::int32_t>(tokens.size());
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = position_offset + static_cast<llama_pos>(i);
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (last_token_logits && i + 1U == tokens.size()) ? 1 : 0;
    }
}

struct Sample {
    double prefill_ms{0.0};
    double decode_ms{0.0};
};

Sample run_sample(
    llama_model* model,
    const std::vector<llama_token>& prompt,
    std::size_t decode_steps,
    std::size_t thread_count) {
    auto context_params = llama_context_default_params();
    context_params.n_ctx = 4096;
    context_params.n_batch = 2048;
    context_params.n_ubatch = 512;
    context_params.n_threads = static_cast<std::uint32_t>(thread_count);
    context_params.n_threads_batch = static_cast<std::uint32_t>(thread_count);

    llama_context* context = llama_init_from_model(model, context_params);
    if (context == nullptr) {
        throw std::runtime_error("Context creation failed.");
    }

    llama_batch batch = llama_batch_init(
        static_cast<std::int32_t>(std::max<std::size_t>(prompt.size(), 1U)), 0, 1);
    if (batch.token == nullptr || batch.pos == nullptr || batch.n_seq_id == nullptr
        || batch.seq_id == nullptr || batch.logits == nullptr) {
        llama_free(context);
        llama_batch_free(batch);
        throw std::runtime_error("Batch allocation failed.");
    }

    Sample result{};
    try {
        configure_batch(batch, prompt, 0, true);
        const auto prefill_start = Clock::now();
        const int prefill_status = llama_decode(context, batch);
        llama_synchronize(context);
        result.prefill_ms = milliseconds(prefill_start, Clock::now());
        if (prefill_status != 0) {
            throw std::runtime_error("Prompt evaluation failed with status "
                                     + std::to_string(prefill_status));
        }

        const auto decode_start = Clock::now();
        for (std::size_t step = 0; step < decode_steps; ++step) {
            batch.n_tokens = 1;
            batch.token[0] = prompt[step % prompt.size()];
            batch.pos[0] = static_cast<llama_pos>(prompt.size() + step);
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            const int status = llama_decode(context, batch);
            llama_synchronize(context);
            if (status != 0) {
                throw std::runtime_error("Decode evaluation failed with status "
                                         + std::to_string(status));
            }
        }
        result.decode_ms = milliseconds(decode_start, Clock::now());
    } catch (...) {
        llama_batch_free(batch);
        llama_free(context);
        throw;
    }

    llama_batch_free(batch);
    llama_free(context);
    return result;
}

void free_model(llama_model* model) {
#if defined(INFERENCE_IK_LLAMA_API)
    llama_free_model(model);
#else
    llama_model_free(model);
#endif
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr
            << "Usage: matched-bench model.gguf threads prompt_tokens decode_steps repetitions\n";
        return 2;
    }

    std::size_t thread_count = 0;
    std::size_t prompt_tokens = 0;
    std::size_t decode_steps = 0;
    std::size_t repetitions = 0;
    if (!parse_positive(argv[2], thread_count) || thread_count > 64
        || !parse_positive(argv[3], prompt_tokens) || prompt_tokens > 2048
        || !parse_positive(argv[4], decode_steps) || decode_steps > 2048
        || !parse_positive(argv[5], repetitions) || repetitions < 3 || repetitions > 20
        || prompt_tokens + decode_steps > 4096) {
        std::cerr << "Invalid benchmark parameters.\n";
        return 2;
    }

    bool backend_initialized = false;
    llama_model* model = nullptr;
    try {
        llama_backend_init();
        backend_initialized = true;

        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = 0;
        model = llama_model_load_from_file(argv[1], model_params);
        if (model == nullptr) {
            throw std::runtime_error("Model load failed.");
        }

        const auto prompt = tokenize_prompt(model, prompt_tokens);
        if (prompt.size() != prompt_tokens) {
            throw std::runtime_error("Prompt tokenizer returned an unexpected token count.");
        }

        // One untimed warmup uses the same prompt and forward sequence.
        (void)run_sample(model, prompt, decode_steps, thread_count);

        std::vector<double> prefill_samples;
        std::vector<double> decode_samples;
        prefill_samples.reserve(repetitions);
        decode_samples.reserve(repetitions);
        for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
            const Sample sample = run_sample(model, prompt, decode_steps, thread_count);
            prefill_samples.push_back(sample.prefill_ms);
            decode_samples.push_back(sample.decode_ms);
        }

        const auto prefill_bounds = std::minmax_element(
            prefill_samples.begin(), prefill_samples.end());
        const auto decode_bounds = std::minmax_element(
            decode_samples.begin(), decode_samples.end());
        const double prefill_median = median(prefill_samples);
        const double decode_median = median(decode_samples);

        std::cout << std::fixed << std::setprecision(3)
            << "MATCHED_PROMPT_TOKENS=" << prompt.size() << '\n'
            << "MATCHED_TOKEN_HASH=" << std::hex << std::setw(16) << std::setfill('0')
            << token_hash(prompt) << std::dec << '\n'
            << "MATCHED_DECODE_STEPS=" << decode_steps << '\n'
            << "MATCHED_REPETITIONS=" << repetitions << '\n'
            << "MATCHED_PREFILL_MS=" << prefill_median << '\n'
            << "MATCHED_PREFILL_MIN_MS=" << *prefill_bounds.first << '\n'
            << "MATCHED_PREFILL_MAX_MS=" << *prefill_bounds.second << '\n'
            << "MATCHED_PREFILL_TOKENS_PER_SECOND="
            << static_cast<double>(prompt.size()) * 1000.0 / prefill_median << '\n'
            << "MATCHED_DECODE_MS=" << decode_median << '\n'
            << "MATCHED_DECODE_MIN_MS=" << *decode_bounds.first << '\n'
            << "MATCHED_DECODE_MAX_MS=" << *decode_bounds.second << '\n'
            << "MATCHED_DECODE_TOKENS_PER_SECOND="
            << static_cast<double>(decode_steps) * 1000.0 / decode_median << '\n';
        free_model(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Matched benchmark failed: " << error.what() << '\n';
        if (model != nullptr) free_model(model);
        if (backend_initialized) llama_backend_free();
        return 1;
    }
}
