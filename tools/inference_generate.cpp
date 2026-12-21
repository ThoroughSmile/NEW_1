#include "inference/cpu/qwen35_executor.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {

bool parse_count(std::string_view value, std::size_t& result) {
    std::uint64_t parsed = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error != std::errc{} || end != value.data() + value.size()
        || parsed == 0 || parsed > std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    result = static_cast<std::size_t>(parsed);
    return true;
}

std::uint32_t greedy_token(const std::vector<float>& logits) {
    if (logits.empty()) throw std::runtime_error("Model returned an empty vocabulary logit vector.");
    std::size_t best_index = 0;
    float best_value = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float value = logits[i];
        if (std::isnan(value)) throw std::runtime_error("Model logits contain NaN.");
        if (value > best_value) {
            best_value = value;
            best_index = i;
        }
    }
    if (!std::isfinite(best_value)) {
        throw std::runtime_error("Model logits contain no finite candidate token.");
    }
    return static_cast<std::uint32_t>(best_index);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: inference_generate <model.gguf> <prompt> [max_new_tokens=64]\n";
        return 2;
    }

    std::size_t max_new_tokens = 64;
    if (argc == 4 && !parse_count(argv[3], max_new_tokens)) {
        std::cerr << "max_new_tokens must be a positive integer.\n";
        return 2;
    }

    try {
        using Clock = std::chrono::steady_clock;
        const auto load_started = Clock::now();
        auto model = inference::Qwen35Model::load(argv[1]);
        const auto load_finished = Clock::now();

        constexpr std::size_t first_release_context = 4096;
        const auto context_started = Clock::now();
        inference::Qwen35ExecutionContext context(*model, first_release_context);
        const auto context_finished = Clock::now();

        const auto formatted = model->tokenizer().format_user_prompt(argv[2]);
        const auto prompt_tokens = model->tokenizer().encode(
            formatted, model->tokenizer().metadata_adds_bos(), true);
        if (prompt_tokens.empty()) {
            throw std::runtime_error("Prompt tokenization returned no input tokens.");
        }
        if (max_new_tokens > first_release_context
            || prompt_tokens.size() > first_release_context - max_new_tokens) {
            throw std::length_error("Prompt plus requested generation exceeds the 4096-token first-release context.");
        }

        const auto prefill_started = Clock::now();
        std::vector<float> logits = context.forward_tokens(prompt_tokens);
        const auto prefill_finished = Clock::now();

        std::size_t output_tokens = 0;
        const auto decode_started = Clock::now();
        for (std::size_t generated = 0; generated < max_new_tokens; ++generated) {
            const auto next = greedy_token(logits);
            if (model->tokenizer().is_end_of_turn(next)) break;

            ++output_tokens;
            const std::vector<std::uint32_t> piece{next};
            const auto decoded = model->tokenizer().decode(piece, true);
            std::cout.write(decoded.data(), static_cast<std::streamsize>(decoded.size()));
            std::cout.flush();

            if (generated + 1U < max_new_tokens) {
                logits = context.forward_token(next);
            }
        }
        const auto decode_finished = Clock::now();
        std::cout << '\n';

        const auto milliseconds = [](Clock::time_point begin, Clock::time_point end) {
            return std::chrono::duration<double, std::milli>(end - begin).count();
        };
        const double decode_ms = milliseconds(decode_started, decode_finished);
        const double tokens_per_second = decode_ms > 0.0
            ? static_cast<double>(output_tokens) * 1000.0 / decode_ms
            : 0.0;

        std::map<std::uint32_t, std::pair<std::uint64_t, std::uint64_t>> gguf_type_stats;
        for (const auto& tensor : model->gguf().file.tensors) {
            auto& stats = gguf_type_stats[tensor.ggml_type];
            ++stats.first;
            if (tensor.byte_size) stats.second += *tensor.byte_size;
        }
        for (const auto& [type, stats] : gguf_type_stats) {
            std::cerr << "GGUF_TYPE_" << type << "_" << inference::get_ggml_type_name(type)
                      << "_TENSORS=" << stats.first << '\n'
                      << "GGUF_TYPE_" << type << "_ENCODED_BYTES=" << stats.second << '\n';
        }
        std::cerr << std::fixed << std::setprecision(3)
                  << "MODEL_LOAD_MS=" << milliseconds(load_started, load_finished) << '\n'
                  << "CONTEXT_INIT_MS=" << milliseconds(context_started, context_finished) << '\n'
                  << "PROMPT_TOKENS=" << prompt_tokens.size() << '\n'
                  << "PREFILL_MS=" << milliseconds(prefill_started, prefill_finished) << '\n'
                  << "OUTPUT_TOKENS=" << output_tokens << '\n'
                  << "DECODE_MS=" << decode_ms << '\n'
                  << "OUTPUT_TOKENS_PER_SECOND=" << tokens_per_second << '\n'
                  << "DECODED_F32_WEIGHT_CACHE_BYTES=" << model->weights().decoded_bytes() << '\n'
                  << "DECODED_F32_WEIGHT_TENSOR_COUNT=" << model->weights().cached_tensor_count() << '\n'
                  << "CPU_WORKER_POOL_SIZE=" << inference::CpuThreadPool::instance().concurrency() << '\n';
        for (const auto& [type, totals] : model->weights().decoded_cache_by_ggml_type()) {
            std::cerr << "DECODED_CACHE_TYPE_" << type << "_" << inference::get_ggml_type_name(type)
                      << "_TENSORS=" << totals.first << '\n'
                      << "DECODED_CACHE_TYPE_" << type << "_BYTES=" << totals.second << '\n';
        }

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Inference failed: " << error.what() << '\n';
        return 1;
    }
}
