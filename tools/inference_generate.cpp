#include "inference/cpu/qwen35_executor.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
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
        std::cerr << "Usage: inference_generate <model.gguf> <prompt> [max_new_tokens=64]\\n";
        return 2;
    }

    std::size_t max_new_tokens = 64;
    if (argc == 4 && !parse_count(argv[3], max_new_tokens)) {
        std::cerr << "max_new_tokens must be a positive integer.\\n";
        return 2;
    }

    try {
        auto model = inference::Qwen35Model::load(argv[1]);
        constexpr std::size_t first_release_context = 4096;
        inference::Qwen35ExecutionContext context(*model, first_release_context);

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

        std::vector<float> logits;
        for (const auto token : prompt_tokens) {
            logits = context.forward_token(token);
        }

        for (std::size_t generated = 0; generated < max_new_tokens; ++generated) {
            const auto next = greedy_token(logits);
            if (model->tokenizer().is_end_of_turn(next)) break;

            const std::vector<std::uint32_t> piece{next};
            const auto decoded = model->tokenizer().decode(piece, true);
            std::cout.write(decoded.data(), static_cast<std::streamsize>(decoded.size()));
            std::cout.flush();

            if (generated + 1U < max_new_tokens) {
                logits = context.forward_token(next);
            }
        }
        std::cout << '\\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Inference failed: " << error.what() << '\\n';
        return 1;
    }
}
