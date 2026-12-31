#include "inference/model/qwen35_model.hpp"

#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
bool parse_positive(std::string_view value, std::size_t& output) {
    std::uint64_t parsed = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error != std::errc{} || end != value.data() + value.size()
        || parsed == 0U || parsed > 4096U) {
        return false;
    }
    output = static_cast<std::size_t>(parsed);
    return true;
}
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: inference_capture_prompt_tokens <model.gguf> <prompt> <repetitions> <output.txt>\n";
        return 2;
    }
    std::size_t repetitions = 0;
    if (!parse_positive(argv[3], repetitions)) {
        std::cerr << "Prompt repetitions must be in [1,4096].\n";
        return 2;
    }
    try {
        auto model = inference::Qwen35Model::load_metadata(argv[1]);
        const std::string segment(argv[2]);
        if (segment.empty() || repetitions > segment.max_size() / segment.size()) {
            throw std::length_error("Repeated prompt text is empty or too large.");
        }
        std::string prompt;
        prompt.reserve(segment.size() * repetitions + repetitions - 1U);
        for (std::size_t i = 0; i < repetitions; ++i) {
            if (i != 0U) prompt.push_back(' ');
            prompt += segment;
        }
        const auto formatted = model->tokenizer().format_user_prompt(prompt);
        const auto tokens = model->tokenizer().encode(
            formatted, model->tokenizer().metadata_adds_bos(), true);
        if (tokens.empty() || tokens.size() > 4096U) {
            throw std::length_error("Captured prompt is empty or exceeds the 4096-token context.");
        }
        std::ofstream output(argv[4], std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("Could not create prompt-token output file.");
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            if (i != 0U) output << ',';
            output << tokens[i];
        }
        output << '\n';
        if (!output) throw std::runtime_error("Could not write complete prompt-token output.");
        std::cout << "PROMPT_TOKENS=" << tokens.size() << '\n'
                  << "PROMPT_REPETITIONS=" << repetitions << '\n'
                  << "PROMPT_TOKEN_FILE=" << argv[4] << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Prompt-token capture failed: " << error.what() << '\n';
        return 1;
    }
}
