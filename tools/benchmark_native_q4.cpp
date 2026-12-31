#include "inference/cpu/native_q4_runtime.hpp"
#include "inference/model/qwen35_model.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
bool parse_positive(std::string_view value, std::size_t& output) {
    std::uint64_t parsed = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error != std::errc{} || end != value.data() + value.size()
        || parsed == 0U || parsed > std::numeric_limits<std::size_t>::max()) return false;
    output = static_cast<std::size_t>(parsed);
    return true;
}
std::vector<std::uint32_t> read_tokens(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Could not open exact prompt-token file: " + path);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    std::string text = buffer.str();
    for (char& c : text) if (c == ',' || c == ';') c = ' ';
    std::istringstream words(text);
    std::vector<std::uint32_t> tokens;
    std::string word;
    while (words >> word) {
        std::uint64_t value = 0;
        const auto [end, error] = std::from_chars(word.data(), word.data() + word.size(), value);
        if (error != std::errc{} || end != word.data() + word.size()
            || value > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("Prompt-token file contains an invalid token ID.");
        }
        tokens.push_back(static_cast<std::uint32_t>(value));
    }
    if (tokens.empty()) throw std::runtime_error("Prompt-token file contains no token IDs.");
    return tokens;
}
double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2U];
}
struct Sample { inference::NativeQ4RunStats result; };
} // namespace

int main(int argc, char** argv) {
    const bool profile_mode = argc == 9 && std::string_view(argv[7]) == "--profile-prefix";
    if (argc != 7 && !profile_mode) {
        std::cerr << "Usage: inference_native_q4_bench <gguf> <model-dir> <weights.q35h> <prompt-ids.txt> <threads> <decode-steps> [--profile-prefix <path>]\n";
        return 2;
    }
    if (profile_mode && std::string_view(argv[8]).empty()) {
        std::cerr << "Profile output prefix cannot be empty.\n";
        return 2;
    }
    std::size_t threads = 0, decode_steps = 0;
    if (!parse_positive(argv[5], threads) || threads > 64U
        || !parse_positive(argv[6], decode_steps) || decode_steps > 4096U) {
        std::cerr << "Invalid CPU thread count or decode-step count.\n";
        return 2;
    }

    try {
        const auto metadata = inference::Qwen35Model::load_metadata(argv[1]);
        const auto prompt = read_tokens(argv[4]);
        constexpr std::size_t context_size = 4096U;
        const std::size_t generation_count = decode_steps + 1U;
        if (prompt.size() + decode_steps > context_size) {
            throw std::length_error("Prompt and decode sequence exceed the 4096-token matched context.");
        }
        std::vector<std::uint32_t> forced;
        forced.reserve(generation_count);
        for (std::size_t i = 0; i < generation_count; ++i) forced.push_back(prompt[i % prompt.size()]);

        auto runtime = inference::NativeQ4Runtime::load(
            argv[2], argv[3], threads, context_size, true, profile_mode);
        std::cout << "NATIVE_Q4_SELECTED_KERNEL_BACKEND=" << runtime->selected_backend_name() << static_cast<char>(10)
                  << "NATIVE_Q4_ISA_TARGET=avx2" << static_cast<char>(10)
                  << "NATIVE_Q4_AVX2_PANEL_REUSE=compiled;dispatch=K_blocks_ge_64,prompt_chunk_ge_64;patch=checked-script-v2" << static_cast<char>(10)
                  << "NATIVE_Q4_AVX2_IQ4NL_PREFILL_REUSE=compiled;dispatch=K_blocks_ge_32,prompt_vectors_ge_64,rows_ge_8;token_chunk=32;patch=checked-script-v1" << static_cast<char>(10);
        std::string tokenizer_diagnostic;
        if (!runtime->tokenizer_matches(metadata->tokenizer(), &tokenizer_diagnostic)) {
            throw std::runtime_error(
                "Native Q4 and GGUF token ID-to-token mappings do not match exactly: "
                + tokenizer_diagnostic);
        }
        std::cout << "TOKENIZER_MAPPING_CHECK=PASS" << static_cast<char>(10)
                  << "TOKENIZER_MAPPING_DIAGNOSTIC=" << tokenizer_diagnostic << static_cast<char>(10);
        if (runtime->vocabulary_size() == 0U
            || !std::all_of(prompt.begin(), prompt.end(), [&](std::uint32_t token) {
                return token < runtime->vocabulary_size();
            })) {
            throw std::runtime_error("Prompt token IDs are incompatible with the native Q4 vocabulary.");
        }

        inference::NativeQ4SamplingOptions smoke_sampling;
        smoke_sampling.temperature = 0.0F;
        smoke_sampling.top_p = 0.8F;
        smoke_sampling.top_k = 20;
        smoke_sampling.repetition_penalty = 1.0F;
        const auto smoke = runtime->generate(prompt, 8U, smoke_sampling, 0x51a7U);
        if (smoke.generated_tokens == 0U || smoke.output_tokens.empty()) {
            throw std::runtime_error("Unforced native Q4 generation smoke test produced no usable tokens.");
        }
        std::cout << "UNFORCED_GENERATION_SMOKE=PASS" << static_cast<char>(10)
                  << "UNFORCED_GENERATION_TOKENS=" << smoke.output_tokens.size() << static_cast<char>(10);

        inference::NativeQ4SamplingOptions sampling;
        sampling.temperature = 0.0F;
        sampling.repetition_penalty = 1.0F;

        if (profile_mode) {
            // Warm the exact forced-token request once, then remove smoke and
            // warmup records so the profile contains one measured pass only.
            (void)runtime->generate(prompt, generation_count, sampling, 1U, {}, forced);
            runtime->clear_profile();
            const auto diagnostic = runtime->generate(
                prompt, generation_count, sampling, 1U, {}, forced);
            if (diagnostic.decode_forwards != decode_steps
                || diagnostic.output_tokens.size() != generation_count) {
                throw std::runtime_error("Native Q4 diagnostic did not execute the exact matched forward sequence.");
            }
            const auto operation_records = runtime->profile_operation_count();
            const auto prefill_records = runtime->profile_prefill_count();
            if (operation_records == 0U || prefill_records == 0U) {
                throw std::runtime_error(
                    "Native Q4 profile sinks produced no records; profiling is not connected to the executed path.");
            }
            runtime->write_profile_files(argv[8], diagnostic);
            std::cout << std::fixed << std::setprecision(3)
                      << "PROFILE_MODE=diagnostic-only\n"
                      << "PROFILE_WARMUP_RUNS=1\n"
                      << "PROFILE_RECORDED_RUNS=1\n"
                      << "PROFILE_PREFILL_MS=" << diagnostic.prefill_ms << '\n'
                      << "PROFILE_DECODE_MS=" << diagnostic.decode_ms << '\n'
                      << "PROFILE_OPERATION_RECORDS=" << operation_records << '\n'
                      << "PROFILE_PREFILL_RECORDS=" << prefill_records << '\n'
                      << "PROFILE_OUTPUT_PREFIX=" << argv[8] << '\n';
            return 0;
        }

        constexpr std::size_t warmups = 1U;
        constexpr std::size_t repetitions = 5U;
        for (std::size_t i = 0; i < warmups; ++i) {
            (void)runtime->generate(prompt, generation_count, sampling, 1U, {}, forced);
        }

        std::vector<Sample> samples;
        samples.reserve(repetitions);
        for (std::size_t i = 0; i < repetitions; ++i) {
            Sample sample;
            sample.result = runtime->generate(prompt, generation_count, sampling, 1U, {}, forced);
            if (sample.result.decode_forwards != decode_steps
                || sample.result.output_tokens.size() != generation_count) {
                throw std::runtime_error("Native Q4 did not execute the exact matched forward sequence.");
            }
            if (!samples.empty() && sample.result.output_tokens != samples.front().result.output_tokens) {
                throw std::runtime_error("Native Q4 forced token IDs changed between repetitions.");
            }
            samples.push_back(std::move(sample));
        }

        std::vector<double> prefill_ms, decode_ms;
        for (const auto& sample : samples) {
            prefill_ms.push_back(sample.result.prefill_ms);
            decode_ms.push_back(sample.result.decode_ms);
        }
        const double prefill = median(prefill_ms);
        const double decode = median(decode_ms);
        const auto prefill_bounds = std::minmax_element(prefill_ms.begin(), prefill_ms.end());
        const auto decode_bounds = std::minmax_element(decode_ms.begin(), decode_ms.end());
        if (!(prefill > 0.0) || !(decode > 0.0)) {
            throw std::runtime_error("Native Q4 benchmark returned an invalid timer.");
        }

        std::cout << std::fixed << std::setprecision(3)
                  << "PROMPT_TOKENS=" << prompt.size() << '\n'
                  << "BENCHMARK_WARMUP_RUNS=" << warmups << '\n'
                  << "BENCHMARK_REPETITIONS=" << repetitions << '\n'
                  << "PREFILL_MS=" << prefill << '\n'
                  << "PREFILL_MS_MIN=" << *prefill_bounds.first << '\n'
                  << "PREFILL_MS_MAX=" << *prefill_bounds.second << '\n'
                  << "PREFILL_TOKENS_PER_SECOND=" << prompt.size() * 1000.0 / prefill << '\n'
                  << "DECODE_MS=" << decode << '\n'
                  << "DECODE_MS_MIN=" << *decode_bounds.first << '\n'
                  << "DECODE_MS_MAX=" << *decode_bounds.second << '\n'
                  << "DECODE_FORWARD_STEPS=" << decode_steps << '\n'
                  << "MODEL_DECODE_TOKENS_PER_SECOND=" << decode_steps * 1000.0 / decode << '\n'
                  << "CPU_WORKER_POOL_SIZE=" << runtime->cpu_threads() << '\n'
                  << "CPU_EXECUTION_BACKEND=native-q4-h128-dot4\n"
                  << "NATIVE_Q4_SOURCE_REVISION=940cb16c11ac15ccf7eda855ae82a24d7cdacf67\n"
                  << "NATIVE_Q4_MODEL_SHA256=6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a\n";
        const auto print_samples = [](const char* key, const std::vector<double>& values) {
            std::cout << key << '=';
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (i != 0U) std::cout << ',';
                std::cout << values[i];
            }
            std::cout << '\n';
        };
        print_samples("PREFILL_MS_SAMPLES", prefill_ms);
        print_samples("DECODE_MS_SAMPLES", decode_ms);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Native Q4 matched benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
