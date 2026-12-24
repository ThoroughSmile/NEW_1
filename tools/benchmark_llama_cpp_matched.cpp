#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cctype>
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
using Clock = std::chrono::steady_clock;

bool number(std::string_view text, std::size_t& value, bool allow_zero = false) {
    std::uint64_t parsed = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (error != std::errc{} || end != text.data() + text.size()
        || (!allow_zero && parsed == 0)
        || parsed > std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    value = static_cast<std::size_t>(parsed);
    return true;
}

bool gpu_layers_arg(std::string_view text, std::int32_t& value) {
    std::int64_t parsed = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (error != std::errc{} || end != text.data() + text.size()
        || parsed < -3 || parsed > 512) {
        return false;
    }
    value = static_cast<std::int32_t>(parsed);
    return true;
}

std::vector<llama_token> ids_from_file(const char* path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open token-ID file.");

    std::ostringstream contents;
    contents << file.rdbuf();
    std::string text = contents.str();
    for (char& value : text) {
        if (value == ',' || value == ';') value = ' ';
    }

    std::istringstream input(text);
    std::vector<llama_token> tokens;
    std::string item;
    while (input >> item) {
        std::int64_t parsed = 0;
        const auto [end, error] = std::from_chars(item.data(), item.data() + item.size(), parsed);
        if (error != std::errc{} || end != item.data() + item.size()
            || parsed < 0 || parsed > std::numeric_limits<llama_token>::max()) {
            throw std::runtime_error("Invalid token ID.");
        }
        tokens.push_back(static_cast<llama_token>(parsed));
    }
    if (tokens.empty()) throw std::runtime_error("Token-ID file is empty.");
    return tokens;
}

double milliseconds(Clock::time_point start, Clock::time_point finish) {
    return std::chrono::duration<double, std::milli>(finish - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2U];
}

struct SelectedGpuDevices {
    std::vector<ggml_backend_dev_t> devices;
    std::vector<std::string> names;
};

SelectedGpuDevices select_target_gpu_devices(std::int32_t gpu_mode) {
    SelectedGpuDevices selected;
    std::vector<std::pair<ggml_backend_dev_t, std::string>> amd_devices;
    std::vector<std::pair<ggml_backend_dev_t, std::string>> intel_devices;

    for (std::size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        if (device == nullptr) continue;

        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(device, &props);

        const std::string name = props.name != nullptr ? props.name : "";
        const std::string description = props.description != nullptr ? props.description : "";
        std::string identity = name + " " + description;
        std::string normalized = identity;
        std::transform(normalized.begin(), normalized.end(), normalized.begin(),
            [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });

        if (props.type == GGML_BACKEND_DEVICE_TYPE_GPU
            && (normalized.find("radeon") != std::string::npos
                || normalized.find("amd") != std::string::npos)) {
            amd_devices.emplace_back(device, std::move(identity));
        } else if (props.type == GGML_BACKEND_DEVICE_TYPE_IGPU
            && (normalized.find("intel") != std::string::npos
                || normalized.find("uhd") != std::string::npos
                || normalized.find("iris") != std::string::npos)) {
            intel_devices.emplace_back(device, std::move(identity));
        }
    }

    // Stable order: discrete Radeon first, integrated Intel second. With a
    // null tensor_split, upstream assigns layers in proportion to free memory.
    const bool include_amd = gpu_mode != -3;
    const bool include_intel = gpu_mode != -2;
    if (include_amd) {
        for (const auto& candidate : amd_devices) {
            selected.devices.push_back(candidate.first);
            selected.names.push_back(candidate.second);
        }
    }
    if (include_intel) {
        for (const auto& candidate : intel_devices) {
            selected.devices.push_back(candidate.first);
            selected.names.push_back(candidate.second);
        }
    }

    if (selected.devices.size() > llama_max_devices()) {
        throw std::runtime_error("Selected GPU count exceeds llama_max_devices().");
    }
    if (selected.devices.empty()) {
        throw std::runtime_error("No supported AMD Radeon or Intel integrated GPU was found.");
    }

    // llama_model_params.devices must be null-terminated.
    selected.devices.push_back(nullptr);
    return selected;
}

void clear_memory(llama_context* context) {
    llama_memory_clear(llama_get_memory(context), true);
}

void evaluate_prompt(
    llama_context* context,
    llama_batch_ext* batch,
    const std::vector<llama_token>& tokens) {
    llama_batch_ext_clear(batch);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const auto index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (index < 0) throw std::runtime_error("Prompt token rejected.");

        const llama_pos position = static_cast<llama_pos>(i);
        if (!llama_batch_ext_set_pos(batch, index, &position)
            || !llama_batch_ext_set_output_logits(batch, index, i + 1U == tokens.size())) {
            throw std::runtime_error("Prompt batch setup failed.");
        }
    }

    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        throw std::runtime_error("Prompt evaluation failed.");
    }
    llama_synchronize(context);
}

double prefill(
    llama_context* context,
    llama_batch_ext* batch,
    const std::vector<llama_token>& tokens) {
    clear_memory(context);
    const auto start = Clock::now();
    evaluate_prompt(context, batch, tokens);
    return milliseconds(start, Clock::now());
}

double decode(
    llama_context* context,
    llama_batch_ext* batch,
    const std::vector<llama_token>& tokens,
    std::size_t steps) {
    clear_memory(context);
    evaluate_prompt(context, batch, tokens);

    const auto start = Clock::now();
    for (std::size_t i = 0; i < steps; ++i) {
        llama_batch_ext_clear(batch);
        const auto index = llama_batch_ext_add_token(batch, 0, tokens[i % tokens.size()]);
        if (index < 0) throw std::runtime_error("Decode token rejected.");

        const llama_pos position = static_cast<llama_pos>(tokens.size() + i);
        if (!llama_batch_ext_set_pos(batch, index, &position)
            || !llama_batch_ext_set_output_logits(batch, index, true)) {
            throw std::runtime_error("Decode batch setup failed.");
        }
        if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            throw std::runtime_error("Decode evaluation failed.");
        }
        llama_synchronize(context);
    }
    return milliseconds(start, Clock::now());
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr
            << "Usage: inference-matched-bench model.gguf ids.txt threads steps reps gpu_layers\n"
            << "  gpu_layers=0: CPU only\n"
            << "  gpu_layers=-1: all layers across Radeon and Intel GPUs\n"
            << "  gpu_layers=-2: all layers on Radeon GPU only\n"
            << "  gpu_layers=-3: all layers on Intel integrated GPU only\n";
        return 2;
    }

    std::size_t thread_count = 0;
    std::size_t steps = 0;
    std::size_t repetitions = 0;
    std::int32_t gpu_layers = 0;
    if (!number(argv[3], thread_count) || thread_count > 64
        || !number(argv[4], steps) || steps > 4096
        || !number(argv[5], repetitions) || repetitions < 3 || repetitions > 20
        || !gpu_layers_arg(argv[6], gpu_layers)) {
        std::cerr << "Bad benchmark parameters.\n";
        return 2;
    }

    llama_model* model = nullptr;
    llama_context* context = nullptr;
    llama_batch_ext* batch = nullptr;
    bool backend_initialized = false;
    SelectedGpuDevices selected_devices;

    try {
        const auto tokens = ids_from_file(argv[2]);
        if (tokens.size() + steps > 4096U) {
            throw std::runtime_error("Prompt plus decode exceeds the 4096-token context.");
        }

        llama_backend_init();
        backend_initialized = true;

        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = gpu_layers < 0 ? -1 : gpu_layers;
        model_params.split_mode = LLAMA_SPLIT_MODE_LAYER;
        model_params.tensor_split = nullptr;

        if (gpu_layers == 0) {
            model_params.devices = nullptr;
        } else {
            selected_devices = select_target_gpu_devices(gpu_layers);
            model_params.devices = selected_devices.devices.data();
        }

        model = llama_model_load_from_file(argv[1], model_params);
        if (model == nullptr) throw std::runtime_error("Model load failed.");

        const auto* vocabulary = llama_model_get_vocab(model);
        for (const auto token : tokens) {
            if (token >= llama_vocab_n_tokens(vocabulary)) {
                throw std::runtime_error("Token ID is outside the model vocabulary.");
            }
        }

        auto context_params = llama_context_default_params();
        context_params.n_ctx = 4096;
        context_params.n_batch = 2048;
        context_params.n_ubatch = 512;
        context_params.n_threads = static_cast<std::int32_t>(thread_count);
        context_params.n_threads_batch = static_cast<std::int32_t>(thread_count);

        context = llama_init_from_model(model, context_params);
        if (context == nullptr) throw std::runtime_error("Context creation failed.");

        batch = llama_batch_ext_init(context);
        if (batch == nullptr) throw std::runtime_error("Batch allocation failed.");

        // One warmup primes kernels and device allocations.
        (void)prefill(context, batch, tokens);
        (void)decode(context, batch, tokens, steps);

        std::vector<double> prefill_samples;
        std::vector<double> decode_samples;
        prefill_samples.reserve(repetitions);
        decode_samples.reserve(repetitions);

        for (std::size_t i = 0; i < repetitions; ++i) {
            prefill_samples.push_back(prefill(context, batch, tokens));
            decode_samples.push_back(decode(context, batch, tokens, steps));
        }

        const auto prefill_bounds = std::minmax_element(
            prefill_samples.begin(), prefill_samples.end());
        const auto decode_bounds = std::minmax_element(
            decode_samples.begin(), decode_samples.end());
        const double prefill_median = median(prefill_samples);
        const double decode_median = median(decode_samples);

        std::cout << std::fixed << std::setprecision(3)
            << "LLAMA_CPP_MATCHED_PROMPT_TOKENS=" << tokens.size() << '\n'
            << "LLAMA_CPP_MATCHED_FORWARD_STEPS=" << steps << '\n'
            << "LLAMA_CPP_MATCHED_REPETITIONS=" << repetitions << '\n'
            << "LLAMA_CPP_MATCHED_GPU_LAYERS=" << gpu_layers << '\n'
            << "LLAMA_CPP_MATCHED_DEVICE_POLICY="
            << (gpu_layers == 0 ? "CPU_ONLY"
                : gpu_layers == -2 ? "RADEON_ONLY"
                : gpu_layers == -3 ? "INTEL_ONLY" : "RADEON_PLUS_INTEL") << '\n'
            << "LLAMA_CPP_MATCHED_SPLIT_MODE=" << (gpu_layers == 0 ? "CPU" : "LAYER") << '\n'
            << "LLAMA_CPP_MATCHED_GPU_DEVICE_COUNT=" << selected_devices.names.size() << '\n';
        for (std::size_t i = 0; i < selected_devices.names.size(); ++i) {
            std::cout << "LLAMA_CPP_MATCHED_GPU_DEVICE_" << i << "="
                      << selected_devices.names[i] << '\n';
        }
        std::cout
            << "LLAMA_CPP_MATCHED_PREFILL_MS=" << prefill_median << '\n'
            << "LLAMA_CPP_MATCHED_PREFILL_MIN_MS=" << *prefill_bounds.first << '\n'
            << "LLAMA_CPP_MATCHED_PREFILL_MAX_MS=" << *prefill_bounds.second << '\n'
            << "LLAMA_CPP_MATCHED_PREFILL_TOKENS_PER_SECOND="
            << static_cast<double>(tokens.size()) * 1000.0 / prefill_median << '\n'
            << "LLAMA_CPP_MATCHED_DECODE_MS=" << decode_median << '\n'
            << "LLAMA_CPP_MATCHED_DECODE_MIN_MS=" << *decode_bounds.first << '\n'
            << "LLAMA_CPP_MATCHED_DECODE_MAX_MS=" << *decode_bounds.second << '\n'
            << "LLAMA_CPP_MATCHED_DECODE_TOKENS_PER_SECOND="
            << static_cast<double>(steps) * 1000.0 / decode_median << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Matched benchmark failed: " << error.what() << '\n';
        if (batch != nullptr) llama_batch_ext_free(batch);
        if (context != nullptr) llama_free(context);
        if (model != nullptr) llama_model_free(model);
        if (backend_initialized) llama_backend_free();
        return 1;
    }

    llama_batch_ext_free(batch);
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
