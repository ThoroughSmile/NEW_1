#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <span>
#include <vector>

namespace inference {

class Qwen35Tokenizer;

struct NativeQ4SamplingOptions {
    float temperature{0.7F};
    float top_p{0.8F};
    int top_k{20};
    float presence_penalty{0.0F};
    float repetition_penalty{1.0F};
};

struct NativeQ4RunStats {
    std::vector<std::uint32_t> output_tokens;
    std::size_t prompt_tokens{0};
    std::size_t generated_tokens{0};
    std::size_t decode_forwards{0};
    double prefill_ms{0.0};
    double decode_ms{0.0};
};

// Optional Qwen3.5 H128/Q4-G32-DOT4 runtime. NEW_1 retains its GGUF tokenizer,
// chat template and protocol; this engine consumes those exact prompt token IDs.
class NativeQ4Runtime final {
public:
    [[nodiscard]] static std::unique_ptr<NativeQ4Runtime> load(
        const std::filesystem::path& model_directory,
        const std::filesystem::path& weights_path,
        std::size_t cpu_threads = 4,
        std::size_t max_context = 4096,
        bool force_avx2 = false,
        bool enable_profile = false);

    ~NativeQ4Runtime();
    NativeQ4Runtime(const NativeQ4Runtime&) = delete;
    NativeQ4Runtime& operator=(const NativeQ4Runtime&) = delete;
    NativeQ4Runtime(NativeQ4Runtime&&) = delete;
    NativeQ4Runtime& operator=(NativeQ4Runtime&&) = delete;

    [[nodiscard]] NativeQ4RunStats generate(
        std::span<const std::uint32_t> prompt_tokens,
        std::size_t max_new_tokens,
        const NativeQ4SamplingOptions& sampling,
        std::uint64_t seed,
        std::span<const std::uint32_t> stop_token_ids = {},
        std::span<const std::uint32_t> forced_output_tokens = {},
        const std::function<void(std::uint32_t)>& on_token = {},
        const std::function<void()>& on_prefill = {});

    [[nodiscard]] std::size_t vocabulary_size() const noexcept;
    // Returns false with the first differing token ID and both escaped mappings.
    [[nodiscard]] bool tokenizer_matches(
        const Qwen35Tokenizer& tokenizer,
        std::string* diagnostic = nullptr) const;
    [[nodiscard]] std::size_t cpu_threads() const noexcept;
    [[nodiscard]] const char* selected_backend_name() const noexcept;
    [[nodiscard]] std::size_t max_context() const noexcept;

    // Diagnostic-only profiling; leave disabled for timed acceptance runs.
    void clear_profile();
    void write_profile_files(
        const std::filesystem::path& prefix,
        const NativeQ4RunStats& stats);
    [[nodiscard]] std::size_t profile_operation_count();
    [[nodiscard]] std::size_t profile_prefill_count();

private:
    struct Impl;
    explicit NativeQ4Runtime(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace inference
