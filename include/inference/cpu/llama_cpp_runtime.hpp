#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace inference {

// Owns a model loaded by the pinned upstream llama.cpp CPU runtime.
class LlamaCppModel final {
public:
    [[nodiscard]] static std::unique_ptr<LlamaCppModel> load(
        const std::filesystem::path& path);

    ~LlamaCppModel();
    LlamaCppModel(const LlamaCppModel&) = delete;
    LlamaCppModel& operator=(const LlamaCppModel&) = delete;
    LlamaCppModel(LlamaCppModel&&) = delete;
    LlamaCppModel& operator=(LlamaCppModel&&) = delete;

    [[nodiscard]] std::size_t vocabulary_size() const noexcept;

private:
    struct Impl;
    explicit LlamaCppModel(std::shared_ptr<Impl> impl);
    [[nodiscard]] void* native_handle() const noexcept;

    std::shared_ptr<Impl> impl_;
    friend class LlamaCppExecutionContext;
};

// One sequence context using the same upstream batch/decode API and CPU
// settings as the pinned llama.cpp matched benchmark.
class LlamaCppExecutionContext final {
public:
    explicit LlamaCppExecutionContext(
        LlamaCppModel& model,
        std::size_t max_context = 4096);

    ~LlamaCppExecutionContext();
    LlamaCppExecutionContext(const LlamaCppExecutionContext&) = delete;
    LlamaCppExecutionContext& operator=(const LlamaCppExecutionContext&) = delete;
    LlamaCppExecutionContext(LlamaCppExecutionContext&&) = delete;
    LlamaCppExecutionContext& operator=(LlamaCppExecutionContext&&) = delete;

    // The returned view is valid until the next forward call or reset.
    [[nodiscard]] std::span<const float> forward_tokens_view(
        std::span<const std::uint32_t> token_ids);
    [[nodiscard]] std::span<const float> forward_token_view(std::uint32_t token_id);

    // Execute the exact same token batch but do not retrieve logits. Used by
    // matched TG benchmarks, which measure forward execution only.
    void evaluate_tokens(std::span<const std::uint32_t> token_ids);
    void evaluate_token(std::uint32_t token_id);

    // Owning variants for callers that need to retain logits.
    [[nodiscard]] std::vector<float> forward_tokens(
        std::span<const std::uint32_t> token_ids);
    [[nodiscard]] std::vector<float> forward_token(std::uint32_t token_id);

    void reset() noexcept;

    [[nodiscard]] std::size_t position() const noexcept;
    [[nodiscard]] std::size_t max_context() const noexcept;
    [[nodiscard]] std::size_t cpu_threads() const noexcept;
    [[nodiscard]] bool failed() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace inference
