#include "inference/cpu/llama_cpp_runtime.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#ifndef INFERENCE_HAS_LLAMA_CPP_RUNTIME
#define INFERENCE_HAS_LLAMA_CPP_RUNTIME 0
#endif

#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
#include <llama.h>
#endif

namespace inference {

#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
namespace {

constexpr std::size_t kCpuThreads = 4U;
constexpr std::size_t kBatchSize = 2048U;
constexpr std::size_t kMicroBatchSize = 512U;

void ensure_llama_backend_initialized() {
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        llama_backend_init();
    });
}

} // namespace

struct LlamaCppModel::Impl {
    llama_model* model{nullptr};
    std::size_t vocabulary_size{0};

    ~Impl() {
        if (model) llama_model_free(model);
    }
};

struct LlamaCppExecutionContext::Impl {
    std::shared_ptr<void> model_owner;
    llama_model* model{nullptr};
    llama_context* context{nullptr};
    llama_batch_ext* batch{nullptr};
    std::size_t vocabulary_size{0};
    std::size_t max_context{0};
    std::size_t position{0};
    bool failed{false};

    ~Impl() {
        if (batch) llama_batch_ext_free(batch);
        if (context) llama_free(context);
    }

    const float* process_tokens(
        std::span<const std::uint32_t> token_ids,
        bool retrieve_logits) {
        if (failed) {
            throw std::logic_error(
                "This llama.cpp execution context failed during an earlier forward; reset it before reuse.");
        }
        if (token_ids.empty()) {
            throw std::invalid_argument("llama.cpp prompt prefill requires at least one token.");
        }
        if (position > max_context || token_ids.size() > max_context - position
            || token_ids.size() > static_cast<std::size_t>(
                std::numeric_limits<std::int32_t>::max())) {
            throw std::length_error(
                "llama.cpp batch exceeds its configured context or batch index range.");
        }

        llama_batch_ext_clear(batch);
        for (std::size_t i = 0; i < token_ids.size(); ++i) {
            if (token_ids[i] >= vocabulary_size
                || token_ids[i] > static_cast<std::uint32_t>(
                    std::numeric_limits<llama_token>::max())) {
                throw std::out_of_range(
                    "Prompt token ID is outside the loaded llama.cpp vocabulary.");
            }

            const auto batch_index = llama_batch_ext_add_token(
                batch, 0, static_cast<llama_token>(token_ids[i]));
            if (batch_index < 0) {
                throw std::runtime_error(
                    "llama.cpp rejected an input token (batch index " +
                    std::to_string(batch_index) + ").");
            }

            const llama_pos token_position =
                static_cast<llama_pos>(position + i);
            if (!llama_batch_ext_set_pos(batch, batch_index, &token_position)
                || !llama_batch_ext_set_output_logits(
                    batch, batch_index, i + 1U == token_ids.size())) {
                throw std::runtime_error("llama.cpp token batch setup failed.");
            }
        }

        const int result = llama_process(
            context, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (result != 0) {
            failed = true;
            throw std::runtime_error(
                "llama.cpp prompt/decode execution failed with status " +
                std::to_string(result) + ".");
        }
        llama_synchronize(context);
        position += token_ids.size();

        if (!retrieve_logits) return nullptr;
        const float* logits = llama_get_logits_ith(context, -1);
        if (!logits) {
            failed = true;
            throw std::runtime_error(
                "llama.cpp did not return logits for the final batch token.");
        }
        return logits;
    }
};
#else
struct LlamaCppModel::Impl {};
struct LlamaCppExecutionContext::Impl {};
#endif

LlamaCppModel::LlamaCppModel(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

LlamaCppModel::~LlamaCppModel() = default;

std::unique_ptr<LlamaCppModel> LlamaCppModel::load(
    const std::filesystem::path& path) {
#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
    if (path.empty()) {
        throw std::invalid_argument("llama.cpp model path must not be empty.");
    }

    ensure_llama_backend_initialized();
    auto impl = std::make_shared<Impl>();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    const auto path_string = path.string();
    impl->model = llama_model_load_from_file(path_string.c_str(), params);
    if (!impl->model) {
        throw std::runtime_error(
            "The pinned llama.cpp CPU runtime could not load model: " + path_string);
    }

    const auto* vocab = llama_model_get_vocab(impl->model);
    if (!vocab) {
        throw std::runtime_error("The pinned llama.cpp model did not expose a vocabulary.");
    }
    const auto vocabulary_size = llama_vocab_n_tokens(vocab);
    if (vocabulary_size <= 0) {
        throw std::runtime_error("The pinned llama.cpp model has an invalid vocabulary size.");
    }
    impl->vocabulary_size = static_cast<std::size_t>(vocabulary_size);
    return std::unique_ptr<LlamaCppModel>(
        new LlamaCppModel(std::move(impl)));
#else
    (void) path;
    throw std::runtime_error(
        "This build has no pinned llama.cpp runtime. Configure with "
        "-DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON.");
#endif
}

std::size_t LlamaCppModel::vocabulary_size() const noexcept {
#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
    return impl_ ? impl_->vocabulary_size : 0U;
#else
    return 0U;
#endif
}

void* LlamaCppModel::native_handle() const noexcept {
#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
    return impl_ ? static_cast<void*>(impl_->model) : nullptr;
#else
    return nullptr;
#endif
}

LlamaCppExecutionContext::LlamaCppExecutionContext(
    LlamaCppModel& model,
    std::size_t max_context)
    : impl_(std::make_unique<Impl>()) {
#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
    if (!model.impl_ || !model.impl_->model || max_context == 0U
        || max_context > static_cast<std::size_t>(
            std::numeric_limits<llama_pos>::max())
        || max_context > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(
            "llama.cpp execution context requires a loaded model and valid context size.");
    }

    impl_->model_owner = std::shared_ptr<void>(
        model.impl_, static_cast<void*>(model.impl_.get()));
    impl_->model = static_cast<llama_model*>(model.native_handle());
    impl_->vocabulary_size = model.vocabulary_size();
    impl_->max_context = max_context;

    auto params = llama_context_default_params();
    params.n_ctx = static_cast<std::uint32_t>(max_context);
    params.n_batch = static_cast<std::uint32_t>(
        std::min(max_context, kBatchSize));
    params.n_ubatch = static_cast<std::uint32_t>(
        std::min<std::size_t>(params.n_batch, kMicroBatchSize));
    params.n_seq_max = 1U;
    params.n_threads = static_cast<std::int32_t>(kCpuThreads);
    params.n_threads_batch = static_cast<std::int32_t>(kCpuThreads);

    impl_->context = llama_init_from_model(impl_->model, params);
    if (!impl_->context) {
        throw std::runtime_error("The pinned llama.cpp CPU context could not be created.");
    }
    impl_->batch = llama_batch_ext_init(impl_->context);
    if (!impl_->batch) {
        throw std::runtime_error("The pinned llama.cpp token batch could not be allocated.");
    }
#else
    (void) model;
    (void) max_context;
    throw std::runtime_error(
        "This build has no pinned llama.cpp runtime. Configure with "
        "-DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON.");
#endif
}

LlamaCppExecutionContext::~LlamaCppExecutionContext() = default;

std::span<const float> LlamaCppExecutionContext::forward_tokens_view(
    std::span<const std::uint32_t> token_ids) {
#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
    const float* logits = impl_->process_tokens(token_ids, true);
    return std::span<const float>(logits, impl_->vocabulary_size);
#else
    (void) token_ids;
    throw std::runtime_error("The pinned llama.cpp runtime is not available in this build.");
#endif
}

std::span<const float> LlamaCppExecutionContext::forward_token_view(
    std::uint32_t token_id) {
    const std::array<std::uint32_t, 1> token_ids{token_id};
    return forward_tokens_view(token_ids);
}

void LlamaCppExecutionContext::evaluate_tokens(
    std::span<const std::uint32_t> token_ids) {
#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
    (void) impl_->process_tokens(token_ids, false);
#else
    (void) token_ids;
    throw std::runtime_error("The pinned llama.cpp runtime is not available in this build.");
#endif
}

void LlamaCppExecutionContext::evaluate_token(std::uint32_t token_id) {
    const std::array<std::uint32_t, 1> token_ids{token_id};
    evaluate_tokens(token_ids);
}

std::vector<float> LlamaCppExecutionContext::forward_tokens(
    std::span<const std::uint32_t> token_ids) {
    const auto logits = forward_tokens_view(token_ids);
    return std::vector<float>(logits.begin(), logits.end());
}

std::vector<float> LlamaCppExecutionContext::forward_token(
    std::uint32_t token_id) {
    const auto logits = forward_token_view(token_id);
    return std::vector<float>(logits.begin(), logits.end());
}

void LlamaCppExecutionContext::reset() noexcept {
#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
    if (impl_ && impl_->context) {
        // Match the pinned llama.cpp comparator, which clears recurrent and KV
        // memory with data=true before each independent prompt evaluation.
        llama_memory_clear(llama_get_memory(impl_->context), true);
        impl_->position = 0U;
        impl_->failed = false;
    }
#endif
}

std::size_t LlamaCppExecutionContext::position() const noexcept {
#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
    return impl_ ? impl_->position : 0U;
#else
    return 0U;
#endif
}

std::size_t LlamaCppExecutionContext::max_context() const noexcept {
#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
    return impl_ ? impl_->max_context : 0U;
#else
    return 0U;
#endif
}

std::size_t LlamaCppExecutionContext::cpu_threads() const noexcept {
#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
    return kCpuThreads;
#else
    return 0U;
#endif
}

bool LlamaCppExecutionContext::failed() const noexcept {
#if INFERENCE_HAS_LLAMA_CPP_RUNTIME
    return impl_ && impl_->failed;
#else
    return true;
#endif
}

} // namespace inference
