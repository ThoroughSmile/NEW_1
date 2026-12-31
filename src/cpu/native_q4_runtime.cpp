#include "inference/cpu/native_q4_runtime.hpp"
#include "inference/model/qwen35_tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <string>
#include <utility>

#ifndef INFERENCE_HAS_NATIVE_Q4_BACKEND
#define INFERENCE_HAS_NATIVE_Q4_BACKEND 0
#endif
#ifndef INFERENCE_HAS_NATIVE_Q4_NL_PROFILE
#define INFERENCE_HAS_NATIVE_Q4_NL_PROFILE 0
#endif

#if INFERENCE_HAS_NATIVE_Q4_BACKEND
#include "qwen35x/compiler/compiler.h"
#include "qwen35x/cpu/q4_dot4.h"
#include "qwen35x/runtime/cpu_engine.h"
#include "qwen35x/tokenizer/tokenizer.h"
#endif

namespace inference {

#if INFERENCE_HAS_NATIVE_Q4_BACKEND
namespace {

class NativeQ4SamplingConstraint final : public qwen35x::CpuSamplingConstraint {
public:
    NativeQ4SamplingConstraint(
        std::vector<std::int32_t> undefined_token_ids,
        std::size_t vocabulary_size,
        float presence_penalty)
        : undefined_token_ids_(std::move(undefined_token_ids)),
          seen_tokens_(vocabulary_size, false),
          presence_penalty_(presence_penalty) {
        std::sort(undefined_token_ids_.begin(), undefined_token_ids_.end());
        undefined_token_ids_.erase(
            std::unique(undefined_token_ids_.begin(), undefined_token_ids_.end()),
            undefined_token_ids_.end());
        // Presence penalty applies only to tokens accepted from this
        // completion, not to the input prompt. accept() maintains this list.
    }

    bool apply(float* logits, std::size_t count, std::string& error) override {
        if (!logits || count == 0U || count != seen_tokens_.size()) {
            error = "Native Q4 sampling received an invalid logits vector.";
            return false;
        }
        if (presence_penalty_ > 0.0F) {
            for (const auto token : seen_token_ids_) {
                if (token < 0 || static_cast<std::size_t>(token) >= count) {
                    error = "Tracked presence-penalty token is outside the logits vector.";
                    return false;
                }
                const auto index = static_cast<std::size_t>(token);
                if (std::isfinite(logits[index])) logits[index] -= presence_penalty_;
            }
        }
        const auto negative_infinity = -std::numeric_limits<float>::infinity();
        for (const auto token : undefined_token_ids_) {
            if (token < 0 || static_cast<std::size_t>(token) >= count) {
                error = "Validated undefined token ID is outside the current logits vector.";
                return false;
            }
            logits[static_cast<std::size_t>(token)] = negative_infinity;
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (std::isfinite(logits[i])) return true;
        }
        error = "No finite logits remain after native Q4 sampling constraints.";
        return false;
    }

    bool accept(std::int32_t token, std::string& error) override {
        if (token < 0 || static_cast<std::size_t>(token) >= seen_tokens_.size()) {
            error = "Native Q4 selected a token outside its validated tokenizer.";
            return false;
        }
        if (std::binary_search(undefined_token_ids_.begin(), undefined_token_ids_.end(), token)) {
            error = "Native Q4 attempted to select an ID absent from its validated tokenizer.";
            return false;
        }
        const auto index = static_cast<std::size_t>(token);
        if (!seen_tokens_[index]) {
            seen_tokens_[index] = true;
            seen_token_ids_.push_back(token);
        }
        return true;
    }

    std::unique_ptr<qwen35x::CpuSamplingConstraint> fork_for_greedy_draft() const override {
        return std::make_unique<NativeQ4SamplingConstraint>(*this);
    }

private:
    std::vector<std::int32_t> undefined_token_ids_;
    std::vector<bool> seen_tokens_;
    std::vector<std::int32_t> seen_token_ids_;
    float presence_penalty_{0.0F};
};


std::string csv_field(std::string_view value) {
    if (value.find_first_of(",\"\r\n") == std::string_view::npos) {
        return std::string(value);
    }
    std::string escaped = "\"";
    for (const char c : value) {
        if (c == '"') escaped += "\"\"";
        else escaped.push_back(c);
    }
    escaped.push_back('"');
    return escaped;
}

} // namespace

struct NativeQ4Runtime::Impl {
    std::shared_ptr<const qwen35x::CpuModel> model;
    // Declare profile sinks before the engine: members are destroyed in
    // reverse declaration order, so the engine must die before its sinks.
    std::vector<qwen35x::CpuDecodeStage> operation_profile;
    std::vector<qwen35x::CpuPrefillStage> prefill_profile;
    std::unique_ptr<qwen35x::CpuEngine> engine;
    std::mutex engine_mutex;
    qwen35x::QwenTokenizer tokenizer;
    std::vector<std::int32_t> undefined_token_ids;
    bool profile_enabled{false};
    bool tokenizer_validated{false};
    std::size_t vocabulary_size{0};
    std::size_t cpu_threads{0};
    std::size_t max_context{0};
};
#else
struct NativeQ4Runtime::Impl {};
#endif

NativeQ4Runtime::NativeQ4Runtime(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

NativeQ4Runtime::~NativeQ4Runtime() = default;

std::unique_ptr<NativeQ4Runtime> NativeQ4Runtime::load(
    const std::filesystem::path& model_directory,
    const std::filesystem::path& weights_path,
    std::size_t cpu_threads,
    std::size_t max_context,
    bool force_avx2,
    bool enable_profile) {
#if INFERENCE_HAS_NATIVE_Q4_BACKEND
    if (model_directory.empty() || weights_path.empty()
        || cpu_threads == 0U || cpu_threads > 64U
        || max_context == 0U
        || max_context > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Native Q4 model paths, CPU thread count or context limit are invalid.");
    }

    std::string error;
    auto profile = qwen35x::ProfileLoader::load_from_hf_directory(
        model_directory.string(), error);
    if (!profile) {
        throw std::runtime_error("Could not read the native Qwen3.5 model profile: " + error);
    }
    if (profile->family != "qwen3.5" || profile->text.vocab_size <= 0) {
        throw std::runtime_error("The native Q4 checkpoint is not a supported Qwen3.5 text model.");
    }

    qwen35x::QwenTokenizer native_tokenizer;
    if (!qwen35x::QwenTokenizer::load_from_hf_directory(
            model_directory.string(), native_tokenizer, error)) {
        throw std::runtime_error("Could not load the native Q4 tokenizer: " + error);
    }
    // The model output matrix can contain reserved/padded rows beyond the
    // tokenizer's highest assigned ID. Validate defined token mappings below
    // rather than requiring tokenizer max-ID count == model embedding rows.

    qwen35x::CpuLoadOptions load_options;
    load_options.model_dir = model_directory.string();
    load_options.cpu_q4_h128_path = weights_path.string();
    load_options.cpu_q8_backend = force_avx2
        ? qwen35x::cpu::Q8_0Backend::avx2
        : qwen35x::cpu::Q8_0Backend::auto_select;
    auto model = qwen35x::CpuModel::load(*profile, load_options, error);
    if (force_avx2 && model
        && model->backend() != qwen35x::cpu::Q8_0Backend::avx2) {
        throw std::runtime_error(
            "AVX2 was requested for the matched benchmark but the native runtime did not select AVX2.");
    }
    if (!model) {
        throw std::runtime_error("Could not load native Q4 weights: " + error);
    }

    qwen35x::CpuEngineConfig engine_config;
    engine_config.threads = static_cast<int>(cpu_threads);
    engine_config.max_context = max_context;
    engine_config.max_resident_requests = 1;

    // The upstream engine retains these caller-owned sink pointers. Allocate
    // Impl and its vectors before engine creation so their addresses remain valid.
    auto impl = std::make_unique<Impl>();
    impl->model = std::move(model);
    impl->profile_enabled = enable_profile;
    if (enable_profile) {
        engine_config.operation_profile = &impl->operation_profile;
        engine_config.prefill_profile = &impl->prefill_profile;
    }
    auto engine = qwen35x::CpuEngine::create(impl->model, engine_config, error);
    if (!engine) {
        throw std::runtime_error("Could not initialize the native Q4 CPU executor: " + error);
    }
    impl->engine = std::move(engine);
    impl->tokenizer = std::move(native_tokenizer);
    impl->vocabulary_size = static_cast<std::size_t>(profile->text.vocab_size);
    impl->cpu_threads = cpu_threads;
    impl->max_context = max_context;
    return std::unique_ptr<NativeQ4Runtime>(
        new NativeQ4Runtime(std::move(impl)));
#else
    (void)model_directory;
    (void)weights_path;
    (void)cpu_threads;
    (void)max_context;
    (void)force_avx2;
    (void)enable_profile;
    throw std::runtime_error(
        "This build does not include the optional native Q4 backend. "
        "Configure with -DINFERENCE_ENABLE_NATIVE_Q4_BACKEND=ON.");
#endif
}

NativeQ4RunStats NativeQ4Runtime::generate(
    std::span<const std::uint32_t> prompt_tokens,
    std::size_t max_new_tokens,
    const NativeQ4SamplingOptions& sampling,
    std::uint64_t seed,
    std::span<const std::uint32_t> stop_token_ids,
    std::span<const std::uint32_t> forced_output_tokens,
    const std::function<void(std::uint32_t)>& on_token,
    const std::function<void()>& on_prefill) {
#if INFERENCE_HAS_NATIVE_Q4_BACKEND
    // CpuEngine exposes a single-owner API; serialize daemon requests that
    // arrive on different HTTP worker threads.
    std::lock_guard<std::mutex> engine_lock(impl_->engine_mutex);
    if (!impl_->tokenizer_validated) {
        throw std::logic_error("Native Q4 token mappings must be validated before generation.");
    }
    if (prompt_tokens.empty() || max_new_tokens == 0U
        || prompt_tokens.size() > impl_->max_context
        || max_new_tokens - 1U > impl_->max_context - prompt_tokens.size()) {
        throw std::length_error("Native Q4 prompt and generation exceed the configured context.");
    }
    if (!forced_output_tokens.empty() && forced_output_tokens.size() != max_new_tokens) {
        throw std::invalid_argument("Forced native Q4 output length must match max_new_tokens.");
    }
    if (!std::isfinite(sampling.presence_penalty) || sampling.presence_penalty < 0.0F
        || sampling.presence_penalty > 2.0F
        || !std::isfinite(sampling.repetition_penalty) || sampling.repetition_penalty < 1.0F
        || sampling.repetition_penalty > 2.0F) {
        throw std::invalid_argument("Native Q4 presence penalty must be 0..2 and repetition penalty must be 1..2.");
    }
    if (seed > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::out_of_range("Native Q4 sampling seed exceeds the supported signed 64-bit range.");
    }

    const auto validate_defined_id = [&](std::uint32_t token, std::string_view role) {
        if (token >= impl_->vocabulary_size
            || token > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::out_of_range(std::string(role) + " token is outside the native Q4 model vocabulary.");
        }
        if (!impl_->tokenizer.id_to_token(static_cast<std::int32_t>(token))) {
            throw std::invalid_argument(
                std::string(role) + " token ID " + std::to_string(token)
                + " is an undefined/reserved native tokenizer row.");
        }
    };

    qwen35x::CpuRequestSpec request;
    request.prompt_tokens.reserve(prompt_tokens.size());
    for (const auto token : prompt_tokens) {
        validate_defined_id(token, "Prompt");
        request.prompt_tokens.push_back(static_cast<std::int32_t>(token));
    }
    request.max_new_tokens = max_new_tokens;
    request.sampling.temperature = sampling.temperature;
    request.sampling.top_p = sampling.top_p;
    request.sampling.top_k = sampling.top_k;
    request.sampling.repetition_penalty = sampling.repetition_penalty;
    request.sampling.seed = static_cast<std::int64_t>(seed);
    // Keep undefined tokenizer rows masked and apply Qwen's presence penalty
    // for ordinary sampled chat. Forced-token benchmark requests stay unchanged.
    if (forced_output_tokens.empty()
        && (!impl_->undefined_token_ids.empty() || sampling.presence_penalty > 0.0F)) {
        request.sampling_constraint = std::make_shared<NativeQ4SamplingConstraint>(
            impl_->undefined_token_ids, impl_->vocabulary_size,
            sampling.presence_penalty);
    }

    request.stop_token_ids.reserve(stop_token_ids.size());
    for (const auto token : stop_token_ids) {
        validate_defined_id(token, "Stop");
        request.stop_token_ids.push_back(static_cast<std::int32_t>(token));
    }
    if (!forced_output_tokens.empty()) {
        request.forced_output_tokens.reserve(forced_output_tokens.size());
        for (const auto token : forced_output_tokens) {
            validate_defined_id(token, "Forced output");
            request.forced_output_tokens.push_back(static_cast<std::int32_t>(token));
        }
    }

    std::string error;
    const auto request_id = impl_->engine->submit(std::move(request), error);
    if (request_id == 0U) {
        throw std::runtime_error("Native Q4 request was rejected: " + error);
    }

    NativeQ4RunStats stats;
    stats.prompt_tokens = prompt_tokens.size();
    std::size_t streamed_tokens = 0U;
    bool prefill_notified = false;
    try {
        for (;;) {
            qwen35x::CpuRequestResult result;
            if (!impl_->engine->result(request_id, result)) {
                throw std::runtime_error("Native Q4 executor lost the active request.");
            }
            if (result.status == qwen35x::CpuRequestStatus::failed) {
                throw std::runtime_error("Native Q4 inference failed: " + result.error);
            }
            if (!prefill_notified
                && (result.status == qwen35x::CpuRequestStatus::decode
                    || result.status == qwen35x::CpuRequestStatus::complete)) {
                if (on_prefill) on_prefill();
                prefill_notified = true;
            }

            while (streamed_tokens < result.output_tokens.size()) {
                const auto token = static_cast<std::uint32_t>(
                    result.output_tokens[streamed_tokens++]);
                if (token >= impl_->vocabulary_size
                    || token > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())
                    || !impl_->tokenizer.id_to_token(static_cast<std::int32_t>(token))) {
                    throw std::runtime_error(
                        "Native Q4 emitted a token ID absent from its validated HF tokenizer: "
                        + std::to_string(token));
                }
                stats.output_tokens.push_back(token);
                if (on_token) on_token(token);
            }

            if (result.status == qwen35x::CpuRequestStatus::complete) {
                stats.generated_tokens = result.generated_tokens;
                stats.decode_forwards = result.decode_forwards;
                stats.prefill_ms = result.prefill_ms;
                stats.decode_ms = result.decode_ms;
                break;
            }
            if (result.status != qwen35x::CpuRequestStatus::prefill
                && result.status != qwen35x::CpuRequestStatus::decode) {
                throw std::runtime_error("Native Q4 executor returned an unexpected request state.");
            }
            if (!impl_->engine->advance(request_id, error)) {
                throw std::runtime_error("Native Q4 execution step failed: " + error);
            }
        }
        impl_->engine->release(request_id);
        return stats;
    } catch (...) {
        impl_->engine->release(request_id);
        throw;
    }
#else
    (void)prompt_tokens;
    (void)max_new_tokens;
    (void)sampling;
    (void)seed;
    (void)stop_token_ids;
    (void)forced_output_tokens;
    (void)on_token;
    (void)on_prefill;
    throw std::runtime_error("This build does not include the optional native Q4 backend.");
#endif
}


void NativeQ4Runtime::clear_profile() {
#if INFERENCE_HAS_NATIVE_Q4_BACKEND
    std::lock_guard<std::mutex> lock(impl_->engine_mutex);
    if (!impl_->profile_enabled) throw std::logic_error("Profiling was not enabled.");
    impl_->operation_profile.clear();
    impl_->prefill_profile.clear();
#if INFERENCE_HAS_NATIVE_Q4_NL_PROFILE
    qwen35x::cpu::q4_dot4_nl_profile_reset();
#endif
#else
    throw std::runtime_error("Native Q4 profiling is unavailable because the backend is not compiled.");
#endif
}

std::size_t NativeQ4Runtime::profile_operation_count() {
#if INFERENCE_HAS_NATIVE_Q4_BACKEND
    std::lock_guard<std::mutex> lock(impl_->engine_mutex);
    return impl_->operation_profile.size();
#else
    return 0U;
#endif
}

std::size_t NativeQ4Runtime::profile_prefill_count() {
#if INFERENCE_HAS_NATIVE_Q4_BACKEND
    std::lock_guard<std::mutex> lock(impl_->engine_mutex);
    return impl_->prefill_profile.size();
#else
    return 0U;
#endif
}

void NativeQ4Runtime::write_profile_files(
    const std::filesystem::path& prefix,
    const NativeQ4RunStats& stats) {
#if INFERENCE_HAS_NATIVE_Q4_BACKEND
    std::lock_guard<std::mutex> lock(impl_->engine_mutex);
    if (!impl_->profile_enabled) throw std::logic_error("Profiling was not enabled.");
    if (!prefix.parent_path().empty()) std::filesystem::create_directories(prefix.parent_path());

    const auto base = prefix.string();
    std::ofstream operations(base + ".operations.csv", std::ios::binary);
    if (!operations) throw std::runtime_error("Could not create operation profile CSV.");
    operations << std::setprecision(12)
        << "kind,rows,columns,vectors,prepare_ms,wall_ms,dispatch_ms,caller_ms,wait_ms,participants,q4_policy\n";
    for (const auto& e : impl_->operation_profile) {
        operations << csv_field(e.kind) << ',' << e.rows << ',' << e.columns << ',' << e.vectors << ','
            << e.prepare_ms << ',' << e.wall_ms << ',' << e.dispatch_ms << ',' << e.caller_ms << ','
            << e.wait_ms << ',' << e.participants << ',' << csv_field(e.q4_policy ? e.q4_policy : "") << '\n';
    }
    if (!operations) throw std::runtime_error("Failed writing operation profile CSV.");

    std::ofstream prefill(base + ".prefill.csv", std::ios::binary);
    if (!prefill) throw std::runtime_error("Could not create prefill profile CSV.");
    prefill << std::setprecision(12)
        << "kind,kernel,position,tokens,participants,query_tile,kv_tile,shared_gqa,query_key_pairs,"
           "projection_ms,prepare_ms,attention_wall_ms,output_ms,conv_ms,head_prepare_ms,activation_ms,"
           "post_ms,pack_worker_ms,qk_worker_ms,softmax_worker_ms,pv_worker_ms\n";
    for (const auto& e : impl_->prefill_profile) {
        prefill << csv_field(e.kind) << ',' << csv_field(e.kernel) << ',' << e.position << ',' << e.tokens << ','
            << e.participants << ',' << e.query_tile << ',' << e.kv_tile << ','
            << (e.shared_gqa ? "true" : "false") << ',' << e.query_key_pairs << ','
            << e.projection_ms << ',' << e.prepare_ms << ',' << e.attention_wall_ms << ',' << e.output_ms << ','
            << e.conv_ms << ',' << e.head_prepare_ms << ',' << e.activation_ms << ',' << e.post_ms << ','
            << e.pack_worker_ms << ',' << e.qk_worker_ms << ',' << e.softmax_worker_ms << ',' << e.pv_worker_ms << '\n';
    }
    if (!prefill) throw std::runtime_error("Failed writing prefill profile CSV.");

#if INFERENCE_HAS_NATIVE_Q4_NL_PROFILE
    const auto nl_profile = qwen35x::cpu::q4_dot4_nl_profile_snapshot();
#endif
    std::ofstream metadata(base + ".metadata.json", std::ios::binary);
    if (!metadata) throw std::runtime_error("Could not create profile metadata JSON.");
    metadata << std::setprecision(12)
        << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"engine\": \"native-q4-h128-dot4\",\n"
        << "  \"selected_backend\": \"" << selected_backend_name() << "\",\n"
        << "  \"cpu_threads\": " << impl_->cpu_threads << ",\n"
        << "  \"prompt_tokens\": " << stats.prompt_tokens << ",\n"
        << "  \"generated_tokens\": " << stats.generated_tokens << ",\n"
        << "  \"decode_forwards\": " << stats.decode_forwards << ",\n"
        << "  \"prefill_ms\": " << stats.prefill_ms << ",\n"
        << "  \"decode_ms\": " << stats.decode_ms << ",\n"
        << "  \"operation_record_count\": " << impl_->operation_profile.size() << ",\n"
        << "  \"prefill_record_count\": " << impl_->prefill_profile.size() << ",\n"
#if INFERENCE_HAS_NATIVE_Q4_NL_PROFILE
        << "  \"q4_nl_detail_profiled\": true,\n"
        << "  \"q4_nl_weight_decode_sampled_worker_ms\": " << static_cast<double>(nl_profile.weight_decode_sampled_ns) / 1.0e6 << ",\n"
        << "  \"q4_nl_dot4_compute_sampled_worker_ms\": " << static_cast<double>(nl_profile.dot4_compute_sampled_ns) / 1.0e6 << ",\n"
        << "  \"q4_nl_sample_count\": " << nl_profile.sample_count << ",\n"
        << "  \"q4_nl_sample_interval_blocks\": " << nl_profile.sample_interval_blocks << ",\n"
#else
        << "  \"q4_nl_detail_profiled\": false,\n"
#endif
        << "  \"worker_interval_note\": \"All *_worker_ms timing fields are summed elapsed intervals across CPU workers, not wall time or OS CPU accounting.\"\n"
        << "}\n";
    if (!metadata) throw std::runtime_error("Failed writing profile metadata JSON.");
#else
    (void)prefix;
    (void)stats;
    throw std::runtime_error("Native Q4 profiling is unavailable because the backend is not compiled.");
#endif
}

std::size_t NativeQ4Runtime::vocabulary_size() const noexcept {
#if INFERENCE_HAS_NATIVE_Q4_BACKEND
    return impl_->vocabulary_size;
#else
    return 0U;
#endif
}

bool NativeQ4Runtime::tokenizer_matches(
    const Qwen35Tokenizer& tokenizer,
    std::string* diagnostic) const {
#if INFERENCE_HAS_NATIVE_Q4_BACKEND
    impl_->tokenizer_validated = false;
    impl_->undefined_token_ids.clear();
    if (diagnostic) diagnostic->clear();
    const auto fail = [&](std::string message) {
        impl_->undefined_token_ids.clear();
        impl_->tokenizer_validated = false;
        if (diagnostic) *diagnostic = std::move(message);
        return false;
    };
    std::vector<std::int32_t> undefined_token_ids;
    const auto describe = [](const std::optional<std::string>& token) {
        if (!token) return std::string("<undefined>");
        constexpr char hex[] = "0123456789ABCDEF";
        std::string result = "\"";
        for (const unsigned char byte : *token) {
            if (byte >= 0x20U && byte <= 0x7eU && byte != '\\' && byte != '"') {
                result.push_back(static_cast<char>(byte));
            } else if (byte == '\\') {
                result += "\\\\";
            } else if (byte == '"') {
                result += "\\\"";
            } else {
                result += "\\x";
                result.push_back(hex[(byte >> 4U) & 0x0fU]);
                result.push_back(hex[byte & 0x0fU]);
            }
        }
        result.push_back('"');
        return result;
    };
    if (impl_->vocabulary_size != tokenizer.vocabulary_size()) {
        return fail(
            "vocabulary dimensions differ: native model rows="
            + std::to_string(impl_->vocabulary_size)
            + ", GGUF tokenizer rows="
            + std::to_string(tokenizer.vocabulary_size()));
    }
    std::size_t unused_padding_rows = 0U;
    for (std::size_t id = 0; id < impl_->vocabulary_size; ++id) {
        const auto native_token = impl_->tokenizer.id_to_token(static_cast<std::int32_t>(id));
        const auto gguf_view = tokenizer.token_text(id);
        const bool native_defined = native_token.has_value();
        const bool gguf_defined = gguf_view.has_value() && !gguf_view->empty();
        const bool gguf_unused_pad = tokenizer.is_unused_padding_token(id);
        if (!native_defined) {
            undefined_token_ids.push_back(static_cast<std::int32_t>(id));
        }

        // llama.cpp's GPT-2 BPE converter fills missing HF vocabulary IDs with
        // [PAD{id}] / TokenType.UNUSED. These are not semantic tokenizer IDs.
        // Exempt only this exact sentinel when the native tokenizer also has
        // no token at that ID. A native token may never map onto a GGUF pad row.
        if (gguf_unused_pad) {
            if (native_defined) {
                std::optional<std::string> gguf_token{std::string(*gguf_view)};
                return fail(
                    "token ID " + std::to_string(id)
                    + " is defined natively but marked as canonical GGUF UNUSED padding: native="
                    + describe(native_token) + ", GGUF=" + describe(gguf_token));
            }
            ++unused_padding_rows;
            continue;
        }

        if (native_defined != gguf_defined) {
            std::optional<std::string> gguf_token;
            if (gguf_defined) gguf_token = std::string(*gguf_view);
            return fail(
                "token ID " + std::to_string(id) + " definition differs: native="
                + describe(native_token) + ", GGUF=" + describe(gguf_token));
        }
        if (native_defined && std::string_view(*native_token) != *gguf_view) {
            std::optional<std::string> gguf_token{std::string(*gguf_view)};
            return fail(
                "token ID " + std::to_string(id) + " text differs: native="
                + describe(native_token) + ", GGUF=" + describe(gguf_token));
        }
    }
    impl_->undefined_token_ids = std::move(undefined_token_ids);
    impl_->tokenizer_validated = true;
    if (diagnostic) {
        *diagnostic = "all defined token IDs and strings match exactly; skipped "
            + std::to_string(unused_padding_rows)
            + " canonical GGUF [PAD{id}] rows marked TokenType.UNUSED; masked "
            + std::to_string(impl_->undefined_token_ids.size())
            + " undefined native tokenizer IDs during generation";
    }
    return true;
#else
    (void)tokenizer;
    if (diagnostic) *diagnostic = "native Q4 support is not compiled into this build";
    return false;
#endif
}

std::size_t NativeQ4Runtime::cpu_threads() const noexcept {
#if INFERENCE_HAS_NATIVE_Q4_BACKEND
    return impl_->cpu_threads;
#else
    return 0U;
#endif
}

const char* NativeQ4Runtime::selected_backend_name() const noexcept {
#if INFERENCE_HAS_NATIVE_Q4_BACKEND
    return qwen35x::cpu::q8_0_backend_name(impl_->model->backend());
#else
    return "unavailable";
#endif
}

std::size_t NativeQ4Runtime::max_context() const noexcept {
#if INFERENCE_HAS_NATIVE_Q4_BACKEND
    return impl_->max_context;
#else
    return 0U;
#endif
}

} // namespace inference
