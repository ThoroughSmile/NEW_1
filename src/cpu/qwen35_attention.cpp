#include "inference/cpu/qwen35_attention.hpp"

#include "inference/cpu/operators_f32.hpp"
#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#ifndef INFERENCE_HAS_AVX2_KERNEL
#define INFERENCE_HAS_AVX2_KERNEL 0
#endif

#ifndef INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE
#define INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE 0
#endif

#if INFERENCE_HAS_AVX2_KERNEL
namespace inference {
float qwen35_attention_dot_f32_avx2(
    std::span<const float>, std::span<const float>);
void qwen35_attention_weighted_accumulate_f32_avx2(
    std::span<float>, std::span<const float>, float);
void qwen35_attention_dot4_f32_avx2(
    const std::array<std::span<const float>, 4>&,
    std::span<const float>, std::array<float, 4>&);
void qwen35_attention_weighted_accumulate4_f32_avx2(
    const std::array<std::span<float>, 4>&,
    std::span<const float>, const std::array<float, 4>&);
bool qwen35_attention_prefill_grouped_tiled_avx2_unchecked(
    std::span<const float>, std::span<const float>, std::span<const float>,
    std::size_t, std::size_t, std::span<float>);
bool qwen35_attention_decode_grouped_cached_tiled_avx2_unchecked(
    std::span<const float>, std::span<const float>, std::span<const float>,
    std::size_t, std::size_t, Qwen35AttentionKeyPanelCache&, std::span<float>);
}
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace inference {
namespace {

std::size_t checked_product(std::size_t a, std::size_t b, const char* label) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::invalid_argument(std::string(label) + " dimensions overflow size_t.");
    }
    return a * b;
}

std::string tensor_name(std::size_t layer, const char* base, const char* suffix = nullptr) {
    std::string name = "blk." + std::to_string(layer) + "." + base;
    if (suffix && *suffix) {
        name += ".";
        name += suffix;
    }
    return name;
}

void add_residual(std::span<const float> residual,
                  std::span<const float> branch,
                  std::span<float> output) {
    if (residual.size() != branch.size() || output.size() != residual.size()) {
        throw std::invalid_argument("Residual add spans have incompatible sizes.");
    }
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] = residual[i] + branch[i];
    }
}

void prepare_text_rope(
    Qwen35FullAttentionLayerState& state,
    std::size_t rotary_dimensions,
    std::size_t position,
    double frequency_base) {
    if (rotary_dimensions == 0 || (rotary_dimensions % 2U) != 0U
        || !(frequency_base > 0.0) || !std::isfinite(frequency_base)) {
        throw std::invalid_argument("RoPE dimensions or frequency base are invalid.");
    }
    const auto pair_count = rotary_dimensions / 2U;
    if (state.rope_frequencies.size() != pair_count
        || state.rope_cosine.size() != pair_count
        || state.rope_sine.size() != pair_count) {
        state.rope_frequencies.resize(pair_count);
        state.rope_cosine.resize(pair_count);
        state.rope_sine.resize(pair_count);
        state.rope_frequency_base = 0.0;
    }
    if (state.rope_frequency_base != frequency_base) {
        for (std::size_t pair = 0; pair < pair_count; ++pair) {
            state.rope_frequencies[pair] = std::pow(
                frequency_base,
                -static_cast<double>(2U * pair) / static_cast<double>(rotary_dimensions));
        }
        state.rope_frequency_base = frequency_base;
    }

    const double position_value = static_cast<double>(position);
    for (std::size_t pair = 0; pair < pair_count; ++pair) {
        const double angle = position_value * state.rope_frequencies[pair];
        state.rope_cosine[pair] = static_cast<float>(std::cos(angle));
        state.rope_sine[pair] = static_cast<float>(std::sin(angle));
    }
}

void apply_text_rope(
    std::span<float> vector,
    std::size_t rotary_dimensions,
    std::span<const float> cosine,
    std::span<const float> sine) {
    const auto pair_count = rotary_dimensions / 2U;
    if (rotary_dimensions == 0 || rotary_dimensions > vector.size()
        || (rotary_dimensions % 2U) != 0U
        || cosine.size() != pair_count || sine.size() != pair_count) {
        throw std::invalid_argument("RoPE vector and angle-table dimensions are invalid.");
    }
    for (std::size_t pair = 0; pair < pair_count; ++pair) {
        const float even = vector[pair * 2U];
        const float odd = vector[pair * 2U + 1U];
        const float cos_value = cosine[pair];
        const float sin_value = sine[pair];
        vector[pair * 2U] = even * cos_value - odd * sin_value;
        vector[pair * 2U + 1U] = even * sin_value + odd * cos_value;
    }
}

void run_feed_forward(
    Qwen35WeightStore& weights,
    std::size_t layer_index,
    const Qwen35Config& config,
    std::span<const float> residual,
    std::span<float> output,
    Qwen35FeedForwardScratch& scratch) {
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    using FfnStepProfileClock = std::chrono::steady_clock;
    const auto ffn_total_started = FfnStepProfileClock::now();
    auto ffn_phase_started = ffn_total_started;
    double ffn_norm_ms = 0.0;
    double ffn_gate_up_ms = 0.0;
    double ffn_swiglu_ms = 0.0;
    double ffn_down_ms = 0.0;
#endif

    const auto name = [&](const char* base, const char* suffix = nullptr) {
        return tensor_name(layer_index, base, suffix);
    };
    const auto embedding = static_cast<std::size_t>(config.embedding_length);
    const auto ffn = static_cast<std::size_t>(config.feed_forward_length);
    if (residual.size() != embedding || output.size() != embedding) {
        throw std::invalid_argument("Feed-forward residual/output dimensions are invalid.");
    }
    scratch.resize(embedding, ffn);
    const auto& norm_weight = weights.tensor(name("post_attention_norm", "weight")).values;
    rms_norm_f32(residual, norm_weight, 1.0e-6F, scratch.normalized);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_norm_ms = std::chrono::duration<double, std::milli>(
        FfnStepProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnStepProfileClock::now();
#endif
    auto gate = std::span<float>(scratch.gate_up).first(ffn);
    auto up = std::span<float>(scratch.gate_up).subspan(ffn, ffn);
    weights.linear_concat(
        name("ffn_gate", "weight"), name("ffn_up", "weight"),
        scratch.normalized, 1, scratch.gate_up);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_gate_up_ms = std::chrono::duration<double, std::milli>(
        FfnStepProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnStepProfileClock::now();
#endif
    swiglu_f32(gate, up, scratch.activated);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_swiglu_ms = std::chrono::duration<double, std::milli>(
        FfnStepProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnStepProfileClock::now();
#endif
    weights.linear(name("ffn_down", "weight"), scratch.activated, 1, scratch.down);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_down_ms = std::chrono::duration<double, std::milli>(
        FfnStepProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnStepProfileClock::now();
#endif
    add_residual(residual, scratch.down, output);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const double ffn_residual_ms = std::chrono::duration<double, std::milli>(
        FfnStepProfileClock::now() - ffn_phase_started).count();
    std::fprintf(stderr,
        "QWEN_FFN_STEP_PROFILE type=full_attention layer=%zu batch=1 "
        "norm_ms=%.3f gate_up_ms=%.3f swiglu_ms=%.3f down_ms=%.3f "
        "residual_ms=%.3f total_ms=%.3f\n",
        layer_index, ffn_norm_ms, ffn_gate_up_ms, ffn_swiglu_ms,
        ffn_down_ms, ffn_residual_ms,
        std::chrono::duration<double, std::milli>(
            FfnStepProfileClock::now() - ffn_total_started).count());
#endif
}

void run_feed_forward_batch(
    Qwen35WeightStore& weights,
    std::size_t layer_index,
    const Qwen35Config& config,
    std::span<const float> residual,
    std::size_t batch_size,
    std::span<float> output) {
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    using FfnProfileClock = std::chrono::steady_clock;
    const auto ffn_total_started = FfnProfileClock::now();
    auto ffn_phase_started = ffn_total_started;
    double ffn_norm_ms = 0.0;
    double ffn_gate_up_ms = 0.0;
    double ffn_swiglu_ms = 0.0;
    double ffn_down_ms = 0.0;
#endif
    const auto embedding = static_cast<std::size_t>(config.embedding_length);
    const auto ffn = static_cast<std::size_t>(config.feed_forward_length);
    if (batch_size == 0 || embedding > std::numeric_limits<std::size_t>::max() / batch_size
        || ffn > std::numeric_limits<std::size_t>::max() / batch_size
        || residual.size() != embedding * batch_size
        || output.size() != embedding * batch_size) {
        throw std::invalid_argument("Batched feed-forward spans have incompatible dimensions.");
    }
    const auto name = [&](const char* base, const char* suffix = nullptr) {
        return tensor_name(layer_index, base, suffix);
    };
    const auto& norm_weight = weights.tensor(name("post_attention_norm", "weight")).values;
    std::vector<float> normalized(embedding * batch_size);
    rms_norm_batch_feature_major_f32(
        residual, norm_weight, batch_size, 1.0e-6F, normalized);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_norm_ms = std::chrono::duration<double, std::milli>(
        FfnProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnProfileClock::now();
#endif
    std::vector<float> gate_up(2U * ffn * batch_size);
    const auto gate = std::span<float>(gate_up).first(ffn * batch_size);
    const auto up = std::span<float>(gate_up).subspan(ffn * batch_size, ffn * batch_size);
    weights.linear_concat(
        name("ffn_gate", "weight"), name("ffn_up", "weight"),
        normalized, batch_size, gate_up);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_gate_up_ms = std::chrono::duration<double, std::milli>(
        FfnProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnProfileClock::now();
#endif
    swiglu_f32(gate, up, gate);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_swiglu_ms = std::chrono::duration<double, std::milli>(
        FfnProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnProfileClock::now();
#endif
    std::vector<float> down(embedding * batch_size);
    weights.linear(name("ffn_down", "weight"), gate, batch_size, down);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    ffn_down_ms = std::chrono::duration<double, std::milli>(
        FfnProfileClock::now() - ffn_phase_started).count();
    ffn_phase_started = FfnProfileClock::now();
#endif
    for (std::size_t i = 0; i < output.size(); ++i) output[i] = residual[i] + down[i];
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const double ffn_residual_ms = std::chrono::duration<double, std::milli>(
        FfnProfileClock::now() - ffn_phase_started).count();
    const double ffn_total_ms = std::chrono::duration<double, std::milli>(
        FfnProfileClock::now() - ffn_total_started).count();
    std::fprintf(stderr,
        "QWEN_FFN_PROFILE layer=%zu batch=%zu norm_ms=%.3f gate_up_ms=%.3f swiglu_ms=%.3f down_ms=%.3f residual_ms=%.3f total_ms=%.3f\n",
        layer_index, batch_size, ffn_norm_ms, ffn_gate_up_ms,
        ffn_swiglu_ms, ffn_down_ms, ffn_residual_ms, ffn_total_ms);
#endif
}

} // namespace

Qwen35FullAttentionLayerState::Qwen35FullAttentionLayerState(
    std::size_t context_limit, std::size_t key_value_heads, std::size_t dimension)
    : max_context(context_limit), kv_heads(key_value_heads), head_dimension(dimension),
      keys(checked_product(checked_product(context_limit, key_value_heads, "KV cache"),
                           dimension, "KV cache"), 0.0F),
      values(checked_product(checked_product(context_limit, key_value_heads, "KV cache"),
                             dimension, "KV cache"), 0.0F),
      normalized(1024), qkv(5120), queries(2048), gates(2048), attended(2048),
      scores(context_limit), probabilities(context_limit), gated(2048),
      projected(1024), after_attention(1024), rope_frequencies(32),
      rope_cosine(32), rope_sine(32) {
    if (max_context == 0 || kv_heads == 0 || head_dimension == 0) {
        throw std::invalid_argument("KV cache dimensions must be non-zero.");
    }
}

void Qwen35FullAttentionLayerState::reset() noexcept {
    // Only [0, position) is live. Future steps overwrite from position zero,
    // so clearing the unused KV capacity is unnecessary; invalidate packed K.
    packed_key_cache.invalidate();
    position = 0;
}

void qwen35_split_query_gate_f32(
    std::span<const float> interleaved,
    std::size_t head_count,
    std::size_t head_dimension,
    std::span<float> queries,
    std::span<float> gates) {
    if (head_count == 0 || head_dimension == 0) {
        throw std::invalid_argument("Qwen3.5 query/gate dimensions must be non-zero.");
    }
    const auto head_size = checked_product(head_count, head_dimension, "Q/G heads");
    if (head_size > std::numeric_limits<std::size_t>::max() / 2U
        || interleaved.size() != head_size * 2U
        || queries.size() != head_size || gates.size() != head_size) {
        throw std::invalid_argument("Interleaved Qwen3.5 query/gate spans have incompatible dimensions.");
    }

    for (std::size_t head = 0; head < head_count; ++head) {
        const auto source = head * head_dimension * 2U;
        const auto destination = head * head_dimension;
        std::copy_n(interleaved.begin() + static_cast<std::ptrdiff_t>(source),
                    head_dimension,
                    queries.begin() + static_cast<std::ptrdiff_t>(destination));
        std::copy_n(interleaved.begin() + static_cast<std::ptrdiff_t>(source + head_dimension),
                    head_dimension,
                    gates.begin() + static_cast<std::ptrdiff_t>(destination));
    }
}


float qwen35_attention_dot_f32(
    std::span<const float> query,
    std::span<const float> key) {
    if (query.size() != key.size()) {
        throw std::invalid_argument("Attention query/key spans have different sizes.");
    }
#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && query.size() >= 32U) {
        return qwen35_attention_dot_f32_avx2(query, key);
    }
#endif
    float result = 0.0F;
    for (std::size_t index = 0; index < query.size(); ++index) {
        result += query[index] * key[index];
    }
    return result;
}

void qwen35_attention_weighted_accumulate_f32(
    std::span<float> output,
    std::span<const float> value,
    float probability) {
    if (output.size() != value.size() || !std::isfinite(probability)) {
        throw std::invalid_argument("Attention weighted-accumulate spans or probability are invalid.");
    }
#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && output.size() >= 32U) {
        qwen35_attention_weighted_accumulate_f32_avx2(output, value, probability);
        return;
    }
#endif
    for (std::size_t index = 0; index < output.size(); ++index) {
        output[index] += probability * value[index];
    }
}

void qwen35_attention_dot4_f32(
    const std::array<std::span<const float>, 4>& queries,
    std::span<const float> key,
    std::array<float, 4>& scores) {
    for (const auto query : queries) {
        if (query.size() != key.size()) {
            throw std::invalid_argument(
                "Grouped attention query/key spans have different sizes.");
        }
    }
#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && key.size() >= 32U) {
        qwen35_attention_dot4_f32_avx2(queries, key, scores);
        return;
    }
#endif
    for (std::size_t head = 0; head < 4U; ++head) {
        float sum = 0.0F;
        for (std::size_t index = 0; index < key.size(); ++index) {
            sum += queries[head][index] * key[index];
        }
        scores[head] = sum;
    }
}

bool qwen35_attention_prefill_grouped_avx2(
    std::span<const float> queries, std::span<const float> keys,
    std::span<const float> values, std::size_t max_context,
    std::size_t initial_position, std::size_t batch_size,
    std::span<float> output) {
#if INFERENCE_HAS_AVX2_KERNEL
    constexpr std::size_t qh=8U, kvh=2U, d=256U;
    // This specialization is only for the 0.8B GQA geometry. Other valid
    // model shapes must fall back to the portable implementation.
    if (initial_position > max_context || batch_size > max_context-initial_position
        || queries.size()!=batch_size*qh*d || keys.size()!=max_context*kvh*d
        || values.size()!=keys.size() || output.size()!=queries.size()) {
        return false;
    }
    static const CpuCapabilities caps=detect_cpu_capabilities();
    if (batch_size==0U || caps.avx2!=FeatureSupport::Supported
        || caps.fma!=FeatureSupport::Supported) return false;
    return qwen35_attention_prefill_grouped_tiled_avx2_unchecked(
        queries,keys,values,initial_position,batch_size,output);
#else
    (void)queries;(void)keys;(void)values;(void)max_context;
    (void)initial_position;(void)batch_size;(void)output;
    return false;
#endif
}

bool qwen35_attention_decode_grouped_cached_avx2(
    std::span<const float> queries,
    std::span<const float> keys,
    std::span<const float> values,
    std::size_t max_context,
    std::size_t position,
    Qwen35AttentionKeyPanelCache& cache,
    std::span<float> output) {
#if INFERENCE_HAS_AVX2_KERNEL
    constexpr std::size_t query_heads = 8U;
    constexpr std::size_t kv_heads = 2U;
    constexpr std::size_t head_dimension = 256U;
    constexpr std::size_t kv_stride = kv_heads * head_dimension;
    if (max_context == 0U
        || position >= max_context
        || max_context > std::numeric_limits<std::size_t>::max() / kv_stride
        || queries.size() != query_heads * head_dimension
        || keys.size() != max_context * kv_stride
        || values.size() != keys.size()
        || output.size() != queries.size()) {
        return false;
    }

    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 != FeatureSupport::Supported
        || capabilities.fma != FeatureSupport::Supported) {
        return false;
    }
    if (!qwen35_attention_decode_grouped_cached_tiled_avx2_unchecked(
            queries, keys, values, max_context, position, cache, output)) {
        return false;
    }

    static std::atomic_flag reported_cache = ATOMIC_FLAG_INIT;
    if (!reported_cache.test_and_set(std::memory_order_relaxed)) {
        std::fputs("NEW1_ATTENTION_PERSISTENT_KV_KEY_CACHE=active\\n", stderr);
    }
    return true;
#else
    (void)queries;
    (void)keys;
    (void)values;
    (void)max_context;
    (void)position;
    (void)cache;
    (void)output;
    return false;
#endif
}

void qwen35_attention_weighted_accumulate4_f32(
    const std::array<std::span<float>, 4>& outputs,
    std::span<const float> value,
    const std::array<float, 4>& probabilities) {
    for (std::size_t head = 0; head < 4U; ++head) {
        if (outputs[head].size() != value.size()
            || !std::isfinite(probabilities[head])) {
            throw std::invalid_argument(
                "Grouped attention weighted-accumulate spans or probabilities are invalid.");
        }
    }
#if INFERENCE_HAS_AVX2_KERNEL
    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    if (capabilities.avx2 == FeatureSupport::Supported
        && capabilities.fma == FeatureSupport::Supported
        && value.size() >= 32U) {
        qwen35_attention_weighted_accumulate4_f32_avx2(
            outputs, value, probabilities);
        return;
    }
#endif
    for (std::size_t head = 0; head < 4U; ++head) {
        for (std::size_t index = 0; index < value.size(); ++index) {
            outputs[head][index] += probabilities[head] * value[index];
        }
    }
}

void qwen35_full_attention_block_step_f32(
    Qwen35WeightStore& weights,
    const Qwen35Config& config,
    std::size_t layer_index,
    std::span<const float> hidden,
    Qwen35FullAttentionLayerState& state,
    std::span<float> output) {
    const bool mtp_layer = config.nextn_predict_layers == 1U
        && layer_index == static_cast<std::size_t>(config.block_count);
    if (!mtp_layer
        && (layer_index >= config.block_count
            || layer_index >= config.recurrent_layers.size()
            || config.recurrent_layers[layer_index])) {
        throw std::invalid_argument("Requested Qwen3.5 block is not a valid full-attention layer.");
    }
    if (config.embedding_length != 1024
        || config.attention_head_count != 8
        || config.attention_head_count_kv != 2
        || config.attention_key_length != 256
        || config.attention_value_length != 256
        || config.rope_dimension_count != 64) {
        throw std::invalid_argument("Qwen3.5 full-attention config is outside the supported 0.8B profile.");
    }

    constexpr std::size_t query_heads = 8;
    constexpr std::size_t kv_heads = 2;
    constexpr std::size_t head_dimension = 256;
    constexpr std::size_t query_and_gate_size = query_heads * head_dimension * 2U;
    constexpr std::size_t kv_size = kv_heads * head_dimension;
    constexpr std::size_t embedding = 1024;

#if INFERENCE_ENABLE_WEIGHT_PROFILING
    using StepProfileClock = std::chrono::steady_clock;
    const auto step_profile_total_started = StepProfileClock::now();
    auto step_profile_phase_started = step_profile_total_started;
    double step_profile_norm_ms = 0.0;
    double step_profile_projection_ms = 0.0;
    double step_profile_prepare_ms = 0.0;
    double step_profile_attention_ms = 0.0;
    double step_profile_gate_ms = 0.0;
    double step_profile_output_projection_ms = 0.0;
#endif

    if (hidden.size() != embedding || output.size() != embedding) {
        throw std::invalid_argument("Qwen3.5 attention block hidden/output must match embedding_length.");
    }
    if (state.max_context == 0 || state.position >= state.max_context
        || state.kv_heads != kv_heads || state.head_dimension != head_dimension) {
        throw std::length_error("Qwen3.5 full-attention KV cache is full or has incompatible dimensions.");
    }
    const auto expected_cache = checked_product(
        checked_product(state.max_context, kv_heads, "KV cache"), head_dimension, "KV cache");
    if (state.keys.size() != expected_cache || state.values.size() != expected_cache) {
        throw std::invalid_argument("Qwen3.5 KV cache storage does not match its declared dimensions.");
    }

    const auto name = [&](const char* base, const char* suffix = nullptr) {
        return tensor_name(layer_index, base, suffix);
    };
    const auto& norm_weight = weights.tensor(name("attn_norm", "weight")).values;
    auto& normalized = state.normalized;
    rms_norm_f32(hidden, norm_weight, 1.0e-6F, normalized);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_norm_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif

    auto& qkv = state.qkv;
    if (weights.has_tensor(name("attn_qkv", "weight"))) {
        weights.linear(name("attn_qkv", "weight"), normalized, 1, qkv);
    } else {
        auto query_and_gate = std::span<float>(qkv).first(query_and_gate_size);
        auto key = std::span<float>(qkv).subspan(query_and_gate_size, kv_size);
        auto value = std::span<float>(qkv).subspan(query_and_gate_size + kv_size, kv_size);
        weights.linear(name("attn_q", "weight"), normalized, 1, query_and_gate);
        weights.linear(name("attn_k", "weight"), normalized, 1, key);
        weights.linear(name("attn_v", "weight"), normalized, 1, value);
    }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_projection_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif

    auto& queries = state.queries;
    auto& gates = state.gates;
    auto keys = std::span<float>(qkv).subspan(query_and_gate_size, kv_size);
    auto values = std::span<float>(qkv).subspan(query_and_gate_size + kv_size, kv_size);
    qwen35_split_query_gate_f32(std::span<const float>(qkv).first(query_and_gate_size),
                                  query_heads, head_dimension, queries, gates);


    const auto& q_norm_weight = weights.tensor(name("attn_q_norm", "weight")).values;
    const auto& k_norm_weight = weights.tensor(name("attn_k_norm", "weight")).values;
    if (q_norm_weight.size() != head_dimension || k_norm_weight.size() != head_dimension) {
        throw GGUFError("Qwen3.5 attention Q/K norm weights must match the head dimension.");
    }

    const auto position = state.position;
    const auto rotary_dimensions = static_cast<std::size_t>(config.rope_dimension_count);
    prepare_text_rope(state, rotary_dimensions, position, config.rope_frequency_base);
    for (std::size_t head = 0; head < query_heads; ++head) {
        auto query = std::span<float>(queries).subspan(head * head_dimension, head_dimension);
        rms_norm_f32(query, q_norm_weight, 1.0e-6F, query);
        apply_text_rope(query, rotary_dimensions, state.rope_cosine, state.rope_sine);
    }
    for (std::size_t head = 0; head < kv_heads; ++head) {
        auto key = std::span<float>(keys).subspan(head * head_dimension, head_dimension);
        rms_norm_f32(key, k_norm_weight, 1.0e-6F, key);
        apply_text_rope(key, rotary_dimensions, state.rope_cosine, state.rope_sine);
    }

    const auto cache_base = position * kv_heads * head_dimension;
    std::copy(keys.begin(), keys.end(), state.keys.begin() + static_cast<std::ptrdiff_t>(cache_base));
    std::copy(values.begin(), values.end(), state.values.begin() + static_cast<std::ptrdiff_t>(cache_base));
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_prepare_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif

    auto& attended = state.attended;
    std::fill(attended.begin(), attended.end(), 0.0F);
    // The tiled GQA kernel handles batch_size=1 as well: it shares each
    // KV-head tile across four query heads instead of rereading K/V eight times.
    const bool tiled_decode_done = qwen35_attention_decode_grouped_cached_avx2(
        queries, state.keys, state.values,
        state.max_context, position, state.packed_key_cache, attended);
    if (!tiled_decode_done) {
        auto scores = std::span<float>(state.scores).first(position + 1U);
        auto probabilities = std::span<float>(state.probabilities).first(position + 1U);
        const float score_scale = 1.0F / std::sqrt(static_cast<float>(head_dimension));
        constexpr std::size_t queries_per_kv_head = query_heads / kv_heads;

        for (std::size_t head = 0; head < query_heads; ++head) {
            const auto kv_head = head / queries_per_kv_head;
            const auto query = std::span<const float>(queries).subspan(head * head_dimension, head_dimension);
            for (std::size_t token = 0; token <= position; ++token) {
                const auto offset = (token * kv_heads + kv_head) * head_dimension;
                const auto key = std::span<const float>(state.keys).subspan(offset, head_dimension);
                const float score = qwen35_attention_dot_f32(query, key);
                scores[token] = score * score_scale;
            }
            softmax_f32(scores, probabilities);
            auto output_head = std::span<float>(attended).subspan(head * head_dimension, head_dimension);
            for (std::size_t token = 0; token <= position; ++token) {
                const auto offset = (token * kv_heads + kv_head) * head_dimension;
                const auto value = std::span<const float>(state.values).subspan(offset, head_dimension);
                qwen35_attention_weighted_accumulate_f32(
                    output_head, value, probabilities[token]);
            }
        }
    }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_attention_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif

    auto& gated = state.gated;
    sigmoid_f32(gates, gated);
    for (std::size_t i = 0; i < gated.size(); ++i) gated[i] *= attended[i];
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_gate_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif

    auto& projected = state.projected;
    weights.linear(name("attn_output", "weight"), gated, 1, projected);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    step_profile_output_projection_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    step_profile_phase_started = StepProfileClock::now();
#endif
    auto& after_attention = state.after_attention;
    add_residual(hidden, projected, after_attention);
    run_feed_forward(weights, layer_index, config, after_attention, output, state.feed_forward);
    state.position += 1U;
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const double step_profile_ffn_ms = std::chrono::duration<double, std::milli>(
        StepProfileClock::now() - step_profile_phase_started).count();
    std::fprintf(stderr,
        "QWEN_LAYER_STEP_PROFILE type=full_attention layer=%zu batch=1 "
        "norm_ms=%.3f projection_ms=%.3f prepare_ms=%.3f attention_ms=%.3f "
        "gate_ms=%.3f output_projection_ms=%.3f ffn_ms=%.3f total_ms=%.3f\n",
        layer_index, step_profile_norm_ms, step_profile_projection_ms,
        step_profile_prepare_ms, step_profile_attention_ms, step_profile_gate_ms,
        step_profile_output_projection_ms, step_profile_ffn_ms,
        std::chrono::duration<double, std::milli>(
            StepProfileClock::now() - step_profile_total_started).count());
#endif
}


void qwen35_full_attention_block_prefill_f32(
    Qwen35WeightStore& weights,
    const Qwen35Config& config,
    std::size_t layer_index,
    std::span<const float> hidden,
    std::size_t batch_size,
    Qwen35FullAttentionLayerState& state,
    std::span<float> output) {
    const bool mtp_layer = config.nextn_predict_layers == 1U
        && layer_index == static_cast<std::size_t>(config.block_count);
    if (!mtp_layer
        && (layer_index >= config.block_count
            || layer_index >= config.recurrent_layers.size()
            || config.recurrent_layers[layer_index])) {
        throw std::invalid_argument("Requested Qwen3.5 block is not a valid full-attention layer.");
    }
    if (config.embedding_length != 1024
        || config.attention_head_count != 8
        || config.attention_head_count_kv != 2
        || config.attention_key_length != 256
        || config.attention_value_length != 256
        || config.rope_dimension_count != 64) {
        throw std::invalid_argument("Qwen3.5 full-attention config is outside the supported 0.8B profile.");
    }

    constexpr std::size_t query_heads = 8;
    constexpr std::size_t kv_heads = 2;
    constexpr std::size_t head_dimension = 256;
    constexpr std::size_t query_and_gate_size = query_heads * head_dimension * 2U;
    constexpr std::size_t kv_size = kv_heads * head_dimension;
    constexpr std::size_t qkv_size = query_and_gate_size + 2U * kv_size;
    constexpr std::size_t embedding = 1024;

#if INFERENCE_ENABLE_WEIGHT_PROFILING
    using ProfileClock = std::chrono::steady_clock;
    const auto profile_total_started = ProfileClock::now();
    auto profile_phase_started = profile_total_started;
    double profile_norm_ms = 0.0;
    double profile_projection_ms = 0.0;
    double profile_prepare_ms = 0.0;
    double profile_attention_ms = 0.0;
    double profile_output_projection_ms = 0.0;
#endif

    if (batch_size == 0 || embedding > std::numeric_limits<std::size_t>::max() / batch_size
        || qkv_size > std::numeric_limits<std::size_t>::max() / batch_size
        || hidden.size() != embedding * batch_size || output.size() != embedding * batch_size) {
        throw std::invalid_argument("Qwen3.5 attention prefill spans have incompatible dimensions.");
    }
    if (state.max_context == 0 || state.position > state.max_context
        || batch_size > state.max_context - state.position
        || state.kv_heads != kv_heads || state.head_dimension != head_dimension) {
        throw std::length_error("Qwen3.5 full-attention KV cache cannot fit the prefill batch.");
    }
    const auto expected_cache = checked_product(
        checked_product(state.max_context, kv_heads, "KV cache"), head_dimension, "KV cache");
    if (state.keys.size() != expected_cache || state.values.size() != expected_cache) {
        throw std::invalid_argument("Qwen3.5 KV cache storage does not match its declared dimensions.");
    }

    // A new prefill sequence overwrites K/V history, so any previous decoded
    // key panels must be rebuilt on the first subsequent single-token step.
    state.packed_key_cache.invalidate();

    const auto name = [&](const char* base, const char* suffix = nullptr) {
        return tensor_name(layer_index, base, suffix);
    };
    const auto& norm_weight = weights.tensor(name("attn_norm", "weight")).values;
    std::vector<float> normalized(embedding * batch_size);
    rms_norm_batch_feature_major_f32(
        hidden, norm_weight, batch_size, 1.0e-6F, normalized);

#if INFERENCE_ENABLE_WEIGHT_PROFILING
    profile_norm_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_phase_started).count();
    profile_phase_started = ProfileClock::now();
#endif
    std::vector<float> qkv_all(qkv_size * batch_size);
    if (weights.has_tensor(name("attn_qkv", "weight"))) {
        weights.linear(name("attn_qkv", "weight"), normalized, batch_size, qkv_all);
    } else {
        const auto query_gate_size = query_and_gate_size;
        std::vector<float> query_gate_all(query_gate_size * batch_size);
        std::vector<float> key_all(kv_size * batch_size), value_all(kv_size * batch_size);
        weights.linear(name("attn_q", "weight"), normalized, batch_size, query_gate_all);
        weights.linear(name("attn_k", "weight"), normalized, batch_size, key_all);
        weights.linear(name("attn_v", "weight"), normalized, batch_size, value_all);
        std::copy(query_gate_all.begin(), query_gate_all.end(), qkv_all.begin());
        std::copy(key_all.begin(), key_all.end(),
                  qkv_all.begin() + static_cast<std::ptrdiff_t>(query_gate_size * batch_size));
        std::copy(value_all.begin(), value_all.end(),
                  qkv_all.begin() + static_cast<std::ptrdiff_t>((query_gate_size + kv_size) * batch_size));
    }
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    profile_projection_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_phase_started).count();
    profile_phase_started = ProfileClock::now();
#endif

    const auto& q_norm_weight = weights.tensor(name("attn_q_norm", "weight")).values;
    const auto& k_norm_weight = weights.tensor(name("attn_k_norm", "weight")).values;
    if (q_norm_weight.size() != head_dimension || k_norm_weight.size() != head_dimension) {
        throw GGUFError("Qwen3.5 attention Q/K norm weights must match the head dimension.");
    }

    const std::size_t initial_position = state.position;
    const std::size_t attended_features = query_heads * head_dimension;
#if !INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE
    std::vector<float> qkv(qkv_size);
    std::vector<float> queries(query_heads * head_dimension), gates(query_heads * head_dimension);
    std::vector<float> keys(kv_size), values(kv_size);
#endif
    std::vector<float> queries_batch(batch_size * attended_features);
    std::vector<float> gates_batch(batch_size * attended_features);
    std::vector<float> attended_batch(batch_size * attended_features);
    std::vector<float> gated_all(attended_features * batch_size);
    const float score_scale = 1.0F / std::sqrt(static_cast<float>(head_dimension));
    constexpr std::size_t queries_per_kv_head = query_heads / kv_heads;

#if INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE
    // Every query position is independent after QKV projection. Materialize
    // RoPE frequencies once, then prepare token-local Q/K/V rows in parallel.
    const auto rotary_dimensions = static_cast<std::size_t>(config.rope_dimension_count);
    prepare_text_rope(state, rotary_dimensions, initial_position, config.rope_frequency_base);
    const auto& rope_frequencies = state.rope_frequencies;
    auto& prep_pool = CpuThreadPool::instance();
    prep_pool.parallel_for(batch_size, 16U, [&](std::size_t begin, std::size_t end) {
        std::array<float, qkv_size> qkv_scratch{};
        std::array<float, query_heads * head_dimension> queries_scratch{};
        std::array<float, query_heads * head_dimension> gates_scratch{};
        std::array<float, kv_size> keys_scratch{};
        std::array<float, kv_size> values_scratch{};
        std::array<float, 32U> cosine{};
        std::array<float, 32U> sine{};
        for (std::size_t token = begin; token < end; ++token) {
            for (std::size_t feature = 0; feature < qkv_size; ++feature) {
                qkv_scratch[feature] = qkv_all[feature * batch_size + token];
            }
            qwen35_split_query_gate_f32(
                std::span<const float>(qkv_scratch).first(query_and_gate_size),
                query_heads, head_dimension, queries_scratch, gates_scratch);
            std::copy_n(qkv_scratch.begin() + static_cast<std::ptrdiff_t>(query_and_gate_size),
                        kv_size, keys_scratch.begin());
            std::copy_n(qkv_scratch.begin() + static_cast<std::ptrdiff_t>(query_and_gate_size + kv_size),
                        kv_size, values_scratch.begin());

            const std::size_t position = initial_position + token;
            const double position_value = static_cast<double>(position);
            for (std::size_t pair = 0; pair < rotary_dimensions / 2U; ++pair) {
                const double angle = position_value * rope_frequencies[pair];
                cosine[pair] = static_cast<float>(std::cos(angle));
                sine[pair] = static_cast<float>(std::sin(angle));
            }
            for (std::size_t head = 0; head < query_heads; ++head) {
                auto query = std::span<float>(queries_scratch)
                    .subspan(head * head_dimension, head_dimension);
                rms_norm_f32(query, q_norm_weight, 1.0e-6F, query);
                apply_text_rope(query, rotary_dimensions, cosine, sine);
            }
            for (std::size_t head = 0; head < kv_heads; ++head) {
                auto key = std::span<float>(keys_scratch)
                    .subspan(head * head_dimension, head_dimension);
                rms_norm_f32(key, k_norm_weight, 1.0e-6F, key);
                apply_text_rope(key, rotary_dimensions, cosine, sine);
            }

            const std::size_t cache_base = position * kv_heads * head_dimension;
            std::copy(keys_scratch.begin(), keys_scratch.end(),
                      state.keys.begin() + static_cast<std::ptrdiff_t>(cache_base));
            std::copy(values_scratch.begin(), values_scratch.end(),
                      state.values.begin() + static_cast<std::ptrdiff_t>(cache_base));
            sigmoid_f32(gates_scratch, gates_scratch);
            const std::size_t token_base = token * attended_features;
            std::copy(queries_scratch.begin(), queries_scratch.end(),
                      queries_batch.begin() + static_cast<std::ptrdiff_t>(token_base));
            std::copy(gates_scratch.begin(), gates_scratch.end(),
                      gates_batch.begin() + static_cast<std::ptrdiff_t>(token_base));
        }
    });
    static std::atomic_flag reported_parallel_prefill_prep = ATOMIC_FLAG_INIT;
    if (!reported_parallel_prefill_prep.test_and_set(std::memory_order_relaxed)) {
        std::fputs("NEW1_PARALLEL_PREFILL_ATTENTION_PREP=active\n", stderr);
    }
#else
    // First populate the complete KV cache and prepare the per-token queries.
    // Attention for different query positions is independent once this phase
    // has finished, so the quadratic causal phase can run across CPU workers.
    for (std::size_t token = 0; token < batch_size; ++token) {
        for (std::size_t feature = 0; feature < qkv_size; ++feature) {
            qkv[feature] = qkv_all[feature * batch_size + token];
        }
        qwen35_split_query_gate_f32(
            std::span<const float>(qkv).first(query_and_gate_size),
            query_heads, head_dimension, queries, gates);
        std::copy_n(qkv.begin() + query_and_gate_size, kv_size, keys.begin());
        std::copy_n(qkv.begin() + query_and_gate_size + kv_size, kv_size, values.begin());

        const auto position = initial_position + token;
        const auto rotary_dimensions = static_cast<std::size_t>(config.rope_dimension_count);
        prepare_text_rope(state, rotary_dimensions, position, config.rope_frequency_base);
        for (std::size_t head = 0; head < query_heads; ++head) {
            auto query = std::span<float>(queries).subspan(head * head_dimension, head_dimension);
            rms_norm_f32(query, q_norm_weight, 1.0e-6F, query);
            apply_text_rope(query, rotary_dimensions, state.rope_cosine, state.rope_sine);
        }
        for (std::size_t head = 0; head < kv_heads; ++head) {
            auto key = std::span<float>(keys).subspan(head * head_dimension, head_dimension);
            rms_norm_f32(key, k_norm_weight, 1.0e-6F, key);
            apply_text_rope(key, rotary_dimensions, state.rope_cosine, state.rope_sine);
        }

        const auto cache_base = position * kv_heads * head_dimension;
        std::copy(keys.begin(), keys.end(),
                  state.keys.begin() + static_cast<std::ptrdiff_t>(cache_base));
        std::copy(values.begin(), values.end(),
                  state.values.begin() + static_cast<std::ptrdiff_t>(cache_base));
        sigmoid_f32(gates, gates);
        const auto token_base = token * attended_features;
        std::copy(queries.begin(), queries.end(),
                  queries_batch.begin() + static_cast<std::ptrdiff_t>(token_base));
        std::copy(gates.begin(), gates.end(),
                  gates_batch.begin() + static_cast<std::ptrdiff_t>(token_base));
    }

#endif

#if INFERENCE_ENABLE_WEIGHT_PROFILING
    profile_prepare_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_phase_started).count();
    profile_phase_started = ProfileClock::now();
#endif
    // Four Q heads share each KV head in this Qwen3.5 profile. The grouped
    // kernels share each K/V load across those four heads and process query
    // positions in parallel once the causal cache has been populated.
    auto& pool = CpuThreadPool::instance();
    const auto attend_tokens = [&](std::size_t begin, std::size_t end) {
        std::array<std::array<std::vector<float>, 4>, kv_heads> scores;
        std::array<std::array<std::vector<float>, 4>, kv_heads> probabilities;
        for (std::size_t kv_head = 0; kv_head < kv_heads; ++kv_head) {
            for (std::size_t query = 0; query < queries_per_kv_head; ++query) {
                scores[kv_head][query].resize(state.max_context);
                probabilities[kv_head][query].resize(state.max_context);
            }
        }

        for (std::size_t token = begin; token < end; ++token) {
            const std::size_t position = initial_position + token;
            const std::size_t token_base = token * attended_features;
            for (std::size_t kv_head = 0; kv_head < kv_heads; ++kv_head) {
                std::array<std::span<const float>, 4> query_group;
                std::array<std::span<float>, 4> output_group;
                for (std::size_t group = 0; group < queries_per_kv_head; ++group) {
                    const std::size_t head = kv_head * queries_per_kv_head + group;
                    const std::size_t offset = token_base + head * head_dimension;
                    query_group[group] = std::span<const float>(queries_batch)
                        .subspan(offset, head_dimension);
                    output_group[group] = std::span<float>(attended_batch)
                        .subspan(offset, head_dimension);
                }

                for (std::size_t key_position = 0; key_position <= position; ++key_position) {
                    const auto offset =
                        (key_position * kv_heads + kv_head) * head_dimension;
                    const auto key = std::span<const float>(state.keys)
                        .subspan(offset, head_dimension);
                    std::array<float, 4> score_values{};
                    qwen35_attention_dot4_f32(query_group, key, score_values);
                    for (std::size_t group = 0; group < queries_per_kv_head; ++group) {
                        scores[kv_head][group][key_position] =
                            score_values[group] * score_scale;
                    }
                }

                for (std::size_t group = 0; group < queries_per_kv_head; ++group) {
                    softmax_f32(
                        std::span<const float>(scores[kv_head][group]).first(position + 1U),
                        std::span<float>(probabilities[kv_head][group]).first(position + 1U));
                }

                for (std::size_t key_position = 0; key_position <= position; ++key_position) {
                    const auto offset =
                        (key_position * kv_heads + kv_head) * head_dimension;
                    const auto value = std::span<const float>(state.values)
                        .subspan(offset, head_dimension);
                    std::array<float, 4> probability_values{};
                    for (std::size_t group = 0; group < queries_per_kv_head; ++group) {
                        probability_values[group] =
                            probabilities[kv_head][group][key_position];
                    }
                    qwen35_attention_weighted_accumulate4_f32(
                        output_group, value, probability_values);
                }
            }
        }
    };

    const bool tiled_attention_done=qwen35_attention_prefill_grouped_avx2(
        queries_batch,state.keys,state.values,state.max_context,
        initial_position,batch_size,attended_batch);
    if (!tiled_attention_done && batch_size >= pool.concurrency() * 2U && pool.concurrency() > 1U) {
        const std::size_t grain = std::max<std::size_t>(
            1U, (batch_size + pool.concurrency() * 4U - 1U)
                / (pool.concurrency() * 4U));
        pool.parallel_for(batch_size, grain, attend_tokens);
    } else if (!tiled_attention_done) {
        attend_tokens(0U, batch_size);
    }

#if INFERENCE_ENABLE_WEIGHT_PROFILING
    profile_attention_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_phase_started).count();
    profile_phase_started = ProfileClock::now();
#endif
    for (std::size_t feature = 0; feature < attended_features; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const std::size_t source = token * attended_features + feature;
            gated_all[feature * batch_size + token] =
                attended_batch[source] * gates_batch[source];
        }
    }
    state.position = initial_position + batch_size;

    std::vector<float> projected(embedding * batch_size);
    weights.linear(name("attn_output", "weight"), gated_all, batch_size, projected);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    profile_output_projection_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_phase_started).count();
    profile_phase_started = ProfileClock::now();
#endif
    // Reuse the output-projection buffer as the residual stream. The
    // attention projection is dead after this point, so this removes one full
    // embedding-by-batch allocation and copy per full-attention layer.
    for (std::size_t i = 0; i < projected.size(); ++i) {
        projected[i] += hidden[i];
    }
    run_feed_forward_batch(weights, layer_index, config, projected, batch_size, output);
#if INFERENCE_ENABLE_WEIGHT_PROFILING
    const double profile_ffn_ms = std::chrono::duration<double, std::milli>(
        ProfileClock::now() - profile_phase_started).count();
    std::fprintf(stderr,
        "QWEN_LAYER_PROFILE type=full_attention layer=%zu batch=%zu norm_ms=%.3f projection_ms=%.3f prepare_ms=%.3f attention_ms=%.3f output_projection_ms=%.3f ffn_ms=%.3f total_ms=%.3f\n",
        layer_index, batch_size, profile_norm_ms, profile_projection_ms,
        profile_prepare_ms, profile_attention_ms, profile_output_projection_ms,
        profile_ffn_ms,
        std::chrono::duration<double, std::milli>(ProfileClock::now()-profile_total_started).count());
#endif
}

} // namespace inference
