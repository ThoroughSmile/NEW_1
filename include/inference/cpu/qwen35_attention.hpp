#pragma once

#include "inference/cpu/qwen35_scratch.hpp"
#include "inference/model/qwen35_config.hpp"
#include "inference/model/qwen35_weights.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace inference {

// Persistent transposed K panels used by single-token grouped attention.
// Panels are stored block-major, then KV-head, with 64 token slots per block.
struct Qwen35AttentionKeyPanelCache {
    std::vector<float> packed_keys;
    std::size_t max_context{0};
    std::size_t end_position{0};
    std::size_t blocks{0};
    bool valid{false};

    void invalidate() noexcept {
        max_context = 0;
        end_position = 0;
        blocks = 0;
        valid = false;
    }
};

// Per-sequence cache for one Qwen3.5 full-attention layer.
// KV layout is [position, KV head, head dimension].
struct Qwen35FullAttentionLayerState {
    std::size_t max_context{0};
    std::size_t position{0};
    std::size_t kv_heads{0};
    std::size_t head_dimension{0};
    std::vector<float> keys;
    std::vector<float> values;

    std::vector<float> normalized;
    std::vector<float> qkv;
    std::vector<float> queries;
    std::vector<float> gates;
    std::vector<float> attended;
    std::vector<float> scores;
    std::vector<float> probabilities;
    std::vector<float> gated;
    std::vector<float> projected;
    std::vector<float> after_attention;
    // Reuse RoPE frequency powers across tokens and one angle table across
    // every query/key head at the current position.
    double rope_frequency_base{0.0};
    std::vector<double> rope_frequencies;
    std::vector<float> rope_cosine;
    std::vector<float> rope_sine;
    Qwen35FeedForwardScratch feed_forward;
    // Keep the decode-only cache after existing hot prefill scratch members so
    // adding it does not shift their object offsets in the prefill path.
    Qwen35AttentionKeyPanelCache packed_key_cache;

    Qwen35FullAttentionLayerState(
        std::size_t context_limit = 4096,
        std::size_t key_value_heads = 2,
        std::size_t dimension = 256);
    void reset() noexcept;
};

// Split Qwen3.5 full-attention Q/G projections, which are interleaved per head
// in the reference graph: [Q0, G0, Q1, G1, ...].
void qwen35_split_query_gate_f32(
    std::span<const float> interleaved,
    std::size_t head_count,
    std::size_t head_dimension,
    std::span<float> queries,
    std::span<float> gates);

// CPU-dispatched full-attention primitives. AVX2/FMA is selected when available;
// portable scalar implementations remain available for other CPU architectures.
float qwen35_attention_dot_f32(
    std::span<const float> query,
    std::span<const float> key);
void qwen35_attention_weighted_accumulate_f32(
    std::span<float> output,
    std::span<const float> value,
    float probability);

// Four query heads that share one KV head. The key/value vector is loaded
// once and reused across the four independent query/attention accumulators.
void qwen35_attention_dot4_f32(
    const std::array<std::span<const float>, 4>& queries,
    std::span<const float> key,
    std::array<float, 4>& scores);
// Tiled grouped-query online-softmax attention for Qwen3.5 prefill.
bool qwen35_attention_prefill_grouped_avx2(
    std::span<const float> queries, std::span<const float> keys,
    std::span<const float> values, std::size_t max_context,
    std::size_t initial_position, std::size_t batch_size,
    std::span<float> output);

// Single-token grouped attention that retains transposed K panels between
// decode steps and reads V directly from the existing token-major KV cache.
bool qwen35_attention_decode_grouped_cached_avx2(
    std::span<const float> queries, std::span<const float> keys,
    std::span<const float> values, std::size_t max_context,
    std::size_t position, Qwen35AttentionKeyPanelCache& cache,
    std::span<float> output);

void qwen35_attention_weighted_accumulate4_f32(
    const std::array<std::span<float>, 4>& outputs,
    std::span<const float> value,
    const std::array<float, 4>& probabilities);

// Execute one complete Qwen3.5 full-attention + SwiGLU FFN block.
// The text-only MRoPE position coordinates are equal, so its configured
// sectioned rotary dimensions reduce to standard 1-D RoPE on the first
// rope_dimension_count dimensions.
void qwen35_full_attention_block_step_f32(
    Qwen35WeightStore& weights,
    const Qwen35Config& config,
    std::size_t layer_index,
    std::span<const float> hidden,
    Qwen35FullAttentionLayerState& state,
    std::span<float> output);


void qwen35_full_attention_block_prefill_f32(
    Qwen35WeightStore& weights,
    const Qwen35Config& config,
    std::size_t layer_index,
    std::span<const float> hidden,
    std::size_t batch_size,
    Qwen35FullAttentionLayerState& state,
    std::span<float> output);

} // namespace inference
