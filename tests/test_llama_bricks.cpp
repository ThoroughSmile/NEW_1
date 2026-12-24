#include "inference/cpu/llama_bricks.hpp"
#include "inference/cpu/matmul_f32.hpp"
#include "inference/cpu/operators_f32.hpp"
#include "inference/cpu/qwen35_attention.hpp"
#include "inference/cpu/qwen35_recurrent.hpp"
#include "inference/cpu/sampling.hpp"
#include "inference/model/dequantize.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

float max_abs_error(std::span<const float> left, std::span<const float> right) {
    require(left.size() == right.size(), "Test outputs have different sizes.");
    float error = 0.0F;
    for (std::size_t i = 0; i < left.size(); ++i) {
        error = std::max(error, std::abs(left[i] - right[i]));
    }
    return error;
}

void check_close(
    const std::string& name,
    std::span<const float> native,
    std::span<const float> upstream,
    float tolerance = 2.0e-3F) {
    const auto error = max_abs_error(native, upstream);
    require(error <= tolerance, name + " max absolute error too large: " + std::to_string(error));
}

void test_vector_operators() {
    std::vector<float> input(257U);
    std::vector<float> weight(257U);
    std::vector<float> gate(257U);
    std::vector<float> up(257U);
    for (std::size_t i = 0; i < input.size(); ++i) {
        const float x = static_cast<float>(i);
        input[i] = std::sin(x * 0.071F) * 1.7F;
        weight[i] = 0.75F + std::cos(x * 0.031F) * 0.2F;
        gate[i] = std::cos(x * 0.047F) * 2.0F;
        up[i] = std::sin(x * 0.019F) * 0.9F;
    }

    const auto compare = [&](const std::string& name, auto operation) {
        std::vector<float> native(input.size());
        std::vector<float> upstream(input.size());
        inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
        operation(native);
        inference::set_cpu_brick_backend(inference::CpuBrickBackend::LlamaCppCpu);
        operation(upstream);
        check_close(name, native, upstream);
    };

    compare("RMSNorm", [&](std::span<float> output) {
        inference::rms_norm_f32(input, weight, 1.0e-5F, output);
    });
    compare("Gated RMSNorm", [&](std::span<float> output) {
        inference::rms_norm_gated_f32(input, weight, gate, 1.0e-5F, output);
    });
    compare("L2 normalization", [&](std::span<float> output) {
        inference::l2_normalize_f32(input, 1.0e-6F, output);
    });
    compare("SiLU", [&](std::span<float> output) {
        inference::silu_f32(input, output);
    });
    compare("Sigmoid", [&](std::span<float> output) {
        inference::sigmoid_f32(input, output);
    });
    compare("Softplus", [&](std::span<float> output) {
        inference::softplus_f32(input, output);
    });
    compare("SwiGLU", [&](std::span<float> output) {
        inference::swiglu_f32(gate, up, output);
    });
    compare("Softmax", [&](std::span<float> output) {
        inference::softmax_f32(input, output);
    });

    inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
}

void test_dequantize_f32() {
    const std::vector<float> values{1.0F, -2.0F, 0.25F, 16.0F};
    const auto bytes = std::as_bytes(std::span<const float>(values));
    std::vector<float> output(values.size());
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::LlamaCppCpu);
    inference::dequantize_ggml_to_f32(0U, bytes, output);
    check_close("F32 dequantization", values, output, 0.0F);
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
}





void test_independent_brick_override() {
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
    inference::set_cpu_brick_backend(
        inference::CpuBrick::Dequantize, inference::CpuBrickBackend::Native);
    inference::set_cpu_brick_backend(
        inference::CpuBrick::SiLU, inference::CpuBrickBackend::LlamaCppCpu);
    require(
        inference::cpu_brick_backend(inference::CpuBrick::SiLU)
            == inference::CpuBrickBackend::LlamaCppCpu,
        "individual SiLU override selects llama.cpp");
    require(
        inference::cpu_brick_backend(inference::CpuBrick::RmsNorm)
            == inference::CpuBrickBackend::Native,
        "unselected RMSNorm remains native");

    inference::set_cpu_brick_backend(
        inference::CpuBrick::Linear, 12U, inference::CpuBrickBackend::LlamaCppCpu);
    require(
        inference::cpu_brick_backend(inference::CpuBrick::Linear, 12U)
            == inference::CpuBrickBackend::LlamaCppCpu,
        "Q4_K linear override selects llama.cpp");
    require(
        inference::cpu_brick_backend(inference::CpuBrick::Linear, 14U)
            == inference::CpuBrickBackend::Native,
        "Q6_K linear remains native when only Q4_K is overridden");
    inference::set_cpu_brick_backend(
        inference::CpuBrick::Linear, 12U, inference::CpuBrickBackend::Inherit);

    inference::set_cpu_brick_backend(
        inference::CpuBrick::Dequantize, 11U, inference::CpuBrickBackend::Inherit);
    require(
        !inference::supports_ggml_dequantization(11U),
        "Q3_K decoder is not advertised while the native backend is selected");
    inference::set_cpu_brick_backend(
        inference::CpuBrick::Dequantize, 11U, inference::CpuBrickBackend::LlamaCppCpu);
    require(
        inference::supports_ggml_dequantization(11U),
        "Q3_K decoder is advertised when its llama.cpp per-type brick is selected");
    inference::set_cpu_brick_backend(
        inference::CpuBrick::Dequantize, 11U, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(
        inference::CpuBrick::Dequantize, inference::CpuBrickBackend::Inherit);

    const auto input = std::vector<float>{-4.0F, -1.0F, 0.0F, 0.5F, 3.0F};
    std::vector<float> output(input.size());
    inference::silu_f32(input, output);
    std::vector<float> expected(input.size());
    inference::llama_bricks_silu(input, expected);
    check_close("independent SiLU replacement", expected, output, 0.0F);

    inference::set_cpu_brick_backend(
        inference::CpuBrick::SiLU, inference::CpuBrickBackend::Inherit);
    require(
        inference::cpu_brick_backend(inference::CpuBrick::SiLU)
            == inference::CpuBrickBackend::Native,
        "brick override can return to inherited global backend");

    inference::set_cpu_brick_backend(
        inference::CpuBrick::RmsNorm, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::Linear, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::LinearConcat, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::Dequantize, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::RmsNormGated, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::L2Normalize, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::Sigmoid, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::Softplus, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::SwiGLU, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::Softmax, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::GatedDeltaStep, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::GatedDeltaPrefill, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::SsmConvolution, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::AttentionDot, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::AttentionWeightedAccumulate, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::AttentionDot4, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::AttentionWeightedAccumulate4, inference::CpuBrickBackend::Inherit);
    inference::set_cpu_brick_backend(inference::CpuBrick::Sampling, inference::CpuBrickBackend::Inherit);
}

void test_sampling_greedy_and_filtered() {
    std::vector<float> logits(4096U);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = std::sin(static_cast<float>(i) * 0.009F) * 2.0F
            + std::cos(static_cast<float>(i) * 0.0017F);
    }
    const auto max_it = std::max_element(logits.begin(), logits.end());
    const auto expected_greedy = static_cast<std::uint32_t>(
        std::distance(logits.begin(), max_it));

    inference::SamplingConfig greedy;
    greedy.temperature = 0.0F;
    std::mt19937_64 native_random(0x12345678ULL);
    std::mt19937_64 llama_random(0x12345678ULL);
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
    const auto native_greedy = inference::sample_logits_f32(logits, greedy, native_random);
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::LlamaCppCpu);
    const auto llama_greedy = inference::sample_logits_f32(logits, greedy, llama_random);
    require(native_greedy == expected_greedy, "native greedy sampling returns the lowest-index argmax");
    require(llama_greedy == expected_greedy, "llama.cpp greedy sampling returns the same argmax");

    std::vector<std::pair<float, std::uint32_t>> ranked;
    ranked.reserve(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        ranked.emplace_back(logits[i], static_cast<std::uint32_t>(i));
    }
    std::partial_sort(ranked.begin(), ranked.begin() + 40, ranked.end(),
        [](const auto& lhs, const auto& rhs) {
            if (lhs.first != rhs.first) return lhs.first > rhs.first;
            return lhs.second < rhs.second;
        });
    inference::SamplingConfig sampled;
    sampled.temperature = 0.8F;
    sampled.top_k = 40U;
    sampled.top_p = 0.9F;
    native_random.seed(0xABCDEFULL);
    llama_random.seed(0xABCDEFULL);
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
    const auto native_token = inference::sample_logits_f32(logits, sampled, native_random);
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::LlamaCppCpu);
    const auto llama_token = inference::sample_logits_f32(logits, sampled, llama_random);
    const auto in_top_40 = [&](std::uint32_t token) {
        return std::any_of(ranked.begin(), ranked.begin() + 40,
            [&](const auto& candidate) { return candidate.second == token; });
    };
    require(in_top_40(native_token), "native sampled token remains within top-k candidates");
    require(in_top_40(llama_token), "llama.cpp sampled token remains within top-k candidates");
}

void test_fused_attention_prefill_matches_reference() {
    constexpr std::size_t batch_size = 3;
    constexpr std::size_t kv_tokens = 7;
    constexpr std::size_t query_heads = 4;
    constexpr std::size_t key_value_heads = 2;
    constexpr std::size_t head_dimension = 16;
    constexpr float score_scale = 0.25F;

    std::vector<float> queries(batch_size * query_heads * head_dimension);
    std::vector<float> keys(kv_tokens * key_value_heads * head_dimension);
    std::vector<float> values(keys.size());
    std::vector<float> expected(queries.size(), 0.0F);
    std::vector<float> actual(queries.size(), 0.0F);

    for (std::size_t i = 0; i < queries.size(); ++i) {
        queries[i] = std::sin(static_cast<float>(i) * 0.071F) * 0.8F;
    }
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = std::cos(static_cast<float>(i) * 0.037F) * 0.7F;
        values[i] = std::sin(static_cast<float>(i) * 0.053F) * 1.1F;
    }

    const auto first_query_position = kv_tokens - batch_size;
    const auto queries_per_kv_head = query_heads / key_value_heads;
    for (std::size_t token = 0; token < batch_size; ++token) {
        const auto position = first_query_position + token;
        for (std::size_t head = 0; head < query_heads; ++head) {
            const auto kv_head = head / queries_per_kv_head;
            const auto query_offset = (token * query_heads + head) * head_dimension;
            std::vector<float> scores(position + 1U);
            float max_score = -std::numeric_limits<float>::infinity();
            for (std::size_t key_position = 0; key_position <= position; ++key_position) {
                const auto key_offset =
                    (key_position * key_value_heads + kv_head) * head_dimension;
                float score = 0.0F;
                for (std::size_t feature = 0; feature < head_dimension; ++feature) {
                    score += queries[query_offset + feature] * keys[key_offset + feature];
                }
                scores[key_position] = score * score_scale;
                max_score = std::max(max_score, scores[key_position]);
            }
            float denominator = 0.0F;
            for (auto& score : scores) {
                score = std::exp(score - max_score);
                denominator += score;
            }
            for (std::size_t key_position = 0; key_position <= position; ++key_position) {
                const auto key_offset =
                    (key_position * key_value_heads + kv_head) * head_dimension;
                const float probability = scores[key_position] / denominator;
                for (std::size_t feature = 0; feature < head_dimension; ++feature) {
                    expected[query_offset + feature] +=
                        probability * values[key_offset + feature];
                }
            }
        }
    }

    inference::llama_bricks_attention_prefill_f32(
        queries, keys, values, batch_size, kv_tokens,
        query_heads, key_value_heads, head_dimension, score_scale, actual);
    check_close("fused flash-attention prefill", expected, actual, 2.0e-3F);
}

void test_fused_attention_prefill_tiled_and_two_kv_tiles() {
    constexpr std::size_t batch_size = 64; // Matches pinned llama.cpp Q_TILE_SZ.
    constexpr std::size_t kv_tokens = 96;   // Forces more than one 64-row KV tile.
    constexpr std::size_t query_heads = 4;
    constexpr std::size_t key_value_heads = 2;
    constexpr std::size_t head_dimension = 256;
    constexpr float score_scale = 0.0625F;

    std::vector<float> queries(batch_size * query_heads * head_dimension);
    std::vector<float> keys(kv_tokens * key_value_heads * head_dimension);
    std::vector<float> values(keys.size());
    std::vector<float> expected(queries.size(), 0.0F);
    std::vector<float> actual(queries.size(), 0.0F);

    for (std::size_t i = 0; i < queries.size(); ++i) {
        queries[i] = std::sin(static_cast<float>(i) * 0.0137F) * 0.8F;
    }
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = std::cos(static_cast<float>(i) * 0.0091F) * 0.7F;
        values[i] = std::sin(static_cast<float>(i) * 0.0173F) * 1.1F;
    }

    const auto first_query_position = kv_tokens - batch_size;
    const auto queries_per_kv_head = query_heads / key_value_heads;
    for (std::size_t token = 0; token < batch_size; ++token) {
        const auto position = first_query_position + token;
        for (std::size_t head = 0; head < query_heads; ++head) {
            const auto kv_head = head / queries_per_kv_head;
            const auto query_offset = (token * query_heads + head) * head_dimension;
            std::vector<float> scores(position + 1U);
            float max_score = -std::numeric_limits<float>::infinity();
            for (std::size_t key_position = 0; key_position <= position; ++key_position) {
                const auto key_offset =
                    (key_position * key_value_heads + kv_head) * head_dimension;
                float score = 0.0F;
                for (std::size_t feature = 0; feature < head_dimension; ++feature) {
                    score += queries[query_offset + feature] * keys[key_offset + feature];
                }
                scores[key_position] = score * score_scale;
                max_score = std::max(max_score, scores[key_position]);
            }
            float denominator = 0.0F;
            for (auto& score : scores) {
                score = std::exp(score - max_score);
                denominator += score;
            }
            for (std::size_t key_position = 0; key_position <= position; ++key_position) {
                const auto key_offset =
                    (key_position * key_value_heads + kv_head) * head_dimension;
                const float probability = scores[key_position] / denominator;
                for (std::size_t feature = 0; feature < head_dimension; ++feature) {
                    expected[query_offset + feature] +=
                        probability * values[key_offset + feature];
                }
            }
        }
    }

    inference::llama_bricks_attention_prefill_f32(
        queries, keys, values, batch_size, kv_tokens,
        query_heads, key_value_heads, head_dimension, score_scale, actual);
    check_close("tiled fused flash-attention prefill", expected, actual, 2.0e-3F);
}

void test_attention_primitives() {
    constexpr std::size_t dimension = 257;
    std::array<std::vector<float>, 4> queries;
    std::array<std::vector<float>, 4> outputs_native;
    std::array<std::vector<float>, 4> outputs_llama;
    const auto key = std::vector<float>(dimension);
    std::vector<float> mutable_key = key;
    for (std::size_t i = 0; i < dimension; ++i) {
        mutable_key[i] = std::sin(static_cast<float>(i) * 0.043F) * 0.4F;
        for (std::size_t head = 0; head < 4U; ++head) {
            if (queries[head].empty()) queries[head].resize(dimension);
            queries[head][i] = std::cos(
                static_cast<float>(i * (head + 3U)) * 0.011F) * 0.7F;
        }
    }
    std::array<std::span<const float>, 4> query_spans{
        queries[0], queries[1], queries[2], queries[3]
    };
    std::array<std::span<float>, 4> native_output_spans;
    std::array<std::span<float>, 4> llama_output_spans;
    for (std::size_t head = 0; head < 4U; ++head) {
        outputs_native[head].resize(dimension);
        outputs_llama[head].resize(dimension);
        for (std::size_t i = 0; i < dimension; ++i) {
            outputs_native[head][i] = static_cast<float>(head + 1U) * 0.03F;
        }
        outputs_llama[head] = outputs_native[head];
        native_output_spans[head] = outputs_native[head];
        llama_output_spans[head] = outputs_llama[head];
    }

    inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
    std::array<float, 4> native_scores{};
    inference::qwen35_attention_dot4_f32(query_spans, mutable_key, native_scores);
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::LlamaCppCpu);
    std::array<float, 4> llama_scores{};
    inference::qwen35_attention_dot4_f32(query_spans, mutable_key, llama_scores);
    check_close("grouped attention dot", native_scores, llama_scores, 3.0e-4F);

    const std::array<float, 4> probabilities{0.1F, 0.2F, 0.3F, 0.4F};
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
    inference::qwen35_attention_weighted_accumulate4_f32(
        native_output_spans, mutable_key, probabilities);
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::LlamaCppCpu);
    inference::qwen35_attention_weighted_accumulate4_f32(
        llama_output_spans, mutable_key, probabilities);
    for (std::size_t head = 0; head < 4U; ++head) {
        check_close("grouped attention weighted accumulation",
                    outputs_native[head], outputs_llama[head], 2.0e-5F);
    }

    const float native_dot = inference::llama_bricks_attention_dot_f32(
        query_spans[0], mutable_key);
    const float expected_dot = llama_scores[0];
    require(std::abs(native_dot - expected_dot) <= 3.0e-4F, "single llama.cpp attention dot matches grouped result");
}

void test_gated_delta_step_and_prefill() {
    constexpr std::size_t heads = 2;
    constexpr std::size_t dimension = 8;
    constexpr std::size_t batch = 5;
    const auto vector_size = heads * dimension;
    const auto activation_count = vector_size * batch;
    auto q = std::vector<float>(activation_count);
    auto k = std::vector<float>(activation_count);
    auto v = std::vector<float>(activation_count);
    auto gate = std::vector<float>(heads * batch);
    auto beta = std::vector<float>(heads * batch);
    for (std::size_t i = 0; i < activation_count; ++i) {
        const float x = static_cast<float>(i);
        q[i] = std::sin(x * 0.071F) * 0.2F;
        k[i] = std::cos(x * 0.037F) * 0.15F;
        v[i] = std::sin(x * 0.023F) * 0.3F;
    }
    for (std::size_t i = 0; i < gate.size(); ++i) {
        gate[i] = -0.08F + static_cast<float>(i % 5U) * 0.01F;
        beta[i] = 0.2F + static_cast<float>(i % 7U) * 0.05F;
    }

    inference::Qwen35GatedDeltaState native_state(heads, dimension);
    inference::Qwen35GatedDeltaState llama_state(heads, dimension);
    for (std::size_t i = 0; i < native_state.values.size(); ++i) {
        native_state.values[i] = std::sin(static_cast<float>(i) * 0.013F) * 0.004F;
    }
    llama_state.values = native_state.values;
    std::vector<float> native_output(activation_count);
    std::vector<float> llama_output(activation_count);

    inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
    inference::qwen35_gated_delta_prefill_f32(
        q, k, v, gate, beta, batch, native_state, native_output);
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::LlamaCppCpu);
    inference::qwen35_gated_delta_prefill_f32(
        q, k, v, gate, beta, batch, llama_state, llama_output);
    check_close("GDN prefill output", native_output, llama_output, 7.0e-4F);
    check_close("GDN prefill state", native_state.values, llama_state.values, 7.0e-4F);

    std::vector<float> q_step(vector_size), k_step(vector_size), v_step(vector_size);
    std::vector<float> gate_step(heads), beta_step(heads);
    for (std::size_t feature = 0; feature < vector_size; ++feature) {
        q_step[feature] = q[feature * batch];
        k_step[feature] = k[feature * batch];
        v_step[feature] = v[feature * batch];
    }
    for (std::size_t head = 0; head < heads; ++head) {
        gate_step[head] = gate[head * batch];
        beta_step[head] = beta[head * batch];
    }
    inference::Qwen35GatedDeltaState native_step_state(heads, dimension);
    inference::Qwen35GatedDeltaState llama_step_state(heads, dimension);
    native_step_state.values = llama_step_state.values = native_state.values;
    std::vector<float> native_step_output(vector_size), llama_step_output(vector_size);
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
    inference::qwen35_gated_delta_step_f32(
        q_step, k_step, v_step, gate_step, beta_step,
        native_step_state, native_step_output);
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::LlamaCppCpu);
    inference::qwen35_gated_delta_step_f32(
        q_step, k_step, v_step, gate_step, beta_step,
        llama_step_state, llama_step_output);
    check_close("GDN step output", native_step_output, llama_step_output, 7.0e-4F);
    check_close("GDN step state", native_step_state.values, llama_step_state.values, 7.0e-4F);
}

void test_ssm_convolution_step() {
    constexpr std::size_t channels = 16;
    constexpr std::size_t kernel_size = 4;
    inference::Qwen35ConvState native_state(channels, kernel_size);
    inference::Qwen35ConvState llama_state(channels, kernel_size);
    std::vector<float> weights(channels * kernel_size);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = std::cos(static_cast<float>(i) * 0.031F) * 0.15F;
    }
    std::vector<float> native_input(channels), llama_input(channels);
    std::vector<float> native_output(channels), llama_output(channels);
    for (std::size_t step = 0; step < 7; ++step) {
        for (std::size_t channel = 0; channel < channels; ++channel) {
            native_input[channel] = std::sin(
                static_cast<float>(step * channels + channel) * 0.047F);
        }
        llama_input = native_input;
        inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
        inference::qwen35_ssm_conv_step_f32(
            native_input, weights, native_state, native_output);
        inference::set_cpu_brick_backend(inference::CpuBrickBackend::LlamaCppCpu);
        inference::qwen35_ssm_conv_step_f32(
            llama_input, weights, llama_state, llama_output);
        check_close("SSM convolution output", native_output, llama_output, 2.0e-5F);
        check_close("SSM convolution history", native_state.values, llama_state.values, 0.0F);
    }
}

void test_linear_f32() {
    // GGML weights use [input_features, output_features]. The engine activation
    // layout is [input_features, batch], with batch lanes adjacent.
    const std::vector<float> weights{
        1.0F, 2.0F, 3.0F,
        4.0F, 5.0F, 6.0F
    };
    const std::vector<float> input{
        1.0F, 2.0F,
        3.0F, 4.0F,
        5.0F, 6.0F
    };
    const auto encoded = std::as_bytes(std::span<const float>(weights));
    std::vector<float> output(4U);
    inference::llama_bricks_linear(
        0U, encoded, 3U, 2U, input, 2U, output);
    const std::vector<float> expected{22.0F, 28.0F, 49.0F, 64.0F};
    check_close("F32 linear projection", expected, output, 1.0e-5F);

    std::vector<float> native_matmul_output(4U);
    std::vector<float> llama_matmul_output(4U);
    const inference::ConstMatrixViewF32 lhs{
        weights.data(), 2U, 3U, 3U};
    const inference::ConstMatrixViewF32 rhs{
        input.data(), 3U, 2U, 2U};
    const inference::MatrixViewF32 native_result{
        native_matmul_output.data(), 2U, 2U, 2U};
    const inference::MatrixViewF32 llama_result{
        llama_matmul_output.data(), 2U, 2U, 2U};
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
    inference::matmul_f32_optimized(lhs, rhs, native_result);
    inference::set_cpu_brick_backend(inference::CpuBrickBackend::LlamaCppCpu);
    inference::matmul_f32_optimized(lhs, rhs, llama_result);
    check_close("F32 matmul backend replacement", native_matmul_output, llama_matmul_output, 1.0e-5F);
}

} // namespace

int main() {
    try {
        test_vector_operators();
        test_dequantize_f32();
        test_linear_f32();
        test_gated_delta_step_and_prefill();
        test_ssm_convolution_step();
        test_attention_primitives();
        test_fused_attention_prefill_matches_reference();
        test_fused_attention_prefill_tiled_and_two_kv_tiles();
        test_sampling_greedy_and_filtered();
        test_independent_brick_override();
        inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
        std::cout << "LLAMA_BRICKS_TESTS=PASSED\n";
        return 0;
    } catch (const std::exception& error) {
        inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
        std::cerr << "LLAMA_BRICKS_TESTS=FAILED: " << error.what() << '\n';
        return 1;
    }
}
