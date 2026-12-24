#include "inference/cpu/llama_bricks.hpp"
#include "inference/cpu/matmul_f32.hpp"
#include "inference/cpu/qwen35_attention.hpp"
#include "inference/cpu/sampling.hpp"
#include "inference/cpu/operators_f32.hpp"
#include "inference/cpu/qwen35_recurrent.hpp"
#include "inference/model/dequantize.hpp"
#include "inference/model/qwen35_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

struct TimedResult {
    bool ok{false};
    double median_ms{0.0};
    std::vector<float> output;
    std::string error;
};

struct TimedStateResult {
    bool ok{false};
    double median_ms{0.0};
    std::vector<float> output;
    std::vector<float> state;
    std::string error;
};

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2U];
}

float max_relative_error(std::span<const float> left, std::span<const float> right) {
    if (left.size() != right.size()) return std::numeric_limits<float>::infinity();
    float maximum = 0.0F;
    for (std::size_t i = 0; i < left.size(); ++i) {
        const float scale = std::max({1.0F, std::abs(left[i]), std::abs(right[i])});
        maximum = std::max(maximum, std::abs(left[i] - right[i]) / scale);
    }
    return maximum;
}

TimedResult time_operation(
    inference::CpuBrickBackend backend,
    std::size_t output_size,
    const std::function<void(std::span<float>)>& operation,
    std::size_t repetitions) {
    TimedResult result;
    try {
        inference::set_cpu_brick_backend(backend);
        result.output.resize(output_size);
        operation(result.output); // warmup and initialization
        std::vector<double> samples;
        samples.reserve(repetitions);
        for (std::size_t i = 0; i < repetitions; ++i) {
            const auto start = Clock::now();
            operation(result.output);
            const auto finish = Clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(finish - start).count());
        }
        result.median_ms = median(std::move(samples));
        result.ok = true;
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}


TimedResult time_operation_batched(
    inference::CpuBrickBackend backend,
    std::size_t output_size,
    const std::function<void(std::span<float>)>& prepare,
    const std::function<void(std::span<float>)>& operation,
    std::size_t repetitions,
    std::size_t inner_operations) {
    TimedResult result;
    if (inner_operations == 0U) {
        result.error = "Batched timing requires at least one inner operation.";
        return result;
    }
    try {
        inference::set_cpu_brick_backend(backend);
        result.output.resize(output_size);
        prepare(result.output);
        operation(result.output);
        std::vector<double> samples;
        samples.reserve(repetitions);
        for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
            prepare(result.output);
            const auto start = Clock::now();
            operation(result.output);
            const auto finish = Clock::now();
            const auto elapsed = std::chrono::duration<double, std::milli>(
                finish - start).count();
            samples.push_back(elapsed / static_cast<double>(inner_operations));
        }
        result.median_ms = median(std::move(samples));
        result.ok = true;
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}

TimedStateResult time_gdn_step(
    inference::CpuBrickBackend backend,
    std::size_t heads,
    std::size_t dimension,
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& gate,
    const std::vector<float>& beta,
    const std::vector<float>& initial_state,
    std::size_t repetitions) {
    TimedStateResult result;
    try {
        inference::set_cpu_brick_backend(backend);
        const auto output_size = heads * dimension;
        result.output.resize(output_size);
        inference::Qwen35GatedDeltaState warm_state(heads, dimension);
        warm_state.values = initial_state;
        inference::qwen35_gated_delta_step_f32(
            q, k, v, gate, beta, warm_state, result.output);

        std::vector<double> samples;
        samples.reserve(repetitions);
        for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
            inference::Qwen35GatedDeltaState state(heads, dimension);
            state.values = initial_state;
            const auto start = Clock::now();
            inference::qwen35_gated_delta_step_f32(
                q, k, v, gate, beta, state, result.output);
            const auto finish = Clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(finish - start).count());
            result.state = std::move(state.values);
        }
        result.median_ms = median(std::move(samples));
        result.ok = true;
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}

TimedStateResult time_gdn_prefill(
    inference::CpuBrickBackend backend,
    std::size_t heads,
    std::size_t dimension,
    std::size_t batch_size,
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& gate,
    const std::vector<float>& beta,
    const std::vector<float>& initial_state,
    std::size_t repetitions) {
    TimedStateResult result;
    try {
        inference::set_cpu_brick_backend(backend);
        const auto output_size = heads * dimension * batch_size;
        result.output.resize(output_size);
        inference::Qwen35GatedDeltaState warm_state(heads, dimension);
        warm_state.values = initial_state;
        inference::qwen35_gated_delta_prefill_f32(
            q, k, v, gate, beta, batch_size, warm_state, result.output);

        std::vector<double> samples;
        samples.reserve(repetitions);
        for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
            inference::Qwen35GatedDeltaState state(heads, dimension);
            state.values = initial_state;
            const auto start = Clock::now();
            inference::qwen35_gated_delta_prefill_f32(
                q, k, v, gate, beta, batch_size, state, result.output);
            const auto finish = Clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(finish - start).count());
            result.state = std::move(state.values);
        }
        result.median_ms = median(std::move(samples));
        result.ok = true;
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}

TimedStateResult time_ssm_conv(
    inference::CpuBrickBackend backend,
    std::size_t channels,
    std::size_t kernel_size,
    const std::vector<float>& input,
    const std::vector<float>& weights,
    const std::vector<float>& initial_state,
    std::size_t repetitions) {
    TimedStateResult result;
    try {
        inference::set_cpu_brick_backend(backend);
        result.output.resize(channels);
        inference::Qwen35ConvState warm_state(channels, kernel_size);
        warm_state.values = initial_state;
        inference::qwen35_ssm_conv_step_f32(
            input, weights, warm_state, result.output);

        std::vector<double> samples;
        samples.reserve(repetitions);
        for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
            inference::Qwen35ConvState state(channels, kernel_size);
            state.values = initial_state;
            const auto start = Clock::now();
            inference::qwen35_ssm_conv_step_f32(
                input, weights, state, result.output);
            const auto finish = Clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(finish - start).count());
            result.state = std::move(state.values);
        }
        result.median_ms = median(std::move(samples));
        result.ok = true;
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}

void report_state_pair(
    const std::string& name,
    const TimedStateResult& native,
    const TimedStateResult& upstream,
    float correctness_limit) {
    std::cout << "BRICK name=" << name;
    if (!native.ok) std::cout << " NATIVE=UNAVAILABLE";
    else std::cout << " NATIVE_MS=" << native.median_ms;
    if (!upstream.ok) std::cout << " LLAMA_CPP=UNAVAILABLE";
    else std::cout << " LLAMA_CPP_MS=" << upstream.median_ms;

    if (!native.ok && upstream.ok) {
        std::cout << " STATUS=MISSING_FILLED DECISION=REPLACE_WITH_LLAMA_CPP";
    } else if (native.ok && !upstream.ok) {
        std::cout << " STATUS=UPSTREAM_ADAPTER_FAILED DECISION=BLOCKED";
    } else if (native.ok && upstream.ok) {
        const float output_error = max_relative_error(native.output, upstream.output);
        const float state_error = max_relative_error(native.state, upstream.state);
        const double native_vs_llama = native.median_ms > 0.0
            ? upstream.median_ms / native.median_ms * 100.0
            : 0.0;
        std::cout << " NATIVE_VS_LLAMA_CPP=" << native_vs_llama
                  << " OUTPUT_MAX_REL_ERROR=" << output_error
                  << " STATE_MAX_REL_ERROR=" << state_error;
        if (native.median_ms <= 0.00005 || upstream.median_ms <= 0.00005) {
            std::cout << " STATUS=TIMING_BELOW_RESOLUTION DECISION=BLOCKED";
        } else if (output_error > correctness_limit || state_error > correctness_limit) {
            std::cout << " STATUS=NUMERICAL_MISMATCH DECISION=BLOCKED";
        } else if (native_vs_llama < 90.0) {
            std::cout << " STATUS=BELOW_90_PERCENT DECISION=REPLACE_WITH_LLAMA_CPP";
        } else {
            std::cout << " STATUS=AT_OR_ABOVE_90_PERCENT DECISION=KEEP_NATIVE";
        }
    } else {
        std::cout << " STATUS=BOTH_IMPLEMENTATIONS_FAILED DECISION=INVESTIGATE";
    }
    std::cout << '\n';
}

void report_pair(
    const std::string& name,
    const TimedResult& native,
    const TimedResult& upstream,
    float correctness_limit = 2.0e-3F) {
    std::cout << "BRICK name=" << name;
    if (!native.ok) {
        std::cout << " NATIVE=UNAVAILABLE";
    } else {
        std::cout << " NATIVE_MS=" << native.median_ms;
    }
    if (!upstream.ok) {
        std::cout << " LLAMA_CPP=UNAVAILABLE";
    } else {
        std::cout << " LLAMA_CPP_MS=" << upstream.median_ms;
    }

    if (!native.ok && upstream.ok) {
        std::cout << " STATUS=MISSING_FILLED DECISION=REPLACE_WITH_LLAMA_CPP";
    } else if (native.ok && !upstream.ok) {
        std::cout << " STATUS=UPSTREAM_ADAPTER_FAILED DECISION=BLOCKED";
    } else if (native.ok && upstream.ok) {
        const float error = max_relative_error(native.output, upstream.output);
        const double native_vs_llama = native.median_ms > 0.0
            ? upstream.median_ms / native.median_ms * 100.0
            : 0.0;
        std::cout << " NATIVE_VS_LLAMA_CPP=" << native_vs_llama
                  << " MAX_REL_ERROR=" << error;
        if (native.median_ms <= 0.00005 || upstream.median_ms <= 0.00005) {
            std::cout << " STATUS=TIMING_BELOW_RESOLUTION DECISION=BLOCKED";
        } else if (error > correctness_limit) {
            std::cout << " STATUS=NUMERICAL_MISMATCH DECISION=BLOCKED";
        } else if (native_vs_llama < 90.0) {
            std::cout << " STATUS=BELOW_90_PERCENT DECISION=REPLACE_WITH_LLAMA_CPP";
        } else {
            std::cout << " STATUS=AT_OR_ABOVE_90_PERCENT DECISION=KEEP_NATIVE";
        }
    } else {
        std::cout << " STATUS=BOTH_IMPLEMENTATIONS_FAILED DECISION=INVESTIGATE";
    }
    std::cout << '\n';
}

std::vector<float> make_values(std::size_t count, float scale, float phase = 0.0F) {
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float x = static_cast<float>(i);
        values[i] = scale * std::sin(x * 0.0137F + phase);
    }
    return values;
}

void bench_operator(
    const std::string& name,
    std::size_t count,
    const std::function<void(std::span<float>)>& operation,
    std::size_t repetitions = 5U) {
    const auto native = time_operation(
        inference::CpuBrickBackend::Native, count, operation, repetitions);
    const auto upstream = time_operation(
        inference::CpuBrickBackend::LlamaCppCpu, count, operation, repetitions);
    report_pair(name, native, upstream);
}



struct TimedSampleResult {
    bool ok{false};
    double median_ms{0.0};
    std::uint32_t token{0};
    std::string error;
};

TimedSampleResult time_sampler(
    inference::CpuBrickBackend backend,
    std::span<const float> logits,
    const inference::SamplingConfig& config,
    std::size_t repetitions) {
    TimedSampleResult result;
    try {
        inference::set_cpu_brick_backend(backend);
        std::mt19937_64 random(0x4c4c414d415F4350ULL);
        result.token = inference::sample_logits_f32(logits, config, random);
        std::vector<double> samples;
        samples.reserve(repetitions);
        for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
            const auto start = Clock::now();
            result.token = inference::sample_logits_f32(logits, config, random);
            const auto finish = Clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(finish - start).count());
        }
        result.median_ms = median(std::move(samples));
        result.ok = true;
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}

void benchmark_sampling(std::span<const float> logits) {
    const auto max_it = std::max_element(logits.begin(), logits.end());
    const auto expected_greedy = static_cast<std::uint32_t>(
        std::distance(logits.begin(), max_it));
    inference::SamplingConfig greedy;
    greedy.temperature = 0.0F;
    const auto native_greedy = time_sampler(
        inference::CpuBrickBackend::Native, logits, greedy, 7U);
    const auto upstream_greedy = time_sampler(
        inference::CpuBrickBackend::LlamaCppCpu, logits, greedy, 7U);
    std::cout << "BRICK name=sampling.greedy.vocabulary";
    if (!native_greedy.ok) std::cout << " NATIVE=UNAVAILABLE";
    else std::cout << " NATIVE_MS=" << native_greedy.median_ms
                   << " NATIVE_TOKEN=" << native_greedy.token;
    if (!upstream_greedy.ok) std::cout << " LLAMA_CPP=UNAVAILABLE";
    else std::cout << " LLAMA_CPP_MS=" << upstream_greedy.median_ms
                   << " LLAMA_CPP_TOKEN=" << upstream_greedy.token;
    if (!native_greedy.ok || !upstream_greedy.ok) {
        std::cout << " STATUS=IMPLEMENTATION_FAILED DECISION=BLOCKED";
    } else if (native_greedy.token != expected_greedy
        || upstream_greedy.token != expected_greedy) {
        std::cout << " STATUS=NUMERICAL_MISMATCH DECISION=BLOCKED";
    } else {
        const double score = native_greedy.median_ms > 0.0
            ? upstream_greedy.median_ms / native_greedy.median_ms * 100.0 : 0.0;
        std::cout << " NATIVE_VS_LLAMA_CPP=" << score
                  << (score < 90.0
                      ? " STATUS=BELOW_90_PERCENT DECISION=REPLACE_WITH_LLAMA_CPP"
                      : " STATUS=AT_OR_ABOVE_90_PERCENT DECISION=KEEP_NATIVE");
    }
    std::cout << '\n';

    inference::SamplingConfig sampled;
    sampled.temperature = 0.8F;
    sampled.top_p = 0.9F;
    sampled.top_k = 40U;
    const auto native = time_sampler(
        inference::CpuBrickBackend::Native, logits, sampled, 7U);
    const auto upstream = time_sampler(
        inference::CpuBrickBackend::LlamaCppCpu, logits, sampled, 7U);
    std::vector<std::pair<float, std::uint32_t>> ranked;
    ranked.reserve(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        ranked.emplace_back(logits[i], static_cast<std::uint32_t>(i));
    }
    const auto descending = [](const auto& left, const auto& right) {
        if (left.first != right.first) return left.first > right.first;
        return left.second < right.second;
    };
    const auto keep = std::min<std::size_t>(sampled.top_k, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(keep),
                      ranked.end(), descending);
    const auto in_top_k = [&](std::uint32_t token) {
        return std::any_of(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(keep),
            [&](const auto& candidate) { return candidate.second == token; });
    };
    std::cout << "BRICK name=sampling.top_k_top_p.vocabulary";
    if (!native.ok) std::cout << " NATIVE=UNAVAILABLE";
    else std::cout << " NATIVE_MS=" << native.median_ms << " NATIVE_TOKEN=" << native.token;
    if (!upstream.ok) std::cout << " LLAMA_CPP=UNAVAILABLE";
    else std::cout << " LLAMA_CPP_MS=" << upstream.median_ms << " LLAMA_CPP_TOKEN=" << upstream.token;
    if (!native.ok || !upstream.ok) {
        std::cout << " STATUS=IMPLEMENTATION_FAILED DECISION=BLOCKED";
    } else if (!in_top_k(native.token) || !in_top_k(upstream.token)) {
        std::cout << " STATUS=TOP_K_VIOLATION DECISION=BLOCKED";
    } else {
        const double score = native.median_ms > 0.0
            ? upstream.median_ms / native.median_ms * 100.0 : 0.0;
        std::cout << " NATIVE_VS_LLAMA_CPP=" << score
                  << (score < 90.0
                      ? " STATUS=BELOW_90_PERCENT DECISION=REPLACE_WITH_LLAMA_CPP"
                      : " STATUS=AT_OR_ABOVE_90_PERCENT DECISION=KEEP_NATIVE");
    }
    std::cout << '\n';
}

void benchmark_attention_bricks() {
    constexpr std::size_t dimension = 256U;
    constexpr std::size_t inner_operations = 128U;
    const auto key = make_values(dimension, 0.08F, 0.3F);
    std::array<std::vector<float>, 4> queries;
    for (std::size_t head = 0; head < 4U; ++head) {
        queries[head] = make_values(dimension, 0.11F, static_cast<float>(head) * 0.4F);
    }
    std::array<std::span<const float>, 4> query_spans{
        queries[0], queries[1], queries[2], queries[3]
    };
    const std::array<float, 4> probabilities{0.07F, 0.13F, 0.29F, 0.51F};
    const auto clear = [](std::span<float> out) {
        std::fill(out.begin(), out.end(), 0.0F);
    };

    const auto dot_batch = [&](std::span<float> out) {
        for (std::size_t i = 0; i < inner_operations; ++i) {
            out[i] = inference::qwen35_attention_dot_f32(queries[0], key);
        }
    };
    const auto dot_native = time_operation_batched(
        inference::CpuBrickBackend::Native, inner_operations, clear, dot_batch, 7U, inner_operations);
    const auto dot_upstream = time_operation_batched(
        inference::CpuBrickBackend::LlamaCppCpu, inner_operations, clear, dot_batch, 7U, inner_operations);
    report_pair("attention_dot.head_256", dot_native, dot_upstream, 3.0e-4F);

    const auto dot4_batch = [&](std::span<float> out) {
        for (std::size_t i = 0; i < inner_operations; ++i) {
            std::array<float, 4> scores{};
            inference::qwen35_attention_dot4_f32(query_spans, key, scores);
            std::copy(scores.begin(), scores.end(),
                      out.begin() + static_cast<std::ptrdiff_t>(i * 4U));
        }
    };
    const auto dot4_native = time_operation_batched(
        inference::CpuBrickBackend::Native, inner_operations * 4U, clear, dot4_batch, 7U, inner_operations);
    const auto dot4_upstream = time_operation_batched(
        inference::CpuBrickBackend::LlamaCppCpu, inner_operations * 4U, clear, dot4_batch, 7U, inner_operations);
    report_pair("attention_dot4.head_256", dot4_native, dot4_upstream, 3.0e-4F);

    const auto value = make_values(dimension, 0.17F, 0.8F);
    const auto weighted_batch = [&](std::span<float> out) {
        for (std::size_t i = 0; i < inner_operations; ++i) {
            inference::qwen35_attention_weighted_accumulate_f32(
                out.subspan(i * dimension, dimension), value, 0.17F);
        }
    };
    const auto weighted_native = time_operation_batched(
        inference::CpuBrickBackend::Native, dimension * inner_operations,
        clear, weighted_batch, 7U, inner_operations);
    const auto weighted_upstream = time_operation_batched(
        inference::CpuBrickBackend::LlamaCppCpu, dimension * inner_operations,
        clear, weighted_batch, 7U, inner_operations);
    report_pair("attention_weighted_accumulate.head_256",
                weighted_native, weighted_upstream, 2.0e-5F);

    const auto weighted4_batch = [&](std::span<float> out) {
        for (std::size_t i = 0; i < inner_operations; ++i) {
            const auto offset = i * dimension * 4U;
            std::array<std::span<float>, 4> outputs{
                out.subspan(offset, dimension),
                out.subspan(offset + dimension, dimension),
                out.subspan(offset + 2U * dimension, dimension),
                out.subspan(offset + 3U * dimension, dimension)
            };
            inference::qwen35_attention_weighted_accumulate4_f32(
                outputs, value, probabilities);
        }
    };
    const auto weighted4_native = time_operation_batched(
        inference::CpuBrickBackend::Native, dimension * 4U * inner_operations,
        clear, weighted4_batch, 7U, inner_operations);
    const auto weighted4_upstream = time_operation_batched(
        inference::CpuBrickBackend::LlamaCppCpu, dimension * 4U * inner_operations,
        clear, weighted4_batch, 7U, inner_operations);
    report_pair("attention_weighted_accumulate4.head_256",
                weighted4_native, weighted4_upstream, 2.0e-5F);
}

void benchmark_f32_matmul() {
    constexpr std::size_t input_features = 512U;
    constexpr std::size_t output_features = 512U;
    const auto weight_count = output_features * input_features;
    const auto weights = make_values(weight_count, 0.02F, 0.1F);
    for (const std::size_t batch_size : {1U, 32U, 128U}) {
        const auto input = make_values(input_features * batch_size, 0.03F, 0.5F);
        const auto operation_native = [&](std::span<float> out) {
            const inference::ConstMatrixViewF32 lhs{
                weights.data(), output_features, input_features, input_features};
            const inference::ConstMatrixViewF32 rhs{
                input.data(), input_features, batch_size, batch_size};
            const inference::MatrixViewF32 result{
                out.data(), output_features, batch_size, batch_size};
            inference::matmul_f32_optimized(lhs, rhs, result);
        };
        const auto operation_llama = operation_native;
        const auto output_count = output_features * batch_size;
        const auto native = time_operation(
            inference::CpuBrickBackend::Native, output_count, operation_native, 5U);
        const auto upstream = time_operation(
            inference::CpuBrickBackend::LlamaCppCpu, output_count, operation_llama, 5U);
        report_pair("f32_matmul.512x512.batch_" + std::to_string(batch_size),
                    native, upstream, 2.0e-4F);
    }
}

void benchmark_vector_bricks(const inference::Qwen35Config& config) {
    const auto embedding = static_cast<std::size_t>(config.embedding_length);
    const auto ffn = static_cast<std::size_t>(config.feed_forward_length);
    const auto vocabulary = static_cast<std::size_t>(config.vocabulary_size);

    const auto x = make_values(embedding, 1.5F);
    const auto w = make_values(embedding, 0.2F, 0.4F);
    const auto g = make_values(embedding, 1.1F, 1.1F);
    const auto u = make_values(embedding, 0.8F, 0.7F);

    bench_operator("rms_norm.embedding", embedding, [&](std::span<float> out) {
        inference::rms_norm_f32(x, w, 1.0e-5F, out);
    });
    bench_operator("rms_norm_gated.embedding", embedding, [&](std::span<float> out) {
        inference::rms_norm_gated_f32(x, w, g, 1.0e-5F, out);
    });
    bench_operator("l2_normalize.embedding", embedding, [&](std::span<float> out) {
        inference::l2_normalize_f32(x, 1.0e-6F, out);
    });

    const auto ffn_x = make_values(ffn, 2.0F, 0.2F);
    const auto ffn_g = make_values(ffn, 1.4F, 0.9F);
    const auto ffn_u = make_values(ffn, 0.9F, 1.7F);
    bench_operator("silu.ffn", ffn, [&](std::span<float> out) {
        inference::silu_f32(ffn_x, out);
    });
    bench_operator("sigmoid.ffn", ffn, [&](std::span<float> out) {
        inference::sigmoid_f32(ffn_x, out);
    });
    bench_operator("softplus.ffn", ffn, [&](std::span<float> out) {
        inference::softplus_f32(ffn_x, out);
    });
    bench_operator("swiglu.ffn", ffn, [&](std::span<float> out) {
        inference::swiglu_f32(ffn_g, ffn_u, out);
    });

    const auto logits = make_values(vocabulary, 3.0F, 0.8F);
    bench_operator("softmax.vocabulary", vocabulary, [&](std::span<float> out) {
        inference::softmax_f32(logits, out);
    });

    const auto heads = static_cast<std::size_t>(config.ssm_group_count);
    const auto dimension = static_cast<std::size_t>(config.ssm_state_size);
    if (heads != 0U && dimension != 0U
        && heads <= std::numeric_limits<std::size_t>::max() / dimension) {
        const std::size_t batch_size = 32U;
        const auto vector_size = heads * dimension;
        if (vector_size <= std::numeric_limits<std::size_t>::max() / batch_size) {
            const auto activation_count = vector_size * batch_size;
            const auto gate_count = heads * batch_size;
            const auto q = make_values(activation_count, 0.025F, 0.1F);
            const auto k = make_values(activation_count, 0.03F, 0.4F);
            const auto v = make_values(activation_count, 0.08F, 0.7F);
            const auto gate = make_values(gate_count, 0.05F, -0.3F);
            const auto beta = make_values(gate_count, 0.1F, 1.0F);
            std::vector<float> initial_state(vector_size * dimension);
            for (std::size_t i = 0; i < initial_state.size(); ++i) {
                initial_state[i] = std::sin(static_cast<float>(i) * 0.0013F) * 0.0005F;
            }
            const auto native_q = [&] {
                std::vector<float> values(vector_size);
                for (std::size_t head = 0; head < heads; ++head)
                    for (std::size_t feature = 0; feature < dimension; ++feature)
                        values[head * dimension + feature] = q[(head * dimension + feature) * batch_size];
                return values;
            }();
            const auto native_k = [&] {
                std::vector<float> values(vector_size);
                for (std::size_t head = 0; head < heads; ++head)
                    for (std::size_t feature = 0; feature < dimension; ++feature)
                        values[head * dimension + feature] = k[(head * dimension + feature) * batch_size];
                return values;
            }();
            const auto native_v = [&] {
                std::vector<float> values(vector_size);
                for (std::size_t head = 0; head < heads; ++head)
                    for (std::size_t feature = 0; feature < dimension; ++feature)
                        values[head * dimension + feature] = v[(head * dimension + feature) * batch_size];
                return values;
            }();
            std::vector<float> gate_step(heads), beta_step(heads);
            for (std::size_t head = 0; head < heads; ++head) {
                gate_step[head] = gate[head * batch_size];
                beta_step[head] = beta[head * batch_size];
            }
            const auto native_step = time_gdn_step(
                inference::CpuBrickBackend::Native, heads, dimension,
                native_q, native_k, native_v, gate_step, beta_step, initial_state, 5U);
            const auto llama_step = time_gdn_step(
                inference::CpuBrickBackend::LlamaCppCpu, heads, dimension,
                native_q, native_k, native_v, gate_step, beta_step, initial_state, 5U);
            report_state_pair("gated_delta_net.step", native_step, llama_step, 5.0e-3F);

            const auto native = time_gdn_prefill(
                inference::CpuBrickBackend::Native, heads, dimension, batch_size,
                q, k, v, gate, beta, initial_state, 5U);
            const auto upstream = time_gdn_prefill(
                inference::CpuBrickBackend::LlamaCppCpu, heads, dimension, batch_size,
                q, k, v, gate, beta, initial_state, 5U);
            report_state_pair("gated_delta_net.prefill.batch_32", native, upstream, 5.0e-3F);
        } else {
            std::cout << "BRICK name=gated_delta_net.prefill STATUS=SIZE_OVERFLOW DECISION=BLOCKED\n";
        }
    } else {
        std::cout << "BRICK name=gated_delta_net.prefill STATUS=MODEL_CONFIG_UNAVAILABLE DECISION=BLOCKED\n";
    }
}

void benchmark_weight_bricks(inference::Qwen35Model& model) {
    const auto& descriptors = model.gguf().file.tensors;
    std::map<std::uint32_t, const inference::GGUFTensorInfo*> selected;
    std::map<std::uint32_t, const inference::GGUFTensorInfo*> dequant_selected;
    for (const auto& descriptor : descriptors) {
        if (descriptor.dimensions.size() != 2
            || descriptor.dimensions[0] > 8192U
            || descriptor.dimensions[1] > 8192U
            || descriptor.dimensions[0] == 0U
            || descriptor.dimensions[1] == 0U
            || descriptor.name.find("token_embd") != std::string::npos) {
            continue;
        }
        const auto previous_dequant = dequant_selected.find(descriptor.ggml_type);
        const auto previous_dequant_size = previous_dequant == dequant_selected.end()
            ? 0U : previous_dequant->second->byte_size.value_or(0U);
        if (previous_dequant == dequant_selected.end()
            || descriptor.byte_size.value_or(0U) > previous_dequant_size) {
            dequant_selected[descriptor.ggml_type] = &descriptor;
        }
        if (!inference::llama_bricks_supports_linear(descriptor.ggml_type)) {
            continue;
        }
        const auto previous = selected.find(descriptor.ggml_type);
        const auto current_size = descriptor.byte_size.value_or(0U);
        const auto previous_size = previous == selected.end()
            ? 0U : previous->second->byte_size.value_or(0U);
        if (previous == selected.end() || current_size > previous_size) {
            selected[descriptor.ggml_type] = &descriptor;
        }
    }

    for (const auto& [type, descriptor] : dequant_selected) {
        // F32 is already in the native representation; routing this no-op/copy
        // path through the adapter cannot create a useful quantized-kernel win.
        if (type == 0U) {
            std::cout << "BRICK name=dequantize.type_0 STATUS=F32_NATIVE_PATH DECISION=KEEP_NATIVE\n";
            continue;
        }
        if (descriptor->dimensions.empty()
            || descriptor->dimensions[0] > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())
            || descriptor->dimensions.size() < 2U
            || descriptor->dimensions[1] > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            std::cout << "BRICK name=dequantize.type_" << type
                      << " STATUS=SIZE_OVERFLOW DECISION=BLOCKED\n";
            continue;
        }
        const auto input_features = static_cast<std::size_t>(descriptor->dimensions[0]);
        const auto available_rows = static_cast<std::size_t>(descriptor->dimensions[1]);
        const auto measured_rows = std::min<std::size_t>(available_rows, 64U);
        const auto payload = model.gguf().tensor_payload(*descriptor);
        const auto row_bytes = inference::llama_bricks_storage_size_bytes(type, input_features);
        if (!row_bytes || *row_bytes == 0U || measured_rows == 0U
            || *row_bytes > payload.size() / measured_rows
            || input_features > std::numeric_limits<std::size_t>::max() / measured_rows) {
            std::cout << "BRICK name=dequantize.type_" << type
                      << " STATUS=INVALID_ROW_LAYOUT DECISION=BLOCKED\n";
            continue;
        }
        const auto output_size = input_features * measured_rows;
        const auto dequantize_rows = [&](std::span<float> out) {
            for (std::size_t row = 0; row < measured_rows; ++row) {
                inference::dequantize_ggml_to_f32(
                    type,
                    payload.subspan(row * *row_bytes, *row_bytes),
                    out.subspan(row * input_features, input_features));
            }
        };
        const auto native_dequant = time_operation(
            inference::CpuBrickBackend::Native, output_size, dequantize_rows, 9U);
        const auto llama_dequant = time_operation(
            inference::CpuBrickBackend::LlamaCppCpu, output_size, dequantize_rows, 9U);
        report_pair("dequantize.type_" + std::to_string(type)
                        + ".rows_" + std::to_string(measured_rows),
                    native_dequant, llama_dequant, 2.0e-4F);
    }

    for (const auto& [type, descriptor] : selected) {
        const auto input_features = static_cast<std::size_t>(descriptor->dimensions[0]);
        const auto rows = static_cast<std::size_t>(descriptor->dimensions[1]);
        const auto payload = model.gguf().tensor_payload(*descriptor);
        for (const std::size_t batch : {1U, 32U, 128U}) {
            if (rows > std::numeric_limits<std::size_t>::max() / batch
                || input_features > std::numeric_limits<std::size_t>::max() / batch) {
                continue;
            }
            const auto input = make_values(input_features * batch, 0.025F, 0.3F);
            const auto output_count = rows * batch;
            const std::string label = "linear.type_" + std::to_string(type)
                + ".batch_" + std::to_string(batch) + "." + descriptor->name;
            const auto operation = [&](std::span<float> out) {
                model.weights().linear(descriptor->name, input, batch, out);
            };
            const auto native = time_operation(
                inference::CpuBrickBackend::Native, output_count, operation, 5U);
            const auto upstream = time_operation(
                inference::CpuBrickBackend::LlamaCppCpu, output_count, operation, 5U);
            report_pair(label, native, upstream, 5.0e-3F);
        }
    }

    std::map<std::uint32_t, std::pair<
        const inference::GGUFTensorInfo*, const inference::GGUFTensorInfo*>> concat_pairs;
    for (std::size_t first_index = 0; first_index < descriptors.size(); ++first_index) {
        const auto& first = descriptors[first_index];
        if (concat_pairs.contains(first.ggml_type)
            || first.dimensions.size() != 2 || first.dimensions[0] == 0U
            || first.dimensions[0] > 8192U || first.dimensions[1] == 0U
            || first.name.find("token_embd") != std::string::npos
            || !inference::llama_bricks_supports_linear(first.ggml_type)) {
            continue;
        }
        for (std::size_t second_index = first_index + 1U;
             second_index < descriptors.size();
             ++second_index) {
            const auto& second = descriptors[second_index];
            if (second.dimensions.size() != 2
                || second.dimensions[0] != first.dimensions[0]
                || second.dimensions[1] == 0U
                || second.name.find("token_embd") != std::string::npos
                || second.ggml_type != first.ggml_type
                || !inference::llama_bricks_supports_linear(second.ggml_type)) {
                continue;
            }
            concat_pairs.emplace(first.ggml_type, std::make_pair(&first, &second));
            break;
        }
    }
    if (concat_pairs.empty()) {
        std::cout << "BRICK name=linear_concat STATUS=NO_COMPATIBLE_WEIGHT_PAIR DECISION=BLOCKED\n";
    }
    for (const auto& [type, pair] : concat_pairs) {
        const auto* concat_first = pair.first;
        const auto* concat_second = pair.second;
        const auto input_features = static_cast<std::size_t>(concat_first->dimensions[0]);
        const auto first_rows = static_cast<std::size_t>(concat_first->dimensions[1]);
        const auto second_rows = static_cast<std::size_t>(concat_second->dimensions[1]);
        if (first_rows > std::numeric_limits<std::size_t>::max() - second_rows) {
            std::cout << "BRICK name=linear_concat.type_" << type
                      << " STATUS=SIZE_OVERFLOW DECISION=BLOCKED\n";
            continue;
        }
        for (const std::size_t batch : {1U, 32U, 128U}) {
            const auto total_rows = first_rows + second_rows;
            if (input_features > std::numeric_limits<std::size_t>::max() / batch
                || total_rows > std::numeric_limits<std::size_t>::max() / batch) {
                continue;
            }
            const auto input = make_values(input_features * batch, 0.027F, 0.8F);
            const auto output_count = total_rows * batch;
            const auto operation = [&](std::span<float> out) {
                model.weights().linear_concat(
                    concat_first->name, concat_second->name, input, batch, out);
            };
            const auto native = time_operation(
                inference::CpuBrickBackend::Native, output_count, operation, 5U);
            const auto upstream = time_operation(
                inference::CpuBrickBackend::LlamaCppCpu, output_count, operation, 5U);
            report_pair(
                "linear_concat.type_" + std::to_string(type)
                    + ".batch_" + std::to_string(batch) + "."
                    + concat_first->name + "+" + concat_second->name,
                native, upstream, 5.0e-3F);
        }
    }
}

void benchmark_ssm_convolution(const inference::Qwen35Config& config) {
    const auto channels = static_cast<std::size_t>(config.ssm_inner_size);
    const auto kernel_size = static_cast<std::size_t>(config.ssm_convolution_kernel);
    if (channels == 0U || kernel_size < 2U
        || channels > std::numeric_limits<std::size_t>::max() / kernel_size) {
        std::cout << "BRICK name=ssm_convolution.step STATUS=MODEL_CONFIG_UNAVAILABLE DECISION=BLOCKED\n";
        return;
    }
    const auto input = make_values(channels, 0.07F, 0.2F);
    std::vector<float> weights(channels * kernel_size);
    std::vector<float> initial_state(channels * (kernel_size - 1U));
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = std::cos(static_cast<float>(i) * 0.0021F) * 0.025F;
    }
    for (std::size_t i = 0; i < initial_state.size(); ++i) {
        initial_state[i] = std::sin(static_cast<float>(i) * 0.0037F) * 0.01F;
    }
    const auto native = time_ssm_conv(
        inference::CpuBrickBackend::Native, channels, kernel_size,
        input, weights, initial_state, 7U);
    const auto upstream = time_ssm_conv(
        inference::CpuBrickBackend::LlamaCppCpu, channels, kernel_size,
        input, weights, initial_state, 7U);
    report_state_pair("ssm_convolution.step", native, upstream, 2.0e-4F);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: inference_cpu_brick_bench model.gguf\n";
        return 2;
    }
    try {
        auto model = inference::Qwen35Model::load(argv[1]);
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "BRICK_REFERENCE=llama.cpp GGML CPU "
                  << "COMMIT=d0a75b311e636c2aee571ba7ef0b555a60370523\n";
        std::cout << "BRICK_MODEL=Qwen3.5 embedding=" << model->config().embedding_length
                  << " ffn=" << model->config().feed_forward_length
                  << " vocab=" << model->config().vocabulary_size << '\n';
        benchmark_vector_bricks(model->config());
        benchmark_attention_bricks();
        const auto sample_logits = make_values(
            static_cast<std::size_t>(model->config().vocabulary_size), 4.0F, 0.7F);
        benchmark_sampling(sample_logits);
        benchmark_f32_matmul();
        benchmark_weight_bricks(*model);
        benchmark_ssm_convolution(model->config());
        inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
        std::cout << "BRICK_BENCHMARK_COMPLETE=1\n";
        return 0;
    } catch (const std::exception& error) {
        inference::set_cpu_brick_backend(inference::CpuBrickBackend::Native);
        std::cerr << "BRICK_BENCHMARK_FAILED=" << error.what() << '\n';
        return 1;
    }
}
