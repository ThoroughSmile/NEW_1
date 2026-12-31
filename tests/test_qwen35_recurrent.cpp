#include "inference/cpu/qwen35_recurrent.hpp"
#include "inference/cpu/operators_f32.hpp"

#include <algorithm>

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void near(float actual, float expected, float tolerance, const std::string& message) {
    if (std::abs(actual - expected) > tolerance)
        throw std::runtime_error(message + ": expected " + std::to_string(expected)
                                 + ", got " + std::to_string(actual));
}
void scalar_gdn_reference(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> gate,
    std::span<const float> beta,
    inference::Qwen35GatedDeltaState& state,
    std::span<float> output) {
    const auto dimension = state.dimension;
    const auto matrix_size = dimension * dimension;
    const float scale = 1.0F / std::sqrt(static_cast<float>(dimension));
    std::vector<float> delta(dimension);
    for (std::size_t head = 0; head < state.heads; ++head) {
        const float decay = std::exp(gate[head]);
        float* matrix = state.values.data() + head * matrix_size;
        const float* q_head = q.data() + head * dimension;
        const float* k_head = k.data() + head * dimension;
        const float* v_head = v.data() + head * dimension;
        float* out_head = output.data() + head * dimension;
        for (float& value : std::span<float>(matrix, matrix_size)) value *= decay;
        for (std::size_t column = 0; column < dimension; ++column) {
            const float* state_column = matrix + column * dimension;
            float predicted = 0.0F;
            for (std::size_t row = 0; row < dimension; ++row) {
                predicted += state_column[row] * k_head[row];
            }
            delta[column] = (v_head[column] - predicted) * beta[head];
        }
        for (std::size_t column = 0; column < dimension; ++column) {
            float* state_column = matrix + column * dimension;
            for (std::size_t row = 0; row < dimension; ++row) {
                state_column[row] += k_head[row] * delta[column];
            }
        }
        for (std::size_t column = 0; column < dimension; ++column) {
            const float* state_column = matrix + column * dimension;
            float value = 0.0F;
            for (std::size_t row = 0; row < dimension; ++row) {
                value += state_column[row] * q_head[row];
            }
            out_head[column] = value * scale;
        }
    }
}

void test_gdn_wide_state_matches_scalar_reference() {
    constexpr std::size_t heads = 16;
    constexpr std::size_t dimension = 128;
    const std::size_t vector_size = heads * dimension;
    inference::Qwen35GatedDeltaState actual(heads, dimension);
    inference::Qwen35GatedDeltaState expected(heads, dimension);
    for (std::size_t i = 0; i < actual.values.size(); ++i) {
        actual.values[i] = static_cast<float>(static_cast<int>(i % 37U) - 18) * 0.0007F;
    }
    expected.values = actual.values;

    std::vector<float> q(vector_size), k(vector_size), v(vector_size);
    for (std::size_t i = 0; i < vector_size; ++i) {
        q[i] = static_cast<float>(static_cast<int>(i % 23U) - 11) * 0.012F;
        k[i] = static_cast<float>(static_cast<int>(i % 19U) - 9) * 0.009F;
        v[i] = static_cast<float>(static_cast<int>(i % 29U) - 14) * 0.015F;
    }
    const std::array<float, heads> gate{-0.08F, 0.04F};
    const std::array<float, heads> beta{0.23F, 0.71F};
    std::vector<float> actual_output(vector_size), expected_output(vector_size);

    for (std::size_t step = 0; step < 4; ++step) {
        scalar_gdn_reference(q, k, v, gate, beta, expected, expected_output);
        inference::qwen35_gated_delta_step_f32(
            q, k, v, gate, beta, actual, actual_output);
        for (std::size_t i = 0; i < vector_size; ++i) {
            near(actual_output[i], expected_output[i], 3e-5F,
                 "wide GDN output matches scalar reference");
        }
        for (std::size_t i = 0; i < actual.values.size(); ++i) {
            near(actual.values[i], expected.values[i], 3e-5F,
                 "wide GDN state matches scalar reference");
        }
    }
}

void test_gdn_parallel_prefill_matches_sequential_tokens() {
    constexpr std::size_t heads = 4;
    constexpr std::size_t dimension = 16;
    constexpr std::size_t batch_size = 9;
    const std::size_t vector_size = heads * dimension;
    const std::size_t activation_count = vector_size * batch_size;

    inference::Qwen35GatedDeltaState batched_state(heads, dimension);
    inference::Qwen35GatedDeltaState sequential_state(heads, dimension);
    for (std::size_t i = 0; i < batched_state.values.size(); ++i) {
        const int centered = static_cast<int>(i % 31U) - 15;
        batched_state.values[i] = static_cast<float>(centered) * 0.0009F;
    }
    sequential_state.values = batched_state.values;

    std::vector<float> q(activation_count), k(activation_count), v(activation_count);
    std::vector<float> gate(heads * batch_size), beta(heads * batch_size);
    std::vector<float> batched_output(activation_count), sequential_output(activation_count);
    for (std::size_t feature = 0; feature < vector_size; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const auto index = feature * batch_size + token;
            q[index] = static_cast<float>(static_cast<int>((feature * 7U + token * 3U) % 29U) - 14) * 0.008F;
            k[index] = static_cast<float>(static_cast<int>((feature * 5U + token * 11U) % 23U) - 11) * 0.007F;
            v[index] = static_cast<float>(static_cast<int>((feature * 13U + token * 2U) % 37U) - 18) * 0.011F;
        }
    }
    for (std::size_t head = 0; head < heads; ++head) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const auto index = head * batch_size + token;
            gate[index] = static_cast<float>(static_cast<int>((head * 3U + token) % 7U) - 3) * 0.025F;
            beta[index] = 0.15F + static_cast<float>((head * 5U + token * 2U) % 13U) * 0.045F;
        }
    }

    inference::qwen35_gated_delta_prefill_f32(
        q, k, v, gate, beta, batch_size, batched_state, batched_output);

    std::vector<float> q_token(vector_size), k_token(vector_size), v_token(vector_size);
    std::vector<float> gate_token(heads), beta_token(heads), output_token(vector_size);
    for (std::size_t token = 0; token < batch_size; ++token) {
        for (std::size_t feature = 0; feature < vector_size; ++feature) {
            q_token[feature] = q[feature * batch_size + token];
            k_token[feature] = k[feature * batch_size + token];
            v_token[feature] = v[feature * batch_size + token];
        }
        for (std::size_t head = 0; head < heads; ++head) {
            gate_token[head] = gate[head * batch_size + token];
            beta_token[head] = beta[head * batch_size + token];
        }
        inference::qwen35_gated_delta_step_f32(
            q_token, k_token, v_token, gate_token, beta_token,
            sequential_state, output_token);
        for (std::size_t feature = 0; feature < vector_size; ++feature) {
            sequential_output[feature * batch_size + token] = output_token[feature];
        }
    }

    for (std::size_t i = 0; i < activation_count; ++i) {
        near(batched_output[i], sequential_output[i], 4.0e-5F,
             "head-parallel GDN prefill output matches sequential token processing");
    }
    for (std::size_t i = 0; i < batched_state.values.size(); ++i) {
        near(batched_state.values[i], sequential_state.values[i], 4.0e-5F,
             "head-parallel GDN prefill state matches sequential token processing");
    }
}

void test_gdn_128_tiled_prefill_matches_sequential_tokens() {
    constexpr std::size_t heads = 4;
    constexpr std::size_t dimension = 128;
    constexpr std::size_t batch_size = 33;
    const std::size_t vector_size = heads * dimension;
    const std::size_t activation_count = vector_size * batch_size;

    inference::Qwen35GatedDeltaState batched_state(heads, dimension);
    inference::Qwen35GatedDeltaState sequential_state(heads, dimension);
    for (std::size_t i = 0; i < batched_state.values.size(); ++i) {
        const int centered = static_cast<int>(i % 37U) - 18;
        batched_state.values[i] = static_cast<float>(centered) * 0.00013F;
    }
    sequential_state.values = batched_state.values;

    std::vector<float> q(activation_count), k(activation_count), v(activation_count);
    std::vector<float> gate(heads * batch_size), beta(heads * batch_size);
    std::vector<float> batched_output(activation_count), sequential_output(activation_count);
    for (std::size_t feature = 0; feature < vector_size; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const auto index = feature * batch_size + token;
            q[index] = static_cast<float>(
                static_cast<int>((feature * 7U + token * 3U) % 29U) - 14) * 0.0018F;
            k[index] = static_cast<float>(
                static_cast<int>((feature * 5U + token * 11U) % 23U) - 11) * 0.0017F;
            v[index] = static_cast<float>(
                static_cast<int>((feature * 13U + token * 2U) % 37U) - 18) * 0.0021F;
        }
    }
    for (std::size_t head = 0; head < heads; ++head) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const auto index = head * batch_size + token;
            gate[index] =
                static_cast<float>(static_cast<int>((head * 3U + token) % 7U) - 3) * 0.0125F;
            beta[index] =
                0.15F + static_cast<float>((head * 5U + token * 2U) % 13U) * 0.015F;
        }
    }

    inference::qwen35_gated_delta_prefill_f32(
        q, k, v, gate, beta, batch_size, batched_state, batched_output);

    std::vector<float> q_token(vector_size), k_token(vector_size), v_token(vector_size);
    std::vector<float> gate_token(heads), beta_token(heads), output_token(vector_size);
    for (std::size_t token = 0; token < batch_size; ++token) {
        for (std::size_t feature = 0; feature < vector_size; ++feature) {
            q_token[feature] = q[feature * batch_size + token];
            k_token[feature] = k[feature * batch_size + token];
            v_token[feature] = v[feature * batch_size + token];
        }
        for (std::size_t head = 0; head < heads; ++head) {
            gate_token[head] = gate[head * batch_size + token];
            beta_token[head] = beta[head * batch_size + token];
        }
        inference::qwen35_gated_delta_step_f32(
            q_token, k_token, v_token, gate_token, beta_token,
            sequential_state, output_token);
        for (std::size_t feature = 0; feature < vector_size; ++feature) {
            sequential_output[feature * batch_size + token] = output_token[feature];
        }
    }

    for (std::size_t i = 0; i < activation_count; ++i) {
        near(batched_output[i], sequential_output[i], 4.0e-5F,
             "8-row AVX2 GDN prefill output matches sequential token processing");
    }
    for (std::size_t i = 0; i < batched_state.values.size(); ++i) {
        near(batched_state.values[i], sequential_state.values[i], 4.0e-5F,
             "8-row AVX2 GDN prefill state matches sequential token processing");
    }
}

void test_gdn_32row_tiled_prefill_matches_scalar_reference_boundaries() {
    constexpr std::size_t heads = 16U;
    constexpr std::size_t dimension = 128U;
    const std::array<std::size_t, 4> batches{31U, 32U, 33U, 1036U};

    for (const std::size_t batch_size : batches) {
        const std::size_t feature_count = heads * dimension;
        const std::size_t activation_count = feature_count * batch_size;
        const std::size_t gate_count = heads * batch_size;
        inference::Qwen35GatedDeltaState actual(heads, dimension);
        inference::Qwen35GatedDeltaState expected(heads, dimension);
        for (std::size_t i = 0; i < actual.values.size(); ++i) {
            const int centered = static_cast<int>((i * 7U) % 37U) - 18;
            actual.values[i] = static_cast<float>(centered) * 0.0006F;
        }
        expected.values = actual.values;

        std::vector<float> q(activation_count), k(activation_count), v(activation_count);
        std::vector<float> gate(gate_count), beta(gate_count);
        std::vector<float> actual_output(activation_count), expected_output(activation_count);
        for (std::size_t feature = 0; feature < feature_count; ++feature) {
            for (std::size_t token = 0; token < batch_size; ++token) {
                const std::size_t index = feature * batch_size + token;
                q[index] = static_cast<float>(
                    static_cast<int>((feature * 7U + token * 3U) % 29U) - 14) * 0.006F;
                k[index] = static_cast<float>(
                    static_cast<int>((feature * 5U + token * 11U) % 23U) - 11) * 0.005F;
                v[index] = static_cast<float>(
                    static_cast<int>((feature * 13U + token * 2U) % 37U) - 18) * 0.007F;
            }
        }
        for (std::size_t head = 0; head < heads; ++head) {
            for (std::size_t token = 0; token < batch_size; ++token) {
                const std::size_t index = head * batch_size + token;
                gate[index] = static_cast<float>(
                    static_cast<int>((head * 3U + token) % 7U) - 3) * 0.012F;
                beta[index] = 0.15F
                    + static_cast<float>((head * 5U + token * 2U) % 13U) * 0.035F;
            }
        }

        inference::qwen35_gated_delta_prefill_f32(
            q, k, v, gate, beta, batch_size, actual, actual_output);

        std::vector<float> q_token(feature_count), k_token(feature_count), v_token(feature_count);
        std::vector<float> gate_token(heads), beta_token(heads), output_token(feature_count);
        for (std::size_t token = 0; token < batch_size; ++token) {
            for (std::size_t feature = 0; feature < feature_count; ++feature) {
                q_token[feature] = q[feature * batch_size + token];
                k_token[feature] = k[feature * batch_size + token];
                v_token[feature] = v[feature * batch_size + token];
            }
            for (std::size_t head = 0; head < heads; ++head) {
                gate_token[head] = gate[head * batch_size + token];
                beta_token[head] = beta[head * batch_size + token];
            }
            scalar_gdn_reference(
                q_token, k_token, v_token, gate_token, beta_token,
                expected, output_token);
            for (std::size_t feature = 0; feature < feature_count; ++feature) {
                expected_output[feature * batch_size + token] = output_token[feature];
            }
        }

        for (std::size_t i = 0; i < activation_count; ++i) {
            near(actual_output[i], expected_output[i], 2.5e-4F,
                 "32-row GDN prefill output matches scalar reference");
        }
        for (std::size_t i = 0; i < actual.values.size(); ++i) {
            near(actual.values[i], expected.values[i], 2.5e-4F,
                 "32-row GDN prefill state matches scalar reference");
        }
    }
}

void test_ssm_conv_batch_matches_token_steps() {
    // Match the Qwen3.5-0.8B model's actual 6,144-channel SSM convolution
    // and exercise the exact short benchmark prompt length as well as tails.
    constexpr std::size_t channels = 6144U;
    constexpr std::size_t kernel = 4U;
    const std::array<std::size_t, 10> batches{1U, 2U, 3U, 7U, 8U, 9U, 33U, 73U, 140U, 257U};
    std::vector<float> weights(channels * kernel);
    for (std::size_t channel = 0; channel < channels; ++channel) {
        for (std::size_t tap = 0; tap < kernel; ++tap) {
            weights[channel * kernel + tap] =
                static_cast<float>(static_cast<int>((channel * 7U + tap * 13U) % 31U) - 15) * 0.0031F;
        }
    }
    for (const std::size_t batch : batches) {
        inference::Qwen35ConvState initial(channels, kernel);
        for (std::size_t i = 0; i < initial.values.size(); ++i) {
            const int centered = static_cast<int>((i * 5U + batch) % 43U) - 21;
            initial.values[i] = static_cast<float>(centered) * 0.0019F;
        }
        inference::Qwen35ConvState batched = initial;
        inference::Qwen35ConvState sequential = initial;
        std::vector<float> input(channels * batch), expected(input.size()), actual(input.size());
        for (std::size_t channel = 0; channel < channels; ++channel) {
            for (std::size_t token = 0; token < batch; ++token) {
                input[channel * batch + token] =
                    static_cast<float>(static_cast<int>((channel * 19U + token * 11U) % 59U) - 29) * 0.0023F;
            }
        }
        std::vector<float> input_token(channels), output_token(channels);
        for (std::size_t token = 0; token < batch; ++token) {
            for (std::size_t channel = 0; channel < channels; ++channel) {
                input_token[channel] = input[channel * batch + token];
            }
            inference::qwen35_ssm_conv_step_f32(
                input_token, weights, sequential, output_token);
            for (std::size_t channel = 0; channel < channels; ++channel) {
                expected[channel * batch + token] = output_token[channel];
            }
        }

        inference::qwen35_ssm_conv_prefill_f32(input, weights, batch, batched, actual);
        for (std::size_t i = 0; i < actual.size(); ++i) {
            near(actual[i], expected[i], 2.0e-6F,
                 "batched causal convolution matches sequential token output");
        }
        for (std::size_t i = 0; i < batched.values.size(); ++i) {
            near(batched.values[i], sequential.values[i], 1.0e-7F,
                 "batched causal convolution retains the same history state");
        }

        inference::Qwen35ConvState inplace_state = initial;
        std::vector<float> inplace = input;
        inference::qwen35_ssm_conv_prefill_f32(
            std::span<const float>(inplace), weights, batch,
            inplace_state, std::span<float>(inplace));
        for (std::size_t i = 0; i < inplace.size(); ++i) {
            near(inplace[i], expected[i], 2.0e-6F,
                 "batched causal convolution supports in-place prompt buffers");
        }
        for (std::size_t i = 0; i < inplace_state.values.size(); ++i) {
            near(inplace_state.values[i], sequential.values[i], 1.0e-7F,
                 "in-place batched convolution preserves final history");
        }
    }
}

void test_ssm_conv_silu_prefill_matches_separate_activation() {
    constexpr std::size_t channels = 6144U, batch = 140U, kernel = 4U;
    std::vector<float> weights(channels * kernel), input(channels * batch);
    std::vector<float> raw_output(channels * batch), expected(channels * batch), actual(channels * batch);
    std::vector<float> initial_history(channels * (kernel - 1U));
    for (std::size_t channel = 0; channel < channels; ++channel) {
        for (std::size_t tap = 0; tap < kernel; ++tap)
            weights[channel * kernel + tap] =
                static_cast<float>(static_cast<int>((channel * 3U + tap * 11U) % 37U) - 18) * 0.0027F;
        for (std::size_t token = 0; token < batch; ++token)
            input[channel * batch + token] =
                static_cast<float>(static_cast<int>((channel * 13U + token * 7U) % 61U) - 30) * 0.0019F;
    }
    for (std::size_t i = 0; i < initial_history.size(); ++i)
        initial_history[i] = static_cast<float>(static_cast<int>((i * 5U) % 41U) - 20) * 0.0021F;
    inference::Qwen35ConvState raw_state(channels, kernel), fused_state(channels, kernel), inplace_state(channels, kernel);
    raw_state.values = initial_history;
    fused_state.values = initial_history;
    inplace_state.values = initial_history;
    inference::qwen35_ssm_conv_prefill_f32(input, weights, batch, raw_state, raw_output);
    for (std::size_t i = 0; i < raw_output.size(); ++i) {
        const float x = raw_output[i], e = std::exp(-std::fabs(x));
        expected[i] = x * (x >= 0.0F ? 1.0F / (1.0F + e) : e / (1.0F + e));
    }
    inference::qwen35_ssm_conv_prefill_silu_f32(input, weights, batch, fused_state, actual);
    for (std::size_t i = 0; i < actual.size(); ++i)
        near(actual[i], expected[i], 2.0e-6F, "fused convolution-SiLU matches separate activation");
    for (std::size_t i = 0; i < raw_state.values.size(); ++i)
        near(fused_state.values[i], raw_state.values[i], 1.0e-7F, "fused convolution-SiLU preserves raw history");
    std::vector<float> inplace = input;
    inference::qwen35_ssm_conv_prefill_silu_f32(
        std::span<const float>(inplace), weights, batch, inplace_state, std::span<float>(inplace));
    for (std::size_t i = 0; i < inplace.size(); ++i)
        near(inplace[i], expected[i], 2.0e-6F, "in-place fused convolution-SiLU matches separate activation");
    for (std::size_t i = 0; i < fused_state.values.size(); ++i)
        near(inplace_state.values[i], raw_state.values[i], 1.0e-7F, "in-place fused convolution-SiLU preserves raw history");
}

void test_gdn_single_head_update_and_decay() {
    inference::Qwen35GatedDeltaState state(1, 2);
    const std::array<float, 2> q{1.0F, 0.0F}, k{1.0F, 0.0F}, v{2.0F, 3.0F};
    const std::array<float, 1> gate{0.0F}, beta{1.0F};
    std::array<float, 2> output{};
    inference::qwen35_gated_delta_step_f32(q, k, v, gate, beta, state, output);
    near(output[0], 2.0F / std::sqrt(2.0F), 1e-6F, "first recurrent output lane");
    near(output[1], 3.0F / std::sqrt(2.0F), 1e-6F, "second recurrent output lane");
    const auto before = state.values;
    const std::array<float, 1> decay_gate{-std::log(2.0F)};
    const std::array<float, 1> no_update{0.0F};
    inference::qwen35_gated_delta_step_f32(q, k, v, decay_gate, no_update, state, output);
    for (std::size_t i = 0; i < state.values.size(); ++i)
        near(state.values[i], before[i] * 0.5F, 1e-6F, "recurrent state decay");
}
void test_gdn_head_independence_and_reset() {
    inference::Qwen35GatedDeltaState state(2, 2);
    const std::array<float, 4> q{1,0,0,1}, k{1,0,0,1}, v{2,0,0,4};
    const std::array<float, 2> gate{0,0}, beta{1,1};
    std::array<float, 4> output{};
    inference::qwen35_gated_delta_step_f32(q,k,v,gate,beta,state,output);
    near(output[0],2/std::sqrt(2.F),1e-6F,"head zero");
    near(output[3],4/std::sqrt(2.F),1e-6F,"head one");
    state.reset();
    require(std::all_of(state.values.begin(),state.values.end(),[](float v){return v==0;}),"state reset");
}
void test_causal_depthwise_convolution_state() {
    inference::Qwen35ConvState state(2,3);
    const std::array<float,6> weights{1,10,100, 2,20,200}; // channel-major taps
    std::array<float,2> output{};
    const std::array<float,2> x0{1,2};
    inference::qwen35_ssm_conv_step_f32(x0,weights,state,output);
    near(output[0],100,1e-6F,"first token channel 0");
    near(output[1],400,1e-6F,"first token channel 1");
    const std::array<float,2> x1{3,4};
    inference::qwen35_ssm_conv_step_f32(x1,weights,state,output);
    near(output[0],310,1e-6F,"second token includes prior history");
    near(output[1],840,1e-6F,"second token channel 1");
    const std::array<float,2> x2{5,6};
    inference::qwen35_ssm_conv_step_f32(x2,weights,state,output);
    near(output[0],531,1e-6F,"third token includes both history values");
    near(output[1],1284,1e-6F,"third token channel 1");
    state.reset();
    require(std::all_of(state.values.begin(),state.values.end(),[](float v){return v==0;}),"conv reset");
}
void test_wide_ssm_convolution_matches_scalar_reference() {
    constexpr std::size_t channels = 19;
    constexpr std::size_t kernel_size = 4;
    inference::Qwen35ConvState actual(channels, kernel_size);
    inference::Qwen35ConvState expected(channels, kernel_size);
    std::vector<float> weights(channels * kernel_size);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = static_cast<float>(static_cast<int>(i % 17U) - 8) * 0.013F;
    }
    std::vector<float> input(channels), actual_output(channels), expected_output(channels);
    for (std::size_t step = 0; step < 7; ++step) {
        for (std::size_t channel = 0; channel < channels; ++channel) {
            input[channel] = static_cast<float>(
                static_cast<int>((channel * 11U + step * 7U) % 29U) - 14) * 0.021F;
        }

        for (std::size_t channel = 0; channel < channels; ++channel) {
            float sum = 0.0F;
            for (std::size_t tap = 0; tap + 1U < kernel_size; ++tap) {
                sum += expected.values[tap * channels + channel]
                    * weights[channel * kernel_size + tap];
            }
            sum += input[channel]
                * weights[channel * kernel_size + kernel_size - 1U];
            expected_output[channel] = sum;
        }
        std::move(expected.values.begin() + static_cast<std::ptrdiff_t>(channels),
                  expected.values.end(), expected.values.begin());
        std::copy(input.begin(), input.end(),
                  expected.values.begin() + static_cast<std::ptrdiff_t>((kernel_size - 2U) * channels));

        inference::qwen35_ssm_conv_step_f32(input, weights, actual, actual_output);
        for (std::size_t channel = 0; channel < channels; ++channel) {
            near(actual_output[channel], expected_output[channel], 2e-6F,
                 "wide SSM convolution output matches scalar reference at step="
                     + std::to_string(step) + " channel=" + std::to_string(channel));
        }
        for (std::size_t i = 0; i < actual.values.size(); ++i) {
            near(actual.values[i], expected.values[i], 0.0F,
                 "wide SSM convolution history matches scalar reference");
        }
        require(actual.kernel_weights_cached,
                "AVX2 SSM convolution caches its transformed kernel weights once");
        require(actual.packed_kernel_weights.size() == weights.size(),
                "AVX2 SSM convolution stores one tap-major copy of its kernel");
        for (std::size_t tap = 0; tap < kernel_size; ++tap) {
            for (std::size_t channel = 0; channel < channels; ++channel) {
                near(actual.packed_kernel_weights[tap * channels + channel],
                     weights[channel * kernel_size + tap], 0.0F,
                     "cached SSM convolution tap-major kernel matches GGUF weight order");
            }
        }
    }
}


void test_parallel_conv_silu_step_matches_separate_ops() {
    constexpr std::size_t channels = 512U;
    constexpr std::size_t kernel_size = 4U;
    inference::Qwen35ConvState candidate_state(channels, kernel_size);
    inference::Qwen35ConvState reference_state(channels, kernel_size);
    std::vector<float> kernel(channels * kernel_size);
    std::vector<float> input(channels);
    std::vector<float> candidate_output(channels);
    std::vector<float> reference_output(channels);

    for (std::size_t channel = 0; channel < channels; ++channel) {
        for (std::size_t tap = 0; tap < kernel_size; ++tap) {
            kernel[channel * kernel_size + tap] =
                static_cast<float>(
                    static_cast<int>((channel * 7U + tap * 11U) % 37U) - 18)
                * 0.017F;
        }
        input[channel] = static_cast<float>(
            static_cast<int>((channel * 13U + 9U) % 53U) - 26) * 0.021F;
    }
    for (std::size_t index = 0; index < candidate_state.values.size(); ++index) {
        const float value = static_cast<float>(
            static_cast<int>((index * 17U + 5U) % 47U) - 23) * 0.013F;
        candidate_state.values[index] = value;
        reference_state.values[index] = value;
    }

    inference::qwen35_ssm_conv_step_f32(
        input, kernel, reference_state, reference_output);
    inference::silu_f32(reference_output, reference_output);
    inference::qwen35_ssm_conv_silu_step_f32(
        input, kernel, candidate_state, candidate_output);

    for (std::size_t channel = 0; channel < channels; ++channel) {
        near(candidate_output[channel], reference_output[channel], 2.0e-5F,
             "parallel convolution+SiLU output matches separate operators");
    }
    for (std::size_t index = 0; index < candidate_state.values.size(); ++index) {
        near(candidate_state.values[index], reference_state.values[index], 0.0F,
             "parallel convolution+SiLU history matches separate operators");
    }
}

void test_invalid_shapes_are_rejected() {
    inference::Qwen35GatedDeltaState state(1,2);
    std::array<float,2> q{1,0},k{1,0},v{1,1},out{};
    std::array<float,1> gate{0};
    std::array<float,2> mismatched_beta{0, 0};
    bool rejected=false;
    try { inference::qwen35_gated_delta_step_f32(q,k,v,gate,mismatched_beta,state,out); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected,"GDN beta/head count mismatch rejected");
}
}
int main(){try{test_ssm_conv_silu_prefill_matches_separate_activation();test_ssm_conv_batch_matches_token_steps();test_gdn_parallel_prefill_matches_sequential_tokens();test_gdn_128_tiled_prefill_matches_sequential_tokens();test_gdn_32row_tiled_prefill_matches_scalar_reference_boundaries();test_gdn_single_head_update_and_decay();test_gdn_wide_state_matches_scalar_reference();test_gdn_head_independence_and_reset();test_causal_depthwise_convolution_state();test_wide_ssm_convolution_matches_scalar_reference();test_parallel_conv_silu_step_matches_separate_ops();test_invalid_shapes_are_rejected();std::cout<<"Qwen3.5 recurrent operators passed\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
