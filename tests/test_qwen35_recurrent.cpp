#include "inference/cpu/qwen35_recurrent.hpp"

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
    std::array<float, heads> gate{};
    std::array<float, heads> beta{};
    for (std::size_t head = 0; head < heads; ++head) {
        gate[head] = -0.08F + static_cast<float>(head) * 0.01F;
        beta[head] = 0.2F + static_cast<float>(head) * 0.03F;
    }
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
int main(){try{test_gdn_single_head_update_and_decay();test_gdn_wide_state_matches_scalar_reference();test_gdn_head_independence_and_reset();test_causal_depthwise_convolution_state();test_wide_ssm_convolution_matches_scalar_reference();test_invalid_shapes_are_rejected();std::cout<<"Qwen3.5 recurrent operators passed\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
