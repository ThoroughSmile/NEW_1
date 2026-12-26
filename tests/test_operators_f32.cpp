#include "inference/cpu/operators_f32.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
void require(bool c,const std::string&m){if(!c)throw std::runtime_error(m);}
void near(float a,float e,float t,const std::string&m){if(std::abs(a-e)>t)throw std::runtime_error(m);}
void test_batched_feature_major_rms_norm() {
    constexpr std::size_t features = 103U;
    constexpr std::size_t batch = 7U;
    std::vector<float> input(features * batch);
    std::vector<float> weight(features);
    std::vector<float> output(input.size(), -17.0F);
    for (std::size_t feature = 0; feature < features; ++feature) {
        weight[feature] = 0.25F + static_cast<float>((feature * 19U) % 101U) / 113.0F;
        for (std::size_t token = 0; token < batch; ++token) {
            const int centered = static_cast<int>((feature * 23U + token * 11U) % 211U) - 105;
            input[feature * batch + token] = static_cast<float>(centered) / 91.0F;
        }
    }

    inference::rms_norm_batch_feature_major_f32(
        input, weight, batch, 1.0e-6F, output);
    for (std::size_t token = 0; token < batch; ++token) {
        double sum_squares = 0.0;
        for (std::size_t feature = 0; feature < features; ++feature) {
            const float x = input[feature * batch + token];
            sum_squares += static_cast<double>(x) * x;
        }
        const float scale = static_cast<float>(
            1.0 / std::sqrt(sum_squares / static_cast<double>(features) + 1.0e-6));
        for (std::size_t feature = 0; feature < features; ++feature) {
            const std::size_t index = feature * batch + token;
            const float expected = input[index] * scale * weight[feature];
            near(output[index], expected, 2.0e-5F,
                 "feature-major batched RMSNorm matches independent token reference");
        }
    }

    auto in_place = input;
    inference::rms_norm_batch_feature_major_f32(
        in_place, weight, batch, 1.0e-6F, in_place);
    for (std::size_t i = 0; i < output.size(); ++i) {
        near(in_place[i], output[i], 2.0e-5F,
             "feature-major batched RMSNorm supports in-place output");
    }

    auto invalid = input;
    invalid[features * batch / 2U] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> sentinel(output.size(), 73.0F);
    bool rejected = false;
    try {
        inference::rms_norm_batch_feature_major_f32(
            invalid, weight, batch, 1.0e-6F, sentinel);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "feature-major batched RMSNorm rejects non-finite inputs");
    require(std::all_of(sentinel.begin(), sentinel.end(),
                        [](float value) { return value == 73.0F; }),
            "feature-major batched RMSNorm validates before writing output");
}

void test_norm(){std::array<float,2>x{3,4},w{2,.5F},y{};inference::rms_norm_f32(x,w,.5F,y);const float s=1/std::sqrt(13.F);near(y[0],6*s,1e-6F,"RMSNorm first");near(y[1],2*s,1e-6F,"RMSNorm second");std::array<float,2>g{0,2};inference::rms_norm_gated_f32(x,w,g,.5F,y);near(y[0],0,1e-7F,"gated zero");near(y[1],2*s*(2/(1+std::exp(-2.F))),1e-6F,"gated RMSNorm");}
void test_l2(){std::array<float,3>x{3,4,0},y{};inference::l2_normalize_f32(x,1e-12F,y);near(y[0],.6F,1e-6F,"L2 first");near(y[1],.8F,1e-6F,"L2 second");}
void test_activations(){std::array<float,3>x{-2,0,2},y{};inference::silu_f32(x,y);near(y[0],-2/(1+std::exp(2.F)),1e-6F,"SiLU");inference::sigmoid_f32(x,y);near(y[2],1/(1+std::exp(-2.F)),1e-6F,"sigmoid");inference::softplus_f32(x,y);near(y[2],2+std::log1p(std::exp(-2.F)),1e-6F,"softplus");std::array<float,3>u{1,2,3};inference::swiglu_f32(x,u,y);near(y[2],2/(1+std::exp(-2.F))*3,1e-6F,"SwiGLU");}

void test_simd_activation_accuracy_and_tails() {
    constexpr std::size_t count = 259;
    std::array<float, count> input{};
    std::array<float, count> up{};
    std::array<float, count> silu{};
    std::array<float, count> sigmoid{};
    std::array<float, count> swiglu{};
    for (std::size_t i = 0; i < count; ++i) {
        const int centered = static_cast<int>(i % 101U) - 50;
        input[i] = static_cast<float>(centered) * 0.5F;
        up[i] = static_cast<float>(static_cast<int>(i % 17U) - 8) * 0.25F;
    }
    input[0] = -80.0F;
    input[1] = -40.0F;
    input[2] = -1.0e-6F;
    input[3] = 0.0F;
    input[4] = 1.0e-6F;
    input[5] = 40.0F;
    input[6] = 80.0F;

    inference::silu_f32(input, silu);
    inference::sigmoid_f32(input, sigmoid);
    inference::swiglu_f32(input, up, swiglu);
    for (std::size_t i = 0; i < count; ++i) {
        const float expected_sigmoid = input[i] >= 0.0F
            ? 1.0F / (1.0F + std::exp(-input[i]))
            : std::exp(input[i]) / (1.0F + std::exp(input[i]));
        near(sigmoid[i], expected_sigmoid, 2.0e-6F,
             "SIMD sigmoid stays within the scalar exponential reference");
        near(silu[i], input[i] * expected_sigmoid, 2.0e-5F,
             "SIMD SiLU stays within the scalar exponential reference");
        near(swiglu[i], (input[i] * expected_sigmoid) * up[i], 2.0e-5F,
             "SIMD SwiGLU stays within the scalar exponential reference");
    }

    auto in_place_swiglu = input;
    inference::swiglu_f32(in_place_swiglu, up, in_place_swiglu);
    for (std::size_t i = 0; i < count; ++i) {
        near(in_place_swiglu[i], swiglu[i], 2.0e-5F,
             "SIMD SwiGLU supports in-place gate-output reuse");
    }

    auto in_place = input;
    inference::silu_f32(in_place, in_place);
    for (std::size_t i = 0; i < count; ++i) {
        const float expected = input[i] * (input[i] >= 0.0F
            ? 1.0F / (1.0F + std::exp(-input[i]))
            : std::exp(input[i]) / (1.0F + std::exp(input[i])));
        near(in_place[i], expected, 2.0e-5F,
             "SIMD SiLU supports in-place execution and scalar tails");
    }
}


void test_parallel_swiglu_large_batch_matches_scalar_reference() {
    constexpr std::size_t count = 65'539U; // parallel threshold plus a three-value tail
    std::vector<float> gate(count);
    std::vector<float> up(count);
    std::vector<float> output(count);
    for (std::size_t i = 0; i < count; ++i) {
        const int centered = static_cast<int>((i * 37U) % 401U) - 200;
        gate[i] = static_cast<float>(centered) * 0.0375F;
        up[i] = static_cast<float>(static_cast<int>((i * 19U) % 83U) - 41) * 0.0625F;
    }
    gate[0] = -80.0F;
    gate[1] = -40.0F;
    gate[2] = -1.0e-6F;
    gate[3] = 0.0F;
    gate[4] = 1.0e-6F;
    gate[5] = 40.0F;
    gate[6] = 80.0F;

    inference::swiglu_f32(gate, up, output);
    for (std::size_t i = 0; i < count; ++i) {
        const float sigmoid = gate[i] >= 0.0F
            ? 1.0F / (1.0F + std::exp(-gate[i]))
            : std::exp(gate[i]) / (1.0F + std::exp(gate[i]));
        const float expected = (gate[i] * sigmoid) * up[i];
        near(output[i], expected, 2.0e-5F,
             "parallel AVX2 SwiGLU matches scalar reference, including the tail");
    }

    auto in_place = gate;
    inference::swiglu_f32(in_place, up, in_place);
    for (std::size_t i = 0; i < count; ++i) {
        near(in_place[i], output[i], 2.0e-5F,
             "parallel AVX2 SwiGLU preserves in-place gate output reuse");
    }
}

void test_simd_normalization_accuracy_and_tails() {
    constexpr std::size_t count = 1031;
    std::array<float, count> input{};
    std::array<float, count> weight{};
    std::array<float, count> rms_output{};
    std::array<float, count> l2_output{};
    for (std::size_t i = 0; i < count; ++i) {
        const int value = static_cast<int>((i * 37U) % 211U) - 105;
        input[i] = static_cast<float>(value) / 91.0F;
        weight[i] = 0.25F + static_cast<float>((i * 19U) % 101U) / 113.0F;
    }

    double rms_squares = 0.0;
    double l2_squares = 0.0;
    for (float value : input) {
        rms_squares += static_cast<double>(value) * value;
        l2_squares += static_cast<double>(value) * value;
    }
    const double rms_mean = rms_squares / static_cast<double>(count);
    const float rms_scale = static_cast<float>(1.0 / std::sqrt(rms_mean + 1.0e-6));
    const float l2_scale = static_cast<float>(1.0 / std::sqrt(l2_squares + 1.0e-12));

    inference::rms_norm_f32(input, weight, 1.0e-6F, rms_output);
    inference::l2_normalize_f32(input, 1.0e-12F, l2_output);
    for (std::size_t i = 0; i < count; ++i) {
        const float expected_rms = input[i] * rms_scale * weight[i];
        const float expected_l2 = input[i] * l2_scale;
        near(rms_output[i], expected_rms, 2.0e-5F,
             "SIMD RMSNorm agrees with the double-precision scalar reference");
        near(l2_output[i], expected_l2, 2.0e-5F,
             "SIMD L2 normalization agrees with the double-precision scalar reference");
    }

    auto in_place_rms = input;
    inference::rms_norm_f32(in_place_rms, weight, 1.0e-6F, in_place_rms);
    auto in_place_l2 = input;
    inference::l2_normalize_f32(in_place_l2, 1.0e-12F, in_place_l2);
    for (std::size_t i = 0; i < count; ++i) {
        near(in_place_rms[i], rms_output[i], 2.0e-5F,
             "SIMD RMSNorm supports in-place operation");
        near(in_place_l2[i], l2_output[i], 2.0e-5F,
             "SIMD L2 normalization supports in-place operation");
    }
}

void test_softmax(){std::array<float,3>x{1000,1001,999},y{};inference::softmax_f32(x,y);float d=1+std::exp(-1.F)+std::exp(-2.F);near(y[0],std::exp(-1.F)/d,1e-6F,"softmax 0");near(y[1],1/d,1e-6F,"softmax 1");std::array<float,3>masked{-INFINITY,-INFINITY,-INFINITY};inference::softmax_f32(masked,y);require(y==std::array<float,3>{0,0,0},"all masked row");}

void test_softmax_long_simd_row_and_special_values() {
    constexpr std::size_t count = 259;
    std::array<float, count> input{};
    std::array<float, count> output{};
    for (std::size_t i = 0; i < count; ++i) {
        const int centered = static_cast<int>((i * 37U) % 191U) - 95;
        input[i] = static_cast<float>(centered) / 17.0F;
    }
    input[0] = -std::numeric_limits<float>::infinity();
    input[17] = -std::numeric_limits<float>::infinity();
    input[258] = -std::numeric_limits<float>::infinity();

    const float maximum = *std::max_element(input.begin(), input.end());
    double denominator = 0.0;
    for (float value : input) {
        if (value != -std::numeric_limits<float>::infinity()) {
            denominator += std::exp(static_cast<double>(value - maximum));
        }
    }
    inference::softmax_f32(input, output);
    double output_sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double expected = input[i] == -std::numeric_limits<float>::infinity()
            ? 0.0 : std::exp(static_cast<double>(input[i] - maximum)) / denominator;
        require(std::abs(static_cast<double>(output[i]) - expected) < 2.0e-6,
                "long-row SIMD softmax agrees with the double-precision reference");
        output_sum += output[i];
    }
    require(std::abs(output_sum - 1.0) < 2.0e-6,
            "long-row SIMD softmax probabilities sum to one");

    std::array<float, 4> infinities{
        std::numeric_limits<float>::infinity(), 1.0F,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
    std::array<float, 4> inf_output{};
    inference::softmax_f32(infinities, inf_output);
    require(inf_output == std::array<float, 4>{0.5F, 0.0F, 0.5F, 0.0F},
            "softmax keeps the positive-infinity special case");

    auto in_place = input;
    inference::softmax_f32(in_place, in_place);
    for (std::size_t i = 0; i < count; ++i) {
        require(std::abs(in_place[i] - output[i]) < 2.0e-6F,
                "SIMD softmax supports in-place execution");
    }
}

void test_invalid(){bool fail=false;try{std::array<float,2>x{1,2};std::array<float,1>w{1};std::array<float,2>y{};inference::rms_norm_f32(x,w,1e-6F,y);}catch(const std::invalid_argument&){fail=true;}require(fail,"shape mismatch");}
void test_norm_validation_preserves_output() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    std::array<float, 3> input{1.0F, nan, 3.0F};
    std::array<float, 3> weight{1.0F, 2.0F, 3.0F};
    std::array<float, 3> output{41.0F, 42.0F, 43.0F};
    bool failed = false;
    try { inference::rms_norm_f32(input, weight, 1e-6F, output); }
    catch (const std::invalid_argument&) { failed = true; }
    require(failed, "RMSNorm rejects non-finite input");
    require(output == std::array<float, 3>{41.0F, 42.0F, 43.0F},
            "RMSNorm validates all input before writing output");

    input = {1.0F, 2.0F, 3.0F};
    weight = {1.0F, inf, 3.0F};
    failed = false;
    try { inference::rms_norm_f32(input, weight, 1e-6F, output); }
    catch (const std::invalid_argument&) { failed = true; }
    require(failed, "RMSNorm rejects non-finite weight");
    require(output == std::array<float, 3>{41.0F, 42.0F, 43.0F},
            "RMSNorm leaves output unchanged for invalid weights");
}

void test_l2_validation_preserves_output() {
    std::array<float, 3> input{1.0F, 2.0F, std::numeric_limits<float>::infinity()};
    std::array<float, 3> output{51.0F, 52.0F, 53.0F};
    bool failed = false;
    try { inference::l2_normalize_f32(input, 1e-6F, output); }
    catch (const std::invalid_argument&) { failed = true; }
    require(failed, "L2 normalization rejects non-finite input");
    require(output == std::array<float, 3>{51.0F, 52.0F, 53.0F},
            "L2 normalization validates input before writing output");
}
}
int main(){try{test_batched_feature_major_rms_norm();test_norm();test_l2();test_activations();test_simd_activation_accuracy_and_tails();test_parallel_swiglu_large_batch_matches_scalar_reference();test_simd_normalization_accuracy_and_tails();test_softmax();test_softmax_long_simd_row_and_special_values();test_invalid();test_norm_validation_preserves_output();test_l2_validation_preserves_output();std::cout<<"CPU operators passed\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
