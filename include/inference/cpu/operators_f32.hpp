#pragma once

#include <span>

namespace inference {
void rms_norm_f32(std::span<const float>, std::span<const float>, float, std::span<float>);
void rms_norm_batch_feature_major_f32(
    std::span<const float>, std::span<const float>, std::size_t, float, std::span<float>);
void rms_norm_gated_f32(std::span<const float>, std::span<const float>, std::span<const float>, float, std::span<float>);
void l2_normalize_f32(std::span<const float>, float, std::span<float>);
void silu_f32(std::span<const float>, std::span<float>);
void sigmoid_f32(std::span<const float>, std::span<float>);
void softplus_f32(std::span<const float>, std::span<float>);
void swiglu_f32(std::span<const float>, std::span<const float>, std::span<float>);
void softmax_f32(std::span<const float>, std::span<float>);
}
