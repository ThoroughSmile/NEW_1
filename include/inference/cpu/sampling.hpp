#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>

namespace inference {

struct SamplingConfig {
    float temperature{0.0F};
    float top_p{1.0F};
    std::size_t top_k{0}; // zero disables top-k filtering
};

[[nodiscard]] std::uint32_t sample_logits_f32(
    std::span<const float> logits,
    const SamplingConfig& config,
    std::mt19937_64& random);

} // namespace inference
