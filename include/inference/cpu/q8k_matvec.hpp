#pragma once

#include <array>
#include <cstdint>

namespace inference {

// Shared Q8_K activation layout used by the single-token Q4_K and Q6_K
// AVX2 kernels.
struct Q8KMatvecActivationBlock {
    float scale{0.0F};
    std::array<std::int8_t, 256> values{};
    std::array<std::int16_t, 16> sums{};
};

} // namespace inference
