#pragma once

#include <cstddef>
#include <vector>

namespace inference {

// Per-layer scratch for a one-token SwiGLU feed-forward block. Buffers are
// sized once and reused by steady-state decoding.
struct Qwen35FeedForwardScratch {
    std::vector<float> normalized;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> activated;
    std::vector<float> down;

    void resize(std::size_t embedding, std::size_t feed_forward) {
        normalized.resize(embedding);
        gate.resize(feed_forward);
        up.resize(feed_forward);
        activated.resize(feed_forward);
        down.resize(embedding);
    }
};

} // namespace inference
