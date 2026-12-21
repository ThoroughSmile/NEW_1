#pragma once

#include "inference/cpu/qwen35_attention.hpp"
#include "inference/cpu/qwen35_layer.hpp"
#include "inference/model/qwen35_model.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace inference {

// One independent sequence/session. Keep this object for the lifetime of a
// conversation; do not share it between simultaneous requests.
class Qwen35ExecutionContext {
public:
    explicit Qwen35ExecutionContext(
        Qwen35Model& model,
        std::size_t max_context = 4096);

    Qwen35ExecutionContext(const Qwen35ExecutionContext&) = delete;
    Qwen35ExecutionContext& operator=(const Qwen35ExecutionContext&) = delete;
    Qwen35ExecutionContext(Qwen35ExecutionContext&&) = delete;
    Qwen35ExecutionContext& operator=(Qwen35ExecutionContext&&) = delete;

    [[nodiscard]] std::vector<float> forward_token(std::uint32_t token_id);

    // Processes a prompt as one batched projection pass while applying
    // recurrent and causal-attention state updates in token order.
    [[nodiscard]] std::vector<float> forward_tokens(std::span<const std::uint32_t> token_ids);

    void reset() noexcept;

    [[nodiscard]] std::size_t position() const noexcept { return position_; }
    [[nodiscard]] std::size_t max_context() const noexcept { return max_context_; }
    [[nodiscard]] bool failed() const noexcept { return failed_; }

private:
    Qwen35Model& model_;
    std::size_t max_context_{0};
    std::size_t position_{0};
    bool failed_{false};
    std::vector<std::unique_ptr<Qwen35RecurrentLayerState>> recurrent_states_;
    std::vector<std::unique_ptr<Qwen35FullAttentionLayerState>> attention_states_;
};

} // namespace inference
