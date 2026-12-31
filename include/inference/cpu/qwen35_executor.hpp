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

    // The referenced weights and configuration must outlive this sequence context.
    Qwen35ExecutionContext(
        Qwen35WeightStore& weights,
        const Qwen35Config& config,
        std::size_t max_context);

    Qwen35ExecutionContext(const Qwen35ExecutionContext&) = delete;
    Qwen35ExecutionContext& operator=(const Qwen35ExecutionContext&) = delete;
    Qwen35ExecutionContext(Qwen35ExecutionContext&&) = delete;
    Qwen35ExecutionContext& operator=(Qwen35ExecutionContext&&) = delete;

    [[nodiscard]] std::vector<float> forward_token(std::uint32_t token_id);
    // MTP-only target step returning final output-normalized h_nextn and logits.
    void forward_token_with_outputs(
        std::uint32_t token_id, std::span<float> hidden_row, std::span<float> logits_row);

    // Processes a prompt as one batched projection pass while applying
    // recurrent and causal-attention state updates in token order.
    [[nodiscard]] std::vector<float> forward_tokens(std::span<const std::uint32_t> token_ids);

    // MTP/verifier path. hidden_rows are final output-normalized target h_nextn
    // states, feature-major [embedding, token]. logits_rows may be either all
    // positions [vocabulary, token] or only the final position [vocabulary].
    void forward_tokens_with_outputs(
        std::span<const std::uint32_t> token_ids,
        std::span<float> hidden_rows,
        std::span<float> logits_rows);

    class Checkpoint {
    public:
        [[nodiscard]] std::size_t position() const noexcept { return position_; }
    private:
        friend class Qwen35ExecutionContext;
        const Qwen35ExecutionContext* owner_{nullptr};
        std::size_t position_{0};
        std::vector<std::vector<float>> recurrent_delta_;
        std::vector<std::vector<float>> recurrent_convolution_;
        std::vector<std::size_t> attention_positions_;
    };

    [[nodiscard]] Checkpoint checkpoint() const;
    void restore(const Checkpoint& checkpoint);

    void reset() noexcept;

    [[nodiscard]] std::size_t position() const noexcept { return position_; }
    [[nodiscard]] std::size_t max_context() const noexcept { return max_context_; }
    [[nodiscard]] bool failed() const noexcept { return failed_; }

private:
    Qwen35WeightStore& weights_;
    const Qwen35Config& config_;
    std::size_t max_context_{0};
    std::size_t position_{0};
    bool failed_{false};
    std::vector<std::unique_ptr<Qwen35RecurrentLayerState>> recurrent_states_;
    std::vector<std::unique_ptr<Qwen35FullAttentionLayerState>> attention_states_;
};

} // namespace inference
