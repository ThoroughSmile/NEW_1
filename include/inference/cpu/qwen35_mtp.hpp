#pragma once
#include "inference/cpu/qwen35_attention.hpp"
#include "inference/cpu/qwen35_executor.hpp"
#include "inference/model/qwen35_config.hpp"
#include "inference/model/qwen35_weights.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>
namespace inference {
class Qwen35MtpContext {
public:
    Qwen35MtpContext(Qwen35WeightStore&, const Qwen35Config&, std::size_t max_context);
    // previous_hidden is feature-major [embedding, token]. Each token is paired
    // with the preceding target h_nextn row; the first prompt row is zero/pending.
    // last_logits may be empty when the next operation will supply an anchor token.
    void catch_up_tokens(std::span<const std::uint32_t>, std::span<const float> previous_hidden,
                         std::span<float> last_hidden, std::span<float> last_logits);
    void forward_token(std::uint32_t, std::span<const float> preceding_hidden,
                       std::span<float> output_hidden, std::span<float> logits);
    void rewind(std::size_t position);
    void reset() noexcept;
    [[nodiscard]] std::size_t position() const noexcept { return state_.position; }
    [[nodiscard]] std::size_t max_context() const noexcept { return state_.max_context; }
private:
    [[nodiscard]] std::string tensor_name(const char*, const char* suffix = nullptr) const;
    [[nodiscard]] std::string embedding_name() const;
    [[nodiscard]] std::string output_norm_name() const;
    [[nodiscard]] std::string output_weight_name() const;
    void validate_weights() const;
    Qwen35WeightStore& weights_;
    const Qwen35Config& config_;
    Qwen35FullAttentionLayerState state_;
    std::vector<float> normalized_embedding_, normalized_hidden_, joined_input_;
    std::vector<float> projected_, block_output_, normalized_output_, logits_scratch_;
    std::vector<float> embedding_batch_, normalized_embedding_batch_, normalized_hidden_batch_;
    std::vector<float> joined_batch_, projected_batch_, block_output_batch_;
};

struct Qwen35MtpGreedyResult {
    std::vector<std::uint32_t> tokens;
    std::size_t draft_proposals{0};
    std::size_t accepted_draft_tokens{0};
    std::size_t zero_accept_rounds{0};
    std::size_t one_accept_rounds{0};
    std::size_t two_accept_rounds{0};
    std::size_t target_verify_batches{0};
    std::size_t target_anchor_forwards{0};
    std::size_t target_recovery_forwards{0};
    std::size_t predictor_accepted_prefix_replay_tokens{0};
    double prefill_ms{0.0};
    double decode_ms{0.0};
};

// Experimental fixed two-token greedy decoder. The ordinary execution context
// remains the protected fallback and is never switched on implicitly.
class Qwen35MtpGreedyGenerator {
public:
    Qwen35MtpGreedyGenerator(
        Qwen35WeightStore&, const Qwen35Config&, std::size_t max_context);

    [[nodiscard]] Qwen35MtpGreedyResult generate(
        std::span<const std::uint32_t> prompt_tokens,
        std::size_t max_new_tokens,
        const std::function<bool(std::uint32_t)>& stop_token = {});

private:
    const Qwen35Config& config_;
    Qwen35ExecutionContext target_;
    Qwen35MtpContext predictor_;
};

} // namespace inference
