#include "inference/cpu/qwen35_executor.hpp"

#include "inference/cpu/operators_f32.hpp"

#include <algorithm>
#include <stdexcept>
#include <limits>
#include <string>
#include <vector>

namespace inference {

Qwen35ExecutionContext::Qwen35ExecutionContext(
    Qwen35Model& model, std::size_t max_context)
    : Qwen35ExecutionContext(model.weights(), model.config(), max_context) {}

Qwen35ExecutionContext::Qwen35ExecutionContext(
    Qwen35WeightStore& weights, const Qwen35Config& config,
    std::size_t max_context)
    : weights_(weights), config_(config), max_context_(max_context),
      recurrent_states_(static_cast<std::size_t>(config.block_count)),
      attention_states_(static_cast<std::size_t>(config.block_count)) {
    if (max_context_ == 0 || max_context_ > config_.context_length
        || config_.recurrent_layers.size() != recurrent_states_.size()) {
        throw std::invalid_argument(
            "Execution context requires a valid context limit and complete layer map.");
    }

    for (std::size_t layer = 0; layer < recurrent_states_.size(); ++layer) {
        if (config_.recurrent_layers[layer]) {
            recurrent_states_[layer] = std::make_unique<Qwen35RecurrentLayerState>();
        } else {
            attention_states_[layer] = std::make_unique<Qwen35FullAttentionLayerState>(
                max_context_, static_cast<std::size_t>(config_.attention_head_count_kv),
                static_cast<std::size_t>(config_.attention_key_length));
        }
    }
}

std::vector<float> Qwen35ExecutionContext::forward_token(std::uint32_t token_id) {
    if (failed_) {
        throw std::logic_error("This Qwen3.5 execution context failed during an earlier token; reset it before reuse.");
    }
    if (position_ >= max_context_) {
        throw std::length_error("Qwen3.5 execution context reached its configured context limit.");
    }

    try {
        const auto& embedding = weights_.embedding_row(token_id);
        std::vector<float> hidden(embedding.begin(), embedding.end());
        std::vector<float> next(hidden.size());

        for (std::size_t layer = 0; layer < recurrent_states_.size(); ++layer) {
            if (recurrent_states_[layer]) {
                qwen35_recurrent_block_step_f32(
                    weights_, config_, layer, hidden,
                    *recurrent_states_[layer], next);
            } else if (attention_states_[layer]) {
                qwen35_full_attention_block_step_f32(
                    weights_, config_, layer, hidden,
                    *attention_states_[layer], next);
            } else {
                throw std::logic_error("Qwen3.5 layer has no execution state.");
            }
            hidden.swap(next);
        }

        const auto& output_norm = weights_.tensor("output_norm.weight").values;
        std::vector<float> normalized(hidden.size());
        rms_norm_f32(hidden, output_norm, 1.0e-6F, normalized);

        const std::string output_weight = weights_.has_tensor("output.weight")
            ? "output.weight" : "token_embd.weight";
        std::vector<float> logits(static_cast<std::size_t>(config_.vocabulary_size));
        weights_.linear(output_weight, normalized, 1, logits);

        ++position_;
        return logits;
    } catch (...) {
        failed_ = true;
        throw;
    }
}


std::vector<float> Qwen35ExecutionContext::forward_tokens(
    std::span<const std::uint32_t> token_ids) {
    if (failed_) {
        throw std::logic_error("This Qwen3.5 execution context failed during an earlier token; reset it before reuse.");
    }
    if (token_ids.empty()) {
        throw std::invalid_argument("Qwen3.5 prompt prefill requires at least one token.");
    }
    if (position_ > max_context_ || token_ids.size() > max_context_ - position_) {
        throw std::length_error("Qwen3.5 prompt prefill exceeds its configured context limit.");
    }

    try {
        const auto embedding_size = static_cast<std::size_t>(config_.embedding_length);
        const auto batch_size = token_ids.size();
        if (embedding_size == 0
            || batch_size > std::numeric_limits<std::size_t>::max() / embedding_size) {
            throw std::length_error("Qwen3.5 prompt prefill dimensions overflow size_t.");
        }

        std::vector<float> hidden(embedding_size * batch_size);
        weights_.embedding_rows(token_ids, hidden);

        std::vector<float> next(hidden.size());
        for (std::size_t layer = 0; layer < recurrent_states_.size(); ++layer) {
            if (recurrent_states_[layer]) {
                qwen35_recurrent_block_prefill_f32(
                    weights_, config_, layer, hidden, batch_size,
                    *recurrent_states_[layer], next);
            } else if (attention_states_[layer]) {
                qwen35_full_attention_block_prefill_f32(
                    weights_, config_, layer, hidden, batch_size,
                    *attention_states_[layer], next);
            } else {
                throw std::logic_error("Qwen3.5 layer has no execution state.");
            }
            hidden.swap(next);
        }

        std::vector<float> last_hidden(embedding_size);
        for (std::size_t feature = 0; feature < embedding_size; ++feature) {
            last_hidden[feature] = hidden[feature * batch_size + batch_size - 1U];
        }
        const auto& output_norm = weights_.tensor("output_norm.weight").values;
        std::vector<float> normalized(embedding_size);
        rms_norm_f32(last_hidden, output_norm, 1.0e-6F, normalized);

        const std::string output_weight = weights_.has_tensor("output.weight")
            ? "output.weight" : "token_embd.weight";
        std::vector<float> logits(static_cast<std::size_t>(config_.vocabulary_size));
        weights_.linear(output_weight, normalized, 1, logits);

        position_ += batch_size;
        return logits;
    } catch (...) {
        failed_ = true;
        throw;
    }
}

void Qwen35ExecutionContext::forward_tokens_with_outputs(
    std::span<const std::uint32_t> token_ids,
    std::span<float> hidden_rows,
    std::span<float> logits_rows) {
    const auto embedding = static_cast<std::size_t>(config_.embedding_length);
    const auto vocabulary = static_cast<std::size_t>(config_.vocabulary_size);
    if (token_ids.empty()) {
        if (!hidden_rows.empty() || !logits_rows.empty())
            throw std::invalid_argument("Empty verifier batch must have empty output spans.");
        return;
    }
    if (failed_)
        throw std::logic_error("Qwen3.5 execution context is failed; reset or restore it before continuing.");
    if (position_ > max_context_ || token_ids.size() > max_context_ - position_)
        throw std::length_error("Qwen3.5 verifier batch exceeds the configured context length.");
    const bool logits_all_positions = vocabulary != 0U
        && token_ids.size() <= std::numeric_limits<std::size_t>::max() / vocabulary
        && logits_rows.size() == vocabulary * token_ids.size();
    const bool logits_final_position = logits_rows.size() == vocabulary;
    if (embedding == 0U || vocabulary == 0U
        || token_ids.size() > std::numeric_limits<std::size_t>::max() / embedding
        || token_ids.size() > std::numeric_limits<std::size_t>::max() / vocabulary
        || hidden_rows.size() != embedding * token_ids.size()
        || (!logits_all_positions && !logits_final_position)) {
        throw std::invalid_argument("Qwen3.5 verifier output spans have invalid dimensions.");
    }
    try {
        const auto batch = token_ids.size();
        std::vector<float> hidden(embedding * batch);
        std::vector<float> next(hidden.size());
        weights_.embedding_rows(token_ids, hidden);
        for (std::size_t layer = 0; layer < recurrent_states_.size(); ++layer) {
            if (recurrent_states_[layer]) {
                qwen35_recurrent_block_prefill_f32(
                    weights_, config_, layer, hidden, batch,
                    *recurrent_states_[layer], next);
            } else if (attention_states_[layer]) {
                qwen35_full_attention_block_prefill_f32(
                    weights_, config_, layer, hidden, batch,
                    *attention_states_[layer], next);
            } else {
                throw std::logic_error("Qwen3.5 layer has no execution state.");
            }
            hidden.swap(next);
        }
        std::vector<float> normalized(hidden.size());
        const auto& norm = weights_.tensor("output_norm.weight").values;
        rms_norm_batch_feature_major_f32(hidden, norm, batch, 1.0e-6F, normalized);
        // Qwen3.5 MTP consumes the target's output-normalized h_nextn rows.
        std::copy(normalized.begin(), normalized.end(), hidden_rows.begin());
        const std::string head = weights_.has_tensor("output.weight")
            ? "output.weight" : "token_embd.weight";
        if (logits_all_positions) {
            weights_.linear(head, normalized, batch, logits_rows);
        } else {
            // Prompt MTP catch-up needs every h_nextn row but only the final
            // target distribution (for the anchor token). Avoid the enormous
            // vocabulary-by-prompt projection matrix in this case.
            std::vector<float> final_normalized(embedding);
            for (std::size_t feature = 0; feature < embedding; ++feature) {
                final_normalized[feature] =
                    normalized[feature * batch + batch - 1U];
            }
            weights_.linear(head, final_normalized, 1U, logits_rows);
        }
        position_ += batch;
    } catch (...) {
        failed_ = true;
        throw;
    }
}

Qwen35ExecutionContext::Checkpoint Qwen35ExecutionContext::checkpoint() const {
    if (failed_)
        throw std::logic_error("Cannot checkpoint a failed Qwen3.5 execution context.");
    Checkpoint saved;
    saved.owner_ = this;
    saved.position_ = position_;
    saved.recurrent_delta_.resize(recurrent_states_.size());
    saved.recurrent_convolution_.resize(recurrent_states_.size());
    saved.attention_positions_.resize(attention_states_.size(), 0U);
    for (std::size_t layer = 0; layer < recurrent_states_.size(); ++layer) {
        if (recurrent_states_[layer]) {
            saved.recurrent_delta_[layer] = recurrent_states_[layer]->delta.values;
            saved.recurrent_convolution_[layer] = recurrent_states_[layer]->convolution.values;
        }
        if (attention_states_[layer])
            saved.attention_positions_[layer] = attention_states_[layer]->position;
    }
    return saved;
}

void Qwen35ExecutionContext::restore(const Checkpoint& saved) {
    if (saved.owner_ != this || saved.position_ > max_context_
        || saved.recurrent_delta_.size() != recurrent_states_.size()
        || saved.recurrent_convolution_.size() != recurrent_states_.size()
        || saved.attention_positions_.size() != attention_states_.size()) {
        throw std::invalid_argument("Qwen3.5 execution checkpoint does not belong to this context.");
    }
    // Validate the complete snapshot before mutating any live state.
    for (std::size_t layer = 0; layer < recurrent_states_.size(); ++layer) {
        if (recurrent_states_[layer]) {
            if (saved.recurrent_delta_[layer].size() != recurrent_states_[layer]->delta.values.size()
                || saved.recurrent_convolution_[layer].size()
                    != recurrent_states_[layer]->convolution.values.size())
                throw std::invalid_argument("Qwen3.5 recurrent checkpoint dimensions do not match.");
        } else if (!saved.recurrent_delta_[layer].empty()
                   || !saved.recurrent_convolution_[layer].empty()) {
            throw std::invalid_argument("Checkpoint contains recurrent state for a non-recurrent layer.");
        }
        if (attention_states_[layer]) {
            if (saved.attention_positions_[layer] > saved.position_)
                throw std::invalid_argument("Attention checkpoint frontier exceeds sequence position.");
        } else if (saved.attention_positions_[layer] != 0U) {
            throw std::invalid_argument("Checkpoint contains attention state for a recurrent layer.");
        }
    }
    for (std::size_t layer = 0; layer < recurrent_states_.size(); ++layer) {
        if (recurrent_states_[layer]) {
            recurrent_states_[layer]->delta.values = saved.recurrent_delta_[layer];
            recurrent_states_[layer]->convolution.values = saved.recurrent_convolution_[layer];
        }
        if (attention_states_[layer]) {
            attention_states_[layer]->position = saved.attention_positions_[layer];
            attention_states_[layer]->packed_key_cache.invalidate();
        }
    }
    position_ = saved.position_;
    failed_ = false;
}

void Qwen35ExecutionContext::reset() noexcept {
    for (auto& state : recurrent_states_) {
        if (state) state->reset();
    }
    for (auto& state : attention_states_) {
        if (state) state->reset();
    }
    position_ = 0;
    failed_ = false;
}
void Qwen35ExecutionContext::forward_token_with_outputs(
    std::uint32_t token_id, std::span<float> hidden_row, std::span<float> logits_row) {
    if (failed_) {
        throw std::logic_error("This Qwen3.5 execution context failed during an earlier token; reset it before reuse.");
    }
    if (position_ >= max_context_) {
        throw std::length_error("Qwen3.5 execution context reached its configured context limit.");
    }
    if (hidden_row.size() != static_cast<std::size_t>(config_.embedding_length)
        || logits_row.size() != static_cast<std::size_t>(config_.vocabulary_size)) {
        throw std::invalid_argument("Qwen3.5 single-token output spans have invalid dimensions.");
    }
    try {
        const auto& embedding = weights_.embedding_row(token_id);
        std::vector<float> hidden(embedding.begin(), embedding.end());
        std::vector<float> next(hidden.size());
        for (std::size_t layer = 0; layer < recurrent_states_.size(); ++layer) {
            if (recurrent_states_[layer]) {
                qwen35_recurrent_block_step_f32(
                    weights_, config_, layer, hidden, *recurrent_states_[layer], next);
            } else if (attention_states_[layer]) {
                qwen35_full_attention_block_step_f32(
                    weights_, config_, layer, hidden, *attention_states_[layer], next);
            } else {
                throw std::logic_error("Qwen3.5 layer has no execution state.");
            }
            hidden.swap(next);
        }
        const auto& output_norm = weights_.tensor("output_norm.weight").values;
        rms_norm_f32(hidden, output_norm, 1.0e-6F, hidden_row);
        const std::string output_weight = weights_.has_tensor("output.weight")
            ? "output.weight" : "token_embd.weight";
        weights_.linear(output_weight, hidden_row, 1, logits_row);
        ++position_;
    } catch (...) {
        failed_ = true;
        throw;
    }
}

} // namespace inference
