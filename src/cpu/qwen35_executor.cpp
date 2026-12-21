#include "inference/cpu/qwen35_executor.hpp"

#include "inference/cpu/operators_f32.hpp"

#include <stdexcept>
#include <limits>
#include <string>
#include <vector>

namespace inference {

Qwen35ExecutionContext::Qwen35ExecutionContext(
    Qwen35Model& model, std::size_t max_context)
    : model_(model), max_context_(max_context),
      recurrent_states_(static_cast<std::size_t>(model.config().block_count)),
      attention_states_(static_cast<std::size_t>(model.config().block_count)) {
    if (max_context_ == 0 || max_context_ > model_.config().context_length) {
        throw std::invalid_argument("Execution context length must be positive and no larger than the model context.");
    }

    for (std::size_t layer = 0; layer < recurrent_states_.size(); ++layer) {
        if (model_.config().recurrent_layers[layer]) {
            recurrent_states_[layer] = std::make_unique<Qwen35RecurrentLayerState>();
        } else {
            attention_states_[layer] = std::make_unique<Qwen35FullAttentionLayerState>(
                max_context_, static_cast<std::size_t>(model_.config().attention_head_count_kv),
                static_cast<std::size_t>(model_.config().attention_key_length));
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
        const auto& embedding = model_.weights().embedding_row(token_id);
        std::vector<float> hidden(embedding.begin(), embedding.end());
        std::vector<float> next(hidden.size());

        for (std::size_t layer = 0; layer < recurrent_states_.size(); ++layer) {
            if (recurrent_states_[layer]) {
                qwen35_recurrent_block_step_f32(
                    model_.weights(), model_.config(), layer, hidden,
                    *recurrent_states_[layer], next);
            } else if (attention_states_[layer]) {
                qwen35_full_attention_block_step_f32(
                    model_.weights(), model_.config(), layer, hidden,
                    *attention_states_[layer], next);
            } else {
                throw std::logic_error("Qwen3.5 layer has no execution state.");
            }
            hidden.swap(next);
        }

        const auto& output_norm = model_.weights().tensor("output_norm.weight").values;
        std::vector<float> normalized(hidden.size());
        rms_norm_f32(hidden, output_norm, 1.0e-6F, normalized);

        const std::string output_weight = model_.weights().has_tensor("output.weight")
            ? "output.weight" : "token_embd.weight";
        std::vector<float> logits(static_cast<std::size_t>(model_.config().vocabulary_size));
        model_.weights().linear(output_weight, normalized, 1, logits);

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
        const auto embedding_size = static_cast<std::size_t>(model_.config().embedding_length);
        const auto batch_size = token_ids.size();
        if (embedding_size == 0
            || batch_size > std::numeric_limits<std::size_t>::max() / embedding_size) {
            throw std::length_error("Qwen3.5 prompt prefill dimensions overflow size_t.");
        }

        std::vector<float> hidden(embedding_size * batch_size);
        for (std::size_t token = 0; token < batch_size; ++token) {
            const auto row = model_.weights().embedding_row(token_ids[token]);
            if (row.size() != embedding_size) {
                throw GGUFError("Qwen3.5 token embedding row has an unexpected dimension.");
            }
            for (std::size_t feature = 0; feature < embedding_size; ++feature) {
                hidden[feature * batch_size + token] = row[feature];
            }
        }

        std::vector<float> next(hidden.size());
        for (std::size_t layer = 0; layer < recurrent_states_.size(); ++layer) {
            if (recurrent_states_[layer]) {
                qwen35_recurrent_block_prefill_f32(
                    model_.weights(), model_.config(), layer, hidden, batch_size,
                    *recurrent_states_[layer], next);
            } else if (attention_states_[layer]) {
                qwen35_full_attention_block_prefill_f32(
                    model_.weights(), model_.config(), layer, hidden, batch_size,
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
        const auto& output_norm = model_.weights().tensor("output_norm.weight").values;
        std::vector<float> normalized(embedding_size);
        rms_norm_f32(last_hidden, output_norm, 1.0e-6F, normalized);

        const std::string output_weight = model_.weights().has_tensor("output.weight")
            ? "output.weight" : "token_embd.weight";
        std::vector<float> logits(static_cast<std::size_t>(model_.config().vocabulary_size));
        model_.weights().linear(output_weight, normalized, 1, logits);

        position_ += batch_size;
        return logits;
    } catch (...) {
        failed_ = true;
        throw;
    }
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

} // namespace inference
