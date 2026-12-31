#include "inference/cpu/qwen35_mtp.hpp"
#include "inference/cpu/operators_f32.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
namespace inference {
namespace {
std::size_t checked_mtp_product(std::size_t a, std::size_t b) {
    if (a != 0U && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::length_error("MTP batch dimensions overflow size_t.");
    return a * b;
}
}
Qwen35MtpContext::Qwen35MtpContext(
    Qwen35WeightStore& weights, const Qwen35Config& config, std::size_t max_context)
    : weights_(weights), config_(config),
      state_(max_context, static_cast<std::size_t>(config.attention_head_count_kv),
             static_cast<std::size_t>(config.attention_key_length)),
      normalized_embedding_(static_cast<std::size_t>(config.embedding_length)),
      normalized_hidden_(static_cast<std::size_t>(config.embedding_length)),
      joined_input_(static_cast<std::size_t>(config.embedding_length) * 2U),
      projected_(static_cast<std::size_t>(config.embedding_length)),
      block_output_(static_cast<std::size_t>(config.embedding_length)),
      normalized_output_(static_cast<std::size_t>(config.embedding_length)),
      logits_scratch_(static_cast<std::size_t>(config.vocabulary_size)) {
    if (max_context == 0U || config.nextn_predict_layers != 1U
        || config.embedding_length != 1024U || config.block_count == 0U
        || config.attention_head_count != 8U || config.attention_head_count_kv != 2U
        || config.attention_key_length != 256U || config.vocabulary_size == 0U)
        throw std::invalid_argument("MTP context requires one Qwen3.5-0.8B NextN layer.");
    validate_weights();
}
std::string Qwen35MtpContext::tensor_name(const char* base, const char* suffix) const {
    std::string name = "blk." + std::to_string(config_.block_count) + "." + base;
    if (suffix) { name.push_back('.'); name += suffix; }
    return name;
}
std::string Qwen35MtpContext::embedding_name() const {
    return weights_.has_tensor(tensor_name("nextn.embed_tokens","weight"))
        ? tensor_name("nextn.embed_tokens","weight") : "token_embd.weight";
}
std::string Qwen35MtpContext::output_norm_name() const {
    return weights_.has_tensor(tensor_name("nextn.shared_head_norm","weight"))
        ? tensor_name("nextn.shared_head_norm","weight") : "output_norm.weight";
}
std::string Qwen35MtpContext::output_weight_name() const {
    if (weights_.has_tensor(tensor_name("nextn.shared_head_head","weight")))
        return tensor_name("nextn.shared_head_head","weight");
    return weights_.has_tensor("output.weight") ? "output.weight" : "token_embd.weight";
}
void Qwen35MtpContext::validate_weights() const {
    const auto require = [&](const std::string& n) {
        if (!weights_.has_tensor(n)) throw GGUFError("Qwen3.5 MTP tensor is missing: " + n);
    };
    for (const char* n : {"nextn.eh_proj","nextn.enorm","nextn.hnorm","attn_norm",
                          "post_attention_norm","attn_q_norm","attn_k_norm","attn_output",
                          "ffn_gate","ffn_up","ffn_down"}) require(tensor_name(n,"weight"));
    if (!weights_.has_tensor(tensor_name("attn_qkv","weight"))) {
        require(tensor_name("attn_q","weight"));
        require(tensor_name("attn_k","weight"));
        require(tensor_name("attn_v","weight"));
    }
    require(embedding_name()); require(output_norm_name()); require(output_weight_name());
}
void Qwen35MtpContext::catch_up_tokens(
    std::span<const std::uint32_t> ids, std::span<const float> previous_hidden,
    std::span<float> last_hidden, std::span<float> last_logits) {
    if (ids.empty()) {
        if (!previous_hidden.empty() || !last_hidden.empty() || !last_logits.empty())
            throw std::invalid_argument("Empty MTP catch-up requires empty input and output spans.");
        return;
    }
    const auto h=static_cast<std::size_t>(config_.embedding_length), n=ids.size();
    const auto vocab=static_cast<std::size_t>(config_.vocabulary_size);
    const auto count=checked_mtp_product(h,n);
    if (previous_hidden.size()!=count || last_hidden.size()!=h
        || (!last_logits.empty() && last_logits.size()!=vocab)
        || state_.position>state_.max_context || n>state_.max_context-state_.position)
        throw std::invalid_argument("MTP catch-up dimensions/context are invalid.");
    embedding_batch_.resize(count); normalized_embedding_batch_.resize(count);
    normalized_hidden_batch_.resize(count); joined_batch_.resize(checked_mtp_product(h*2U,n));
    projected_batch_.resize(count); block_output_batch_.resize(count);
    weights_.embedding_rows(embedding_name(),ids,embedding_batch_);
    const auto& en=weights_.tensor(tensor_name("nextn.enorm","weight")).values;
    const auto& hn=weights_.tensor(tensor_name("nextn.hnorm","weight")).values;
    rms_norm_batch_feature_major_f32(embedding_batch_,en,n,1.0e-6F,normalized_embedding_batch_);
    rms_norm_batch_feature_major_f32(previous_hidden,hn,n,1.0e-6F,normalized_hidden_batch_);
    for(std::size_t f=0;f<h;++f) {
        std::copy_n(normalized_embedding_batch_.begin()+static_cast<std::ptrdiff_t>(f*n),n,
                    joined_batch_.begin()+static_cast<std::ptrdiff_t>(f*n));
        std::copy_n(normalized_hidden_batch_.begin()+static_cast<std::ptrdiff_t>(f*n),n,
                    joined_batch_.begin()+static_cast<std::ptrdiff_t>((h+f)*n));
    }
    weights_.linear(tensor_name("nextn.eh_proj","weight"),joined_batch_,n,projected_batch_);
    qwen35_full_attention_block_prefill_f32(weights_,config_,
        static_cast<std::size_t>(config_.block_count),projected_batch_,n,state_,block_output_batch_);
    std::vector<float> final_raw_hidden(h);
    for (std::size_t feature=0; feature<h; ++feature)
        final_raw_hidden[feature]=block_output_batch_[feature*n+n-1U];
    rms_norm_f32(final_raw_hidden,weights_.tensor(output_norm_name()).values,
                 1.0e-6F,normalized_output_);
    std::copy(normalized_output_.begin(),normalized_output_.end(),last_hidden.begin());
    if (!last_logits.empty()) {
        weights_.linear(output_weight_name(),normalized_output_,1,logits_scratch_);
        std::copy(logits_scratch_.begin(),logits_scratch_.end(),last_logits.begin());
    }
}
void Qwen35MtpContext::forward_token(
    std::uint32_t id,std::span<const float> preceding,std::span<float> output_hidden,
    std::span<float> logits) {
    const auto h=static_cast<std::size_t>(config_.embedding_length);
    const auto vocab=static_cast<std::size_t>(config_.vocabulary_size);
    if(preceding.size()!=h||output_hidden.size()!=h||logits.size()!=vocab
       ||state_.position>=state_.max_context)
        throw std::invalid_argument("MTP draft token dimensions/context are invalid.");
    const auto embedded=weights_.embedding_row(embedding_name(),id);
    const auto& en=weights_.tensor(tensor_name("nextn.enorm","weight")).values;
    const auto& hn=weights_.tensor(tensor_name("nextn.hnorm","weight")).values;
    rms_norm_f32(embedded,en,1.0e-6F,normalized_embedding_);
    rms_norm_f32(preceding,hn,1.0e-6F,normalized_hidden_);
    std::copy(normalized_embedding_.begin(),normalized_embedding_.end(),joined_input_.begin());
    std::copy(normalized_hidden_.begin(),normalized_hidden_.end(),
              joined_input_.begin()+static_cast<std::ptrdiff_t>(h));
    weights_.linear(tensor_name("nextn.eh_proj","weight"),joined_input_,1,projected_);
    qwen35_full_attention_block_step_f32(weights_,config_,
        static_cast<std::size_t>(config_.block_count),projected_,state_,block_output_);
    rms_norm_f32(block_output_,weights_.tensor(output_norm_name()).values,1.0e-6F,normalized_output_);
    weights_.linear(output_weight_name(),normalized_output_,1,logits_scratch_);
    std::copy(normalized_output_.begin(),normalized_output_.end(),output_hidden.begin());
    std::copy(logits_scratch_.begin(),logits_scratch_.end(),logits.begin());
}
void Qwen35MtpContext::rewind(std::size_t position) {
    if(position>state_.position) throw std::invalid_argument("MTP rewind cannot advance KV position.");
    state_.position=position; state_.packed_key_cache.invalidate();
}
void Qwen35MtpContext::reset() noexcept { state_.reset(); }

namespace {
std::uint32_t mtp_greedy_token(std::span<const float> logits) {
    if (logits.empty()) throw std::runtime_error("MTP greedy selection received no logits.");
    std::size_t best = 0;
    float best_value = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (std::isnan(logits[i]))
            throw std::runtime_error("MTP greedy selection received NaN logits.");
        if (logits[i] > best_value) {
            best = i;
            best_value = logits[i];
        }
    }
    if (!std::isfinite(best_value))
        throw std::runtime_error("MTP greedy selection found no finite logit.");
    if (best > std::numeric_limits<std::uint32_t>::max())
        throw std::length_error("MTP vocabulary index exceeds token ID range.");
    return static_cast<std::uint32_t>(best);
}
}

Qwen35MtpGreedyGenerator::Qwen35MtpGreedyGenerator(
    Qwen35WeightStore& weights, const Qwen35Config& config, std::size_t max_context)
    : config_(config), target_(weights, config, max_context),
      predictor_(weights, config, max_context) {}

Qwen35MtpGreedyResult Qwen35MtpGreedyGenerator::generate(
    std::span<const std::uint32_t> prompt_tokens, std::size_t max_new_tokens,
    const std::function<bool(std::uint32_t)>& stop_token) {
    if (prompt_tokens.empty()) throw std::invalid_argument("MTP generation requires a non-empty prompt.");
    if (max_new_tokens == 0U) return {};
    if (prompt_tokens.size() > target_.max_context()
        || max_new_tokens > target_.max_context() - prompt_tokens.size()) {
        throw std::length_error("MTP prompt and generation exceed the configured context.");
    }
    target_.reset();
    predictor_.reset();
    Qwen35MtpGreedyResult result;
    result.tokens.reserve(max_new_tokens);

    const auto h = static_cast<std::size_t>(config_.embedding_length);
    const auto vocab = static_cast<std::size_t>(config_.vocabulary_size);
    if (h == 0U || vocab == 0U) throw std::invalid_argument("MTP hidden/vocabulary dimensions cannot be zero.");

    using Clock = std::chrono::steady_clock;
    const auto prefill_started = Clock::now();
    const auto n_prompt = prompt_tokens.size();
    std::vector<float> target_hidden(checked_mtp_product(h, n_prompt));
    std::vector<float> target_logits(vocab);
    target_.forward_tokens_with_outputs(prompt_tokens, target_hidden, target_logits);

    // Prompt token x[i] is paired with preceding target h_nextn[i-1].
    std::vector<float> shifted_hidden(target_hidden.size(), 0.0F);
    for (std::size_t feature = 0; feature < h; ++feature) {
        if (n_prompt > 1U) {
            std::copy_n(target_hidden.begin() + static_cast<std::ptrdiff_t>(feature * n_prompt),
                        n_prompt - 1U,
                        shifted_hidden.begin() + static_cast<std::ptrdiff_t>(feature * n_prompt + 1U));
        }
    }
    std::vector<float> predictor_hidden(h), predictor_logits(vocab);
    predictor_.catch_up_tokens(prompt_tokens, shifted_hidden, predictor_hidden, std::span<float>{});

    const auto last_prompt = n_prompt - 1U;
    std::vector<float> target_hidden_pending(h);
    for (std::size_t feature = 0; feature < h; ++feature)
        target_hidden_pending[feature] = target_hidden[feature * n_prompt + last_prompt];

    const auto prefill_finished = Clock::now();
    result.prefill_ms = std::chrono::duration<double, std::milli>(
        prefill_finished - prefill_started).count();
    const auto decode_started = Clock::now();

    std::vector<float> hidden_after_anchor(h), hidden_after_first(h), hidden_after_second(h);
    std::vector<float> predictor_hidden_after_first(h), predictor_logits_after_first(vocab);
    std::vector<float> verify_hidden(checked_mtp_product(h, 2U));
    std::vector<float> verify_logits(checked_mtp_product(vocab, 2U));
    std::vector<float> target_after_first(vocab);
    std::vector<float> replay_hidden(checked_mtp_product(h, 2U));
    std::vector<float> replay_output_hidden(h);

    const auto append = [&](std::uint32_t token) {
        if (stop_token && stop_token(token)) return true;
        result.tokens.push_back(token);
        return false;
    };
    const auto finish = [&]() {
        result.decode_ms = std::chrono::duration<double, std::milli>(
            Clock::now() - decode_started).count();
        return result;
    };
    const auto target_logits_column = [&](std::size_t column, std::span<float> dest) {
        for (std::size_t token = 0; token < vocab; ++token)
            dest[token] = verify_logits[token * 2U + column];
    };
    const auto target_hidden_column = [&](std::size_t column, std::span<float> dest) {
        for (std::size_t feature = 0; feature < h; ++feature)
            dest[feature] = verify_hidden[feature * 2U + column];
    };
    const auto process_anchor = [&](std::uint32_t anchor) {
        if (append(anchor)) return true;
        if (result.tokens.size() == max_new_tokens) return true;
        target_.forward_token_with_outputs(anchor, hidden_after_anchor, target_logits);
        ++result.target_anchor_forwards;
        predictor_.forward_token(anchor, target_hidden_pending, predictor_hidden, predictor_logits);
        target_hidden_pending.swap(hidden_after_anchor);
        return false;
    };

    const auto first_anchor = mtp_greedy_token(target_logits);
    if (process_anchor(first_anchor)) return finish();

    while (result.tokens.size() < max_new_tokens) {
        if (max_new_tokens - result.tokens.size() == 1U) {
            (void)append(mtp_greedy_token(target_logits));
            break;
        }
        const auto checkpoint = target_.checkpoint();
        const auto base_position = checkpoint.position();
        if (predictor_.position() != base_position)
            throw std::logic_error("Qwen3.5 target and MTP positions diverged before drafting.");

        const auto preceding_target_hidden = target_hidden_pending;
        const auto draft_first = mtp_greedy_token(predictor_logits);
        ++result.draft_proposals;
        predictor_.forward_token(draft_first, predictor_hidden,
                                  predictor_hidden_after_first, predictor_logits_after_first);
        const auto draft_second = mtp_greedy_token(predictor_logits_after_first);
        ++result.draft_proposals;

        const std::array<std::uint32_t, 2> drafts{draft_first, draft_second};
        target_.forward_tokens_with_outputs(drafts, verify_hidden, verify_logits);
        ++result.target_verify_batches;
        target_logits_column(0U, target_after_first);
        target_hidden_column(0U, hidden_after_first);
        target_hidden_column(1U, hidden_after_second);

        std::size_t accepted = 0U;
        if (draft_first == mtp_greedy_token(target_logits)) {
            accepted = 1U;
            if (draft_second == mtp_greedy_token(target_after_first)) accepted = 2U;
        }
        if (accepted == 0U) ++result.zero_accept_rounds;
        else if (accepted == 1U) ++result.one_accept_rounds;
        else ++result.two_accept_rounds;

        if (accepted >= 1U) {
            ++result.accepted_draft_tokens;
            if (append(draft_first)) break;
        }
        if (accepted == 2U) {
            ++result.accepted_draft_tokens;
            if (append(draft_second)) break;
        }
        if (result.tokens.size() == max_new_tokens) break;

        // Leave the target at the exact accepted prefix.
        if (accepted < 2U) {
            target_.restore(checkpoint);
            if (accepted == 1U) {
                target_.forward_token_with_outputs(draft_first, hidden_after_first, target_logits);
                ++result.target_recovery_forwards;
                target_hidden_pending = hidden_after_first;
            }
        } else {
            target_logits_column(1U, target_logits);
            target_hidden_pending = hidden_after_second;
        }

        // Rebuild MTP KV from accepted tokens and preceding TARGET h_nextn rows.
        predictor_.rewind(base_position);
        if (accepted > 0U) {
            for (std::size_t feature = 0; feature < h; ++feature) {
                replay_hidden[feature * accepted] = preceding_target_hidden[feature];
                if (accepted == 2U)
                    replay_hidden[feature * 2U + 1U] = hidden_after_first[feature];
            }
            predictor_.catch_up_tokens(
                std::span<const std::uint32_t>(drafts.data(), accepted),
                std::span<const float>(replay_hidden.data(), h * accepted),
                replay_output_hidden, std::span<float>{});
            result.predictor_accepted_prefix_replay_tokens += accepted;
        }
        if (predictor_.position() != target_.position())
            throw std::logic_error("Qwen3.5 target/MTP positions diverged after accepted-prefix replay.");

        // Every new draft cycle starts with the next target-sampled anchor.
        const auto next_anchor = mtp_greedy_token(target_logits);
        if (process_anchor(next_anchor)) break;
    }
    return finish();
}

} // namespace inference
