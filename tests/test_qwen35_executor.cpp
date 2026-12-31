#include "inference/cpu/qwen35_executor.hpp"
#include "inference/cpu/qwen35_mtp.hpp"
#include "inference/model/dequantize.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

static_assert(!std::is_copy_constructible_v<inference::Qwen35ExecutionContext>);
static_assert(!std::is_move_constructible_v<inference::Qwen35ExecutionContext>);

void append_test_tensor(
    inference::GGUFLoadedModel& model,
    std::string name,
    std::vector<std::uint64_t> dimensions,
    std::uint32_t type,
    float fill_value = 0.0F) {
    std::uint64_t element_count = 1;
    for (const auto dimension : dimensions) {
        require(dimension != 0
                    && element_count <= std::numeric_limits<std::uint64_t>::max() / dimension,
                "test tensor dimensions are valid");
        element_count *= dimension;
    }
    require(element_count <= std::numeric_limits<std::size_t>::max(),
            "test tensor fits size_t");
    const auto encoded_size = inference::ggml_storage_size_bytes(
        type, static_cast<std::size_t>(element_count));
    require(encoded_size.has_value(), "test tensor encoding has a supported block layout");

    std::vector<std::byte> encoded;
    encoded.reserve(*encoded_size);
    if (type == 0) {
        const auto bits = std::bit_cast<std::uint32_t>(fill_value);
        for (std::size_t i = 0; i < static_cast<std::size_t>(element_count); ++i) {
            for (std::size_t byte = 0; byte < 4; ++byte) {
                encoded.push_back(static_cast<std::byte>((bits >> (byte * 8U)) & 0xffU));
            }
        }
    } else {
        // Zeroed Q4_K blocks represent zero-valued weights without expanding
        // their model-sized tensors into F32 test storage.
        encoded.resize(*encoded_size, std::byte{0});
    }

    inference::GGUFTensorInfo tensor;
    tensor.name = std::move(name);
    tensor.dimensions = std::move(dimensions);
    tensor.element_count = element_count;
    tensor.ggml_type = type;
    tensor.offset = model.tensor_storage.size();
    tensor.absolute_file_offset = model.file.tensor_data_offset + tensor.offset;
    tensor.byte_size = *encoded_size;
    model.tensor_storage.insert(model.tensor_storage.end(), encoded.begin(), encoded.end());
    model.file.tensors.push_back(std::move(tensor));
}

void append_norm(inference::GGUFLoadedModel& model, const std::string& name,
                 std::uint64_t length) {
    append_test_tensor(model, name, {length}, 0, 1.0F);
}

void append_quantized_matrix(inference::GGUFLoadedModel& model, const std::string& name,
                             std::uint64_t input, std::uint64_t output) {
    append_test_tensor(model, name, {input, output}, 12);
}

inference::GGUFLoadedModel make_prefill_fixture(bool stateful = false) {
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    // Recurrent block 0.
    append_norm(model, "blk.0.attn_norm.weight", 1024);
    if (stateful) append_test_tensor(model, "blk.0.attn_qkv_gate.weight", {1024, 8192}, 1);
    else append_quantized_matrix(model, "blk.0.attn_qkv_gate.weight", 1024, 8192);
    append_test_tensor(model, "blk.0.ssm_conv1d.weight", {4, 6144}, 0);
    append_quantized_matrix(model, "blk.0.ssm_beta_alpha.weight", 1024, 32);
    append_test_tensor(model, "blk.0.ssm_dt.bias", {16}, 0);
    append_test_tensor(model, "blk.0.ssm_a", {16}, 0, -1.0F);
    append_norm(model, "blk.0.ssm_norm.weight", 128);
    if (stateful) append_test_tensor(model, "blk.0.ssm_out.weight", {2048, 1024}, 1);
    else append_quantized_matrix(model, "blk.0.ssm_out.weight", 2048, 1024);
    append_norm(model, "blk.0.post_attention_norm.weight", 1024);
    append_quantized_matrix(model, "blk.0.ffn_gate.weight", 1024, 3584);
    append_quantized_matrix(model, "blk.0.ffn_up.weight", 1024, 3584);
    append_quantized_matrix(model, "blk.0.ffn_down.weight", 3584, 1024);

    // Full-attention block 1.
    append_norm(model, "blk.1.attn_norm.weight", 1024);
    if (stateful) append_test_tensor(model, "blk.1.attn_qkv.weight", {1024, 5120}, 1);
    else append_quantized_matrix(model, "blk.1.attn_qkv.weight", 1024, 5120);
    append_norm(model, "blk.1.attn_q_norm.weight", 256);
    append_norm(model, "blk.1.attn_k_norm.weight", 256);
    if (stateful) append_test_tensor(model, "blk.1.attn_output.weight", {2048, 1024}, 1);
    else append_quantized_matrix(model, "blk.1.attn_output.weight", 2048, 1024);
    append_norm(model, "blk.1.post_attention_norm.weight", 1024);
    append_quantized_matrix(model, "blk.1.ffn_gate.weight", 1024, 3584);
    append_quantized_matrix(model, "blk.1.ffn_up.weight", 1024, 3584);
    append_quantized_matrix(model, "blk.1.ffn_down.weight", 3584, 1024);

    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();
    return model;
}

inference::Qwen35Config make_prefill_config() {
    inference::Qwen35Config config;
    config.embedding_length = 1024;
    config.context_length = 16;
    config.block_count = 2;
    config.feed_forward_length = 3584;
    config.attention_head_count = 8;
    config.attention_head_count_kv = 2;
    config.attention_key_length = 256;
    config.attention_value_length = 256;
    config.rope_dimension_count = 64;
    config.rope_frequency_base = 1.0e7;
    config.rms_norm_epsilon = 1.0e-6;
    config.ssm_convolution_kernel = 4;
    config.ssm_inner_size = 2048;
    config.ssm_state_size = 128;
    config.ssm_time_step_rank = 16;
    config.ssm_group_count = 16;
    config.recurrent_layers = {true, false};
    return config;
}

std::vector<float> make_hidden_batch() {
    constexpr std::size_t embedding = 1024;
    constexpr std::size_t batch = 2;
    std::vector<float> hidden(embedding * batch);
    for (std::size_t feature = 0; feature < embedding; ++feature) {
        hidden[feature * batch] =
            static_cast<float>((feature * 7U) % 31U) / 31.0F - 0.5F;
        hidden[feature * batch + 1U] =
            static_cast<float>((feature * 11U) % 37U) / 37.0F - 0.5F;
    }
    return hidden;
}

void require_equal_outputs(
    const std::vector<float>& expected,
    const std::vector<float>& actual,
    const std::string& label) {
    require(expected.size() == actual.size(), label + " output size");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        require(std::abs(expected[i] - actual[i]) < 1.0e-5F,
                label + " output values match sequential reference");
    }
}

inference::GGUFLoadedModel make_mtp_fixture(bool mtp_shared, bool active_predictor = false) {
    auto model = make_prefill_fixture();
    append_norm(model, "blk.2.attn_norm.weight", 1024);
    append_quantized_matrix(model, "blk.2.attn_qkv.weight", 1024, 5120);
    append_norm(model, "blk.2.attn_q_norm.weight", 256);
    append_norm(model, "blk.2.attn_k_norm.weight", 256);
    append_quantized_matrix(model, "blk.2.attn_output.weight", 2048, 1024);
    append_norm(model, "blk.2.post_attention_norm.weight", 1024);
    append_quantized_matrix(model, "blk.2.ffn_gate.weight", 1024, 3584);
    append_quantized_matrix(model, "blk.2.ffn_up.weight", 1024, 3584);
    append_quantized_matrix(model, "blk.2.ffn_down.weight", 3584, 1024);
    if (active_predictor)
        append_test_tensor(model, "blk.2.nextn.eh_proj.weight", {2048, 1024}, 1);
    else
        append_quantized_matrix(model, "blk.2.nextn.eh_proj.weight", 2048, 1024);
    append_norm(model, "blk.2.nextn.enorm.weight", 1024);
    append_norm(model, "blk.2.nextn.hnorm.weight", 1024);
    append_test_tensor(model, "token_embd.weight", {1024, 4}, 0, 0.125F);
    append_norm(model, "output_norm.weight", 1024);
    append_test_tensor(model, "output.weight", {1024, 4}, 0, 0.01F);
    if (mtp_shared) {
        append_test_tensor(model, "blk.2.nextn.embed_tokens.weight", {1024, 4}, 0, 0.25F);
        append_test_tensor(model, "blk.2.nextn.shared_head_head.weight", {1024, 4}, 0, 0.02F);
        append_norm(model, "blk.2.nextn.shared_head_norm.weight", 1024);
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();
    return model;
}
inference::Qwen35Config make_mtp_config() {
    auto c = make_prefill_config();
    c.vocabulary_size = 4;
    c.context_length = 16;
    c.total_block_count = 3;
    c.nextn_predict_layers = 1;
    return c;
}
void test_mtp_predictor_context_and_rewind() {
    auto fixture = make_mtp_fixture(true);
    inference::Qwen35WeightStore weights(fixture);
    auto config = make_mtp_config();
    inference::Qwen35MtpContext mtp(weights, config, 8);
    constexpr std::size_t H = 1024, B = 3;
    const std::vector<std::uint32_t> tokens{1, 2, 3};
    std::vector<float> previous(H * B);
    for (std::size_t f = 0; f < H; ++f)
        for (std::size_t t = 0; t < B; ++t)
            previous[f * B + t] = static_cast<float>((f + 3U * t) % 17U) / 17.0F;
    std::vector<float> initial_hidden(H), initial_logits(4);
    mtp.catch_up_tokens(tokens, previous, initial_hidden, initial_logits);
    for (float v : initial_hidden) require(std::isfinite(v), "MTP catch-up hidden is finite");
    for (float v : initial_logits) require(std::isfinite(v), "MTP catch-up logits are finite");
    require(mtp.position() == B, "MTP catch-up fills separate KV cache");
    mtp.rewind(1);
    require(mtp.position() == 1, "MTP rewind moves accepted-prefix frontier");
    std::vector<float> hidden(H, 0.25F), next(H), logits(4);
    mtp.forward_token(2, hidden, next, logits);
    require(mtp.position() == 2, "MTP forward appends after rewind");
    for (float v : next) require(std::isfinite(v), "MTP hidden is finite");
    for (float v : logits) require(std::isfinite(v), "MTP logits are finite");
    mtp.reset();
    require(mtp.position() == 0, "MTP context reset");
}
void test_mtp_predictor_uses_target_shared_weight_fallbacks() {
    auto fixture = make_mtp_fixture(false);
    inference::Qwen35WeightStore weights(fixture);
    auto config = make_mtp_config();
    inference::Qwen35MtpContext mtp(weights, config, 8);
    std::vector<float> hidden(1024, -0.125F), next(1024), logits(4);
    mtp.forward_token(1, hidden, next, logits);
    require(mtp.position() == 1, "MTP fallback draft step executes");
}

void set_f16_tensor_element(inference::GGUFLoadedModel& model,
                            const std::string& name, std::size_t index,
                            std::uint16_t bits) {
    const auto tensor = std::find_if(model.file.tensors.begin(), model.file.tensors.end(),
        [&](const auto& item) { return item.name == name; });
    require(tensor != model.file.tensors.end(), "F16 test tensor exists: " + name);
    require(tensor->ggml_type == 1U && index < tensor->element_count,
            "F16 test tensor element is in range: " + name);
    const auto offset = static_cast<std::size_t>(tensor->offset) + index * 2U;
    require(offset + 1U < model.tensor_storage.size(), "F16 test storage is in range");
    model.tensor_storage[offset] = static_cast<std::byte>(bits & 0xffU);
    model.tensor_storage[offset + 1U] = static_cast<std::byte>((bits >> 8U) & 0xffU);
}

void set_f32_tensor_element(inference::GGUFLoadedModel& model,
                            const std::string& name, std::size_t index,
                            float value) {
    const auto tensor = std::find_if(model.file.tensors.begin(), model.file.tensors.end(),
        [&](const auto& item) { return item.name == name; });
    require(tensor != model.file.tensors.end(), "F32 test tensor exists: " + name);
    require(tensor->ggml_type == 0U && index < tensor->element_count,
            "F32 test tensor element is in range: " + name);
    const auto offset = static_cast<std::size_t>(tensor->offset) + index * 4U;
    require(offset + 3U < model.tensor_storage.size(), "F32 test storage is in range");
    const auto bits = std::bit_cast<std::uint32_t>(value);
    for (std::size_t byte = 0; byte < 4U; ++byte)
        model.tensor_storage[offset + byte] =
            static_cast<std::byte>((bits >> (byte * 8U)) & 0xffU);
}


inference::GGUFLoadedModel make_speculative_mtp_fixture(int acceptance_mode) {
    auto model = make_mtp_fixture(true, true);
    constexpr std::size_t embedding = 1024;
    constexpr std::size_t vocabulary = 4;
    for (std::size_t token = 0; token < vocabulary; ++token) {
        for (std::size_t feature = 0; feature < embedding; ++feature) {
            float value = 0.0F;
            if (token == 0U && feature == 0U) value = 2.0F;
            if (token == 1U && feature == 1U) value = 2.0F;
            set_f32_tensor_element(model, "token_embd.weight",
                                   token * embedding + feature, value);
            set_f32_tensor_element(model, "blk.2.nextn.embed_tokens.weight",
                                   token * embedding + feature, value);
        }
    }
    for (std::size_t output = 0; output < vocabulary; ++output) {
        for (std::size_t feature = 0; feature < embedding; ++feature) {
            const float value = feature < 2U ? (output == 0U ? 1.0F : -1.0F) : 0.0F;
            set_f32_tensor_element(model, "output.weight",
                                   output * embedding + feature, value);
        }
    }
    // EH projection is [out_feature, input_feature], with [embedding, hidden]
    // concatenated. Map embedding feature 0/1 into MTP feature 0, then the
    // prior MTP hidden feature 0 (input offset 1024) into MTP feature 1.
    set_f16_tensor_element(model, "blk.2.nextn.eh_proj.weight", 0U, 0x3c00U);
    set_f16_tensor_element(model, "blk.2.nextn.eh_proj.weight", 1U, 0x3c00U);
    set_f16_tensor_element(model, "blk.2.nextn.eh_proj.weight", 3072U, 0x3c00U);

    for (std::size_t feature = 0; feature < embedding; ++feature) {
        set_f32_tensor_element(model, "blk.2.nextn.shared_head_norm.weight", feature, 2.0F);
    }
    for (std::size_t output = 0; output < vocabulary; ++output) {
        for (std::size_t feature = 0; feature < embedding; ++feature) {
            float value = 0.0F;
            if (acceptance_mode == 0) {
                if (feature < 2U) value = output == 0U ? 1.0F : -1.0F;
            } else if (acceptance_mode == 1) {
                if (output == 0U && feature == 0U) value = 1.0F;
                if (output == 1U && feature == 1U) value = 2.0F;
                if (output >= 2U && feature < 2U) value = -1.0F;
            } else {
                if (feature < 2U) value = output == 1U ? 1.0F : -1.0F;
            }
            set_f32_tensor_element(model, "blk.2.nextn.shared_head_head.weight",
                                   output * embedding + feature, value);
        }
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();
    return model;
}

std::vector<std::uint32_t> ordinary_greedy_reference(
    inference::Qwen35WeightStore& weights,
    const inference::Qwen35Config& config,
    const std::vector<std::uint32_t>& prompt,
    std::size_t new_tokens) {
    inference::Qwen35ExecutionContext target(weights, config, 16);
    auto logits = target.forward_tokens(prompt);
    std::vector<std::uint32_t> result;
    result.reserve(new_tokens);
    for (std::size_t i = 0; i < new_tokens; ++i) {
        const auto best = static_cast<std::uint32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
        result.push_back(best);
        if (i + 1U < new_tokens) logits = target.forward_token(best);
    }
    return result;
}


void test_mtp_catch_up_matches_sequential_shifted_hidden_rows() {
    auto fixture = make_speculative_mtp_fixture(0);
    inference::Qwen35WeightStore weights(fixture);
    const auto config = make_mtp_config();
    const std::vector<std::uint32_t> tokens{1U, 0U, 1U};
    constexpr std::size_t hidden_size = 1024U;
    constexpr std::size_t vocabulary = 4U;
    const auto count = tokens.size();

    inference::Qwen35ExecutionContext target(weights, config, 16);
    std::vector<float> target_hidden(hidden_size * count);
    std::vector<float> target_logits(vocabulary * count);
    target.forward_tokens_with_outputs(tokens, target_hidden, target_logits);

    std::vector<float> shifted_hidden(hidden_size * count, 0.0F);
    for (std::size_t feature = 0; feature < hidden_size; ++feature) {
        std::copy_n(target_hidden.begin() + static_cast<std::ptrdiff_t>(feature * count),
                    count - 1U,
                    shifted_hidden.begin() + static_cast<std::ptrdiff_t>(feature * count + 1U));
    }

    inference::Qwen35MtpContext batched(weights, config, 16);
    std::vector<float> batched_hidden(hidden_size);
    std::vector<float> batched_logits(vocabulary);
    batched.catch_up_tokens(tokens, shifted_hidden, batched_hidden, batched_logits);

    inference::Qwen35MtpContext sequential(weights, config, 16);
    std::vector<float> preceding(hidden_size), sequential_hidden(hidden_size);
    std::vector<float> sequential_logits(vocabulary);
    for (std::size_t position = 0; position < count; ++position) {
        for (std::size_t feature = 0; feature < hidden_size; ++feature) {
            preceding[feature] = shifted_hidden[feature * count + position];
        }
        sequential.forward_token(tokens[position], preceding,
                                 sequential_hidden, sequential_logits);
    }

    require_equal_outputs(sequential_hidden, batched_hidden,
                          "MTP catch-up hidden state with shifted target rows");
    require_equal_outputs(sequential_logits, batched_logits,
                          "MTP catch-up logits with shifted target rows");
    require(batched.position() == count && sequential.position() == count,
            "MTP shifted catch-up and sequential paths advance the same KV frontier");
    const auto rms = [](const std::vector<float>& values) {
        double sum = 0.0;
        for (const float value : values) sum += static_cast<double>(value) * value;
        return std::sqrt(sum / static_cast<double>(values.size()));
    };
    require(std::abs(rms(batched_hidden) - 2.0) < 1.0e-4,
            "MTP catch-up exports the output-normalized h_nextn row");
    require(std::abs(rms(sequential_hidden) - 2.0) < 1.0e-4,
            "MTP token step exports the output-normalized h_nextn row");
}


void test_mtp_catch_up_can_skip_unused_vocabulary_projection() {
    auto fixture = make_speculative_mtp_fixture(0);
    inference::Qwen35WeightStore weights(fixture);
    const auto config = make_mtp_config();
    const std::vector<std::uint32_t> tokens{1U, 0U, 1U};
    constexpr std::size_t hidden_size = 1024U;
    std::vector<float> shifted_hidden(hidden_size * tokens.size(), 0.0F);
    std::vector<float> full_hidden(hidden_size), full_logits(4U);
    std::vector<float> hidden_only(hidden_size);

    inference::Qwen35MtpContext full(weights, config, 16);
    full.catch_up_tokens(tokens, shifted_hidden, full_hidden, full_logits);
    inference::Qwen35MtpContext skipped(weights, config, 16);
    skipped.catch_up_tokens(tokens, shifted_hidden, hidden_only, std::span<float>{});

    require_equal_outputs(full_hidden, hidden_only,
                          "MTP catch-up with optional vocabulary projection skipped");
    require(full.position() == skipped.position(),
            "MTP catch-up with skipped logits advances the same KV frontier");
}

void test_mtp_greedy_controller_matches_target_for_two_one_and_zero_accepts() {
    const std::vector<std::uint32_t> prompt{1U};
    constexpr std::size_t new_tokens = 6;
    for (int mode = 0; mode < 3; ++mode) {
        auto fixture = make_speculative_mtp_fixture(mode);
        inference::Qwen35WeightStore weights(fixture);
        const auto config = make_mtp_config();
        inference::Qwen35MtpGreedyGenerator generator(weights, config, 16);
        const auto actual = generator.generate(prompt, new_tokens);
        const auto expected = ordinary_greedy_reference(weights, config, prompt, new_tokens);
        require(actual.tokens == expected,
                "MTP speculative greedy output exactly matches ordinary greedy output");
        require(actual.tokens.size() == new_tokens,
                "MTP speculative controller respects requested output length");
        require(actual.draft_proposals > 0U && actual.target_verify_batches > 0U,
                "MTP controller records draft and target verification work");
        if (mode == 0) {
            require(actual.two_accept_rounds > 0U
                    && actual.accepted_draft_tokens == actual.draft_proposals,
                    "two accepted drafts retain the verified target batch");
            require(actual.target_anchor_forwards > 1U,
                    "MTP processes a fresh target-sampled anchor after acceptance");
            require(actual.predictor_accepted_prefix_replay_tokens > 0U
                        && actual.predictor_accepted_prefix_replay_tokens
                            <= actual.accepted_draft_tokens,
                    "MTP predictor replays committed accepted tokens; a final completed batch needs no replay");
            const auto stopped = generator.generate(
                prompt, new_tokens, [](std::uint32_t token) { return token == 0U; });
            require(stopped.tokens.empty(),
                    "MTP stops before appending the configured end-of-turn token");
        } else if (mode == 1) {
            require(actual.one_accept_rounds > 0U && actual.zero_accept_rounds > 0U,
                    "one-accepted and zero-accepted rollback paths both execute");
            require(actual.predictor_accepted_prefix_replay_tokens > 0U
                        && actual.predictor_accepted_prefix_replay_tokens
                            <= actual.accepted_draft_tokens,
                    "partial accepted prefixes replay with target hidden rows");
        } else {
            require(actual.zero_accept_rounds > 0U
                    && actual.accepted_draft_tokens == 0U,
                    "zero-accepted rollback path executes without accepting a draft");
        }
    }
}

inference::GGUFLoadedModel make_stateful_verifier_fixture() {
    auto model = make_prefill_fixture(true);
    constexpr std::size_t embedding = 1024;
    constexpr std::size_t vocabulary = 4;
    append_test_tensor(model, "token_embd.weight", {embedding, vocabulary}, 0);
    append_norm(model, "output_norm.weight", embedding);
    append_test_tensor(model, "output.weight", {embedding, vocabulary}, 0);

    // Give each token a distinct embedding. Sparse F16 projections make both
    // recurrent state and the full-attention KV cache nonzero for rollback tests.
    for (std::size_t token = 0; token < vocabulary; ++token) {
        for (std::size_t feature = 0; feature < embedding; ++feature) {
            const float value = (0.10F + 0.04F * static_cast<float>(token))
                * (1.0F + 0.002F * static_cast<float>(feature % 11U));
            set_f32_tensor_element(model, "token_embd.weight",
                                   token * embedding + feature, value);
        }
    }
    for (std::size_t output = 0; output < vocabulary; ++output) {
        const float coefficient = (output % 2U == 0U) ? 1.0F : -0.75F;
        set_f32_tensor_element(model, "output.weight", output * embedding, coefficient);
    }

    constexpr std::uint16_t half_point_five = 0x3800U;
    // Recurrent q/k/v plus the z gate; the latest convolution tap uses qkv.
    for (const std::size_t row : {0U, 2048U, 4096U, 6144U}) {
        set_f16_tensor_element(model, "blk.0.attn_qkv_gate.weight",
                               row * embedding, half_point_five);
    }
    for (const std::size_t channel : {0U, 2048U, 4096U})
        set_f32_tensor_element(model, "blk.0.ssm_conv1d.weight",
                               channel * 4U + 3U, 1.0F);
    set_f16_tensor_element(model, "blk.0.ssm_out.weight", 0U, 0x3c00U);

    // Interleaved first query/gate, followed by the first K and V channels.
    for (const std::size_t row : {0U, 256U, 4096U, 4608U})
        set_f16_tensor_element(model, "blk.1.attn_qkv.weight",
                               row * embedding, half_point_five);
    set_f16_tensor_element(model, "blk.1.attn_output.weight", 0U, 0x3c00U);
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();
    return model;
}

inference::Qwen35Config make_verifier_config() {
    auto config = make_prefill_config();
    config.context_length = 16;
    config.vocabulary_size = 4;
    return config;
}

void test_target_prefill_hidden_with_last_only_logits_matches_full_verifier() {
    auto fixture = make_stateful_verifier_fixture();
    inference::Qwen35WeightStore weights(fixture);
    const auto config = make_verifier_config();
    const std::vector<std::uint32_t> prompt{0U, 1U, 2U};

    inference::Qwen35ExecutionContext all_positions(weights, config, 16);
    std::vector<float> all_hidden(1024U * prompt.size());
    std::vector<float> all_logits(4U * prompt.size());
    all_positions.forward_tokens_with_outputs(prompt, all_hidden, all_logits);

    inference::Qwen35ExecutionContext final_only(weights, config, 16);
    std::vector<float> final_hidden(1024U * prompt.size());
    std::vector<float> final_logits(4U);
    final_only.forward_tokens_with_outputs(prompt, final_hidden, final_logits);

    inference::Qwen35ExecutionContext sequential(weights, config, 16);
    std::vector<float> sequential_hidden(all_hidden.size()), sequential_logits(all_logits.size());
    std::vector<float> hidden_row(1024U), logits_row(4U);
    for (std::size_t position = 0; position < prompt.size(); ++position) {
        sequential.forward_token_with_outputs(prompt[position], hidden_row, logits_row);
        for (std::size_t feature = 0; feature < hidden_row.size(); ++feature)
            sequential_hidden[feature * prompt.size() + position] = hidden_row[feature];
        for (std::size_t token = 0; token < logits_row.size(); ++token)
            sequential_logits[token * prompt.size() + position] = logits_row[token];
    }
    require_equal_outputs(all_hidden, sequential_hidden,
                          "Single-token target hidden outputs match batched prefill");
    require_equal_outputs(all_logits, sequential_logits,
                          "Single-token target logits match batched prefill");
    require_equal_outputs(all_hidden, final_hidden,
                          "Target prefill hidden rows with last-only logits");
    for (std::size_t token = 0; token < final_logits.size(); ++token) {
        require(std::abs(final_logits[token]
            - all_logits[token * prompt.size() + prompt.size() - 1U]) < 1.0e-5F,
            "Target last-only logits match the final all-position verifier column");
    }
    require(all_positions.position() == final_only.position(),
            "Target prefill full and last-only head paths advance identical state");
}

void test_target_verifier_matches_sequential_and_restores_speculative_suffix() {
    auto fixture = make_stateful_verifier_fixture();
    inference::Qwen35WeightStore weights(fixture);
    const auto config = make_verifier_config();
    constexpr std::size_t embedding = 1024;
    constexpr std::size_t vocabulary = 4;

    const std::vector<std::uint32_t> prompt{0U, 1U, 2U};
    std::vector<float> hidden(embedding * prompt.size());
    std::vector<float> logits(vocabulary * prompt.size());
    inference::Qwen35ExecutionContext verifier(weights, config, 16);
    verifier.forward_tokens_with_outputs(prompt, hidden, logits);
    require(verifier.position() == prompt.size(),
            "all-position verifier advances the target frontier");
    for (const float value : hidden)
        require(std::isfinite(value), "all-position verifier hidden rows are finite");

    inference::Qwen35ExecutionContext sequential(weights, config, 16);
    for (std::size_t token = 0; token < prompt.size(); ++token) {
        const auto expected = sequential.forward_token(prompt[token]);
        for (std::size_t output = 0; output < vocabulary; ++output) {
            require(std::abs(expected[output]
                - logits[output * prompt.size() + token]) < 1.0e-4F,
                "all-position verifier logits match token-by-token execution");
        }
    }

    const std::vector<std::uint32_t> prefix{0U, 1U};
    const std::vector<std::uint32_t> first_drafts{2U, 3U};
    const std::vector<std::uint32_t> second_drafts{3U, 0U};
    inference::Qwen35ExecutionContext candidate(weights, config, 16);
    inference::Qwen35ExecutionContext reference(weights, config, 16);
    (void)candidate.forward_tokens(prefix);
    (void)reference.forward_tokens(prefix);

    const auto zero_accept_checkpoint = candidate.checkpoint();
    std::vector<float> draft_hidden(embedding * first_drafts.size());
    std::vector<float> draft_logits(vocabulary * first_drafts.size());
    candidate.forward_tokens_with_outputs(first_drafts, draft_hidden, draft_logits);
    candidate.restore(zero_accept_checkpoint);
    require(candidate.position() == prefix.size(),
            "zero-accepted-draft rollback restores the target frontier");

    (void)candidate.forward_token(2U);
    (void)reference.forward_token(2U);
    const auto one_accept_checkpoint = candidate.checkpoint();
    std::vector<float> rejected_hidden(embedding * second_drafts.size());
    std::vector<float> rejected_logits(vocabulary * second_drafts.size());
    candidate.forward_tokens_with_outputs(second_drafts, rejected_hidden, rejected_logits);
    candidate.restore(one_accept_checkpoint);
    require(candidate.position() == prefix.size() + 1U,
            "one-accepted-draft rollback preserves the accepted prefix");

    const auto actual = candidate.forward_token(0U);
    const auto expected = reference.forward_token(0U);
    require_equal_outputs(expected, actual,
        "Recurrent and full-attention state after partial speculative rollback");
}

void test_recurrent_prefill_matches_sequential_steps() {
    auto fixture = make_prefill_fixture();
    inference::Qwen35WeightStore sequential_weights(fixture);
    inference::Qwen35WeightStore batched_weights(fixture);
    const auto config = make_prefill_config();
    const auto hidden = make_hidden_batch();

    constexpr std::size_t embedding = 1024;
    constexpr std::size_t batch = 2;
    std::vector<float> sequential_output(embedding * batch);
    std::vector<float> batched_output(embedding * batch);
    std::vector<float> input_column(embedding), output_column(embedding);
    inference::Qwen35RecurrentLayerState sequential_state;
    inference::Qwen35RecurrentLayerState batched_state;

    for (std::size_t token = 0; token < batch; ++token) {
        for (std::size_t feature = 0; feature < embedding; ++feature) {
            input_column[feature] = hidden[feature * batch + token];
        }
        inference::qwen35_recurrent_block_step_f32(
            sequential_weights, config, 0, input_column, sequential_state, output_column);
        for (std::size_t feature = 0; feature < embedding; ++feature) {
            sequential_output[feature * batch + token] = output_column[feature];
        }
    }

    inference::qwen35_recurrent_block_prefill_f32(
        batched_weights, config, 0, hidden, batch, batched_state, batched_output);
    require_equal_outputs(sequential_output, batched_output,
                          "Recurrent batched prefill");
    require(sequential_state.delta.values == batched_state.delta.values,
            "Recurrent batched prefill preserves Gated DeltaNet state order");
    require(sequential_state.convolution.values == batched_state.convolution.values,
            "Recurrent batched prefill preserves convolution state order");
}

void test_full_attention_prefill_matches_sequential_steps() {
    auto fixture = make_prefill_fixture();
    inference::Qwen35WeightStore sequential_weights(fixture);
    inference::Qwen35WeightStore batched_weights(fixture);
    const auto config = make_prefill_config();
    const auto hidden = make_hidden_batch();

    constexpr std::size_t embedding = 1024;
    constexpr std::size_t batch = 2;
    std::vector<float> sequential_output(embedding * batch);
    std::vector<float> batched_output(embedding * batch);
    std::vector<float> input_column(embedding), output_column(embedding);
    inference::Qwen35FullAttentionLayerState sequential_state(8, 2, 256);
    inference::Qwen35FullAttentionLayerState batched_state(8, 2, 256);

    for (std::size_t token = 0; token < batch; ++token) {
        for (std::size_t feature = 0; feature < embedding; ++feature) {
            input_column[feature] = hidden[feature * batch + token];
        }
        inference::qwen35_full_attention_block_step_f32(
            sequential_weights, config, 1, input_column, sequential_state, output_column);
        for (std::size_t feature = 0; feature < embedding; ++feature) {
            sequential_output[feature * batch + token] = output_column[feature];
        }
    }

    inference::qwen35_full_attention_block_prefill_f32(
        batched_weights, config, 1, hidden, batch, batched_state, batched_output);
    require_equal_outputs(sequential_output, batched_output,
                          "Full-attention batched prefill");
    require(sequential_state.position == batch && batched_state.position == batch,
            "Full-attention batched prefill advances the KV position for every token");
    require(sequential_state.keys == batched_state.keys
                && sequential_state.values == batched_state.values,
            "Full-attention batched prefill preserves causal KV state order");
}

} // namespace

int main() {
    try {
        require(sizeof(inference::Qwen35ExecutionContext) > 0,
                "execution context type is available");
        test_recurrent_prefill_matches_sequential_steps();
        test_full_attention_prefill_matches_sequential_steps();
        test_target_verifier_matches_sequential_and_restores_speculative_suffix();
        test_mtp_catch_up_matches_sequential_shifted_hidden_rows();
        test_target_prefill_hidden_with_last_only_logits_matches_full_verifier();
        test_mtp_catch_up_can_skip_unused_vocabulary_projection();
        test_mtp_greedy_controller_matches_target_for_two_one_and_zero_accepts();
        test_mtp_predictor_context_and_rewind();
        test_mtp_predictor_uses_target_shared_weight_fallbacks();
        std::cout << "Qwen3.5 execution context and batched prefill tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen3.5 executor test failure: " << error.what() << '\n';
        return 1;
    }
}
