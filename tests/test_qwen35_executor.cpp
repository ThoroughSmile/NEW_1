#include "inference/cpu/qwen35_executor.hpp"
#include "inference/model/dequantize.hpp"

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

inference::GGUFLoadedModel make_prefill_fixture() {
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    // Recurrent block 0.
    append_norm(model, "blk.0.attn_norm.weight", 1024);
    append_quantized_matrix(model, "blk.0.attn_qkv_gate.weight", 1024, 8192);
    append_test_tensor(model, "blk.0.ssm_conv1d.weight", {4, 6144}, 0);
    append_quantized_matrix(model, "blk.0.ssm_beta_alpha.weight", 1024, 32);
    append_test_tensor(model, "blk.0.ssm_dt.bias", {16}, 0);
    append_test_tensor(model, "blk.0.ssm_a", {16}, 0, -1.0F);
    append_norm(model, "blk.0.ssm_norm.weight", 128);
    append_quantized_matrix(model, "blk.0.ssm_out.weight", 2048, 1024);
    append_norm(model, "blk.0.post_attention_norm.weight", 1024);
    append_quantized_matrix(model, "blk.0.ffn_gate.weight", 1024, 3584);
    append_quantized_matrix(model, "blk.0.ffn_up.weight", 1024, 3584);
    append_quantized_matrix(model, "blk.0.ffn_down.weight", 3584, 1024);

    // Full-attention block 1.
    append_norm(model, "blk.1.attn_norm.weight", 1024);
    append_quantized_matrix(model, "blk.1.attn_qkv.weight", 1024, 5120);
    append_norm(model, "blk.1.attn_q_norm.weight", 256);
    append_norm(model, "blk.1.attn_k_norm.weight", 256);
    append_quantized_matrix(model, "blk.1.attn_output.weight", 2048, 1024);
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
        std::cout << "Qwen3.5 execution context and batched prefill tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen3.5 executor test failure: " << error.what() << '\n';
        return 1;
    }
}
