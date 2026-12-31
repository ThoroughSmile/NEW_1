#include "inference/model/qwen35_tensor_schema.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

inference::Qwen35Config target_config() {
    inference::Qwen35Config c;
    c.vocabulary_size = 248320;
    c.embedding_length = 1024;
    c.block_count = 24;
    c.total_block_count = 24;
    c.feed_forward_length = 3584;
    c.attention_head_count = 8;
    c.attention_head_count_kv = 2;
    c.attention_key_length = 256;
    c.attention_value_length = 256;
    c.ssm_convolution_kernel = 4;
    c.ssm_inner_size = 2048;
    c.ssm_state_size = 128;
    c.ssm_time_step_rank = 16;
    c.ssm_group_count = 16;
    for (std::size_t i = 0; i < 24; ++i) c.recurrent_layers.push_back(i % 4 != 3);
    return c;
}

void add_tensor(inference::GGUFFile& file, const std::string& name,
                std::vector<std::uint64_t> shape, std::uint32_t type = 0) {
    inference::GGUFTensorInfo tensor;
    tensor.name = name;
    tensor.dimensions = std::move(shape);
    tensor.ggml_type = type;
    std::uint64_t elements = 1;
    for (const auto d : tensor.dimensions) elements *= d;
    const auto info = inference::get_ggml_type_info(type);
    require(info.has_value(), "test uses a known GGML storage type");
    tensor.byte_size = (elements / info->block_elements) * info->bytes_per_block;
    file.tensors.push_back(std::move(tensor));
}

std::string layer_name(std::size_t layer, const std::string& base,
                       const std::string& suffix) {
    return "blk." + std::to_string(layer) + "." + base
        + (suffix.empty() ? "" : "." + suffix);
}

inference::GGUFFile make_fused_fixture() {
    inference::GGUFFile file;
    const auto c = target_config();
    add_tensor(file, "token_embd.weight", {1024, 248320}, 12);
    add_tensor(file, "output_norm.weight", {1024}, 1);
    for (std::size_t i = 0; i < 24; ++i) {
        add_tensor(file, layer_name(i, "attn_norm", "weight"), {1024}, 1);
        add_tensor(file, layer_name(i, "post_attention_norm", "weight"), {1024}, 1);
        if (c.recurrent_layers[i]) {
            add_tensor(file, layer_name(i, "attn_qkv_gate", "weight"), {1024, 8192}, 12);
            add_tensor(file, layer_name(i, "ssm_conv1d", "weight"), {4, 6144}, 1);
            add_tensor(file, layer_name(i, "ssm_dt", "bias"), {16}, 0);
            add_tensor(file, layer_name(i, "ssm_a", ""), {16}, 0);
            add_tensor(file, layer_name(i, "ssm_beta_alpha", "weight"), {1024, 32}, 12);
            add_tensor(file, layer_name(i, "ssm_norm", "weight"), {128}, 1);
            add_tensor(file, layer_name(i, "ssm_out", "weight"), {2048, 1024}, 12);
        } else {
            add_tensor(file, layer_name(i, "attn_qkv", "weight"), {1024, 5120}, 12);
            add_tensor(file, layer_name(i, "attn_q_norm", "weight"), {256}, 1);
            add_tensor(file, layer_name(i, "attn_k_norm", "weight"), {256}, 1);
            add_tensor(file, layer_name(i, "attn_output", "weight"), {2048, 1024}, 12);
        }
        add_tensor(file, layer_name(i, "ffn_gate", "weight"), {1024, 3584}, 12);
        add_tensor(file, layer_name(i, "ffn_up", "weight"), {1024, 3584}, 12);
        add_tensor(file, layer_name(i, "ffn_down", "weight"), {3584, 1024}, 12);
    }
    return file;
}

inference::GGUFFile make_split_fixture() {
    auto file = make_fused_fixture();
    // Replace the first recurrent layer's fused projections with separate
    // QKV, gate, beta and alpha tensors.
    auto remove = [&](const std::string& name) {
        std::erase_if(file.tensors, [&](const auto& t) { return t.name == name; });
    };
    remove("blk.0.attn_qkv_gate.weight");
    remove("blk.0.ssm_beta_alpha.weight");
    add_tensor(file, "blk.0.attn_qkv.weight", {1024, 6144}, 12);
    add_tensor(file, "blk.0.attn_gate.weight", {1024, 2048}, 12);
    add_tensor(file, "blk.0.ssm_beta.weight", {1024, 16}, 1);
    add_tensor(file, "blk.0.ssm_alpha.weight", {1024, 16}, 1);

    remove("blk.3.attn_qkv.weight");
    add_tensor(file, "blk.3.attn_q.weight", {1024, 4096}, 12);
    add_tensor(file, "blk.3.attn_k.weight", {1024, 512}, 12);
    add_tensor(file, "blk.3.attn_v.weight", {1024, 512}, 12);
    return file;
}

inference::Qwen35Config mtp_target_config() {
    auto c = target_config();
    c.total_block_count = 25;
    c.nextn_predict_layers = 1;
    return c;
}

inference::GGUFFile make_mtp_fixture() {
    auto file = make_fused_fixture();
    const auto add_mtp = [&](const std::string& name,
                             std::vector<std::uint64_t> shape) {
        add_tensor(file, name, std::move(shape), 1);
    };
    const std::string block = "blk.24.";
    add_mtp(block + "attn_norm.weight", {1024});
    add_mtp(block + "post_attention_norm.weight", {1024});
    add_mtp(block + "attn_q.weight", {1024, 4096});
    add_mtp(block + "attn_k.weight", {1024, 512});
    add_mtp(block + "attn_v.weight", {1024, 512});
    add_mtp(block + "attn_q_norm.weight", {256});
    add_mtp(block + "attn_k_norm.weight", {256});
    add_mtp(block + "attn_output.weight", {2048, 1024});
    add_mtp(block + "ffn_gate.weight", {1024, 3584});
    add_mtp(block + "ffn_up.weight", {1024, 3584});
    add_mtp(block + "ffn_down.weight", {3584, 1024});
    add_mtp(block + "nextn.eh_proj.weight", {2048, 1024});
    add_mtp(block + "nextn.enorm.weight", {1024});
    add_mtp(block + "nextn.hnorm.weight", {1024});
    // MTP embedding, shared head and shared norm are optional.
    return file;
}

void test_accepts_complete_optional_mtp_block() {
    auto file = make_mtp_fixture();
    const auto result = inference::Qwen35TensorSchema::validate(
        file, mtp_target_config());
    require(result.ok(), result.errors.empty() ? "MTP schema passes" : result.errors.front());
    require(result.mtp_available, "complete MTP block is exposed as available");
}

void test_mtp_weights_are_optional_but_partial_blocks_fail_closed() {
    auto file = make_fused_fixture();
    const auto absent = inference::Qwen35TensorSchema::validate(
        file, mtp_target_config());
    require(absent.ok(), absent.errors.empty() ? "trunk remains loadable" : absent.errors.front());
    require(!absent.mtp_available, "missing optional MTP block disables speculation");

    file = make_mtp_fixture();
    std::erase_if(file.tensors, [](const auto& tensor) {
        return tensor.name == "blk.24.nextn.eh_proj.weight";
    });
    const auto partial = inference::Qwen35TensorSchema::validate(
        file, mtp_target_config());
    require(!partial.ok(), "partial MTP block must fail model schema validation");
    require(!partial.mtp_available, "partial MTP block must never be marked usable");
}

void test_mtp_rejects_wrong_projection_shape() {
    auto file = make_mtp_fixture();
    for (auto& tensor : file.tensors) {
        if (tensor.name == "blk.24.nextn.eh_proj.weight") {
            tensor.dimensions = {1024, 1024};
            break;
        }
    }
    const auto result = inference::Qwen35TensorSchema::validate(
        file, mtp_target_config());
    require(!result.ok(), "MTP 2H-to-H projection shape is enforced");
}

void test_accepts_fused_qwen35_trunk_and_tied_output() {
    auto file = make_fused_fixture();
    const auto result = inference::Qwen35TensorSchema::validate(file, target_config());
    require(result.ok(), result.errors.empty() ? "schema passes" : result.errors.front());
    require(result.warnings.size() == 1, "tied output projection warning");
}

void test_accepts_split_projection_variants() {
    auto file = make_split_fixture();
    const auto result = inference::Qwen35TensorSchema::validate(file, target_config());
    require(result.ok(), result.errors.empty() ? "split schema passes" : result.errors.front());
}

void test_rejects_missing_tensor_wrong_shape_and_unsupported_decoder() {
    auto file = make_fused_fixture();
    file.tensors.erase(std::remove_if(file.tensors.begin(), file.tensors.end(),
        [](const auto& tensor) { return tensor.name == "blk.0.ssm_out.weight"; }),
        file.tensors.end());
    auto result = inference::Qwen35TensorSchema::validate(file, target_config());
    require(!result.ok(), "missing recurrent output projection is rejected");

    file = make_fused_fixture();
    for (auto& tensor : file.tensors) {
        if (tensor.name == "blk.3.attn_output.weight") {
            tensor.dimensions = {1024, 2048};
            break;
        }
    }
    result = inference::Qwen35TensorSchema::validate(file, target_config());
    require(!result.ok(), "wrong attention output shape is rejected");

    file = make_fused_fixture();
    for (auto& tensor : file.tensors) {
        if (tensor.name == "blk.0.attn_qkv_gate.weight") {
            tensor.ggml_type = 11; // Q3_K: parsed, but no CPU decoder yet.
            break;
        }
    }
    result = inference::Qwen35TensorSchema::validate(file, target_config());
    require(!result.ok(), "known but unsupported quantization is rejected for CPU execution");
}

} // namespace

int main() {
    try {
        test_accepts_fused_qwen35_trunk_and_tied_output();
        test_accepts_split_projection_variants();
        test_rejects_missing_tensor_wrong_shape_and_unsupported_decoder();
        test_accepts_complete_optional_mtp_block();
        test_mtp_weights_are_optional_but_partial_blocks_fail_closed();
        test_mtp_rejects_wrong_projection_shape();
        std::cout << "All Qwen3.5 tensor schema tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen3.5 tensor schema test failure: " << error.what() << '\n';
        return 1;
    }
}
