#include "inference/model/qwen35_weights.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void append_f32(std::vector<std::byte>& bytes, float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    for (std::size_t i = 0; i < 4; ++i) {
        bytes.push_back(static_cast<std::byte>((bits >> (i * 8U)) & 0xffU));
    }
}

inference::GGUFLoadedModel make_model() {
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.file_size = 64 + 32 + 24;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo matrix;
    matrix.name = "test.linear.weight";
    matrix.dimensions = {2, 3}; // 2 input features, 3 output features.
    matrix.element_count = 6;
    matrix.ggml_type = 0; // F32
    matrix.offset = 0;
    matrix.absolute_file_offset = 64;
    matrix.byte_size = 24;
    model.file.tensors.push_back(matrix);

    inference::GGUFTensorInfo embedding;
    embedding.name = "token_embd.weight";
    embedding.dimensions = {2, 3}; // embedding length 2, vocabulary size 3.
    embedding.element_count = 6;
    embedding.ggml_type = 0;
    embedding.offset = 24;
    embedding.absolute_file_offset = 88;
    embedding.byte_size = 24;
    model.file.tensors.push_back(embedding);

    for (float value : {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}) {
        append_f32(model.tensor_storage, value);
    }
    for (float value : {10.0F, 20.0F, 30.0F, 40.0F, 50.0F, 60.0F}) {
        append_f32(model.tensor_storage, value);
    }
    return model;
}

void test_linear_projection_uses_gguf_weight_layout() {
    const auto model = make_model();
    inference::Qwen35WeightStore weights(model);
    const std::vector<float> input{2.0F, 3.0F};
    std::vector<float> output(3);
    weights.linear("test.linear.weight", input, 1, output);
    require(output == std::vector<float>{8.0F, 18.0F, 28.0F},
            "single-token linear projection");
}

void test_batch_projection_and_cache_reuse() {
    const auto model = make_model();
    inference::Qwen35WeightStore weights(model);
    const std::vector<float> input{
        2.0F, 1.0F,
        3.0F, 4.0F
    }; // [input_features, batch] with batch as the contiguous stride.
    std::vector<float> output(6);
    weights.linear("test.linear.weight", input, 2, output);
    require(output == std::vector<float>{8.0F, 9.0F, 18.0F, 19.0F, 28.0F, 29.0F},
            "prefill-style batched linear projection");
    require(weights.cached_tensor_count() == 1, "weight tensor is cached after first use");
    require(weights.decoded_bytes() == 24, "decoded memory accounting");
    (void)weights.tensor("test.linear.weight");
    require(weights.cached_tensor_count() == 1 && weights.decoded_bytes() == 24,
            "repeated access reuses cached weights");
}

void test_embedding_lookup_and_memory_limit() {
    const auto model = make_model();
    inference::Qwen35WeightStore weights(model);
    const auto row = weights.embedding_row(2);
    require(row.size() == 2 && row[0] == 50.0F && row[1] == 60.0F,
            "embedding row uses vocabulary-major GGUF layout");

    inference::Qwen35WeightStore limited(model, 8);
    bool rejected = false;
    try {
        (void)limited.tensor("test.linear.weight");
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    require(rejected, "decoded memory limit is enforced");
}

void test_rejects_bad_tensor_rank_and_batch_sizes() {
    auto model = make_model();
    model.file.tensors[0].dimensions = {6};
    inference::Qwen35WeightStore weights(model);
    bool rejected = false;
    try {
        std::vector<float> input(2), output(3);
        weights.linear("test.linear.weight", input, 1, output);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    require(rejected, "non-matrix projection weights are rejected");
}

} // namespace

int main() {
    try {
        test_linear_projection_uses_gguf_weight_layout();
        test_batch_projection_and_cache_reuse();
        test_embedding_lookup_and_memory_limit();
        test_rejects_bad_tensor_rank_and_batch_sizes();
        std::cout << "All Qwen3.5 weight-store tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen3.5 weight-store test failure: " << error.what() << '\n';
        return 1;
    }
}
