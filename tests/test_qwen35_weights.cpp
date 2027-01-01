#include "inference/model/qwen35_weights.hpp"
#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/q6k_matvec_avx2.hpp"
#include "inference/cpu/qwen35_recurrent.hpp"
#include "inference/cpu/operators_f32.hpp"
#include "inference/model/dequantize.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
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

void put_u16(std::vector<std::byte>& bytes, std::size_t offset, std::uint16_t value) {
    bytes[offset] = static_cast<std::byte>(value & 0xffU);
    bytes[offset + 1] = static_cast<std::byte>((value >> 8U) & 0xffU);
}

void append_q4k_row(std::vector<std::byte>& storage, std::uint8_t packed_quant) {
    std::vector<std::byte> block(144, std::byte{0});
    put_u16(block, 0, 0x3c00U); // d = 1
    for (std::size_t i = 0; i < 4; ++i) block[4 + i] = std::byte{1};
    for (std::size_t i = 0; i < 4; ++i) block[8 + i] = std::byte{1};
    // Q4_K scale indices 4..7 store their low six bits in bytes 12..15.
    for (std::size_t i = 0; i < 4; ++i) block[12 + i] = std::byte{1};
    for (std::size_t i = 0; i < 128; ++i) block[16 + i] = static_cast<std::byte>(packed_quant);
    storage.insert(storage.end(), block.begin(), block.end());
}

inference::GGUFLoadedModel make_q4k_model() {
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo linear;
    linear.name = "test.q4.weight";
    linear.dimensions = {256, 2};
    linear.element_count = 512;
    linear.ggml_type = 12;
    linear.offset = 0;
    linear.absolute_file_offset = 64;
    linear.byte_size = 288;
    model.file.tensors.push_back(linear);

    inference::GGUFTensorInfo embedding;
    embedding.name = "token_embd.weight";
    embedding.dimensions = {256, 2};
    embedding.element_count = 512;
    embedding.ggml_type = 12;
    embedding.offset = 288;
    embedding.absolute_file_offset = 352;
    embedding.byte_size = 288;
    model.file.tensors.push_back(embedding);

    append_q4k_row(model.tensor_storage, 0x21);
    append_q4k_row(model.tensor_storage, 0x43);
    append_q4k_row(model.tensor_storage, 0x21);
    append_q4k_row(model.tensor_storage, 0x43);
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();
    return model;
}

void append_q4k_superblock(std::vector<std::byte>& storage, std::uint8_t seed) {
    std::vector<std::byte> block(144, std::byte{0});
    put_u16(block, 0, 0x3c00U); // d = 1
    put_u16(block, 2, 0x3800U); // dmin = 0.5
    for (std::size_t i = 0; i < 4; ++i) {
        block[4 + i] = std::byte{1};    // scale indices 0..3
        block[8 + i] = std::byte{2};    // minimum indices 0..3
        block[12 + i] = std::byte{0x21}; // packed scale/minimum indices 4..7
    }
    for (std::size_t i = 0; i < 128; ++i) {
        block[16 + i] = static_cast<std::byte>((i * 37U + seed * 19U) & 0xffU);
    }
    storage.insert(storage.end(), block.begin(), block.end());
}

inference::GGUFLoadedModel make_q4k_multiblock_model() {
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q4.multiblock.weight";
    weight.dimensions = {512, 2};
    weight.element_count = 1024;
    weight.ggml_type = 12;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = 576;
    model.file.tensors.push_back(weight);

    for (std::uint8_t row = 0; row < 2; ++row) {
        append_q4k_superblock(model.tensor_storage, static_cast<std::uint8_t>(row + 3U));
        append_q4k_superblock(model.tensor_storage, static_cast<std::uint8_t>(row + 9U));
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();
    return model;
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


void append_q6k_row(std::vector<std::byte>& storage, std::uint8_t seed) {
    std::vector<std::byte> block(210, std::byte{0});
    for (std::size_t i = 0; i < 128; ++i) {
        block[i] = static_cast<std::byte>((i * 19U + seed * 7U) & 0xffU);
    }
    for (std::size_t i = 128; i < 192; ++i) {
        block[i] = static_cast<std::byte>((i * 11U + seed * 3U) & 0xffU);
    }
    for (std::size_t i = 192; i < 208; ++i) {
        const auto signed_scale = static_cast<std::int8_t>(
            static_cast<int>((i + seed) % 7U) - 3);
        block[i] = static_cast<std::byte>(static_cast<std::uint8_t>(signed_scale));
    }
    put_u16(block, 208, 0x3c00U); // d = 1
    storage.insert(storage.end(), block.begin(), block.end());
}

inference::GGUFLoadedModel make_q6k_model() {
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q6.weight";
    weight.dimensions = {256, 2};
    weight.element_count = 512;
    weight.ggml_type = 14;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = 420;
    model.file.tensors.push_back(weight);

    append_q6k_row(model.tensor_storage, 3);
    append_q6k_row(model.tensor_storage, 5);
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();
    return model;
}

inference::GGUFLoadedModel make_q6k_r4_model() {
    constexpr std::size_t columns = 512U;
    constexpr std::size_t rows = 8U;
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64U;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q6.r4.weight";
    weight.dimensions = {columns, rows};
    weight.element_count = columns * rows;
    weight.ggml_type = 14U;
    weight.offset = 0U;
    weight.absolute_file_offset = model.file.tensor_data_offset;
    weight.byte_size = rows * (columns / 256U) * 210U;
    model.file.tensors.push_back(weight);

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t block = 0; block < columns / 256U; ++block) {
            append_q6k_row(
                model.tensor_storage,
                static_cast<std::uint8_t>(3U + row * 7U + block * 13U));
        }
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();
    return model;
}


void append_q8_0_row_for_columns(
    std::vector<std::byte>& storage, std::uint8_t seed, std::size_t columns) {
    if (columns == 0 || columns % 32U != 0U) {
        throw std::runtime_error("Q8_0 test row columns must be a positive multiple of 32.");
    }
    for (std::size_t block = 0; block < columns / 32U; ++block) {
        std::vector<std::byte> packed(34, std::byte{0});
        put_u16(packed, 0, 0x3c00U); // d = 1
        for (std::size_t i = 0; i < 32; ++i) {
            const auto signed_quant = static_cast<std::int8_t>(
                i == 0U && block == 0U
                    ? -128
                    : static_cast<int>((i * 13U + block * 7U + seed) % 255U) - 127);
            packed[2 + i] = static_cast<std::byte>(static_cast<std::uint8_t>(signed_quant));
        }
        storage.insert(storage.end(), packed.begin(), packed.end());
    }
}

void append_q8_0_row(std::vector<std::byte>& storage, std::uint8_t seed) {
    for (std::size_t block = 0; block < 8; ++block) {
        std::vector<std::byte> packed(34, std::byte{0});
        put_u16(packed, 0, 0x3c00U); // d = 1
        for (std::size_t i = 0; i < 32; ++i) {
            const auto signed_quant = static_cast<std::int8_t>(
                i == 0U && block == 0U
                    ? -128
                    : static_cast<int>((i * 13U + block * 7U + seed) % 255U) - 127);
            packed[2 + i] = static_cast<std::byte>(static_cast<std::uint8_t>(signed_quant));
        }
        storage.insert(storage.end(), packed.begin(), packed.end());
    }
}

inference::GGUFLoadedModel make_q8_0_model() {
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q8.weight";
    weight.dimensions = {256, 2};
    weight.element_count = 512;
    weight.ggml_type = 8;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = 544;
    model.file.tensors.push_back(weight);

    append_q8_0_row(model.tensor_storage, 3);
    append_q8_0_row(model.tensor_storage, 9);
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();
    return model;
}


void append_q4_0_row(std::vector<std::byte>& storage, std::uint8_t seed,
                    std::size_t columns = 256U) {
    if (columns == 0U || columns % 32U != 0U) {
        throw std::runtime_error("Q4_0 test row columns must be a positive multiple of 32.");
    }
    for (std::size_t block = 0; block < columns / 32U; ++block) {
        std::vector<std::byte> packed(18U, std::byte{0});
        put_u16(packed, 0U, 0x3c00U); // d = 1
        for (std::size_t i = 0; i < 16U; ++i) {
            const auto low = static_cast<std::uint8_t>((i * 7U + seed + block * 3U) & 0x0fU);
            const auto high = static_cast<std::uint8_t>((i * 11U + seed * 3U + block * 5U) & 0x0fU);
            packed[2U + i] = static_cast<std::byte>(
                static_cast<std::uint8_t>((high << 4U) | low));
        }
        storage.insert(storage.end(), packed.begin(), packed.end());
    }
}

inference::GGUFLoadedModel make_q4_0_model() {
    constexpr std::size_t columns = 256U;
    constexpr std::size_t rows = 3U;
    constexpr std::size_t row_bytes = (columns / 32U) * 18U;
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64U;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q4_0.weight";
    weight.dimensions = {columns, rows};
    weight.element_count = columns * rows;
    weight.ggml_type = 2U;
    weight.offset = 0U;
    weight.absolute_file_offset = 64U;
    weight.byte_size = rows * row_bytes;
    model.file.tensors.push_back(weight);

    inference::GGUFTensorInfo embedding;
    embedding.name = "token_embd.weight";
    embedding.dimensions = {columns, rows};
    embedding.element_count = columns * rows;
    embedding.ggml_type = 2U;
    embedding.offset = rows * row_bytes;
    embedding.absolute_file_offset = 64U + rows * row_bytes;
    embedding.byte_size = rows * row_bytes;
    model.file.tensors.push_back(embedding);

    for (std::size_t row = 0; row < rows; ++row) {
        append_q4_0_row(model.tensor_storage, static_cast<std::uint8_t>(row * 5U + 3U));
    }
    for (std::size_t row = 0; row < rows; ++row) {
        append_q4_0_row(model.tensor_storage, static_cast<std::uint8_t>(row * 9U + 7U));
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();
    return model;
}

void test_q4_0_projection_and_embedding_avoid_fp32_model_cache() {
    constexpr std::size_t columns = 256U;
    constexpr std::size_t rows = 3U;
    constexpr std::size_t row_bytes = (columns / 32U) * 18U;
    constexpr std::size_t batch_size = 5U;
    const auto model = make_q4_0_model();
    inference::Qwen35WeightStore weights(model);
    const auto weight_payload = model.tensor_payload(model.file.tensors[0]);

    std::vector<float> input(columns);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        input[feature] = static_cast<float>(
            static_cast<int>((feature * 13U + 17U) % 101U) - 50) / 67.0F;
    }
    std::vector<float> output(rows);
    weights.linear("test.q4_0.weight", input, 1U, output);
    std::vector<float> decoded(columns);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            2U, weight_payload.subspan(row * row_bytes, row_bytes), decoded);
        float expected = 0.0F;
        float absolute_dot_bound = 0.0F;
        for (std::size_t feature = 0; feature < columns; ++feature) {
            const float product = decoded[feature] * input[feature];
            expected += product;
            absolute_dot_bound += std::abs(product);
        }
        require(std::abs(output[row] - expected) <= 0.02F * absolute_dot_bound + 0.01F,
                "Q4_0 single-token AVX2 projection matches its decoded reference");
    }

    std::vector<float> batched_input(columns * batch_size);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const int pattern = static_cast<int>((feature * 7U + token * 13U) % 101U) - 50;
            batched_input[feature * batch_size + token] = static_cast<float>(pattern) / 67.0F;
        }
    }
    std::vector<float> batched_output(rows * batch_size);
    weights.linear("test.q4_0.weight", batched_input, batch_size, batched_output);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            2U, weight_payload.subspan(row * row_bytes, row_bytes), decoded);
        for (std::size_t token = 0; token < batch_size; ++token) {
            float expected = 0.0F;
            float absolute_dot_bound = 0.0F;
            for (std::size_t feature = 0; feature < columns; ++feature) {
                const float product = decoded[feature]
                    * batched_input[feature * batch_size + token];
                expected += product;
                absolute_dot_bound += std::abs(product);
            }
            require(std::abs(batched_output[row * batch_size + token] - expected)
                        <= 0.02F * absolute_dot_bound + 0.01F,
                    "Q4_0 batched prefill projection matches its decoded reference");
        }
    }

    const auto embedding_payload = model.tensor_payload(model.file.tensors[1]);
    std::vector<float> expected_embedding(columns);
    inference::dequantize_ggml_to_f32(
        2U, embedding_payload.subspan(row_bytes, row_bytes), expected_embedding);
    const auto embedding = weights.embedding_row("token_embd.weight", 1U);
    require(embedding.size() == columns, "Q4_0 embedding lookup returns one complete row");
    for (std::size_t feature = 0; feature < columns; ++feature) {
        require(embedding[feature] == expected_embedding[feature],
                "Q4_0 embedding lookup decodes the requested compressed row");
    }

    const std::array<std::uint32_t, 3> token_ids{2U, 0U, 1U};
    std::vector<float> embedding_batch(columns * token_ids.size());
    weights.embedding_rows("token_embd.weight", token_ids, embedding_batch);
    std::vector<float> expected_row(columns);
    for (std::size_t token = 0; token < token_ids.size(); ++token) {
        inference::dequantize_ggml_to_f32(
            2U,
            embedding_payload.subspan(token_ids[token] * row_bytes, row_bytes),
            expected_row);
        for (std::size_t feature = 0; feature < columns; ++feature) {
            require(embedding_batch[feature * token_ids.size() + token] == expected_row[feature],
                    "Q4_0 batched embedding gather matches direct row decoding");
        }
    }
    require(weights.cached_tensor_count() == 0U && weights.decoded_bytes() == 0U,
            "Q4_0 projections and embeddings keep the source matrix compressed");
}

void test_q8_0_batched_parallel_integer_dot_matches_reference() {
    constexpr std::size_t rows = 1024U;
    constexpr std::size_t columns = 4096U;
    constexpr std::size_t batch_size = 9U; // Two four-token register tiles plus a tail
    constexpr std::size_t row_bytes = (columns / 32U) * 34U;

    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q8.batched.weight";
    weight.dimensions = {columns, rows};
    weight.element_count = columns * rows;
    weight.ggml_type = 8;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = rows * row_bytes;
    model.file.tensors.push_back(weight);

    for (std::size_t row = 0; row < rows; ++row) {
        append_q8_0_row_for_columns(
            model.tensor_storage, static_cast<std::uint8_t>(row * 19U + 7U), columns);
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(columns * batch_size);
    std::uint32_t random = 0xabcdef01U;
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            random = random * 1664525U + 1013904223U;
            const auto signed_value =
                static_cast<std::int32_t>((random >> 8U) & 0xffffU) - 32768;
            input[feature * batch_size + token] =
                static_cast<float>(signed_value) / 32768.0F;
        }
    }

    std::vector<float> output(rows * batch_size);
    weights.linear("test.q8.batched.weight", input, batch_size, output);
    const auto payload = model.tensor_payload(model.file.tensors.front());
    std::vector<float> decoded(columns);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            8U, payload.subspan(row * row_bytes, row_bytes), decoded);
        for (std::size_t token = 0; token < batch_size; ++token) {
            float expected = 0.0F;
            float absolute_dot_bound = 0.0F;
            for (std::size_t feature = 0; feature < columns; ++feature) {
                const float product = decoded[feature] * input[feature * batch_size + token];
                expected += product;
                absolute_dot_bound += std::abs(product);
            }
            const float allowed_error = 0.012F * absolute_dot_bound + 0.01F;
            require(std::abs(output[row * batch_size + token] - expected) <= allowed_error,
                    "parallel batched Q8_0 integer dot matches decoded reference within quantization error");
        }
    }
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "parallel batched Q8_0 integer-dot projection keeps weights quantized");
}

void test_q8_0_parallel_q8_activation_integer_dot_matches_reference() {
    constexpr std::size_t rows = 1024U;
    constexpr std::size_t columns = 4096U;
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q8.parallel.weight";
    weight.dimensions = {columns, rows};
    weight.element_count = columns * rows;
    weight.ggml_type = 8;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = rows * (columns / 32U) * 34U;
    model.file.tensors.push_back(weight);

    for (std::size_t row = 0; row < rows; ++row) {
        append_q8_0_row_for_columns(
            model.tensor_storage, static_cast<std::uint8_t>(row * 17U + 3U), columns);
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(columns);
    std::uint32_t random = 0x31415926U;
    for (float& value : input) {
        random = random * 1664525U + 1013904223U;
        const auto signed_value = static_cast<std::int32_t>((random >> 8U) & 0xffffU) - 32768;
        value = static_cast<float>(signed_value) / 32768.0F;
    }

    std::vector<float> output(rows);
    weights.linear("test.q8.parallel.weight", input, 1, output);
    const auto payload = model.tensor_payload(model.file.tensors.front());
    std::vector<float> decoded(columns);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            8U,
            payload.subspan(row * (columns / 32U) * 34U, (columns / 32U) * 34U),
            decoded);
        float expected = 0.0F;
        float absolute_dot_bound = 0.0F;
        for (std::size_t feature = 0; feature < columns; ++feature) {
            const float product = decoded[feature] * input[feature];
            expected += product;
            absolute_dot_bound += std::abs(product);
        }
        const float allowed_error = 0.012F * absolute_dot_bound + 0.01F;
        require(std::abs(output[row] - expected) <= allowed_error,
                "parallel Q8_0 integer dot matches decoded reference within activation quantization error");
    }
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "parallel Q8_0 integer-dot projection keeps weights quantized");
}

void test_q8_0_direct_matvec_matches_decoder_and_stays_quantized() {
    const auto model = make_q8_0_model();
    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(256);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 19U) - 9) / 13.0F;
    }

    std::vector<float> output(2);
    weights.linear("test.q8.weight", input, 1, output);
    std::vector<float> scalar_output(2);
    inference::ggml_q8_0_matvec_f32(
        model.tensor_payload(model.file.tensors.front()), 2, 256, input, scalar_output);

    std::vector<float> expected_output(2);
    std::vector<float> absolute_dot_bounds(2);
    for (std::size_t row = 0; row < 2; ++row) {
        std::vector<float> decoded(256);
        const auto row_payload = model.tensor_payload(model.file.tensors.front())
            .subspan(row * 272U, 272U);
        inference::dequantize_ggml_to_f32(8, row_payload, decoded);
        for (std::size_t i = 0; i < 256; ++i) expected_output[row] += decoded[i] * input[i];
        for (std::size_t i = 0; i < 256; ++i) {
            absolute_dot_bounds[row] += std::abs(decoded[i] * input[i]);
        }
        require(std::abs(output[row] - expected_output[row])
                    <= 0.012F * absolute_dot_bounds[row] + 0.01F,
                "Q8_0 Q8 activation integer-dot projection stays within quantization error");
        require(std::abs(scalar_output[row] - expected_output[row]) < 2e-3F,
                "Q8_0 portable scalar matrix-vector projection matches reference decoder");
    }
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "Q8_0 decode projection does not materialize a full FP32 tensor");

    std::vector<float> batched_input(256 * 2);
    for (std::size_t i = 0; i < 256; ++i) {
        batched_input[i * 2] = input[i];
        batched_input[i * 2 + 1] = input[i] * 0.5F;
    }
    std::vector<float> batched_output(2 * 2);
    weights.linear("test.q8.weight", batched_input, 2, batched_output);
    std::vector<float> half_input = input;
    for (float& value : half_input) value *= 0.5F;
    std::vector<float> expected_half(2);
    inference::ggml_q8_0_matvec_f32(
        model.tensor_payload(model.file.tensors.front()), 2, 256, half_input, expected_half);
    for (std::size_t row = 0; row < 2; ++row) {
        require(std::abs(batched_output[row * 2] - expected_output[row])
                    <= 0.012F * absolute_dot_bounds[row] + 0.01F
                    && std::abs(batched_output[row * 2 + 1] - expected_half[row])
                    <= 0.006F * absolute_dot_bounds[row] + 0.01F,
                "Q8_0 batched integer-dot projection matches scalar reference within activation quantization error");
    }
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "Q8_0 batched prefill uses bounded tiles without retaining full FP32 weights");
}


void append_q5k_row(std::vector<std::byte>& storage, std::uint8_t seed) {
    std::vector<std::byte> block(176, std::byte{0});
    put_u16(block, 0, 0x3c00U); // d = 1
    put_u16(block, 2, 0x0000U); // dmin = 0
    for (std::size_t i = 0; i < 4; ++i) block[4 + i] = std::byte{1};
    for (std::size_t i = 0; i < 4; ++i) block[8 + i] = std::byte{0};
    for (std::size_t i = 0; i < 4; ++i) block[12 + i] = std::byte{1};
    for (std::size_t i = 0; i < 32; ++i) {
        block[16 + i] = static_cast<std::byte>((i * 17U + seed * 13U) & 0xffU);
    }
    for (std::size_t i = 0; i < 128; ++i) {
        block[48 + i] = static_cast<std::byte>((i * 29U + seed * 7U) & 0xffU);
    }
    storage.insert(storage.end(), block.begin(), block.end());
}

inference::GGUFLoadedModel make_q5k_model() {
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q5.weight";
    weight.dimensions = {256, 2};
    weight.element_count = 512;
    weight.ggml_type = 13;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = 352;
    model.file.tensors.push_back(weight);

    append_q5k_row(model.tensor_storage, 3);
    append_q5k_row(model.tensor_storage, 9);
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();
    return model;
}

void test_q5k_parallel_q8_activation_integer_dot_matches_reference() {
    constexpr std::size_t rows = 1024U;
    constexpr std::size_t columns = 4096U;
    constexpr std::size_t batch_size = 5U; // four-token transpose group plus one-token tail
    constexpr std::size_t blocks_per_row = columns / 256U;
    constexpr std::size_t row_bytes = blocks_per_row * 176U;

    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q5.parallel.weight";
    weight.dimensions = {columns, rows};
    weight.element_count = columns * rows;
    weight.ggml_type = 13;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = rows * row_bytes;
    model.file.tensors.push_back(weight);

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            append_q5k_row(
                model.tensor_storage,
                static_cast<std::uint8_t>((row * 11U + block * 17U + 5U) & 0xffU));
        }
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(columns * batch_size);
    std::uint32_t random = 0x16180339U;
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            random = random * 1664525U + 1013904223U;
            const auto signed_value =
                static_cast<std::int32_t>((random >> 8U) & 0xffffU) - 32768;
            input[feature * batch_size + token] =
                static_cast<float>(signed_value) / 32768.0F;
        }
    }

    std::vector<float> output(rows * batch_size);
    weights.linear("test.q5.parallel.weight", input, batch_size, output);
    const auto payload = model.tensor_payload(model.file.tensors.front());
    std::vector<float> decoded(columns);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            13U, payload.subspan(row * row_bytes, row_bytes), decoded);
        for (std::size_t token = 0; token < batch_size; ++token) {
            float expected = 0.0F;
            float absolute_dot_bound = 0.0F;
            for (std::size_t feature = 0; feature < columns; ++feature) {
                const float product =
                    decoded[feature] * input[feature * batch_size + token];
                expected += product;
                absolute_dot_bound += std::abs(product);
            }
            const float allowed_error = 0.012F * absolute_dot_bound + 0.01F;
            require(std::abs(output[row * batch_size + token] - expected) <= allowed_error,
                    "parallel multi-block Q5_K Q8_K integer dot matches decoded reference within quantization error");
        }
    }
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "parallel Q5_K integer-dot projection keeps the quantized weights compressed");
}

void test_q5k_direct_matvec_matches_decoder_and_stays_quantized() {
    const auto model = make_q5k_model();
    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(256);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 23U) - 11) / 17.0F;
    }

    std::vector<float> output(2);
    weights.linear("test.q5.weight", input, 1, output);
    std::vector<float> scalar_output(2);
    inference::ggml_q5_k_matvec_f32(
        model.tensor_payload(model.file.tensors.front()), 2, 256, input, scalar_output);

    std::vector<float> expected(2);
    std::vector<float> absolute_dot_bounds(2);
    std::vector<float> absolute_half_dot_bounds(2);
    for (std::size_t row = 0; row < 2; ++row) {
        std::vector<float> decoded(256);
        const auto row_payload = model.tensor_payload(model.file.tensors.front())
            .subspan(row * 176U, 176U);
        inference::dequantize_ggml_to_f32(13, row_payload, decoded);
        for (std::size_t i = 0; i < 256; ++i) expected[row] += decoded[i] * input[i];
        for (std::size_t i = 0; i < 256; ++i) {
            absolute_dot_bounds[row] += std::abs(decoded[i] * input[i]);
        }
        absolute_half_dot_bounds[row] = 0.5F * absolute_dot_bounds[row];
        require(std::abs(output[row] - expected[row])
                    <= 0.012F * absolute_dot_bounds[row] + 0.01F,
                "Q5_K Q8_K integer-dot projection stays within quantization error");
        require(std::abs(scalar_output[row] - expected[row]) < 2e-3F,
                "portable scalar Q5_K matrix-vector projection matches reference decoder");
    }

    std::vector<float> half_input = input;
    for (float& value : half_input) value *= 0.5F;
    std::vector<float> expected_half(2);
    inference::ggml_q5_k_matvec_f32(
        model.tensor_payload(model.file.tensors.front()), 2, 256, half_input, expected_half);
    std::vector<float> batched_input(256 * 2);
    for (std::size_t i = 0; i < 256; ++i) {
        batched_input[i * 2] = input[i];
        batched_input[i * 2 + 1] = half_input[i];
    }
    std::vector<float> batched_output(2 * 2);
    weights.linear("test.q5.weight", batched_input, 2, batched_output);
    for (std::size_t row = 0; row < 2; ++row) {
        require(std::abs(batched_output[row * 2] - expected[row])
                    <= 0.012F * absolute_dot_bounds[row] + 0.01F
                    && std::abs(batched_output[row * 2 + 1] - expected_half[row])
                    <= 0.012F * absolute_half_dot_bounds[row] + 0.01F,
                "Q5_K batched Q8_K integer-dot projection matches the scalar reference within quantization error");
    }
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "Q5_K projection does not materialize a full FP32 tensor");
}

void test_q6k_direct_matvec_matches_decoder() {
    const auto model = make_q6k_model();
    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(256);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 23U) - 11) / 17.0F;
    }

    std::vector<float> output(2);
    weights.linear("test.q6.weight", input, 1, output);
    std::vector<float> scalar_output(2);
    inference::ggml_q6_k_matvec_f32(
        model.tensor_payload(model.file.tensors.front()), 2, 256, input, scalar_output);

    for (std::size_t row = 0; row < 2; ++row) {
        std::vector<float> decoded(256);
        const auto payload = model.tensor_payload(model.file.tensors.front())
            .subspan(row * 210U, 210U);
        inference::dequantize_ggml_to_f32(14, payload, decoded);
        float expected = 0.0F;
        float absolute_dot_bound = 0.0F;
        for (std::size_t i = 0; i < 256; ++i) {
            const float product = decoded[i] * input[i];
            expected += product;
            absolute_dot_bound += std::abs(product);
        }
        const float q8_allowed_error = 0.012F * absolute_dot_bound + 0.01F;
        require(std::abs(output[row] - expected) <= q8_allowed_error,
                "Q6_K Q8_K activation projection stays within its quantization error bound");
        require(std::abs(scalar_output[row] - expected) < 2e-2F,
                "portable scalar Q6_K matrix-vector projection matches block decoder");
    }
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "Q6_K projection does not materialize a full FP32 tensor");
}


void test_q6k_r4_decode_matches_dequantized_reference_and_reuses_cache() {
    constexpr std::size_t columns = 512U;
    constexpr std::size_t rows = 8U;
    constexpr std::size_t row_bytes = (columns / 256U) * 210U;
    const auto model = make_q6k_r4_model();
    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(columns);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        input[feature] =
            static_cast<float>(static_cast<int>((feature * 17U + 9U) % 61U) - 30) / 37.0F;
    }

    std::vector<float> output(rows);
    weights.linear("test.q6.r4.weight", input, 1U, output);
    const auto* descriptor = model.find_tensor("test.q6.r4.weight");
    require(descriptor != nullptr, "Q6_K_R4 fixture tensor is present");
    const auto payload = model.tensor_payload(*descriptor);

    const auto capabilities = inference::detect_cpu_capabilities();
    const bool has_r4_isa =
        capabilities.avx2 == inference::FeatureSupport::Supported
        && capabilities.fma == inference::FeatureSupport::Supported
        && capabilities.f16c == inference::FeatureSupport::Supported;
    if (has_r4_isa) {
        require(weights.q6k_interleaved4_cached_bytes() == payload.size(),
                "Q6_K R4 cache stores one same-size interleaved copy");
    } else {
        require(weights.q6k_interleaved4_cached_bytes() == 0U,
                "Q6_K R4 cache is unused without AVX2/FMA/F16C");
    }

    std::vector<float> repeated(rows);
    weights.linear("test.q6.r4.weight", input, 1U, repeated);
    require(repeated == output,
            "Q6_K R4 decode reuses packed weights and returns repeatable logits");
    require(weights.q6k_interleaved4_cached_bytes()
                == (has_r4_isa ? payload.size() : 0U),
            "Q6_K R4 weights are not repacked for every decode token");

    std::vector<float> decoded(256U);
    for (std::size_t row = 0; row < rows; ++row) {
        float expected = 0.0F;
        float absolute_dot_bound = 0.0F;
        for (std::size_t block = 0; block < columns / 256U; ++block) {
            const auto block_payload = payload.subspan(
                row * row_bytes + block * 210U, 210U);
            inference::dequantize_ggml_to_f32(14U, block_payload, decoded);
            for (std::size_t feature = 0; feature < 256U; ++feature) {
                const float product =
                    decoded[feature] * input[block * 256U + feature];
                expected += product;
                absolute_dot_bound += std::abs(product);
            }
        }
        const float allowed_error = 0.012F * absolute_dot_bound + 0.01F;
        require(std::abs(output[row] - expected) <= allowed_error,
                "Q6_K R4 four-row AVX2 projection matches dequantized multi-block reference");
    }
    require(weights.cached_tensor_count() == 0U && weights.decoded_bytes() == 0U,
            "Q6_K R4 decode keeps original quantized model weights compressed");
}


void test_q6k_r4_fused_conv_silu_matches_separate_path() {
    constexpr std::size_t columns = 512U;
    constexpr std::size_t rows = 8U;
    const auto model = make_q6k_r4_model();
    const auto* descriptor = model.find_tensor("test.q6.r4.weight");
    require(descriptor != nullptr, "Q6_K fused-convolution fixture tensor exists");
    const auto payload = model.tensor_payload(*descriptor);

    const auto capabilities = inference::detect_cpu_capabilities();
    if (capabilities.avx2 != inference::FeatureSupport::Supported
        || capabilities.fma != inference::FeatureSupport::Supported
        || capabilities.f16c != inference::FeatureSupport::Supported) {
        return;
    }

    std::vector<float> input(columns);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        input[feature] = static_cast<float>(
            static_cast<int>((feature * 23U + 17U) % 71U) - 35) / 43.0F;
    }
    std::vector<float> kernel_original(rows * 4U);
    std::vector<float> kernel_packed(rows * 4U);
    for (std::size_t channel = 0; channel < rows; ++channel) {
        for (std::size_t tap = 0; tap < 4U; ++tap) {
            const float value = static_cast<float>(
                static_cast<int>(channel * 7U + tap * 5U) - 9) / 53.0F;
            kernel_original[channel * 4U + tap] = value;
            kernel_packed[tap * rows + channel] = value;
        }
    }

    inference::Qwen35WeightStore weights(model);
    std::vector<float> raw_qkv(rows);
    weights.linear("test.q6.r4.weight", input, 1U, raw_qkv);

    inference::Qwen35ConvState separate_state(rows, 4U);
    inference::Qwen35ConvState fused_state(rows, 4U);
    for (std::size_t index = 0; index < separate_state.values.size(); ++index) {
        const float value = static_cast<float>(
            static_cast<int>((index * 11U) % 37U) - 18) / 79.0F;
        separate_state.values[index] = value;
        fused_state.values[index] = value;
    }

    std::vector<float> separate_output(rows);
    inference::qwen35_ssm_conv_step_f32(
        raw_qkv, kernel_original, separate_state, separate_output);
    inference::silu_f32(separate_output, separate_output);

    std::vector<std::byte> repacked(payload.size());
    inference::ggml_q6_k_repack_rows_interleaved4_avx2(
        payload, rows, columns, repacked);
    std::vector<float> fused_output(rows);
    inference::ggml_q6_k_matvec_interleaved4_conv_silu_f32_avx2(
        repacked, rows, columns, input, kernel_packed,
        fused_state.values, fused_output);

    for (std::size_t channel = 0; channel < rows; ++channel) {
        require(std::abs(fused_output[channel] - separate_output[channel]) <= 2.0e-5F,
                "fused Q6_K projection/convolution/SiLU matches separate stages");
    }
    for (std::size_t index = 0; index < fused_state.values.size(); ++index) {
        require(std::abs(fused_state.values[index] - separate_state.values[index]) <= 1.0e-6F,
                "fused Q6_K convolution advances identical raw-token history");
    }
}

void test_q6k_batched_q8_activation_projection_matches_reference() {
    constexpr std::size_t columns = 4096U;
    constexpr std::size_t rows = 1024U;
    // Exercise two paired eight-token tiles and the three-token Q6_K tail.
    constexpr std::size_t batch_size = 19U;
    constexpr std::size_t blocks_per_row = columns / 256U;
    constexpr std::size_t row_bytes = blocks_per_row * 210U;

    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q6.batched.weight";
    weight.dimensions = {columns, rows};
    weight.element_count = columns * rows;
    weight.ggml_type = 14;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = rows * row_bytes;
    model.file.tensors.push_back(weight);

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            append_q6k_row(model.tensor_storage,
                static_cast<std::uint8_t>((row * 7U + block * 11U + 3U) & 0xffU));
        }
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(columns * batch_size);
    std::uint32_t random = 0x91e10da5U;
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            random = random * 1664525U + 1013904223U;
            const auto signed_value =
                static_cast<std::int32_t>((random >> 8U) & 0xffffU) - 32768;
            input[feature * batch_size + token] =
                static_cast<float>(signed_value) / 32768.0F;
        }
    }

    std::vector<float> output(rows * batch_size);
    weights.linear("test.q6.batched.weight", input, batch_size, output);
    const auto payload = model.tensor_payload(model.file.tensors.front());
    std::vector<float> decoded(columns);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            14U, payload.subspan(row * row_bytes, row_bytes), decoded);
        for (std::size_t token = 0; token < batch_size; ++token) {
            float expected = 0.0F;
            float absolute_dot_bound = 0.0F;
            for (std::size_t feature = 0; feature < columns; ++feature) {
                const float product = decoded[feature]
                    * input[feature * batch_size + token];
                expected += product;
                absolute_dot_bound += std::abs(product);
            }
            const float allowed_error = 0.012F * absolute_dot_bound + 0.01F;
            require(std::abs(output[row * batch_size + token] - expected) <= allowed_error,
                    "parallel multi-block Q6_K batched Q8_K projection matches the decoded reference");
        }
    }
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "Q6_K batched prefill retains compressed weights only");
}

void test_q6k_q8_activation_matvec_matches_decoder_for_multi_block_rows() {
    constexpr std::size_t columns = 1024;
    constexpr std::size_t rows = 65;
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q6.multiblock.weight";
    weight.dimensions = {columns, rows};
    weight.element_count = columns * rows;
    weight.ggml_type = 14;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = rows * (columns / 256U) * 210U;
    model.file.tensors.push_back(weight);

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t block = 0; block < columns / 256U; ++block) {
            append_q6k_row(model.tensor_storage,
                static_cast<std::uint8_t>((row * 7U + block * 11U + 3U) & 0xffU));
        }
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(columns);
    std::uint32_t random = 0x12345678U;
    for (float& value : input) {
        random = random * 1664525U + 1013904223U;
        const auto signed_value = static_cast<std::int32_t>((random >> 8U) & 0xffffU) - 32768;
        value = static_cast<float>(signed_value) / 32768.0F;
    }

    std::vector<float> output(rows);
    weights.linear("test.q6.multiblock.weight", input, 1, output);

    const auto payload = model.tensor_payload(model.file.tensors.front());
    std::vector<float> decoded(columns);
    float maximum_error_ratio = 0.0F;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto row_payload = payload.subspan(
            row * (columns / 256U) * 210U, (columns / 256U) * 210U);
        inference::dequantize_ggml_to_f32(14, row_payload, decoded);
        float expected = 0.0F;
        float absolute_dot_bound = 0.0F;
        for (std::size_t i = 0; i < columns; ++i) {
            const float product = decoded[i] * input[i];
            expected += product;
            absolute_dot_bound += std::abs(product);
        }
        const float error = std::abs(output[row] - expected);
        const float allowed = 0.012F * absolute_dot_bound + 0.01F;
        maximum_error_ratio = std::max(maximum_error_ratio, error / allowed);
        require(error <= allowed,
                "Q6_K Q8_K activation dot stays within the quantization error bound");
    }
    require(maximum_error_ratio <= 1.0F,
            "Q6_K Q8_K activation projection has a bounded numerical error");
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "Q6_K Q8_K projection keeps the quantized weight tensor compressed");
}

void test_q4k_parallel_q8_activation_integer_dot_matches_reference() {
    // More than 16 prompt tokens exercises parallel activation preparation,
    // while the matrix size also exercises the parallel output-row kernel.
    constexpr std::size_t rows = 192U;
    constexpr std::size_t columns = 4096U;
    constexpr std::size_t batch_size = 19U;
    constexpr std::size_t blocks_per_row = columns / 256U;
    constexpr std::size_t row_bytes = blocks_per_row * 144U;

    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q4.parallel.weight";
    weight.dimensions = {columns, rows};
    weight.element_count = columns * rows;
    weight.ggml_type = 12;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = rows * row_bytes;
    model.file.tensors.push_back(weight);

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            append_q4k_superblock(
                model.tensor_storage,
                static_cast<std::uint8_t>((row * 5U + block * 13U + 3U) & 0xffU));
        }
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(columns * batch_size);
    std::uint32_t random = 0x27182818U;
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            random = random * 1664525U + 1013904223U;
            const auto signed_value =
                static_cast<std::int32_t>((random >> 8U) & 0xffffU) - 32768;
            input[feature * batch_size + token] =
                static_cast<float>(signed_value) / 32768.0F;
        }
    }

    std::vector<float> output(rows * batch_size);
    weights.linear("test.q4.parallel.weight", input, batch_size, output);
    const auto payload = model.tensor_payload(model.file.tensors.front());
    std::vector<float> decoded(columns);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            12U,
            payload.subspan(row * row_bytes, row_bytes),
            decoded);
        for (std::size_t token = 0; token < batch_size; ++token) {
            float expected = 0.0F;
            float absolute_dot_bound = 0.0F;
            for (std::size_t feature = 0; feature < columns; ++feature) {
                const float product =
                    decoded[feature] * input[feature * batch_size + token];
                expected += product;
                absolute_dot_bound += std::abs(product);
            }
            const float allowed_error = 0.012F * absolute_dot_bound + 0.01F;
            require(std::abs(output[row * batch_size + token] - expected) <= allowed_error,
                    "parallel multi-block Q4_K Q8_K integer dot matches decoded reference within quantization error");
        }
    }
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "parallel Q4_K integer-dot projection keeps the quantized weights compressed");
}

void test_q4k_direct_matvec_matches_decoder_with_minimums() {
    const auto model = make_q4k_multiblock_model();
    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(512);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 31U) - 15) / 19.0F;
    }

    std::vector<float> output(2);
    weights.linear("test.q4.multiblock.weight", input, 1, output);
    std::vector<float> scalar_output(2);
    inference::ggml_q4_k_matvec_f32(
        model.tensor_payload(model.file.tensors.front()), 2, 512, input, scalar_output);

    for (std::size_t row = 0; row < 2; ++row) {
        std::vector<float> decoded(512);
        const auto row_payload = model.tensor_payload(model.file.tensors.front())
            .subspan(row * 288U, 288U);
        inference::dequantize_ggml_to_f32(12, row_payload, decoded);
        float expected = 0.0F;
        for (std::size_t i = 0; i < input.size(); ++i) {
            expected += decoded[i] * input[i];
        }
        float absolute_dot_bound = 0.0F;
        for (std::size_t i = 0; i < input.size(); ++i) {
            absolute_dot_bound += std::abs(decoded[i] * input[i]);
        }
        const float actual_error = std::abs(output[row] - expected);
        const float allowed_error = 0.012F * absolute_dot_bound + 0.01F;
        if (actual_error > allowed_error) {
            throw std::runtime_error(
                "Q4_K Q8_K integer-dot mismatch row=" + std::to_string(row)
                + " actual=" + std::to_string(output[row])
                + " expected=" + std::to_string(expected)
                + " error=" + std::to_string(actual_error)
                + " allowed=" + std::to_string(allowed_error));
        }
        require(std::abs(scalar_output[row] - expected) < 2e-2F,
                "Q4_K portable scalar matrix-vector projection matches decoder with nonzero minima");
    }
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "Q4_K multiblock projection does not retain a full FP32 weight matrix");
}


void test_q4k_single_token_row_pair_tail_matches_decoder() {
    constexpr std::size_t columns = 512U;
    constexpr std::size_t rows = 3U;
    constexpr std::size_t row_bytes = 288U;

    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q4.rowpair.weight";
    weight.dimensions = {columns, rows};
    weight.element_count = columns * rows;
    weight.ggml_type = 12;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = rows * row_bytes;
    model.file.tensors.push_back(weight);

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t block = 0; block < columns / 256U; ++block) {
            append_q4k_superblock(
                model.tensor_storage,
                static_cast<std::uint8_t>((row * 17U + block * 29U + 11U) & 0xffU));
        }
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(columns);
    for (std::size_t i = 0; i < columns; ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 37U) - 18) / 23.0F;
    }

    std::vector<float> output(rows);
    weights.linear("test.q4.rowpair.weight", input, 1U, output);
    const auto payload = model.tensor_payload(model.file.tensors.front());
    std::vector<float> decoded(columns);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            12U, payload.subspan(row * row_bytes, row_bytes), decoded);
        float expected = 0.0F;
        float absolute_dot_bound = 0.0F;
        for (std::size_t feature = 0; feature < columns; ++feature) {
            const float product = decoded[feature] * input[feature];
            expected += product;
            absolute_dot_bound += std::abs(product);
        }
        const float allowed_error = 0.012F * absolute_dot_bound + 0.01F;
        require(std::abs(output[row] - expected) <= allowed_error,
                "Q4_K two-row single-token projection matches decoder including an odd row tail");
    }
}


void test_q4k_interleaved8_decode_matches_decoder_and_reuses_cache() {
    constexpr std::size_t columns = 512U;
    constexpr std::size_t rows = 16U;
    constexpr std::size_t blocks_per_row = columns / 256U;
    constexpr std::size_t row_bytes = blocks_per_row * 144U;

    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64U;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q4.interleaved8.weight";
    weight.dimensions = {columns, rows};
    weight.element_count = rows * columns;
    weight.ggml_type = 12U;
    weight.offset = 0U;
    weight.absolute_file_offset = 64U;
    weight.byte_size = rows * row_bytes;
    model.file.tensors.push_back(weight);

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            append_q4k_superblock(
                model.tensor_storage,
                static_cast<std::uint8_t>((row * 17U + block * 29U + 11U) & 0xffU));
        }
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    inference::Qwen35WeightStore weights(model);
    std::vector<float> input(columns);
    for (std::size_t i = 0; i < columns; ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 37U) - 18) / 23.0F;
    }

    std::vector<float> output(rows);
    weights.linear("test.q4.interleaved8.weight", input, 1U, output);
    const auto payload = model.tensor_payload(model.file.tensors.front());
    std::vector<float> decoded(256U);
    for (std::size_t row = 0; row < rows; ++row) {
        float expected = 0.0F;
        float absolute_dot_bound = 0.0F;
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            const auto block_payload = payload.subspan(
                row * row_bytes + block * 144U, 144U);
            inference::dequantize_ggml_to_f32(12U, block_payload, decoded);
            for (std::size_t feature = 0; feature < 256U; ++feature) {
                const float product =
                    decoded[feature] * input[block * 256U + feature];
                expected += product;
                absolute_dot_bound += std::abs(product);
            }
        }
        const float allowed_error = 0.012F * absolute_dot_bound + 0.01F;
        require(std::abs(output[row] - expected) <= allowed_error,
                "Q4_K interleaved 8-row decode matches the dequantized reference");
    }

    const auto capabilities = inference::detect_cpu_capabilities();
    const bool has_required_isa =
        capabilities.avx2 == inference::FeatureSupport::Supported
        && capabilities.fma == inference::FeatureSupport::Supported
        && capabilities.f16c == inference::FeatureSupport::Supported;
    if (has_required_isa) {
        require(weights.q4k_interleaved8_cached_bytes() == payload.size(),
                "Q4_K decode caches one interleaved copy per quantized tensor");
    } else {
        require(weights.q4k_interleaved8_cached_bytes() == 0U,
                "Q4_K interleaving cache stays unused without the required AVX2 features");
    }

    std::vector<float> repeated(rows);
    weights.linear("test.q4.interleaved8.weight", input, 1U, repeated);
    require(repeated == output, "Q4_K interleaved decode returns repeatable cached output");
    require(weights.q4k_interleaved8_cached_bytes()
                == (has_required_isa ? payload.size() : 0U),
            "Q4_K interleaved weights are not repacked on every decode token");
}


void test_q4k_projection_and_embedding_avoid_fp32_model_cache() {
    const auto model = make_q4k_model();
    inference::Qwen35WeightStore weights(model);
    const std::vector<float> input(256, 1.0F);
    std::vector<float> output(2);
    weights.linear("test.q4.weight", input, 1, output);
    require(std::abs(output[0] - 384.0F) < 1e-3F
                && std::abs(output[1] - 896.0F) < 1e-3F,
            "Q4_K direct matrix-vector projection");

    std::vector<float> batched_input(256 * 2);
    for (std::size_t i = 0; i < 256; ++i) {
        batched_input[i * 2] = 1.0F;
        batched_input[i * 2 + 1] = 2.0F;
    }
    std::vector<float> batched_output(2 * 2);
    weights.linear("test.q4.weight", batched_input, 2, batched_output);
    require(std::abs(batched_output[0] - 384.0F) < 1e-3F
                && std::abs(batched_output[1] - 768.0F) < 1e-3F
                && std::abs(batched_output[2] - 896.0F) < 1e-3F
                && std::abs(batched_output[3] - 1792.0F) < 1e-3F,
            "Q4_K tiled batched projection");
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "Q4_K batched projection does not materialize a full FP32 tensor");

    std::vector<float> scalar_output(2);
    const auto& q4_tensor = model.file.tensors.front();
    inference::ggml_q4_k_matvec_f32(
        model.tensor_payload(q4_tensor), 2, 256, input, scalar_output);
    require(std::abs(scalar_output[0] - 384.0F) < 1e-3F
                && std::abs(scalar_output[1] - 896.0F) < 1e-3F,
            "portable scalar Q4_K matrix-vector projection");
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "Q4_K projection does not materialize a full FP32 tensor");

    const auto embedding_row = weights.embedding_row(1);
    require(embedding_row.size() == 256
                && embedding_row[0] == 3.0F
                && embedding_row[31] == 3.0F
                && embedding_row[32] == 4.0F
                && embedding_row[63] == 4.0F,
            "Q4_K embedding lookup decodes only the requested row");
    require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
            "Q4_K embedding lookup does not materialize the full vocabulary matrix");
}



void test_q4k_interleaved_batched_gemm_matches_existing_path() {
    const auto capabilities = inference::detect_cpu_capabilities();
    if (capabilities.avx2 != inference::FeatureSupport::Supported
        || capabilities.fma != inference::FeatureSupport::Supported
        || capabilities.f16c != inference::FeatureSupport::Supported) {
        return;
    }

    constexpr std::size_t rows = 128U;
    constexpr std::size_t columns = 512U;
    constexpr std::size_t batch_size = 260U;
    std::vector<std::byte> encoded;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t block = 0; block < columns / 256U; ++block) {
            append_q4k_superblock(
                encoded, static_cast<std::uint8_t>(row * 3U + block * 11U + 1U));
        }
    }

    std::vector<float> input(columns * batch_size);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const int pattern =
                static_cast<int>((feature * 13U + token * 17U) % 101U) - 50;
            input[feature * batch_size + token] =
                static_cast<float>(pattern) / 73.0F;
        }
    }

    std::vector<float> reference(rows * batch_size);
    std::vector<float> actual(rows * batch_size);
    inference::ggml_q4_k_matmul_f32_avx2(
        encoded, rows, columns, input, batch_size, reference);

    std::vector<std::byte> interleaved(encoded.size());
    inference::ggml_q4_k_repack_rows_interleaved8_avx2(
        encoded, rows, columns, interleaved);
    inference::ggml_q4_k_matmul_interleaved8_f32_avx2(
        interleaved, rows, columns, input, batch_size, actual);

    for (std::size_t i = 0; i < actual.size(); ++i) {
        const float tolerance = 2.0e-3F + std::abs(reference[i]) * 3.0e-4F;
        require(std::abs(actual[i] - reference[i]) <= tolerance,
                "Q4_K upstream 8x8 interleaved GEMM matches long-batch reference projection");
    }
}

void test_q4k_256_token_tiled_prefill_matches_dequantized_reference() {
    // The final 17-row tile exercises the paired kernel's missing-row lane.
    constexpr std::size_t rows = 273U;
    constexpr std::size_t columns = 256U;
    constexpr std::size_t batch_size = 257U;
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q4.tiled.weight";
    weight.dimensions = {columns, rows};
    weight.element_count = columns * rows;
    weight.ggml_type = 12U;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = rows * 144U;
    model.file.tensors.push_back(weight);
    for (std::size_t row = 0; row < rows; ++row) {
        append_q4k_superblock(
            model.tensor_storage, static_cast<std::uint8_t>(row * 17U + 5U));
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    std::vector<float> input(columns * batch_size);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const int value =
                static_cast<int>((feature * 19U + token * 7U) % 101U) - 50;
            input[feature * batch_size + token] = static_cast<float>(value) / 67.0F;
        }
    }

    inference::Qwen35WeightStore weights(model);
    std::vector<float> output(rows * batch_size);
    weights.linear("test.q4.tiled.weight", input, batch_size, output);
    const auto payload = model.tensor_payload(model.file.tensors.front());
    std::vector<float> decoded(columns);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            12U, payload.subspan(row * 144U, 144U), decoded);
        for (std::size_t token = 0; token < batch_size; ++token) {
            float expected = 0.0F;
            float absolute_dot_bound = 0.0F;
            for (std::size_t feature = 0; feature < columns; ++feature) {
                const float product = decoded[feature] * input[feature * batch_size + token];
                expected += product;
                absolute_dot_bound += std::abs(product);
            }
            const float tolerance = 0.025F * absolute_dot_bound + 0.03F;
            require(std::abs(output[row * batch_size + token] - expected) <= tolerance,
                    "257-token tiled Q4_K prefill agrees with decoded reference, including odd-row tail");
        }
    }
    // Match the small prompt sizes used in the full-model benchmark. The
    // tiled implementation pads the final token group to its 16-token
    // microtile; this checks that padded lanes remain isolated from output.
    constexpr std::size_t narrow_batch_size = 13U;
    std::vector<float> narrow_input(columns * narrow_batch_size);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < narrow_batch_size; ++token) {
            const int value =
                static_cast<int>((feature * 19U + token * 7U) % 101U) - 50;
            narrow_input[feature * narrow_batch_size + token] =
                static_cast<float>(value) / 67.0F;
        }
    }
    std::vector<float> narrow_output(rows * narrow_batch_size);
    weights.linear("test.q4.tiled.weight", narrow_input, narrow_batch_size, narrow_output);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            12U, payload.subspan(row * 144U, 144U), decoded);
        for (std::size_t token = 0; token < narrow_batch_size; ++token) {
            float expected = 0.0F;
            float absolute_dot_bound = 0.0F;
            for (std::size_t feature = 0; feature < columns; ++feature) {
                const float product =
                    decoded[feature] * narrow_input[feature * narrow_batch_size + token];
                expected += product;
                absolute_dot_bound += std::abs(product);
            }
            const float tolerance = 0.025F * absolute_dot_bound + 0.03F;
            require(std::abs(narrow_output[row * narrow_batch_size + token] - expected) <= tolerance,
                    "13-token tiled Q4_K prefill agrees with decoded reference and ignores padded lanes");
        }
    }
    require(weights.decoded_bytes() == 0U,
            "13-token tiled Q4_K prefill keeps compressed weights out of the F32 tensor cache");
}

void test_q6k_256_token_tiled_prefill_matches_dequantized_reference() {
    constexpr std::size_t rows = 272U;
    constexpr std::size_t columns = 256U;
    constexpr std::size_t batch_size = 257U;
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo weight;
    weight.name = "test.q6.tiled.weight";
    weight.dimensions = {columns, rows};
    weight.element_count = columns * rows;
    weight.ggml_type = 14U;
    weight.offset = 0;
    weight.absolute_file_offset = 64;
    weight.byte_size = rows * 210U;
    model.file.tensors.push_back(weight);
    for (std::size_t row = 0; row < rows; ++row) {
        append_q6k_row(
            model.tensor_storage, static_cast<std::uint8_t>(row * 13U + 9U));
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    std::vector<float> input(columns * batch_size);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const int value =
                static_cast<int>((feature * 11U + token * 23U) % 113U) - 56;
            input[feature * batch_size + token] = static_cast<float>(value) / 71.0F;
        }
    }

    inference::Qwen35WeightStore weights(model);
    std::vector<float> output(rows * batch_size);
    weights.linear("test.q6.tiled.weight", input, batch_size, output);
    const auto payload = model.tensor_payload(model.file.tensors.front());
    std::vector<float> decoded(columns);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            14U, payload.subspan(row * 210U, 210U), decoded);
        for (std::size_t token = 0; token < batch_size; ++token) {
            float expected = 0.0F;
            float absolute_dot_bound = 0.0F;
            for (std::size_t feature = 0; feature < columns; ++feature) {
                const float product = decoded[feature] * input[feature * batch_size + token];
                expected += product;
                absolute_dot_bound += std::abs(product);
            }
            const float tolerance = 0.025F * absolute_dot_bound + 0.03F;
            require(std::abs(output[row * batch_size + token] - expected) <= tolerance,
                    "256-token tiled Q6_K prefill agrees with decoded reference");
        }
    }
    // Exercise a short, non-multiple-of-16 prompt to validate the narrow
    // tiled dispatch and the final padded microtile.
    constexpr std::size_t narrow_batch_size = 13U;
    std::vector<float> narrow_input(columns * narrow_batch_size);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < narrow_batch_size; ++token) {
            const int value =
                static_cast<int>((feature * 11U + token * 23U) % 113U) - 56;
            narrow_input[feature * narrow_batch_size + token] =
                static_cast<float>(value) / 71.0F;
        }
    }
    std::vector<float> narrow_output(rows * narrow_batch_size);
    weights.linear("test.q6.tiled.weight", narrow_input, narrow_batch_size, narrow_output);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            14U, payload.subspan(row * 210U, 210U), decoded);
        for (std::size_t token = 0; token < narrow_batch_size; ++token) {
            float expected = 0.0F;
            float absolute_dot_bound = 0.0F;
            for (std::size_t feature = 0; feature < columns; ++feature) {
                const float product =
                    decoded[feature] * narrow_input[feature * narrow_batch_size + token];
                expected += product;
                absolute_dot_bound += std::abs(product);
            }
            const float tolerance = 0.025F * absolute_dot_bound + 0.03F;
            require(std::abs(narrow_output[row * narrow_batch_size + token] - expected) <= tolerance,
                    "13-token tiled Q6_K prefill agrees with decoded reference");
        }
    }
    require(weights.decoded_bytes() == 0U,
            "13-token tiled Q6_K prefill keeps compressed weights out of the F32 tensor cache");
}

void test_q6k_tiled_prefill_odd_row_tails_match_dequantized_reference() {
    constexpr std::size_t columns = 256U;
    constexpr std::size_t batch_size = 257U;
    constexpr std::size_t row_bytes = 210U;
    constexpr std::array<std::size_t, 7> row_counts{
        1U, 16U, 17U, 31U, 32U, 33U, 35U,
    };

    std::vector<float> input(columns * batch_size);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const int value =
                static_cast<int>((feature * 19U + token * 31U) % 251U) - 125;
            input[feature * batch_size + token] =
                static_cast<float>(value) / 127.0F;
        }
    }

    for (const std::size_t rows : row_counts) {
        inference::GGUFLoadedModel model;
        model.file.tensor_ranges_validated = true;
        model.file.tensor_data_offset = 64;

        inference::GGUFTensorInfo weight;
        weight.name = "test.q6.tail.weight";
        weight.dimensions = {columns, rows};
        weight.element_count = columns * rows;
        weight.ggml_type = 14U;
        weight.offset = 0U;
        weight.absolute_file_offset = 64U;
        weight.byte_size = rows * row_bytes;
        model.file.tensors.push_back(weight);

        for (std::size_t row = 0; row < rows; ++row) {
            append_q6k_row(
                model.tensor_storage,
                static_cast<std::uint8_t>(row * 17U + 29U));
        }
        model.file.file_size =
            model.file.tensor_data_offset + model.tensor_storage.size();

        inference::Qwen35WeightStore weights(model);
        std::vector<float> output(rows * batch_size);
        weights.linear("test.q6.tail.weight", input, batch_size, output);

        const auto payload = model.tensor_payload(model.file.tensors.front());
        std::vector<float> decoded(columns);
        for (std::size_t row = 0; row < rows; ++row) {
            inference::dequantize_ggml_to_f32(
                14U, payload.subspan(row * row_bytes, row_bytes), decoded);
            for (std::size_t token = 0; token < batch_size; ++token) {
                float expected = 0.0F;
                float absolute_dot_bound = 0.0F;
                for (std::size_t feature = 0; feature < columns; ++feature) {
                    const float product =
                        decoded[feature] * input[feature * batch_size + token];
                    expected += product;
                    absolute_dot_bound += std::abs(product);
                }
                const float tolerance = 0.025F * absolute_dot_bound + 0.03F;
                require(
                    std::abs(output[row * batch_size + token] - expected) <= tolerance,
                    "activation-biased Q6_K tiled projection matches decoded reference on row tails");
            }
        }
    }
}


void test_q4k_concatenated_long_batch_matches_two_linear_calls() {
    constexpr std::size_t rows = 16U;
    constexpr std::size_t columns = 256U;
    constexpr std::size_t batch_size = 260U;
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    for (const auto& spec : {
             std::pair<std::string, std::uint8_t>{"test.tiled_gate.weight", 23U},
             std::pair<std::string, std::uint8_t>{"test.tiled_up.weight", 41U}}) {
        inference::GGUFTensorInfo weight;
        weight.name = spec.first;
        weight.dimensions = {columns, rows};
        weight.element_count = columns * rows;
        weight.ggml_type = 12U;
        weight.offset = model.tensor_storage.size();
        weight.absolute_file_offset = model.file.tensor_data_offset + weight.offset;
        weight.byte_size = rows * 144U;
        model.file.tensors.push_back(weight);
        for (std::size_t row = 0; row < rows; ++row) {
            append_q4k_superblock(
                model.tensor_storage,
                static_cast<std::uint8_t>(spec.second + row * 5U));
        }
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    std::vector<float> input(columns * batch_size);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const int pattern = static_cast<int>((feature * 23U + token * 13U) % 109U) - 54;
            input[feature * batch_size + token] = static_cast<float>(pattern) / 73.0F;
        }
    }

    inference::Qwen35WeightStore separate_weights(model);
    inference::Qwen35WeightStore fused_weights(model);
    std::vector<float> gate(rows * batch_size), up(rows * batch_size);
    std::vector<float> concatenated(2U * rows * batch_size);
    separate_weights.linear("test.tiled_gate.weight", input, batch_size, gate);
    separate_weights.linear("test.tiled_up.weight", input, batch_size, up);
    fused_weights.linear_concat(
        "test.tiled_gate.weight", "test.tiled_up.weight",
        input, batch_size, concatenated);

    for (std::size_t i = 0; i < gate.size(); ++i) {
        const float gate_tolerance = 2.0e-4F + std::abs(gate[i]) * 2.0e-5F;
        const float up_tolerance = 2.0e-4F + std::abs(up[i]) * 2.0e-5F;
        require(std::abs(concatenated[i] - gate[i]) <= gate_tolerance,
                "large-batch joined Q4_K first projection matches the standalone result");
        require(std::abs(concatenated[gate.size() + i] - up[i]) <= up_tolerance,
                "large-batch joined Q4_K second projection matches the standalone result");
    }
    require(fused_weights.decoded_bytes() == 0U,
            "joined tiled Q4_K projections retain compressed weights");
}

void test_q4k_q6k_mixed_tiled_concat_shares_activation_quantization() {
    constexpr std::size_t q4_rows = 16U;
    constexpr std::size_t q6_rows = 16U;
    constexpr std::size_t columns = 256U;
    constexpr std::size_t batch_size = 65U;
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    inference::GGUFTensorInfo q4_weight;
    q4_weight.name = "test.mixed.q4.weight";
    q4_weight.dimensions = {columns, q4_rows};
    q4_weight.element_count = columns * q4_rows;
    q4_weight.ggml_type = 12U;
    q4_weight.offset = 0U;
    q4_weight.absolute_file_offset = 64U;
    q4_weight.byte_size = q4_rows * 144U;
    model.file.tensors.push_back(q4_weight);
    for (std::size_t row = 0; row < q4_rows; ++row) {
        append_q4k_superblock(
            model.tensor_storage, static_cast<std::uint8_t>(row * 13U + 7U));
    }

    inference::GGUFTensorInfo q6_weight;
    q6_weight.name = "test.mixed.q6.weight";
    q6_weight.dimensions = {columns, q6_rows};
    q6_weight.element_count = columns * q6_rows;
    q6_weight.ggml_type = 14U;
    q6_weight.offset = model.tensor_storage.size();
    q6_weight.absolute_file_offset =
        model.file.tensor_data_offset + q6_weight.offset;
    q6_weight.byte_size = q6_rows * 210U;
    model.file.tensors.push_back(q6_weight);
    for (std::size_t row = 0; row < q6_rows; ++row) {
        append_q6k_row(
            model.tensor_storage, static_cast<std::uint8_t>(row * 5U + 3U));
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    std::vector<float> input(columns * batch_size);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const int pattern =
                static_cast<int>((feature * 29U + token * 11U) % 127U) - 63;
            input[feature * batch_size + token] =
                static_cast<float>(pattern) / 83.0F;
        }
    }

    inference::Qwen35WeightStore separate_weights(model);
    inference::Qwen35WeightStore fused_weights(model);
    std::vector<float> q4_output(q4_rows * batch_size);
    std::vector<float> q6_output(q6_rows * batch_size);
    std::vector<float> concatenated((q4_rows + q6_rows) * batch_size);

    separate_weights.linear(
        "test.mixed.q4.weight", input, batch_size, q4_output);
    separate_weights.linear(
        "test.mixed.q6.weight", input, batch_size, q6_output);
    fused_weights.linear_concat(
        "test.mixed.q4.weight", "test.mixed.q6.weight",
        input, batch_size, concatenated);

    for (std::size_t i = 0; i < q4_output.size(); ++i) {
        const float q4_tolerance =
            2.0e-4F + std::abs(q4_output[i]) * 2.0e-5F;
        const float q6_tolerance =
            2.0e-4F + std::abs(q6_output[i]) * 2.0e-5F;
        require(
            std::abs(concatenated[i] - q4_output[i]) <= q4_tolerance,
            "mixed tiled Q4_K/Q6_K fusion preserves the Q4_K projection");
        require(
            std::abs(concatenated[q4_output.size() + i] - q6_output[i])
                <= q6_tolerance,
            "mixed tiled Q4_K/Q6_K fusion preserves the Q6_K projection");
    }
    require(fused_weights.decoded_bytes() == 0U,
            "mixed tiled Q4_K/Q6_K fusion keeps both tensors quantized");
}

void test_q4k_concatenated_projection_matches_two_linear_calls() {
    constexpr std::size_t rows = 16U;
    constexpr std::size_t columns = 512U;
    constexpr std::size_t batch_size = 12U;
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    for (const auto& spec : {
             std::pair<std::string, std::uint8_t>{"test.ffn_gate.weight", 7U},
             std::pair<std::string, std::uint8_t>{"test.ffn_up.weight", 19U}}) {
        inference::GGUFTensorInfo weight;
        weight.name = spec.first;
        weight.dimensions = {columns, rows};
        weight.element_count = columns * rows;
        weight.ggml_type = 12U;
        weight.offset = model.tensor_storage.size();
        weight.absolute_file_offset = model.file.tensor_data_offset + weight.offset;
        weight.byte_size = rows * (columns / 256U) * 144U;
        model.file.tensors.push_back(weight);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t block = 0; block < columns / 256U; ++block) {
                append_q4k_superblock(
                    model.tensor_storage,
                    static_cast<std::uint8_t>(spec.second + row * 3U + block * 11U));
            }
        }
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    std::vector<float> input(columns * batch_size);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch_size; ++token) {
            const int pattern = static_cast<int>((feature * 17U + token * 7U) % 97U) - 48;
            input[feature * batch_size + token] = static_cast<float>(pattern) / 61.0F;
        }
    }

    inference::Qwen35WeightStore separate_weights(model);
    inference::Qwen35WeightStore fused_weights(model);
    std::vector<float> gate(rows * batch_size), up(rows * batch_size);
    std::vector<float> concatenated(2U * rows * batch_size);
    separate_weights.linear("test.ffn_gate.weight", input, batch_size, gate);
    separate_weights.linear("test.ffn_up.weight", input, batch_size, up);
    fused_weights.linear_concat(
        "test.ffn_gate.weight", "test.ffn_up.weight",
        input, batch_size, concatenated);

    for (std::size_t i = 0; i < gate.size(); ++i) {
        require(std::abs(concatenated[i] - gate[i]) <= 2.0e-3F
                    + std::abs(gate[i]) * 3.0e-4F,
                "concatenated Q4_K first projection matches its independent result");
        require(std::abs(concatenated[gate.size() + i] - up[i]) <= 2.0e-3F
                    + std::abs(up[i]) * 3.0e-4F,
                "concatenated Q4_K second projection matches its independent result");
    }
    require(fused_weights.decoded_bytes() == 0U,
            "concatenated Q4_K projections keep both weights quantized");
    const auto capabilities = inference::detect_cpu_capabilities();
    if (capabilities.avx2 == inference::FeatureSupport::Supported
        && capabilities.fma == inference::FeatureSupport::Supported
        && capabilities.f16c == inference::FeatureSupport::Supported) {
        if (batch_size >= 64U) {
            require(fused_weights.q4k_tiled_pair_cached_bytes()
                        == model.tensor_storage.size(),
                    "long-batch fused Q4_K projections cache one joined tiled payload");
        } else {
            require(fused_weights.q4k_interleaved8_cached_bytes()
                        == model.tensor_storage.size(),
                    "medium-batch fused Q4_K projections cache one joined interleaved payload");
        }
    }
}

void test_q6k_same_type_concat_keeps_vulkan_dispatch_eligible() {
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64;

    const auto add_q6k = [&](const std::string& name) {
        inference::GGUFTensorInfo weight;
        weight.name = name;
        weight.dimensions = {256, 2};
        weight.element_count = 512;
        weight.ggml_type = 14U;
        weight.offset = model.tensor_storage.size();
        weight.absolute_file_offset = model.file.tensor_data_offset + weight.offset;
        weight.byte_size = inference::ggml_storage_size_bytes(14U, 512U);
        require(weight.byte_size.has_value(), "Q6_K grouped fixture storage size");
        model.tensor_storage.resize(
            model.tensor_storage.size() + static_cast<std::size_t>(*weight.byte_size),
            std::byte{0});
        model.file.tensors.push_back(std::move(weight));
    };

    add_q6k("test.q6.first.weight");
    add_q6k("test.q6.second.weight");
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    inference::Qwen35WeightStore weights(model);
    const std::vector<float> input(256U, 1.0F);
    std::vector<float> output(4U, 123.0F);
    weights.linear_concat(
        "test.q6.first.weight", "test.q6.second.weight",
        input, 1U, output);

    require(output == std::vector<float>{0.0F, 0.0F, 0.0F, 0.0F},
            "same-type Q6_K grouped projections return both correct outputs");
    require(weights.cached_tensor_count() == 0U && weights.decoded_bytes() == 0U,
            "same-type Q6_K grouped projections keep both weights compressed");
}

void test_q5k_q6k_projections_use_bounded_scratch() {
    for (const std::uint32_t type : {13U, 14U}) {
        inference::GGUFLoadedModel model;
        model.file.tensor_ranges_validated = true;
        model.file.tensor_data_offset = 64;

        inference::GGUFTensorInfo weight;
        weight.name = "test.quantized.weight";
        weight.dimensions = {256, 2};
        weight.element_count = 512;
        weight.ggml_type = type;
        weight.offset = 0;
        weight.absolute_file_offset = 64;
        weight.byte_size = inference::ggml_storage_size_bytes(type, 512);
        require(weight.byte_size.has_value(), "Q5_K/Q6_K fixture storage size");
        model.tensor_storage.resize(static_cast<std::size_t>(*weight.byte_size), std::byte{0});
        model.file.tensors.push_back(weight);
        model.file.file_size = 64 + model.tensor_storage.size();

        inference::Qwen35WeightStore weights(model);
        const std::vector<float> input(256, 1.0F);
        std::vector<float> output(2, 123.0F);
        weights.linear("test.quantized.weight", input, 1, output);
        require(output[0] == 0.0F && output[1] == 0.0F,
                "zero-filled Q5_K/Q6_K projection");
        const std::vector<float> batched_input(256 * 2, 0.5F);
        std::vector<float> batched_output(2 * 2, 123.0F);
        weights.linear("test.quantized.weight", batched_input, 2, batched_output);
        require(batched_output == std::vector<float>{0.0F, 0.0F, 0.0F, 0.0F},
                "zero-filled Q5_K/Q6_K batched projection");
        require(weights.cached_tensor_count() == 0 && weights.decoded_bytes() == 0,
                "Q5_K/Q6_K projection does not retain a full decoded tensor");
    }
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

void test_batched_quantized_embedding_gather_matches_rows() {
    constexpr std::size_t features = 256U;
    constexpr std::size_t vocabulary = 4U;
    constexpr std::size_t row_bytes = 210U;
    inference::GGUFLoadedModel model;
    model.file.tensor_ranges_validated = true;
    model.file.tensor_data_offset = 64U;

    inference::GGUFTensorInfo embedding;
    embedding.name = "token_embd.weight";
    embedding.dimensions = {features, vocabulary};
    embedding.element_count = features * vocabulary;
    embedding.ggml_type = 14U;
    embedding.offset = 0U;
    embedding.absolute_file_offset = model.file.tensor_data_offset;
    embedding.byte_size = vocabulary * row_bytes;
    model.file.tensors.push_back(embedding);
    for (std::size_t token = 0; token < vocabulary; ++token) {
        append_q6k_row(model.tensor_storage, static_cast<std::uint8_t>(token * 37U + 11U));
    }
    model.file.file_size = model.file.tensor_data_offset + model.tensor_storage.size();

    const std::array<std::uint32_t, 5> token_ids{3U, 1U, 0U, 3U, 2U};
    inference::Qwen35WeightStore weights(model);
    std::vector<float> batch(features * token_ids.size());
    weights.embedding_rows(token_ids, batch);

    const auto payload = model.tensor_payload("token_embd.weight");
    std::vector<float> expected_row(features);
    for (std::size_t token = 0; token < token_ids.size(); ++token) {
        const auto offset = static_cast<std::size_t>(token_ids[token]) * row_bytes;
        inference::dequantize_ggml_to_f32(
            14U, payload.subspan(offset, row_bytes), expected_row);
        for (std::size_t feature = 0; feature < features; ++feature) {
            require(
                batch[feature * token_ids.size() + token] == expected_row[feature],
                "batched Q6_K embedding gather matches independent row decoding");
        }
    }
    require(weights.decoded_bytes() == 0U && weights.cached_tensor_count() == 0U,
            "batched quantized embedding gather keeps the vocabulary compressed");

    const std::array<std::uint32_t, 2> invalid_ids{1U, 9U};
    std::vector<float> sentinel(features * invalid_ids.size(), 91.0F);
    bool rejected = false;
    try {
        weights.embedding_rows(invalid_ids, sentinel);
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    require(rejected, "batched embedding gather rejects an invalid token ID");
    require(std::all_of(sentinel.begin(), sentinel.end(),
                        [](float value) { return value == 91.0F; }),
            "batched embedding gather validates IDs before writing output");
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
        test_q4_0_projection_and_embedding_avoid_fp32_model_cache();
        test_q8_0_batched_parallel_integer_dot_matches_reference();
        test_q8_0_parallel_q8_activation_integer_dot_matches_reference();
        test_q8_0_direct_matvec_matches_decoder_and_stays_quantized();
        test_q5k_parallel_q8_activation_integer_dot_matches_reference();
        test_q5k_direct_matvec_matches_decoder_and_stays_quantized();
        test_q6k_direct_matvec_matches_decoder();
        test_q6k_r4_decode_matches_dequantized_reference_and_reuses_cache();
        test_q6k_r4_fused_conv_silu_matches_separate_path();
        test_q6k_batched_q8_activation_projection_matches_reference();
        test_q6k_q8_activation_matvec_matches_decoder_for_multi_block_rows();
        test_q4k_parallel_q8_activation_integer_dot_matches_reference();
        test_q4k_direct_matvec_matches_decoder_with_minimums();
        test_q4k_single_token_row_pair_tail_matches_decoder();
        test_q4k_interleaved8_decode_matches_decoder_and_reuses_cache();
        test_q4k_projection_and_embedding_avoid_fp32_model_cache();
        test_q4k_256_token_tiled_prefill_matches_dequantized_reference();
        test_q4k_q6k_mixed_tiled_concat_shares_activation_quantization();
        test_q4k_concatenated_long_batch_matches_two_linear_calls();
        test_q6k_256_token_tiled_prefill_matches_dequantized_reference();
        test_q6k_tiled_prefill_odd_row_tails_match_dequantized_reference();
        test_q4k_interleaved_batched_gemm_matches_existing_path();test_q4k_concatenated_projection_matches_two_linear_calls();
        test_q6k_same_type_concat_keeps_vulkan_dispatch_eligible();
        test_q5k_q6k_projections_use_bounded_scratch();
        test_linear_projection_uses_gguf_weight_layout();
        test_batch_projection_and_cache_reuse();
        test_batched_quantized_embedding_gather_matches_rows();
        test_embedding_lookup_and_memory_limit();
        test_rejects_bad_tensor_rank_and_batch_sizes();
        std::cout << "All Qwen3.5 weight-store tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen3.5 weight-store test failure: " << error.what() << '\n';
        return 1;
    }
}
