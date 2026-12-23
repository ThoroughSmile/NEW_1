#include "inference/model/dequantize.hpp"

#include <algorithm>
#include <array>
#include <cmath>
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

std::vector<std::byte> bytes(std::size_t size) {
    return std::vector<std::byte>(size, std::byte{0});
}

void put_u16(std::vector<std::byte>& data, std::size_t offset, std::uint16_t value) {
    data[offset] = static_cast<std::byte>(value & 0xffU);
    data[offset + 1] = static_cast<std::byte>((value >> 8U) & 0xffU);
}

void test_plain_float_storage() {
    auto f32 = bytes(8);
    put_u16(f32, 0, 0x0000);
    put_u16(f32, 2, 0x3f80);
    put_u16(f32, 4, 0x0000);
    put_u16(f32, 6, 0xbf80);
    std::array<float, 2> output{};
    inference::dequantize_ggml_to_f32(0, f32, output);
    require(output[0] == 1.0F && output[1] == -1.0F, "F32 little-endian decoding");

    auto f16 = bytes(4);
    put_u16(f16, 0, 0x3e00);
    put_u16(f16, 2, 0xc000);
    inference::dequantize_ggml_to_f32(1, f16, output);
    require(output[0] == 1.5F && output[1] == -2.0F, "F16 decoding");

    auto bf16 = bytes(4);
    put_u16(bf16, 0, 0x3f80);
    put_u16(bf16, 2, 0xc000);
    inference::dequantize_ggml_to_f32(30, bf16, output);
    require(output[0] == 1.0F && output[1] == -2.0F, "BF16 decoding");
}

void test_q4_and_q5_32_element_blocks() {
    std::array<float, 32> output{};
    auto q4_0 = bytes(18);
    put_u16(q4_0, 0, 0x3c00);
    for (std::size_t i = 0; i < 16; ++i) q4_0[2 + i] = std::byte{0x98};
    inference::dequantize_ggml_to_f32(2, q4_0, output);
    for (std::size_t i = 0; i < 16; ++i)
        require(output[i] == 0.0F && output[16 + i] == 1.0F, "Q4_0 nibble order");

    auto q4_1 = bytes(20);
    put_u16(q4_1, 0, 0x3c00);
    put_u16(q4_1, 2, 0x3800);
    for (std::size_t i = 0; i < 16; ++i) q4_1[4 + i] = std::byte{0x21};
    inference::dequantize_ggml_to_f32(3, q4_1, output);
    for (std::size_t i = 0; i < 16; ++i)
        require(output[i] == 1.5F && output[16 + i] == 2.5F, "Q4_1 offset decoding");

    auto q5_0 = bytes(22);
    put_u16(q5_0, 0, 0x3c00);
    q5_0[4] = std::byte{0x01};
    for (std::size_t i = 0; i < 16; ++i) q5_0[6 + i] = std::byte{0x10};
    inference::dequantize_ggml_to_f32(6, q5_0, output);
    for (std::size_t i = 0; i < 16; ++i)
        require(output[i] == -16.0F, "Q5_0 lower fifth-bit plane");
    require(output[16] == 1.0F, "Q5_0 upper fifth-bit plane begins at bit 16");
    for (std::size_t i = 17; i < 32; ++i)
        require(output[i] == -15.0F, "Q5_0 upper nibble uses the matching high-bit lane");

    auto q5_1 = bytes(24);
    put_u16(q5_1, 0, 0x3c00);
    put_u16(q5_1, 2, 0x3800);
    q5_1[6] = std::byte{0x01};
    for (std::size_t i = 0; i < 16; ++i) q5_1[8 + i] = std::byte{0x10};
    inference::dequantize_ggml_to_f32(7, q5_1, output);
    for (std::size_t i = 0; i < 16; ++i)
        require(output[i] == 0.5F, "Q5_1 lower fifth-bit plane");
    require(output[16] == 17.5F, "Q5_1 upper fifth-bit plane begins at bit 16");
    for (std::size_t i = 17; i < 32; ++i)
        require(output[i] == 1.5F, "Q5_1 upper nibble uses the matching high-bit lane");

    auto q8_0 = bytes(34);
    put_u16(q8_0, 0, 0x3c00);
    q8_0[2] = std::byte{0xff};
    q8_0[3] = std::byte{0x00};
    q8_0[4] = std::byte{0x01};
    inference::dequantize_ggml_to_f32(8, q8_0, output);
    require(output[0] == -1.0F && output[1] == 0.0F && output[2] == 1.0F,
            "Q8_0 signed integer decoding");
}

void initialize_k_scale_layout(std::vector<std::byte>& block, std::size_t offset) {
    for (std::size_t i = 0; i < 4; ++i) block[offset + i] = std::byte{1};
    for (std::size_t i = 0; i < 4; ++i) block[offset + 8 + i] = std::byte{0x01};
}

void test_q4_k_and_q5_k_superblocks() {
    std::array<float, 256> output{};
    auto q4 = bytes(144);
    put_u16(q4, 0, 0x3c00);
    initialize_k_scale_layout(q4, 4);
    for (std::size_t i = 0; i < 128; ++i) q4[16 + i] = std::byte{0x21};
    inference::dequantize_ggml_to_f32(12, q4, output);
    for (std::size_t chunk = 0; chunk < 4; ++chunk)
        for (std::size_t i = 0; i < 32; ++i)
            require(output[chunk * 64 + i] == 1.0F
                        && output[chunk * 64 + 32 + i] == 2.0F,
                    "Q4_K packed scales and nibble layout");

    auto q5 = bytes(176);
    put_u16(q5, 0, 0x3c00);
    initialize_k_scale_layout(q5, 4);
    for (std::size_t i = 0; i < 32; ++i) q5[16 + i] = std::byte{0x55};
    for (std::size_t i = 0; i < 128; ++i) q5[48 + i] = std::byte{0x21};
    inference::dequantize_ggml_to_f32(13, q5, output);
    for (std::size_t chunk = 0; chunk < 4; ++chunk)
        for (std::size_t i = 0; i < 32; ++i)
            require(output[chunk * 64 + i] == 17.0F
                        && output[chunk * 64 + 32 + i] == 2.0F,
                    "Q5_K high-bit masks across the four 64-value groups");
}

void test_q6_k_superblock() {
    auto q6 = bytes(210);
    for (std::size_t i = 0; i < 128; ++i) q6[i] = std::byte{0x21};
    for (std::size_t i = 0; i < 64; ++i) q6[128 + i] = std::byte{0xff};
    for (std::size_t i = 0; i < 16; ++i) q6[192 + i] = std::byte{1};
    put_u16(q6, 208, 0x3c00);
    std::array<float, 256> output{};
    inference::dequantize_ggml_to_f32(14, q6, output);
    for (std::size_t half = 0; half < 2; ++half) {
        const auto base = half * 128;
        for (std::size_t i = 0; i < 32; ++i) {
            require(output[base + i] == 17.0F, "Q6_K first packed lane");
            require(output[base + 32 + i] == 17.0F, "Q6_K second packed lane");
            require(output[base + 64 + i] == 18.0F, "Q6_K third packed lane");
            require(output[base + 96 + i] == 18.0F, "Q6_K fourth packed lane");
        }
    }
}


void test_q4_k_r4_repack_and_matmul() {
    constexpr std::size_t rows = 4;
    constexpr std::size_t columns = 256;
    constexpr std::size_t batch = 13;
    std::vector<std::byte> encoded(rows * 144U);
    for (std::size_t row = 0; row < rows; ++row) {
        const std::size_t base = row * 144U;
        put_u16(encoded, base + 0U, static_cast<std::uint16_t>(0x3800U + row * 0x0100U));
        put_u16(encoded, base + 2U, static_cast<std::uint16_t>(0x3000U + row * 0x0080U));
        for (std::size_t i = 0; i < 12U; ++i) {
            encoded[base + 4U + i] =
                static_cast<std::byte>((i * 17U + row * 23U + 9U) & 0xffU);
        }
        for (std::size_t i = 0; i < 128U; ++i) {
            encoded[base + 16U + i] =
                static_cast<std::byte>((i * 29U + row * 31U + 0x53U) & 0xffU);
        }
    }

    std::vector<std::byte> interleaved(encoded.size());
    inference::ggml_q4_k_repack_rows_interleaved4_avx2(
        encoded, rows, columns, interleaved);

    std::vector<float> decoded(rows * columns);
    for (std::size_t row = 0; row < rows; ++row) {
        inference::dequantize_ggml_to_f32(
            12U,
            std::span<const std::byte>(encoded).subspan(row * 144U, 144U),
            std::span<float>(decoded).subspan(row * columns, columns));
    }

    std::vector<float> input(columns * batch);
    for (std::size_t feature = 0; feature < columns; ++feature) {
        for (std::size_t token = 0; token < batch; ++token) {
            const int pattern =
                static_cast<int>((feature * 13U + token * 7U) % 31U) - 15;
            input[feature * batch + token] = static_cast<float>(pattern) / 11.0F;
        }
    }

    // Match the Q8_K activation quantization used by the production GEMM.
    std::vector<float> q8_input(columns * batch);
    for (std::size_t token = 0; token < batch; ++token) {
        float absolute_max = 0.0F;
        float signed_max = 0.0F;
        for (std::size_t feature = 0; feature < columns; ++feature) {
            const float value = input[feature * batch + token];
            if (std::abs(value) > absolute_max) {
                absolute_max = std::abs(value);
                signed_max = value;
            }
        }
        if (absolute_max == 0.0F) continue;
        const float inverse_scale = -127.0F / signed_max;
        const float scale = 1.0F / inverse_scale;
        for (std::size_t feature = 0; feature < columns; ++feature) {
            const float value = input[feature * batch + token];
            const int quantized = std::clamp(
                static_cast<int>(std::nearbyint(value * inverse_scale)), -127, 127);
            q8_input[feature * batch + token] =
                static_cast<float>(quantized) * scale;
        }
    }

    std::vector<float> actual(rows * batch);
    inference::ggml_q4_k_matmul_interleaved4_tiled_avx2(
        interleaved, rows, columns, input, batch, actual);

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t token = 0; token < batch; ++token) {
            float expected = 0.0F;
            for (std::size_t feature = 0; feature < columns; ++feature) {
                expected += decoded[row * columns + feature]
                    * q8_input[feature * batch + token];
            }
            const float error = std::abs(actual[row * batch + token] - expected);
            const float tolerance = 0.10F + std::abs(expected) * 0.01F;
            if (error > tolerance) {
                throw std::runtime_error(
                    "Q4_K R4 reference mismatch row=" + std::to_string(row)
                    + " token=" + std::to_string(token)
                    + " expected=" + std::to_string(expected)
                    + " actual=" + std::to_string(actual[row * batch + token])
                    + " error=" + std::to_string(error)
                    + " tolerance=" + std::to_string(tolerance));
            }
        }
    }

    bool rejected = false;
    try {
        std::vector<std::byte> invalid(encoded.size());
        inference::ggml_q4_k_repack_rows_interleaved4_avx2(
            encoded, rows + 1U, columns, invalid);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Q4_K R4 rejects an unsupported output-row count");
}

void test_rejects_invalid_shapes_and_payload_sizes() {
    require(inference::ggml_storage_size_bytes(12, 256) == 144, "Q4_K storage size");
    require(inference::ggml_storage_size_bytes(13, 256) == 176, "Q5_K storage size");
    require(inference::ggml_storage_size_bytes(14, 256) == 210, "Q6_K storage size");
    require(!inference::ggml_storage_size_bytes(12, 255), "partial quant block rejected");
    require(inference::supports_ggml_dequantization(12)
                && !inference::supports_ggml_dequantization(11),
            "only implemented decoders are advertised");

    std::array<float, 256> output{};
    auto truncated = bytes(143);
    bool rejected = false;
    try {
        inference::dequantize_ggml_to_f32(12, truncated, output);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "truncated quantized payload rejected");

    auto unknown = bytes(100);
    rejected = false;
    try {
        inference::dequantize_ggml_to_f32(11, unknown, output);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "unsupported GGML type rejected");
}

} // namespace

int main() {
    try {
        test_plain_float_storage();
        test_q4_and_q5_32_element_blocks();
        test_q4_k_and_q5_k_superblocks();
        test_q6_k_superblock();
        test_q4_k_r4_repack_and_matmul();
        test_rejects_invalid_shapes_and_payload_sizes();
        std::cout << "All GGML dequantization tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GGML dequantization test failure: " << error.what() << '\n';
        return 1;
    }
}
