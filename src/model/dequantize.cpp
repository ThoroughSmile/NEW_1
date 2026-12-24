#include "inference/model/dequantize.hpp"
#include "inference/model/gguf_reader.hpp"
#ifndef INFERENCE_ENABLE_LLAMA_BRICKS
#define INFERENCE_ENABLE_LLAMA_BRICKS 0
#endif
#if INFERENCE_ENABLE_LLAMA_BRICKS
#include "inference/cpu/llama_bricks.hpp"
#endif

#include <bit>
#include <limits>
#include <stdexcept>

namespace inference {
namespace {

std::uint8_t u8(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return std::to_integer<std::uint8_t>(bytes[offset]);
}

std::uint16_t u16(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return static_cast<std::uint16_t>(u8(bytes, offset))
        | static_cast<std::uint16_t>(static_cast<std::uint16_t>(u8(bytes, offset + 1)) << 8U);
}

std::uint32_t u32(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return static_cast<std::uint32_t>(u16(bytes, offset))
        | (static_cast<std::uint32_t>(u16(bytes, offset + 2)) << 16U);
}

float half_to_float(std::uint16_t half) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000U) << 16U;
    const std::uint32_t exponent = (half >> 10U) & 0x1fU;
    std::uint32_t mantissa = half & 0x03ffU;
    std::uint32_t bits = sign;
    if (exponent == 0U) {
        if (mantissa == 0U) return std::bit_cast<float>(bits);
        int unbiased_exponent = -14;
        while ((mantissa & 0x0400U) == 0U) {
            mantissa <<= 1U;
            --unbiased_exponent;
        }
        mantissa &= 0x03ffU;
        bits |= (static_cast<std::uint32_t>(unbiased_exponent + 127) << 23U)
            | (mantissa << 13U);
    } else if (exponent == 0x1fU) {
        bits |= 0x7f800000U | (mantissa << 13U);
    } else {
        bits |= ((exponent + 112U) << 23U) | (mantissa << 13U);
    }
    return std::bit_cast<float>(bits);
}

int signed_byte(std::uint8_t value) noexcept {
    return value < 0x80U ? static_cast<int>(value) : static_cast<int>(value) - 256;
}

void get_scale_min_k4(int index, std::span<const std::byte> q,
                      std::uint8_t& d, std::uint8_t& m) noexcept {
    if (index < 4) {
        d = static_cast<std::uint8_t>(u8(q, static_cast<std::size_t>(index)) & 63U);
        m = static_cast<std::uint8_t>(u8(q, static_cast<std::size_t>(index + 4)) & 63U);
    } else {
        d = static_cast<std::uint8_t>((u8(q, static_cast<std::size_t>(index + 4)) & 0x0fU)
            | ((u8(q, static_cast<std::size_t>(index - 4)) >> 6U) << 4U));
        m = static_cast<std::uint8_t>((u8(q, static_cast<std::size_t>(index + 4)) >> 4U)
            | ((u8(q, static_cast<std::size_t>(index)) >> 6U) << 4U));
    }
}

void dequantize_q4_k(std::span<const std::byte> encoded, std::span<float> output) {
    constexpr std::size_t block_bytes = 144;
    constexpr std::size_t block_elements = 256;
    for (std::size_t block = 0; block < output.size() / block_elements; ++block) {
        const auto input = encoded.subspan(block * block_bytes, block_bytes);
        const float d = half_to_float(u16(input, 0));
        const float dmin = half_to_float(u16(input, 2));
        const auto scales = input.subspan(4, 12);
        const auto quants = input.subspan(16, 128);
        auto* dst = output.data() + block * block_elements;
        int is = 0;
        std::size_t out = 0;
        for (std::size_t chunk = 0; chunk < 256; chunk += 64) {
            std::uint8_t scale = 0, minimum = 0;
            get_scale_min_k4(is, scales, scale, minimum);
            const float d1 = d * static_cast<float>(scale);
            const float m1 = dmin * static_cast<float>(minimum);
            get_scale_min_k4(is + 1, scales, scale, minimum);
            const float d2 = d * static_cast<float>(scale);
            const float m2 = dmin * static_cast<float>(minimum);
            const auto q_offset = chunk / 2;
            for (std::size_t i = 0; i < 32; ++i) {
                const auto q = u8(quants, q_offset + i);
                dst[out + i] = d1 * static_cast<float>(q & 0x0fU) - m1;
                dst[out + 32 + i] = d2 * static_cast<float>(q >> 4U) - m2;
            }
            out += 64;
            is += 2;
        }
    }
}

void dequantize_q5_k(std::span<const std::byte> encoded, std::span<float> output) {
    constexpr std::size_t block_bytes = 176;
    constexpr std::size_t block_elements = 256;
    for (std::size_t block = 0; block < output.size() / block_elements; ++block) {
        const auto input = encoded.subspan(block * block_bytes, block_bytes);
        const float d = half_to_float(u16(input, 0));
        const float dmin = half_to_float(u16(input, 2));
        const auto scales = input.subspan(4, 12);
        const auto high_bits = input.subspan(16, 32);
        const auto low_bits = input.subspan(48, 128);
        auto* dst = output.data() + block * block_elements;
        int is = 0;
        std::uint8_t mask1 = 1, mask2 = 2;
        std::size_t out = 0;
        for (std::size_t chunk = 0; chunk < 256; chunk += 64) {
            std::uint8_t scale = 0, minimum = 0;
            get_scale_min_k4(is, scales, scale, minimum);
            const float d1 = d * static_cast<float>(scale);
            const float m1 = dmin * static_cast<float>(minimum);
            get_scale_min_k4(is + 1, scales, scale, minimum);
            const float d2 = d * static_cast<float>(scale);
            const float m2 = dmin * static_cast<float>(minimum);
            const auto q_offset = chunk / 2;
            for (std::size_t i = 0; i < 32; ++i) {
                const auto q = u8(low_bits, q_offset + i);
                const auto h = u8(high_bits, i);
                const auto q1 = static_cast<unsigned>((q & 0x0fU)
                    + ((h & mask1) != 0U ? 16U : 0U));
                const auto q2 = static_cast<unsigned>((q >> 4U)
                    + ((h & mask2) != 0U ? 16U : 0U));
                dst[out + i] = d1 * static_cast<float>(q1) - m1;
                dst[out + 32 + i] = d2 * static_cast<float>(q2) - m2;
            }
            out += 64;
            is += 2;
            mask1 = static_cast<std::uint8_t>(mask1 << 2U);
            mask2 = static_cast<std::uint8_t>(mask2 << 2U);
        }
    }
}

void dequantize_q6_k(std::span<const std::byte> encoded, std::span<float> output) {
    constexpr std::size_t block_bytes = 210;
    constexpr std::size_t block_elements = 256;
    for (std::size_t block = 0; block < output.size() / block_elements; ++block) {
        const auto input = encoded.subspan(block * block_bytes, block_bytes);
        const auto ql = input.subspan(0, 128);
        const auto qh = input.subspan(128, 64);
        const auto scales = input.subspan(192, 16);
        const float d = half_to_float(u16(input, 208));
        auto* dst = output.data() + block * block_elements;
        for (std::size_t half = 0; half < 2; ++half) {
            const std::size_t ql_offset = half * 64;
            const std::size_t qh_offset = half * 32;
            const std::size_t sc_offset = half * 8;
            const std::size_t out = half * 128;
            for (std::size_t i = 0; i < 32; ++i) {
                const auto low0 = u8(ql, ql_offset + i);
                const auto low1 = u8(ql, ql_offset + 32 + i);
                const auto high = u8(qh, qh_offset + i);
                const int q1 = static_cast<int>((low0 & 0x0fU) | ((high & 0x03U) << 4U)) - 32;
                const int q2 = static_cast<int>((low1 & 0x0fU) | ((high & 0x0cU) << 2U)) - 32;
                const int q3 = static_cast<int>((low0 >> 4U) | (high & 0x30U)) - 32;
                const int q4 = static_cast<int>((low1 >> 4U) | ((high & 0xc0U) >> 2U)) - 32;
                const float s1 = d * static_cast<float>(signed_byte(u8(scales, sc_offset + i / 16)));
                const float s2 = d * static_cast<float>(signed_byte(u8(scales, sc_offset + 2 + i / 16)));
                const float s3 = d * static_cast<float>(signed_byte(u8(scales, sc_offset + 4 + i / 16)));
                const float s4 = d * static_cast<float>(signed_byte(u8(scales, sc_offset + 6 + i / 16)));
                dst[out + i] = s1 * static_cast<float>(q1);
                dst[out + 32 + i] = s2 * static_cast<float>(q2);
                dst[out + 64 + i] = s3 * static_cast<float>(q3);
                dst[out + 96 + i] = s4 * static_cast<float>(q4);
            }
        }
    }
}

void dequantize_simple(std::uint32_t type, std::span<const std::byte> encoded,
                       std::span<float> output) {
    const auto info = get_ggml_type_info(type);
    const auto block_elements = static_cast<std::size_t>(info->block_elements);
    const auto block_bytes = static_cast<std::size_t>(info->bytes_per_block);
    for (std::size_t block = 0; block < output.size() / block_elements; ++block) {
        const auto input = encoded.subspan(block * block_bytes, block_bytes);
        auto* dst = output.data() + block * block_elements;
        switch (type) {
        case 0:
            for (std::size_t i = 0; i < block_elements; ++i)
                dst[i] = std::bit_cast<float>(u32(input, i * 4));
            break;
        case 1:
            for (std::size_t i = 0; i < block_elements; ++i)
                dst[i] = half_to_float(u16(input, i * 2));
            break;
        case 30:
            for (std::size_t i = 0; i < block_elements; ++i)
                dst[i] = std::bit_cast<float>(static_cast<std::uint32_t>(u16(input, i * 2)) << 16U);
            break;
        case 2: {
            const float d = half_to_float(u16(input, 0));
            for (std::size_t i = 0; i < 16; ++i) {
                const auto q = u8(input, 2 + i);
                dst[i] = d * static_cast<float>(static_cast<int>(q & 15U) - 8);
                dst[16 + i] = d * static_cast<float>(static_cast<int>(q >> 4U) - 8);
            }
            break;
        }
        case 3: {
            const float d = half_to_float(u16(input, 0));
            const float m = half_to_float(u16(input, 2));
            for (std::size_t i = 0; i < 16; ++i) {
                const auto q = u8(input, 4 + i);
                dst[i] = d * static_cast<float>(q & 15U) + m;
                dst[16 + i] = d * static_cast<float>(q >> 4U) + m;
            }
            break;
        }
        case 6: case 7: {
            const bool with_min = type == 7;
            const float d = half_to_float(u16(input, 0));
            const float m = with_min ? half_to_float(u16(input, 2)) : 0.0F;
            const std::size_t high_offset = with_min ? 4 : 2;
            const std::size_t low_offset = with_min ? 8 : 6;
            for (std::size_t i = 0; i < 32; ++i) {
                const auto q = u8(input, low_offset + i % 16);
                const auto nibble = i < 16 ? (q & 15U) : (q >> 4U);
                const auto high = (u8(input, high_offset + i / 8) >> (i % 8)) & 1U;
                const auto quant = static_cast<unsigned>(nibble | (high << 4U));
                dst[i] = d * static_cast<float>(quant) + m
                    - (with_min ? 0.0F : d * 16.0F);
            }
            break;
        }
        case 8: {
            const float d = half_to_float(u16(input, 0));
            for (std::size_t i = 0; i < 32; ++i)
                dst[i] = d * static_cast<float>(signed_byte(u8(input, 2 + i)));
            break;
        }
        default:
            throw std::invalid_argument("CPU dequantization is not implemented for this GGML type.");
        }
    }
}

} // namespace

std::optional<std::size_t> ggml_storage_size_bytes(
    std::uint32_t ggml_type, std::size_t element_count) noexcept {
    const auto info = get_ggml_type_info(ggml_type);
    if (!info || info->block_elements == 0 || info->bytes_per_block == 0
        || element_count % info->block_elements != 0) {
#if INFERENCE_ENABLE_LLAMA_BRICKS
        return llama_bricks_storage_size_bytes(ggml_type, element_count);
#else
        return std::nullopt;
#endif
    }
    const auto blocks = element_count / info->block_elements;
    if (blocks > std::numeric_limits<std::size_t>::max() / info->bytes_per_block)
        return std::nullopt;
    return blocks * info->bytes_per_block;
}

bool supports_ggml_dequantization(std::uint32_t type) noexcept {
    switch (type) {
    case 0: case 1: case 2: case 3: case 6: case 7: case 8:
    case 12: case 13: case 14: case 30: return true;
    default:
#if INFERENCE_ENABLE_LLAMA_BRICKS
        return cpu_brick_backend(CpuBrick::Dequantize, type) == CpuBrickBackend::LlamaCppCpu
            && llama_bricks_supports_dequantize(type);
#else
        return false;
#endif
    }
}

void dequantize_ggml_to_f32(
    std::uint32_t type, std::span<const std::byte> encoded, std::span<float> output) {
    const auto required = ggml_storage_size_bytes(type, output.size());
    if (!required || !supports_ggml_dequantization(type))
        throw std::invalid_argument("Unsupported GGML type or invalid tensor element count.");
    if (encoded.size() != *required)
        throw std::invalid_argument("GGML payload byte count does not match tensor type and shape.");
    if (output.empty()) return;
#if INFERENCE_ENABLE_LLAMA_BRICKS
    if (cpu_brick_backend(CpuBrick::Dequantize, type) == CpuBrickBackend::LlamaCppCpu
        && llama_bricks_supports_dequantize(type)) {
        llama_bricks_dequantize(type, encoded, output);
        return;
    }
#endif

    switch (type) {
    case 12: dequantize_q4_k(encoded, output); return;
    case 13: dequantize_q5_k(encoded, output); return;
    case 14: dequantize_q6_k(encoded, output); return;
    default: dequantize_simple(type, encoded, output); return;
    }
}

void ggml_q4_k_matvec_f32(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    constexpr std::size_t block_elements = 256;
    constexpr std::size_t block_bytes = 144;
    if (columns == 0 || columns % block_elements != 0
        || input.size() != columns || output.size() != rows
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q4_K matrix-vector dimensions are invalid.");
    }
    const auto expected_bytes = ggml_storage_size_bytes(12, rows * columns);
    const auto row_bytes = ggml_storage_size_bytes(12, columns);
    if (!expected_bytes || !row_bytes || encoded.size() != *expected_bytes) {
        throw std::invalid_argument("Q4_K matrix-vector payload size does not match its dimensions.");
    }

    for (std::size_t row = 0; row < rows; ++row) {
        const auto row_data = encoded.subspan(row * *row_bytes, *row_bytes);
        float total = 0.0F;
        for (std::size_t block = 0; block < columns / block_elements; ++block) {
            const auto packed = row_data.subspan(block * block_bytes, block_bytes);
            const float d = half_to_float(u16(packed, 0));
            const float dmin = half_to_float(u16(packed, 2));
            const auto scales = packed.subspan(4, 12);
            const auto quants = packed.subspan(16, 128);
            const auto activation_base = block * block_elements;
            int scale_index = 0;
            std::size_t output_offset = 0;
            for (std::size_t chunk = 0; chunk < block_elements; chunk += 64) {
                std::uint8_t scale = 0, minimum = 0;
                get_scale_min_k4(scale_index, scales, scale, minimum);
                const float d1 = d * static_cast<float>(scale);
                const float m1 = dmin * static_cast<float>(minimum);
                get_scale_min_k4(scale_index + 1, scales, scale, minimum);
                const float d2 = d * static_cast<float>(scale);
                const float m2 = dmin * static_cast<float>(minimum);

                const auto quant_offset = chunk / 2;
                for (std::size_t i = 0; i < 32; ++i) {
                    const auto q = u8(quants, quant_offset + i);
                    total += input[activation_base + output_offset + i]
                        * (d1 * static_cast<float>(q & 0x0fU) - m1);
                    total += input[activation_base + output_offset + 32 + i]
                        * (d2 * static_cast<float>(q >> 4U) - m2);
                }
                output_offset += 64;
                scale_index += 2;
            }
        }
        output[row] = total;
    }
}

void ggml_q6_k_matvec_f32(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    constexpr std::size_t block_elements = 256;
    constexpr std::size_t block_bytes = 210;
    if (rows == 0 || columns == 0 || columns % block_elements != 0
        || input.size() != columns || output.size() != rows
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q6_K matrix-vector dimensions are invalid.");
    }
    const auto expected_bytes = ggml_storage_size_bytes(14, rows * columns);
    const auto row_bytes = ggml_storage_size_bytes(14, columns);
    if (!expected_bytes || !row_bytes || encoded.size() != *expected_bytes) {
        throw std::invalid_argument("Q6_K matrix-vector payload size does not match its dimensions.");
    }

    for (std::size_t row = 0; row < rows; ++row) {
        const auto row_data = encoded.subspan(row * *row_bytes, *row_bytes);
        float total = 0.0F;
        for (std::size_t block = 0; block < columns / block_elements; ++block) {
            const auto packed = row_data.subspan(block * block_bytes, block_bytes);
            const auto ql = packed.subspan(0, 128);
            const auto qh = packed.subspan(128, 64);
            const auto scales = packed.subspan(192, 16);
            const float d = half_to_float(u16(packed, 208));
            const auto activation_base = block * block_elements;

            for (std::size_t half = 0; half < 2; ++half) {
                const auto ql_offset = half * 64;
                const auto qh_offset = half * 32;
                const auto scale_offset = half * 8;
                const auto output_offset = half * 128;
                for (std::size_t i = 0; i < 32; ++i) {
                    const auto low0 = u8(ql, ql_offset + i);
                    const auto low1 = u8(ql, ql_offset + 32 + i);
                    const auto high = u8(qh, qh_offset + i);
                    const int q1 = static_cast<int>((low0 & 0x0fU) | ((high & 0x03U) << 4U)) - 32;
                    const int q2 = static_cast<int>((low1 & 0x0fU) | ((high & 0x0cU) << 2U)) - 32;
                    const int q3 = static_cast<int>((low0 >> 4U) | (high & 0x30U)) - 32;
                    const int q4 = static_cast<int>((low1 >> 4U) | ((high & 0xc0U) >> 2U)) - 32;
                    const float s1 = d * static_cast<float>(signed_byte(u8(scales, scale_offset + i / 16)));
                    const float s2 = d * static_cast<float>(signed_byte(u8(scales, scale_offset + 2 + i / 16)));
                    const float s3 = d * static_cast<float>(signed_byte(u8(scales, scale_offset + 4 + i / 16)));
                    const float s4 = d * static_cast<float>(signed_byte(u8(scales, scale_offset + 6 + i / 16)));
                    total += input[activation_base + output_offset + i] * (s1 * static_cast<float>(q1));
                    total += input[activation_base + output_offset + 32 + i] * (s2 * static_cast<float>(q2));
                    total += input[activation_base + output_offset + 64 + i] * (s3 * static_cast<float>(q3));
                    total += input[activation_base + output_offset + 96 + i] * (s4 * static_cast<float>(q4));
                }
            }
        }
        output[row] = total;
    }
}

void ggml_q8_0_matvec_f32(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    constexpr std::size_t block_elements = 32;
    constexpr std::size_t block_bytes = 34;
    if (rows == 0 || columns == 0 || columns % block_elements != 0
        || input.size() != columns || output.size() != rows
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q8_0 matrix-vector dimensions are invalid.");
    }
    const auto expected_bytes = ggml_storage_size_bytes(8, rows * columns);
    const auto row_bytes = ggml_storage_size_bytes(8, columns);
    if (!expected_bytes || !row_bytes || encoded.size() != *expected_bytes) {
        throw std::invalid_argument("Q8_0 matrix-vector payload size does not match its dimensions.");
    }

    for (std::size_t row = 0; row < rows; ++row) {
        const auto row_data = encoded.subspan(row * *row_bytes, *row_bytes);
        float total = 0.0F;
        for (std::size_t block = 0; block < columns / block_elements; ++block) {
            const auto packed = row_data.subspan(block * block_bytes, block_bytes);
            const float scale = half_to_float(u16(packed, 0));
            const auto quants = packed.subspan(2, block_elements);
            const auto activation = block * block_elements;
            for (std::size_t i = 0; i < block_elements; ++i) {
                const int quant = signed_byte(u8(quants, i));
                total += input[activation + i] * (scale * static_cast<float>(quant));
            }
        }
        output[row] = total;
    }
}

void ggml_q5_k_matvec_f32(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    constexpr std::size_t block_elements = 256;
    constexpr std::size_t block_bytes = 176;
    if (rows == 0 || columns == 0 || columns % block_elements != 0
        || input.size() != columns || output.size() != rows
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q5_K matrix-vector dimensions are invalid.");
    }
    const auto expected_bytes = ggml_storage_size_bytes(13, rows * columns);
    const auto row_bytes = ggml_storage_size_bytes(13, columns);
    if (!expected_bytes || !row_bytes || encoded.size() != *expected_bytes) {
        throw std::invalid_argument("Q5_K matrix-vector payload size does not match its dimensions.");
    }

    for (std::size_t row = 0; row < rows; ++row) {
        const auto row_data = encoded.subspan(row * *row_bytes, *row_bytes);
        float total = 0.0F;
        for (std::size_t block = 0; block < columns / block_elements; ++block) {
            const auto packed = row_data.subspan(block * block_bytes, block_bytes);
            const float d = half_to_float(u16(packed, 0));
            const float dmin = half_to_float(u16(packed, 2));
            const auto scales = packed.subspan(4, 12);
            const auto high_bits = packed.subspan(16, 32);
            const auto low_bits = packed.subspan(48, 128);
            const auto activation_base = block * block_elements;

            int scale_index = 0;
            std::uint8_t mask1 = 1;
            std::uint8_t mask2 = 2;
            for (std::size_t chunk = 0; chunk < block_elements; chunk += 64) {
                std::uint8_t scale = 0, minimum = 0;
                get_scale_min_k4(scale_index, scales, scale, minimum);
                const float d1 = d * static_cast<float>(scale);
                const float m1 = dmin * static_cast<float>(minimum);
                get_scale_min_k4(scale_index + 1, scales, scale, minimum);
                const float d2 = d * static_cast<float>(scale);
                const float m2 = dmin * static_cast<float>(minimum);

                const auto quant_offset = chunk / 2;
                for (std::size_t i = 0; i < 32; ++i) {
                    const auto low = u8(low_bits, quant_offset + i);
                    const auto high = u8(high_bits, i);
                    const auto q1 = static_cast<unsigned>(low & 0x0fU)
                        + ((high & mask1) != 0U ? 16U : 0U);
                    const auto q2 = static_cast<unsigned>(low >> 4U)
                        + ((high & mask2) != 0U ? 16U : 0U);
                    total += input[activation_base + chunk + i]
                        * (d1 * static_cast<float>(q1) - m1);
                    total += input[activation_base + chunk + 32U + i]
                        * (d2 * static_cast<float>(q2) - m2);
                }
                scale_index += 2;
                mask1 = static_cast<std::uint8_t>(mask1 << 2U);
                mask2 = static_cast<std::uint8_t>(mask2 << 2U);
            }
        }
        output[row] = total;
    }
}

} // namespace inference
