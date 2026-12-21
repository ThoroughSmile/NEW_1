#include "inference/model/dequantize.hpp"

#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace inference {
namespace {

std::uint8_t q8_u8(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return std::to_integer<std::uint8_t>(bytes[offset]);
}

std::uint16_t q8_u16(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return static_cast<std::uint16_t>(q8_u8(bytes, offset))
        | static_cast<std::uint16_t>(static_cast<std::uint16_t>(q8_u8(bytes, offset + 1)) << 8U);
}

float q8_half_to_float(std::uint16_t half) noexcept {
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

void validate_q8_matvec(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    if (rows == 0 || columns == 0 || columns % 32U != 0U
        || input.size() != columns || output.size() != rows
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q8_0 matrix-vector dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(8, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q8_0 matrix-vector payload size does not match its dimensions.");
    }
}

void q8_rows(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    // Q8_0 stores one FP16 scale followed by 32 signed 8-bit values per block.
    constexpr std::size_t block_elements = 32;
    constexpr std::size_t block_bytes = 34;
    const auto row_bytes = *ggml_storage_size_bytes(8, columns);

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * row_bytes, row_bytes);
        float total = 0.0F;
        for (std::size_t block = 0; block < columns / block_elements; ++block) {
            const auto packed = row_data.subspan(block * block_bytes, block_bytes);
            const float scale = q8_half_to_float(q8_u16(packed, 0));
            const auto activation = block * block_elements;
            const __m128i quant0 = _mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(packed.data() + 2U));
            const __m128i quant1 = _mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(packed.data() + 10U));
            const __m128i quant2 = _mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(packed.data() + 18U));
            const __m128i quant3 = _mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(packed.data() + 26U));
            const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(quant0));
            const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(quant1));
            const __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(quant2));
            const __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(quant3));
            const __m256 x0 = _mm256_loadu_ps(input.data() + activation);
            const __m256 x1 = _mm256_loadu_ps(input.data() + activation + 8U);
            const __m256 x2 = _mm256_loadu_ps(input.data() + activation + 16U);
            const __m256 x3 = _mm256_loadu_ps(input.data() + activation + 24U);
            const __m256 product0 = _mm256_mul_ps(q0, x0);
            const __m256 product1 = _mm256_mul_ps(q1, x1);
            const __m256 product2 = _mm256_mul_ps(q2, x2);
            const __m256 product3 = _mm256_mul_ps(q3, x3);
            const __m256 sum = _mm256_add_ps(
                _mm256_add_ps(product0, product1),
                _mm256_add_ps(product2, product3));
            alignas(32) float lanes[8];
            _mm256_store_ps(lanes, sum);
            float block_sum = 0.0F;
            for (const float lane : lanes) block_sum += lane;
            total += scale * block_sum;
        }
        output[row] = total;
    }
}

} // namespace

void ggml_q8_0_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    validate_q8_matvec(encoded, rows, columns, input, output);

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    if (operations >= 2'500'000U && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q8_rows(encoded, columns, input, output, begin, end);
        });
        return;
    }

    q8_rows(encoded, columns, input, output, 0, rows);
}

} // namespace inference
