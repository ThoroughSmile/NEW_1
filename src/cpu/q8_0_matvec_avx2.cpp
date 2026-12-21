#include "inference/model/dequantize.hpp"

#include "inference/cpu/cpu_features.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <stdexcept>
#include <thread>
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
            __m256 sum = _mm256_setzero_ps();
            for (std::size_t i = 0; i < block_elements; i += 8) {
                const auto* quant_bytes = reinterpret_cast<const __m128i*>(packed.data() + 2 + i);
                const __m128i quant = _mm_loadl_epi64(quant_bytes);
                const __m256 quant_f32 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(quant));
                const __m256 values = _mm256_loadu_ps(input.data() + activation + i);
                sum = _mm256_add_ps(sum, _mm256_mul_ps(quant_f32, values));
            }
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

    static const CpuCapabilities capabilities = detect_cpu_capabilities();
    const auto available_threads = std::max<std::uint32_t>(1, capabilities.logical_processors);
    const auto thread_count = rows * columns >= 16'000'000U
        ? std::min<std::size_t>(8, std::min<std::size_t>(available_threads, rows))
        : 1U;
    const auto rows_per_thread = (rows + thread_count - 1U) / thread_count;
    if (thread_count == 1) {
        q8_rows(encoded, columns, input, output, 0, rows);
        return;
    }

    std::vector<std::jthread> workers;
    workers.reserve(thread_count - 1U);
    for (std::size_t worker = 1; worker < thread_count; ++worker) {
        const auto begin = worker * rows_per_thread;
        const auto end = std::min(rows, begin + rows_per_thread);
        if (begin < end) {
            workers.emplace_back([&, begin, end] {
                q8_rows(encoded, columns, input, output, begin, end);
            });
        }
    }
    q8_rows(encoded, columns, input, output, 0, std::min(rows, rows_per_thread));
    for (auto& worker : workers) worker.join();
}

} // namespace inference
