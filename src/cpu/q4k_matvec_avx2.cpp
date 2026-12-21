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

std::uint8_t q4_u8(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return std::to_integer<std::uint8_t>(bytes[offset]);
}

std::uint16_t q4_u16(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return static_cast<std::uint16_t>(q4_u8(bytes, offset))
        | static_cast<std::uint16_t>(static_cast<std::uint16_t>(q4_u8(bytes, offset + 1)) << 8U);
}

float q4_half_to_float(std::uint16_t half) noexcept {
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

void q4_get_scale_min(
    int index, std::span<const std::byte> q,
    std::uint8_t& scale, std::uint8_t& minimum) noexcept {
    if (index < 4) {
        scale = static_cast<std::uint8_t>(q4_u8(q, static_cast<std::size_t>(index)) & 63U);
        minimum = static_cast<std::uint8_t>(q4_u8(q, static_cast<std::size_t>(index + 4)) & 63U);
    } else {
        scale = static_cast<std::uint8_t>(
            (q4_u8(q, static_cast<std::size_t>(index + 4)) & 0x0fU)
            | ((q4_u8(q, static_cast<std::size_t>(index - 4)) >> 6U) << 4U));
        minimum = static_cast<std::uint8_t>(
            (q4_u8(q, static_cast<std::size_t>(index + 4)) >> 4U)
            | ((q4_u8(q, static_cast<std::size_t>(index)) >> 6U) << 4U));
    }
}

void validate_q4k_matvec(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    if (rows == 0 || columns == 0 || columns % 256U != 0U
        || input.size() != columns || output.size() != rows
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q4_K matrix-vector dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(12, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q4_K matrix-vector payload size does not match its dimensions.");
    }
}

void q4k_rows(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256;
    constexpr std::size_t block_bytes = 144;
    const auto row_bytes = *ggml_storage_size_bytes(12, columns);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * row_bytes, row_bytes);
        __m256 sum_low_even = _mm256_setzero_ps();
        __m256 sum_low_odd = _mm256_setzero_ps();
        __m256 sum_high_even = _mm256_setzero_ps();
        __m256 sum_high_odd = _mm256_setzero_ps();

        for (std::size_t block = 0; block < columns / block_elements; ++block) {
            const auto packed = row_data.subspan(block * block_bytes, block_bytes);
            const float d = q4_half_to_float(q4_u16(packed, 0));
            const float dmin = q4_half_to_float(q4_u16(packed, 2));
            const auto scales = packed.subspan(4, 12);
            const auto quants = packed.subspan(16, 128);
            const auto activation_base = block * block_elements;

            int scale_index = 0;
            std::size_t output_offset = 0;
            for (std::size_t chunk = 0; chunk < block_elements; chunk += 64) {
                const bool odd_chunk = ((chunk / 64U) & 1U) != 0U;
                __m256& active_low = odd_chunk ? sum_low_odd : sum_low_even;
                __m256& active_high = odd_chunk ? sum_high_odd : sum_high_even;
                std::uint8_t scale = 0, minimum = 0;
                q4_get_scale_min(scale_index, scales, scale, minimum);
                const __m256 d1 = _mm256_set1_ps(d * static_cast<float>(scale));
                const __m256 m1 = _mm256_set1_ps(dmin * static_cast<float>(minimum));
                q4_get_scale_min(scale_index + 1, scales, scale, minimum);
                const __m256 d2 = _mm256_set1_ps(d * static_cast<float>(scale));
                const __m256 m2 = _mm256_set1_ps(dmin * static_cast<float>(minimum));

                const auto quant_offset = chunk / 2;
                __m256 low_dot = _mm256_setzero_ps();
                __m256 low_activation_sum = _mm256_setzero_ps();
                __m256 high_dot = _mm256_setzero_ps();
                __m256 high_activation_sum = _mm256_setzero_ps();
                for (std::size_t i = 0; i < 32; i += 8) {
                    const auto* qptr = reinterpret_cast<const __m128i*>(
                        quants.data() + quant_offset + i);
                    const __m128i qbytes = _mm_loadl_epi64(qptr);
                    const __m128i qlow = _mm_and_si128(qbytes, nibble_mask);
                    const __m128i qhigh = _mm_and_si128(_mm_srli_epi16(qbytes, 4), nibble_mask);
                    const __m256 qlow_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qlow));
                    const __m256 qhigh_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qhigh));
                    const __m256 xlow = _mm256_loadu_ps(
                        input.data() + activation_base + output_offset + i);
                    const __m256 xhigh = _mm256_loadu_ps(
                        input.data() + activation_base + output_offset + 32 + i);
                    low_dot = _mm256_add_ps(low_dot, _mm256_mul_ps(qlow_f, xlow));
                    low_activation_sum = _mm256_add_ps(low_activation_sum, xlow);
                    high_dot = _mm256_add_ps(high_dot, _mm256_mul_ps(qhigh_f, xhigh));
                    high_activation_sum = _mm256_add_ps(high_activation_sum, xhigh);
                }
                active_low = _mm256_add_ps(active_low, _mm256_sub_ps(
                    _mm256_mul_ps(low_dot, d1),
                    _mm256_mul_ps(low_activation_sum, m1)));
                active_high = _mm256_add_ps(active_high, _mm256_sub_ps(
                    _mm256_mul_ps(high_dot, d2),
                    _mm256_mul_ps(high_activation_sum, m2)));
                output_offset += 64;
                scale_index += 2;
            }
        }

        const __m256 sum_low = _mm256_add_ps(sum_low_even, sum_low_odd);
        const __m256 sum_high = _mm256_add_ps(sum_high_even, sum_high_odd);
        alignas(32) float low_lanes[8];
        alignas(32) float high_lanes[8];
        _mm256_store_ps(low_lanes, sum_low);
        _mm256_store_ps(high_lanes, sum_high);
        float total = 0.0F;
        for (std::size_t lane = 0; lane < 8; ++lane) {
            total += low_lanes[lane] + high_lanes[lane];
        }
        output[row] = total;
    }
}

} // namespace

void ggml_q4_k_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    validate_q4k_matvec(encoded, rows, columns, input, output);

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    if (operations >= 2'500'000U && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q4k_rows(encoded, columns, input, output, begin, end);
        });
        return;
    }

    q4k_rows(encoded, columns, input, output, 0, rows);
}

} // namespace inference
