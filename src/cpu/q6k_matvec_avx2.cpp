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

std::uint8_t q6_u8(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return std::to_integer<std::uint8_t>(bytes[offset]);
}

std::uint16_t q6_u16(std::span<const std::byte> bytes, std::size_t offset) noexcept {
    return static_cast<std::uint16_t>(q6_u8(bytes, offset))
        | static_cast<std::uint16_t>(static_cast<std::uint16_t>(q6_u8(bytes, offset + 1)) << 8U);
}

float q6_half_to_float(std::uint16_t half) noexcept {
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

int q6_signed_byte(std::uint8_t value) noexcept {
    return value < 0x80U ? static_cast<int>(value) : static_cast<int>(value) - 256;
}

void validate_q6k_matvec(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    if (rows == 0 || columns == 0 || columns % 256U != 0U
        || input.size() != columns || output.size() != rows
        || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("Q6_K matrix-vector dimensions are invalid.");
    }
    const auto required = ggml_storage_size_bytes(14, rows * columns);
    if (!required || encoded.size() != *required) {
        throw std::invalid_argument("Q6_K matrix-vector payload size does not match its dimensions.");
    }
}

void q6k_rows(
    std::span<const std::byte> encoded,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output,
    std::size_t row_begin,
    std::size_t row_end) {
    constexpr std::size_t block_elements = 256;
    constexpr std::size_t block_bytes = 210;
    const auto row_bytes = *ggml_storage_size_bytes(14, columns);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    const __m128i two_bit_mask = _mm_set1_epi8(0x03);
    const __m128i two_high_mask = _mm_set1_epi8(0x0c);
    const __m128i four_bit_mask = _mm_set1_epi8(0x30);
    const __m128i six_bit_mask = _mm_set1_epi8(static_cast<char>(0xc0));

    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto row_data = encoded.subspan(row * row_bytes, row_bytes);
        __m256 sum_q1 = _mm256_setzero_ps();
        __m256 sum_q2 = _mm256_setzero_ps();
        __m256 sum_q3 = _mm256_setzero_ps();
        __m256 sum_q4 = _mm256_setzero_ps();

        for (std::size_t block = 0; block < columns / block_elements; ++block) {
            const auto packed = row_data.subspan(block * block_bytes, block_bytes);
            const auto ql = packed.subspan(0, 128);
            const auto qh = packed.subspan(128, 64);
            const auto scales = packed.subspan(192, 16);
            const float d = q6_half_to_float(q6_u16(packed, 208));
            const auto activation_base = block * block_elements;

            for (std::size_t half = 0; half < 2; ++half) {
                const auto ql_offset = half * 64;
                const auto qh_offset = half * 32;
                const auto scale_offset = half * 8;
                const auto output_offset = half * 128;
                for (std::size_t scale_group = 0; scale_group < 2; ++scale_group) {
                    const auto group_offset = scale_group * 16;
                    const float scale1 = d * static_cast<float>(
                        q6_signed_byte(q6_u8(scales, scale_offset + scale_group)));
                    const float scale2 = d * static_cast<float>(
                        q6_signed_byte(q6_u8(scales, scale_offset + 2 + scale_group)));
                    const float scale3 = d * static_cast<float>(
                        q6_signed_byte(q6_u8(scales, scale_offset + 4 + scale_group)));
                    const float scale4 = d * static_cast<float>(
                        q6_signed_byte(q6_u8(scales, scale_offset + 6 + scale_group)));

                    // Accumulate the two adjacent 8-value chunks before applying
                    // the common scale. This removes one vector multiply per
                    // decoded value while preserving the exact quantized weights.
                    __m256 partial_q1 = _mm256_setzero_ps();
                    __m256 partial_q2 = _mm256_setzero_ps();
                    __m256 partial_q3 = _mm256_setzero_ps();
                    __m256 partial_q4 = _mm256_setzero_ps();
                    for (std::size_t subchunk = 0; subchunk < 16; subchunk += 8) {
                        const auto i = group_offset + subchunk;
                        const auto* low0_pointer = reinterpret_cast<const __m128i*>(ql.data() + ql_offset + i);
                        const auto* low1_pointer = reinterpret_cast<const __m128i*>(ql.data() + ql_offset + 32 + i);
                        const auto* high_pointer = reinterpret_cast<const __m128i*>(qh.data() + qh_offset + i);
                        const __m128i low0 = _mm_loadl_epi64(low0_pointer);
                        const __m128i low1 = _mm_loadl_epi64(low1_pointer);
                        const __m128i high = _mm_loadl_epi64(high_pointer);

                        const __m128i q1_bytes = _mm_or_si128(
                            _mm_and_si128(low0, nibble_mask),
                            _mm_slli_epi16(_mm_and_si128(high, two_bit_mask), 4));
                        const __m128i q2_bytes = _mm_or_si128(
                            _mm_and_si128(low1, nibble_mask),
                            _mm_slli_epi16(_mm_and_si128(high, two_high_mask), 2));
                        const __m128i q3_bytes = _mm_or_si128(
                            _mm_and_si128(_mm_srli_epi16(low0, 4), nibble_mask),
                            _mm_and_si128(high, four_bit_mask));
                        const __m128i q4_bytes = _mm_or_si128(
                            _mm_and_si128(_mm_srli_epi16(low1, 4), nibble_mask),
                            _mm_srli_epi16(_mm_and_si128(high, six_bit_mask), 2));

                        const __m256 q1 = _mm256_sub_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1_bytes)),
                            _mm256_set1_ps(32.0F));
                        const __m256 q2 = _mm256_sub_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q2_bytes)),
                            _mm256_set1_ps(32.0F));
                        const __m256 q3 = _mm256_sub_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q3_bytes)),
                            _mm256_set1_ps(32.0F));
                        const __m256 q4 = _mm256_sub_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q4_bytes)),
                            _mm256_set1_ps(32.0F));

                        const __m256 x1 = _mm256_loadu_ps(input.data() + activation_base + output_offset + i);
                        const __m256 x2 = _mm256_loadu_ps(input.data() + activation_base + output_offset + 32 + i);
                        const __m256 x3 = _mm256_loadu_ps(input.data() + activation_base + output_offset + 64 + i);
                        const __m256 x4 = _mm256_loadu_ps(input.data() + activation_base + output_offset + 96 + i);

                        partial_q1 = _mm256_add_ps(partial_q1, _mm256_mul_ps(q1, x1));
                        partial_q2 = _mm256_add_ps(partial_q2, _mm256_mul_ps(q2, x2));
                        partial_q3 = _mm256_add_ps(partial_q3, _mm256_mul_ps(q3, x3));
                        partial_q4 = _mm256_add_ps(partial_q4, _mm256_mul_ps(q4, x4));
                    }

                    sum_q1 = _mm256_add_ps(sum_q1, _mm256_mul_ps(
                        partial_q1, _mm256_set1_ps(scale1)));
                    sum_q2 = _mm256_add_ps(sum_q2, _mm256_mul_ps(
                        partial_q2, _mm256_set1_ps(scale2)));
                    sum_q3 = _mm256_add_ps(sum_q3, _mm256_mul_ps(
                        partial_q3, _mm256_set1_ps(scale3)));
                    sum_q4 = _mm256_add_ps(sum_q4, _mm256_mul_ps(
                        partial_q4, _mm256_set1_ps(scale4)));
                }
            }
        }

        const __m256 total_low = _mm256_add_ps(sum_q1, sum_q2);
        const __m256 total_high = _mm256_add_ps(sum_q3, sum_q4);
        const __m256 total_vector = _mm256_add_ps(total_low, total_high);
        const __m128 low_lanes = _mm256_castps256_ps128(total_vector);
        const __m128 high_lanes = _mm256_extractf128_ps(total_vector, 1);
        const __m128 sum_lanes = _mm_add_ps(low_lanes, high_lanes);
        const __m128 pair_sums = _mm_hadd_ps(sum_lanes, sum_lanes);
        const __m128 total_sum = _mm_hadd_ps(pair_sums, pair_sums);
        output[row] = _mm_cvtss_f32(total_sum);
    }
}

} // namespace

void ggml_q6_k_matvec_f32_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output) {
    validate_q6k_matvec(encoded, rows, columns, input, output);

    auto& pool = CpuThreadPool::instance();
    const auto available_threads = pool.concurrency();
    const auto operations = rows * columns;
    if (operations >= 2'500'000U && rows >= available_threads * 2U) {
        const auto grain = std::max<std::size_t>(
            8U, (rows + available_threads * 4U - 1U) / (available_threads * 4U));
        pool.parallel_for(rows, grain, [&](std::size_t begin, std::size_t end) {
            q6k_rows(encoded, columns, input, output, begin, end);
        });
        return;
    }

    q6k_rows(encoded, columns, input, output, 0, rows);
}

} // namespace inference
