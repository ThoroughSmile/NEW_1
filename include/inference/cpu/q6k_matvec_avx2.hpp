#pragma once

#include "inference/cpu/q8k_matvec.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace inference {

// Repack regular GGUF Q6_K rows into IK's four-row interleaved R4 layout.
// The packed representation is the same total size as the source tensor.
void ggml_q6_k_repack_rows_interleaved4_avx2(
    std::span<const std::byte> encoded,
    std::size_t rows,
    std::size_t columns,
    std::span<std::byte> repacked);

// Compute a single-token Q6_K projection from an R4-packed tensor.
// Output rows are written in the standard NEW_1 row-major layout.
void ggml_q6_k_matvec_interleaved4_f32_avx2(
    std::span<const std::byte> repacked,
    std::size_t rows,
    std::size_t columns,
    std::span<const float> input,
    std::span<float> output);

std::vector<Q8KMatvecActivationBlock> ggml_q6_k_prepare_q8k_activations_avx2(
    std::span<const float> input);

void ggml_q6_k_matvec_interleaved4_run_groups_avx2(
    std::span<const std::byte> repacked,
    std::size_t rows,
    std::size_t columns,
    std::span<const Q8KMatvecActivationBlock> activations,
    std::span<float> output,
    std::size_t group_begin,
    std::size_t group_end);

} // namespace inference
