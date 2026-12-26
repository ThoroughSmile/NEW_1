#pragma once

#include "inference/cpu/q8k_matvec.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace inference {

std::vector<Q8KMatvecActivationBlock> ggml_q4_k_prepare_q8k_activations_avx2(
    std::span<const float> input);

void ggml_q4_k_matvec_interleaved8_run_groups_avx2(
    std::span<const std::byte> interleaved,
    std::size_t rows,
    std::size_t columns,
    std::span<const Q8KMatvecActivationBlock> activations,
    std::span<float> output,
    std::size_t group_begin,
    std::size_t group_end);

} // namespace inference
