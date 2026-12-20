#pragma once

#include "inference/model/gguf_reader.hpp"

#include <cstdint>
#include <vector>

namespace inference {

// Strict metadata profile for the first supported model family/size.
// Fields are retained as 64-bit values and range-checked before execution.
struct Qwen35Config {
    std::uint64_t vocabulary_size{0};
    std::uint64_t context_length{0};
    std::uint64_t embedding_length{0};
    // block_count is the executable trunk, excluding optional NextN/MTP blocks.
    std::uint64_t block_count{0};
    std::uint64_t total_block_count{0};
    std::uint64_t nextn_predict_layers{0};
    std::uint64_t feed_forward_length{0};

    std::uint64_t attention_head_count{0};
    std::uint64_t attention_head_count_kv{0};
    std::uint64_t attention_key_length{0};
    std::uint64_t attention_value_length{0};
    std::uint64_t rope_dimension_count{0};
    std::vector<std::uint64_t> rope_dimension_sections;
    double rope_frequency_base{0.0};
    double rms_norm_epsilon{0.0};

    std::uint64_t ssm_convolution_kernel{0};
    std::uint64_t ssm_inner_size{0};
    std::uint64_t ssm_state_size{0};
    std::uint64_t ssm_time_step_rank{0};
    std::uint64_t ssm_group_count{0};
    std::vector<bool> recurrent_layers;

    [[nodiscard]] static Qwen35Config from_gguf(const GGUFFile& file);
    void validate_first_release_target() const;
};

} // namespace inference
