#include "inference/model/qwen35_config.hpp"

#include <cmath>
#include <limits>
#include <string>

namespace inference {
namespace {

std::uint64_t require_unsigned(const GGUFFile& file, const std::string& key) {
    const auto value = file.get_unsigned(key);
    if (!value) throw GGUFError("Missing or invalid required unsigned GGUF metadata: " + key);
    return *value;
}

double require_number(const GGUFFile& file, const std::string& key) {
    const auto value = file.get_number(key);
    if (!value || !std::isfinite(*value)) {
        throw GGUFError("Missing or invalid required numeric GGUF metadata: " + key);
    }
    return *value;
}

std::vector<std::uint64_t> require_unsigned_array(
    const GGUFFile& file, const std::string& key) {
    auto values = file.get_unsigned_array(key);
    if (!values) throw GGUFError("Missing or invalid required unsigned GGUF metadata array: " + key);
    return *values;
}

} // namespace

Qwen35Config Qwen35Config::from_gguf(const GGUFFile& file) {
    const auto architecture = file.get_string("general.architecture");
    if (!architecture || *architecture != "qwen35") {
        throw GGUFError("This loader currently supports only GGUF architecture 'qwen35'.");
    }

    const auto key = [](const char* suffix) {
        return std::string("qwen35.") + suffix;
    };

    Qwen35Config config;
    const auto tokens = file.find_metadata("tokenizer.ggml.tokens");
    if (!tokens || !tokens->is_array()
        || tokens->array_element_type != 8) {
        throw GGUFError("Qwen3.5 GGUF is missing its string tokenizer vocabulary.");
    }
    config.vocabulary_size = tokens->array()->size();

    config.context_length = require_unsigned(file, key("context_length"));
    config.embedding_length = require_unsigned(file, key("embedding_length"));
    config.total_block_count = require_unsigned(file, key("block_count"));
    config.nextn_predict_layers = file.get_unsigned(key("nextn_predict_layers")).value_or(0);
    if (config.total_block_count == 0
        || config.nextn_predict_layers >= config.total_block_count) {
        throw GGUFError("Qwen3.5 GGUF has an invalid NextN/MTP decoder-layer count.");
    }
    // GGUF block_count includes optional NextN/MTP blocks. This engine currently
    // executes only the ordinary autoregressive trunk, not speculative MTP layers.
    config.block_count = config.total_block_count - config.nextn_predict_layers;
    config.feed_forward_length = require_unsigned(file, key("feed_forward_length"));

    config.attention_head_count = require_unsigned(file, key("attention.head_count"));
    config.attention_head_count_kv = require_unsigned(file, key("attention.head_count_kv"));
    config.attention_key_length = require_unsigned(file, key("attention.key_length"));
    config.attention_value_length = require_unsigned(file, key("attention.value_length"));
    config.rope_dimension_count = require_unsigned(file, key("rope.dimension_count"));
    config.rope_dimension_sections = require_unsigned_array(file, key("rope.dimension_sections"));
    config.rope_frequency_base = require_number(file, key("rope.freq_base"));
    config.rms_norm_epsilon = require_number(file, key("attention.layer_norm_rms_epsilon"));

    config.ssm_convolution_kernel = require_unsigned(file, key("ssm.conv_kernel"));
    config.ssm_inner_size = require_unsigned(file, key("ssm.inner_size"));
    config.ssm_state_size = require_unsigned(file, key("ssm.state_size"));
    config.ssm_time_step_rank = require_unsigned(file, key("ssm.time_step_rank"));
    config.ssm_group_count = require_unsigned(file, key("ssm.group_count"));

    // Recent Qwen3.5 GGUF conversions may omit the explicit boolean layer map.
    // Match llama.cpp's compatibility rule: derive the hybrid layout from the
    // optional full-attention interval (default 4), and mark MTP blocks dense.
    const auto recurrent = file.get_boolean_array(key("attention.recurrent_layers"));
    config.recurrent_layers.reserve(static_cast<std::size_t>(config.block_count));
    if (recurrent) {
        if (recurrent->size() != config.total_block_count
            && recurrent->size() != config.block_count) {
            throw GGUFError("Qwen3.5 recurrent-layer metadata array length does not match the decoder block count.");
        }
        for (std::size_t layer = 0; layer < static_cast<std::size_t>(config.block_count); ++layer) {
            config.recurrent_layers.push_back((*recurrent)[layer]);
        }
        for (std::size_t layer = static_cast<std::size_t>(config.block_count);
             layer < recurrent->size(); ++layer) {
            if ((*recurrent)[layer]) {
                throw GGUFError("Qwen3.5 NextN/MTP layers must use full attention, not recurrent attention.");
            }
        }
    } else {
        const auto interval = file.get_unsigned(key("full_attention_interval")).value_or(4);
        if (interval == 0) {
            throw GGUFError("Qwen3.5 full-attention interval must be greater than zero.");
        }
        for (std::uint64_t layer = 0; layer < config.block_count; ++layer) {
            config.recurrent_layers.push_back(((layer + 1U) % interval) != 0U);
        }
    }

    config.validate_first_release_target();
    return config;
}

void Qwen35Config::validate_first_release_target() const {
    const auto require_equal = [](std::uint64_t actual, std::uint64_t expected,
                                  const char* label) {
        if (actual != expected) {
            throw GGUFError(std::string("Qwen3.5-0.8B metadata mismatch for ")
                + label + ": expected " + std::to_string(expected)
                + ", got " + std::to_string(actual));
        }
    };

    require_equal(vocabulary_size, 248320, "tokenizer vocabulary size");
    require_equal(context_length, 262144, "context length");
    require_equal(embedding_length, 1024, "embedding length");
    require_equal(block_count, 24, "decoder trunk block count");
    if (nextn_predict_layers > 1 || total_block_count != block_count + nextn_predict_layers) {
        throw GGUFError("Qwen3.5-0.8B may contain at most one optional NextN/MTP layer.");
    }
    require_equal(feed_forward_length, 3584, "feed-forward length");
    require_equal(attention_head_count, 8, "attention head count");
    require_equal(attention_head_count_kv, 2, "KV head count");
    require_equal(attention_key_length, 256, "attention key length");
    require_equal(attention_value_length, 256, "attention value length");
    require_equal(rope_dimension_count, 64, "RoPE dimension count");
    require_equal(ssm_convolution_kernel, 4, "SSM convolution kernel");
    require_equal(ssm_inner_size, 2048, "SSM inner size");
    require_equal(ssm_state_size, 128, "SSM state size");
    require_equal(ssm_time_step_rank, 16, "SSM time-step rank");
    require_equal(ssm_group_count, 16, "SSM group count");

    if (std::abs(rms_norm_epsilon - 1.0e-6) > 1.0e-12) {
        throw GGUFError("Qwen3.5-0.8B RMSNorm epsilon does not match the supported profile.");
    }
    if (std::abs(rope_frequency_base - 1.0e7) > 1.0) {
        throw GGUFError("Qwen3.5-0.8B RoPE frequency base does not match the supported profile.");
    }
    if (rope_dimension_sections != std::vector<std::uint64_t>{11, 11, 10, 0}) {
        throw GGUFError("Qwen3.5-0.8B RoPE dimension sections do not match the supported profile.");
    }
    if (recurrent_layers.size() != block_count) {
        throw GGUFError("Qwen3.5-0.8B recurrent layer map must match the decoder block count.");
    }
    for (std::size_t layer = 0; layer < recurrent_layers.size(); ++layer) {
        const bool expected_recurrent = (layer % 4U) != 3U;
        if (recurrent_layers[layer] != expected_recurrent) {
            throw GGUFError("Qwen3.5-0.8B recurrent layer map must repeat three Gated DeltaNet blocks followed by one full-attention block.");
        }
    }
}

} // namespace inference
