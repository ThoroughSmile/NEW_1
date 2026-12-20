#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <optional>

namespace inference {

void dequantize_ggml_to_f32(
    std::uint32_t ggml_type,
    std::span<const std::byte> encoded,
    std::span<float> output);

[[nodiscard]] std::optional<std::size_t> ggml_storage_size_bytes(
    std::uint32_t ggml_type,
    std::size_t element_count) noexcept;

[[nodiscard]] bool supports_ggml_dequantization(std::uint32_t ggml_type) noexcept;

} // namespace inference
