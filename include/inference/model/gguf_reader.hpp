#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace inference {

using GGUFScalar = std::variant<
    std::uint64_t,
    std::int64_t,
    double,
    bool,
    std::string>;

struct GGUFMetadataValue {
    // Original GGUF metadata value type ID, as defined by the GGUF format.
    std::uint32_t type{0};
    std::uint32_t array_element_type{0}; // Meaningful only when type == 9 (array).
    std::variant<GGUFScalar, std::vector<GGUFScalar>> value{GGUFScalar{std::uint64_t{0}}};

    [[nodiscard]] bool is_array() const noexcept;
    [[nodiscard]] const GGUFScalar* scalar() const noexcept;
    [[nodiscard]] const std::vector<GGUFScalar>* array() const noexcept;
};

struct GGMLTypeInfo {
    std::uint32_t block_elements{1};
    std::uint32_t bytes_per_block{0};
    bool quantized{false};
};

[[nodiscard]] std::optional<GGMLTypeInfo> get_ggml_type_info(std::uint32_t type) noexcept;
[[nodiscard]] std::string_view get_ggml_type_name(std::uint32_t type) noexcept;

struct GGUFTensorInfo {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    std::uint64_t element_count{0};
    std::uint32_t ggml_type{0};
    std::uint64_t offset{0};             // Relative to the start of tensor data.
    std::uint64_t absolute_file_offset{0};
    std::optional<std::uint64_t> byte_size;
};

struct GGUFReadLimits {
    std::uint64_t max_metadata_entries{1'000'000};
    std::uint64_t max_tensors{1'000'000};
    std::uint64_t max_array_elements{1'000'000};
    std::uint64_t max_string_bytes{64ULL * 1024ULL * 1024ULL};
    std::uint32_t max_dimensions{4};
    std::uint32_t max_alignment{1U << 20U};
};

struct GGUFFile {
    std::uint32_t version{0};
    std::uint64_t file_size{0};
    std::uint64_t tensor_count{0};
    std::uint64_t metadata_count{0};
    std::uint32_t alignment{32};
    std::uint64_t tensor_data_offset{0};
    bool tensor_ranges_validated{true};
    std::map<std::string, GGUFMetadataValue, std::less<>> metadata;
    std::vector<GGUFTensorInfo> tensors;

    [[nodiscard]] const GGUFMetadataValue* find_metadata(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<std::string> get_string(std::string_view key) const;
    [[nodiscard]] std::optional<std::uint64_t> get_unsigned(std::string_view key) const;
    [[nodiscard]] std::optional<double> get_number(std::string_view key) const;
    [[nodiscard]] std::optional<bool> get_boolean(std::string_view key) const;
    [[nodiscard]] std::optional<std::vector<std::uint64_t>> get_unsigned_array(std::string_view key) const;
    [[nodiscard]] std::optional<std::vector<std::int64_t>> get_signed_array(std::string_view key) const;
    [[nodiscard]] std::optional<std::vector<double>> get_number_array(std::string_view key) const;
    [[nodiscard]] std::optional<std::vector<std::string>> get_string_array(std::string_view key) const;
    [[nodiscard]] std::optional<std::vector<bool>> get_boolean_array(std::string_view key) const;
};

class GGUFError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class GGUFReader {
public:
    explicit GGUFReader(GGUFReadLimits limits = {});

    [[nodiscard]] GGUFFile read(const std::filesystem::path& path) const;

private:
    GGUFReadLimits limits_;
};

} // namespace inference
