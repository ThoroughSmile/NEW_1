#include "inference/model/gguf_reader.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <fstream>
#include <limits>
#include <set>
#include <type_traits>
#include <utility>

namespace inference {
namespace {

constexpr std::uint32_t kGGUFArray = 9;
constexpr std::uint32_t kGGUFTypeCount = 13;

std::uint64_t checked_position(std::istream& input) {
    const auto position = input.tellg();
    if (position < 0) {
        throw GGUFError("Could not determine the current GGUF file position.");
    }
    return static_cast<std::uint64_t>(position);
}

void read_exact(std::istream& input, char* destination, std::size_t size) {
    if (size == 0) return;
    input.read(destination, static_cast<std::streamsize>(size));
    if (!input || static_cast<std::size_t>(input.gcount()) != size) {
        throw GGUFError("Unexpected end of file while reading GGUF data.");
    }
}

template <typename T>
T read_little_endian(std::istream& input) {
    static_assert(std::is_integral_v<T> || std::is_floating_point_v<T>);
    using Bits = std::conditional_t<
        sizeof(T) == 1, std::uint8_t,
        std::conditional_t<sizeof(T) == 2, std::uint16_t,
        std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>>;

    std::array<unsigned char, sizeof(T)> bytes{};
    read_exact(input, reinterpret_cast<char*>(bytes.data()), bytes.size());
    Bits bits = 0;
    for (std::size_t index = 0; index < bytes.size(); ++index) {
        const auto shifted = static_cast<Bits>(
            static_cast<std::uint64_t>(bytes[index]) << (index * 8U));
        bits = static_cast<Bits>(bits | shifted);
    }
    if constexpr (std::is_floating_point_v<T> || std::is_signed_v<T>) {
        return std::bit_cast<T>(bits);
    } else {
        return static_cast<T>(bits);
    }
}

std::string read_string(std::istream& input, const GGUFReadLimits& limits,
                        std::uint64_t file_size) {
    const auto length = read_little_endian<std::uint64_t>(input);
    const auto position = checked_position(input);
    if (position > file_size || length > limits.max_string_bytes
        || length > file_size - position
        || length > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw GGUFError("GGUF string length is outside the allowed file or safety limit.");
    }
    std::string value(static_cast<std::size_t>(length), '\0');
    read_exact(input, value.data(), value.size());
    return value;
}

GGUFScalar read_scalar(std::istream& input, std::uint32_t type,
                       const GGUFReadLimits& limits, std::uint64_t file_size) {
    switch (type) {
    case 0: return static_cast<std::uint64_t>(read_little_endian<std::uint8_t>(input));
    case 1: return static_cast<std::int64_t>(read_little_endian<std::int8_t>(input));
    case 2: return static_cast<std::uint64_t>(read_little_endian<std::uint16_t>(input));
    case 3: return static_cast<std::int64_t>(read_little_endian<std::int16_t>(input));
    case 4: return static_cast<std::uint64_t>(read_little_endian<std::uint32_t>(input));
    case 5: return static_cast<std::int64_t>(read_little_endian<std::int32_t>(input));
    case 6: return static_cast<double>(read_little_endian<float>(input));
    case 7: {
        const auto value = read_little_endian<std::uint8_t>(input);
        if (value > 1) throw GGUFError("GGUF boolean metadata value must be 0 or 1.");
        return value != 0;
    }
    case 8: return read_string(input, limits, file_size);
    case 10: return read_little_endian<std::uint64_t>(input);
    case 11: return read_little_endian<std::int64_t>(input);
    case 12: return read_little_endian<double>(input);
    default: throw GGUFError("Unsupported GGUF metadata value type.");
    }
}

std::uint32_t read_value_type(std::istream& input) {
    const auto type = read_little_endian<std::uint32_t>(input);
    if (type >= kGGUFTypeCount) {
        throw GGUFError("GGUF metadata contains an unknown value type.");
    }
    return type;
}

std::uint32_t resolve_alignment(const GGUFFile& file, const GGUFReadLimits& limits) {
    const auto* metadata = file.find_metadata("general.alignment");
    if (!metadata) return 32;

    const auto* scalar = metadata->scalar();
    if (!scalar) {
        throw GGUFError("GGUF general.alignment must be a scalar integer.");
    }

    std::uint64_t alignment = 0;
    if (const auto* value = std::get_if<std::uint64_t>(scalar)) {
        alignment = *value;
    } else if (const auto* value = std::get_if<std::int64_t>(scalar)) {
        if (*value > 0) alignment = static_cast<std::uint64_t>(*value);
    } else {
        throw GGUFError("GGUF general.alignment must be an unsigned or positive signed integer.");
    }

    if (alignment == 0 || alignment > limits.max_alignment
        || (alignment & (alignment - 1U)) != 0) {
        throw GGUFError("GGUF tensor alignment must be a supported power of two.");
    }
    return static_cast<std::uint32_t>(alignment);
}

std::uint64_t align_up(std::uint64_t value, std::uint32_t alignment) {
    const auto mask = static_cast<std::uint64_t>(alignment) - 1U;
    if (value > std::numeric_limits<std::uint64_t>::max() - mask) {
        throw GGUFError("GGUF tensor data offset overflows 64-bit arithmetic.");
    }
    return (value + mask) & ~mask;
}

} // namespace

bool GGUFMetadataValue::is_array() const noexcept {
    return std::holds_alternative<std::vector<GGUFScalar>>(value);
}

const GGUFScalar* GGUFMetadataValue::scalar() const noexcept {
    return std::get_if<GGUFScalar>(&value);
}

const std::vector<GGUFScalar>* GGUFMetadataValue::array() const noexcept {
    return std::get_if<std::vector<GGUFScalar>>(&value);
}


std::optional<GGMLTypeInfo> get_ggml_type_info(std::uint32_t type) noexcept {
    // Block layouts follow ggml's public GGML_TYPE_* definitions. Q4_K_M is
    // a file-level mix of tensor encodings, not a single per-tensor type.
    switch (type) {
    case 0: return GGMLTypeInfo{1, 4, false};   // F32
    case 1: return GGMLTypeInfo{1, 2, false};   // F16
    case 2: return GGMLTypeInfo{32, 18, true};  // Q4_0
    case 3: return GGMLTypeInfo{32, 20, true};  // Q4_1
    case 6: return GGMLTypeInfo{32, 22, true};  // Q5_0
    case 7: return GGMLTypeInfo{32, 24, true};  // Q5_1
    case 8: return GGMLTypeInfo{32, 34, true};  // Q8_0
    case 9: return GGMLTypeInfo{32, 40, true};  // Q8_1
    case 10: return GGMLTypeInfo{256, 84, true}; // Q2_K
    case 11: return GGMLTypeInfo{256, 110, true}; // Q3_K
    case 12: return GGMLTypeInfo{256, 144, true}; // Q4_K
    case 13: return GGMLTypeInfo{256, 176, true}; // Q5_K
    case 14: return GGMLTypeInfo{256, 210, true}; // Q6_K
    case 15: return GGMLTypeInfo{256, 292, true}; // Q8_K
    case 24: return GGMLTypeInfo{1, 1, false};   // I8
    case 25: return GGMLTypeInfo{1, 2, false};   // I16
    case 26: return GGMLTypeInfo{1, 4, false};   // I32
    case 27: return GGMLTypeInfo{1, 8, false};   // I64
    case 28: return GGMLTypeInfo{1, 8, false};   // F64
    case 30: return GGMLTypeInfo{1, 2, false};   // BF16
    default: return std::nullopt;
    }
}


std::string_view get_ggml_type_name(std::uint32_t type) noexcept {
    switch (type) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 6: return "Q5_0";
    case 7: return "Q5_1";
    case 8: return "Q8_0";
    case 9: return "Q8_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 15: return "Q8_K";
    case 24: return "I8";
    case 25: return "I16";
    case 26: return "I32";
    case 27: return "I64";
    case 28: return "F64";
    case 30: return "BF16";
    default: return "UNKNOWN";
    }
}

const GGUFMetadataValue* GGUFFile::find_metadata(std::string_view key) const noexcept {
    const auto found = metadata.find(key);
    return found == metadata.end() ? nullptr : &found->second;
}

std::optional<std::string> GGUFFile::get_string(std::string_view key) const {
    const auto* item = find_metadata(key);
    const auto* value = item ? item->scalar() : nullptr;
    const auto* text = value ? std::get_if<std::string>(value) : nullptr;
    if (!text) return std::nullopt;
    return *text;
}

std::optional<std::uint64_t> GGUFFile::get_unsigned(std::string_view key) const {
    const auto* item = find_metadata(key);
    const auto* value = item ? item->scalar() : nullptr;
    const auto* number = value ? std::get_if<std::uint64_t>(value) : nullptr;
    if (!number) return std::nullopt;
    return *number;
}


std::optional<double> GGUFFile::get_number(std::string_view key) const {
    const auto* item = find_metadata(key);
    const auto* value = item ? item->scalar() : nullptr;
    if (!value) return std::nullopt;
    if (const auto* number = std::get_if<double>(value)) return *number;
    if (const auto* number = std::get_if<std::uint64_t>(value)) return static_cast<double>(*number);
    if (const auto* number = std::get_if<std::int64_t>(value)) return static_cast<double>(*number);
    return std::nullopt;
}

std::optional<bool> GGUFFile::get_boolean(std::string_view key) const {
    const auto* item = find_metadata(key);
    const auto* value = item ? item->scalar() : nullptr;
    const auto* boolean = value ? std::get_if<bool>(value) : nullptr;
    if (!boolean) return std::nullopt;
    return *boolean;
}

std::optional<std::vector<std::uint64_t>> GGUFFile::get_unsigned_array(std::string_view key) const {
    const auto* item = find_metadata(key);
    const auto* values = item ? item->array() : nullptr;
    if (!values) return std::nullopt;

    std::vector<std::uint64_t> result;
    result.reserve(values->size());
    for (const auto& value : *values) {
        if (const auto* number = std::get_if<std::uint64_t>(&value)) {
            result.push_back(*number);
        } else if (const auto* signed_number = std::get_if<std::int64_t>(&value);
                   signed_number && *signed_number >= 0) {
            result.push_back(static_cast<std::uint64_t>(*signed_number));
        } else {
            return std::nullopt;
        }
    }
    return result;
}


std::optional<std::vector<std::int64_t>> GGUFFile::get_signed_array(std::string_view key) const {
    const auto* item = find_metadata(key);
    const auto* values = item ? item->array() : nullptr;
    if (!values) return std::nullopt;

    std::vector<std::int64_t> result;
    result.reserve(values->size());
    for (const auto& value : *values) {
        if (const auto* number = std::get_if<std::int64_t>(&value)) {
            result.push_back(*number);
        } else if (const auto* unsigned_number = std::get_if<std::uint64_t>(&value);
                   unsigned_number
                   && *unsigned_number <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            result.push_back(static_cast<std::int64_t>(*unsigned_number));
        } else {
            return std::nullopt;
        }
    }
    return result;
}

std::optional<std::vector<double>> GGUFFile::get_number_array(std::string_view key) const {
    const auto* item = find_metadata(key);
    const auto* values = item ? item->array() : nullptr;
    if (!values) return std::nullopt;

    std::vector<double> result;
    result.reserve(values->size());
    for (const auto& value : *values) {
        if (const auto* number = std::get_if<double>(&value)) {
            result.push_back(*number);
        } else if (const auto* unsigned_number = std::get_if<std::uint64_t>(&value)) {
            result.push_back(static_cast<double>(*unsigned_number));
        } else if (const auto* signed_number = std::get_if<std::int64_t>(&value)) {
            result.push_back(static_cast<double>(*signed_number));
        } else {
            return std::nullopt;
        }
    }
    return result;
}

std::optional<std::vector<std::string>> GGUFFile::get_string_array(std::string_view key) const {
    const auto* item = find_metadata(key);
    const auto* values = item ? item->array() : nullptr;
    if (!values) return std::nullopt;

    std::vector<std::string> result;
    result.reserve(values->size());
    for (const auto& value : *values) {
        const auto* string_value = std::get_if<std::string>(&value);
        if (!string_value) return std::nullopt;
        result.push_back(*string_value);
    }
    return result;
}

std::optional<std::vector<bool>> GGUFFile::get_boolean_array(std::string_view key) const {
    const auto* item = find_metadata(key);
    const auto* values = item ? item->array() : nullptr;
    if (!values) return std::nullopt;

    std::vector<bool> result;
    result.reserve(values->size());
    for (const auto& value : *values) {
        const auto* boolean = std::get_if<bool>(&value);
        if (!boolean) return std::nullopt;
        result.push_back(*boolean);
    }
    return result;
}

GGUFReader::GGUFReader(GGUFReadLimits limits) : limits_(limits) {
    if (limits_.max_metadata_entries == 0 || limits_.max_tensors == 0
        || limits_.max_array_elements == 0 || limits_.max_string_bytes == 0
        || limits_.max_dimensions == 0 || limits_.max_alignment == 0) {
        throw std::invalid_argument("GGUF read limits must all be non-zero.");
    }
}

GGUFFile GGUFReader::read(const std::filesystem::path& path) const {
    std::error_code filesystem_error;
    const auto size = std::filesystem::file_size(path, filesystem_error);
    if (filesystem_error) {
        throw GGUFError("Could not determine GGUF file size: " + filesystem_error.message());
    }
    if (size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamoff>::max())) {
        throw GGUFError("GGUF file is too large for this platform's stream interface.");
    }

    std::ifstream input(path, std::ios::binary);
    if (!input) throw GGUFError("Could not open GGUF file.");

    GGUFFile file;
    file.file_size = static_cast<std::uint64_t>(size);

    std::array<char, 4> magic{};
    read_exact(input, magic.data(), magic.size());
    if (magic != std::array<char, 4>{'G', 'G', 'U', 'F'}) {
        throw GGUFError("Invalid GGUF magic; expected GGUF.");
    }

    file.version = read_little_endian<std::uint32_t>(input);
    if (file.version != 2 && file.version != 3) {
        throw GGUFError("Unsupported GGUF version; only versions 2 and 3 are accepted.");
    }

    file.tensor_count = read_little_endian<std::uint64_t>(input);
    file.metadata_count = read_little_endian<std::uint64_t>(input);
    if (file.tensor_count > limits_.max_tensors
        || file.metadata_count > limits_.max_metadata_entries) {
        throw GGUFError("GGUF header counts exceed configured safety limits.");
    }

    for (std::uint64_t index = 0; index < file.metadata_count; ++index) {
        auto key = read_string(input, limits_, file.file_size);
        if (key.empty()) throw GGUFError("GGUF metadata keys cannot be empty.");

        const auto type = read_value_type(input);
        GGUFMetadataValue metadata;
        metadata.type = type;
        if (type == kGGUFArray) {
            const auto element_type = read_value_type(input);
            metadata.array_element_type = element_type;
            if (element_type == kGGUFArray) {
                throw GGUFError("Nested GGUF metadata arrays are not supported.");
            }
            const auto count = read_little_endian<std::uint64_t>(input);
            if (count > limits_.max_array_elements
                || count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
                throw GGUFError("GGUF metadata array exceeds the configured element limit.");
            }
            std::vector<GGUFScalar> values;
            values.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t item = 0; item < count; ++item) {
                values.push_back(read_scalar(input, element_type, limits_, file.file_size));
            }
            metadata.value = std::move(values);
        } else {
            metadata.value = read_scalar(input, type, limits_, file.file_size);
        }

        if (!file.metadata.emplace(std::move(key), std::move(metadata)).second) {
            throw GGUFError("GGUF metadata contains a duplicate key.");
        }
    }

    file.alignment = resolve_alignment(file, limits_);
    file.tensors.reserve(static_cast<std::size_t>(file.tensor_count));
    std::set<std::string, std::less<>> tensor_names;

    for (std::uint64_t index = 0; index < file.tensor_count; ++index) {
        GGUFTensorInfo tensor;
        tensor.name = read_string(input, limits_, file.file_size);
        if (tensor.name.empty() || !tensor_names.insert(tensor.name).second) {
            throw GGUFError("GGUF tensor names must be non-empty and unique.");
        }

        const auto dimension_count = read_little_endian<std::uint32_t>(input);
        if (dimension_count == 0 || dimension_count > limits_.max_dimensions) {
            throw GGUFError("GGUF tensor has an invalid dimension count.");
        }

        tensor.dimensions.reserve(dimension_count);
        tensor.element_count = 1;
        for (std::uint32_t dimension = 0; dimension < dimension_count; ++dimension) {
            const auto extent = read_little_endian<std::uint64_t>(input);
            if (extent == 0) throw GGUFError("GGUF tensor dimensions must be non-zero.");
            if (tensor.element_count > std::numeric_limits<std::uint64_t>::max() / extent) {
                throw GGUFError("GGUF tensor element count overflows 64-bit arithmetic.");
            }
            tensor.element_count *= extent;
            tensor.dimensions.push_back(extent);
        }

        tensor.ggml_type = read_little_endian<std::uint32_t>(input);
        tensor.offset = read_little_endian<std::uint64_t>(input);
        if (tensor.offset % file.alignment != 0) {
            throw GGUFError("GGUF tensor offset does not satisfy the declared alignment.");
        }
        file.tensors.push_back(std::move(tensor));
    }

    const auto info_end = checked_position(input);
    file.tensor_data_offset = align_up(info_end, file.alignment);
    if (file.tensor_data_offset > file.file_size) {
        throw GGUFError("GGUF tensor data section begins beyond the end of the file.");
    }

    const auto data_size = file.file_size - file.tensor_data_offset;
    for (auto& tensor : file.tensors) {
        if (tensor.offset >= data_size) {
            throw GGUFError("GGUF tensor offset points outside the tensor data section.");
        }
        if (tensor.offset > std::numeric_limits<std::uint64_t>::max() - file.tensor_data_offset) {
            throw GGUFError("GGUF tensor absolute byte offset overflows 64-bit arithmetic.");
        }
        tensor.absolute_file_offset = file.tensor_data_offset + tensor.offset;

        const auto type_info = get_ggml_type_info(tensor.ggml_type);
        if (!type_info) {
            file.tensor_ranges_validated = false;
            continue;
        }
        if (tensor.dimensions.front() % type_info->block_elements != 0) {
            throw GGUFError("GGUF tensor's first dimension is not divisible by its storage block size.");
        }
        const auto blocks = tensor.element_count / type_info->block_elements;
        if (blocks > std::numeric_limits<std::uint64_t>::max() / type_info->bytes_per_block) {
            throw GGUFError("GGUF tensor byte size overflows 64-bit arithmetic.");
        }
        tensor.byte_size = blocks * type_info->bytes_per_block;
        if (*tensor.byte_size > data_size - tensor.offset) {
            throw GGUFError("GGUF tensor payload extends beyond the end of the file.");
        }
    }

    std::vector<std::pair<std::uint64_t, std::uint64_t>> validated_ranges;
    for (const auto& tensor : file.tensors) {
        if (!tensor.byte_size) continue;
        validated_ranges.emplace_back(tensor.offset, tensor.offset + *tensor.byte_size);
    }
    std::sort(validated_ranges.begin(), validated_ranges.end());
    for (std::size_t index = 1; index < validated_ranges.size(); ++index) {
        if (validated_ranges[index].first < validated_ranges[index - 1].second) {
            throw GGUFError("GGUF tensor payload ranges overlap.");
        }
    }

    return file;
}

} // namespace inference
