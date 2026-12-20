#include "inference/model/gguf_reader.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename T>
void write_little_endian(std::ostream& output, T value) {
    using Bits = std::conditional_t<
        sizeof(T) == 1, std::uint8_t,
        std::conditional_t<sizeof(T) == 2, std::uint16_t,
        std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>>;
    Bits bits{};
    if constexpr (std::is_floating_point_v<T>) {
        bits = std::bit_cast<Bits>(value);
    } else {
        bits = static_cast<Bits>(value);
    }
    for (std::size_t index = 0; index < sizeof(T); ++index) {
        output.put(static_cast<char>((bits >> (index * 8U)) & 0xffU));
    }
}

void write_string(std::ostream& output, const std::string& value) {
    write_little_endian(output, static_cast<std::uint64_t>(value.size()));
    output.write(value.data(), static_cast<std::streamsize>(value.size()));
}

void write_tensor(std::ostream& output, const std::string& name,
                  const std::vector<std::uint64_t>& dimensions,
                  std::uint32_t type, std::uint64_t offset) {
    write_string(output, name);
    write_little_endian(output, static_cast<std::uint32_t>(dimensions.size()));
    for (const auto dimension : dimensions) write_little_endian(output, dimension);
    write_little_endian(output, type);
    write_little_endian(output, offset);
}

std::filesystem::path fixture_path() {
    return std::filesystem::temp_directory_path() / "new1_gguf_reader_test.gguf";
}

void write_fixture(const std::filesystem::path& path,
                   std::uint64_t second_tensor_offset = 16384,
                   const std::array<char, 4>& magic = {'G', 'G', 'U', 'F'},
                   std::uint32_t version = 3,
                   const std::vector<std::uint64_t>& first_tensor_dimensions = {1024, 8},
                   std::uint32_t second_tensor_type = 0,
                   std::uint32_t first_tensor_type = 1) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(output), "could not create GGUF test fixture");
    output.write(magic.data(), static_cast<std::streamsize>(magic.size()));
    write_little_endian(output, version);
    write_little_endian(output, std::uint64_t{2});
    write_little_endian(output, std::uint64_t{3});

    write_string(output, "general.alignment");
    write_little_endian(output, std::uint32_t{4});
    write_little_endian(output, std::uint32_t{64});

    write_string(output, "general.architecture");
    write_little_endian(output, std::uint32_t{8});
    write_string(output, "qwen3_5");

    write_string(output, "tokenizer.ggml.tokens");
    write_little_endian(output, std::uint32_t{9});
    write_little_endian(output, std::uint32_t{8});
    write_little_endian(output, std::uint64_t{3});
    write_string(output, "<unk>");
    write_string(output, "hello");
    write_string(output, "world");

    write_tensor(output, "token_embd.weight", first_tensor_dimensions, first_tensor_type, 0);
    write_tensor(output, "blk.0.attn_norm.weight", {1024}, second_tensor_type, second_tensor_offset);

    const auto position = static_cast<std::uint64_t>(output.tellp());
    const auto aligned = (position + 63U) & ~std::uint64_t{63U};
    for (auto padding = position; padding < aligned; ++padding) output.put('\0');
    for (std::uint64_t index = 0; index < 32768; ++index) output.put('\0');
    output.close();
    require(static_cast<bool>(output), "could not finish GGUF test fixture");
}

void test_reads_header_metadata_arrays_and_tensor_info() {
    const auto path = fixture_path();
    write_fixture(path);
    try {
        const auto file = inference::GGUFReader{}.read(path);
        require(file.version == 3, "GGUF version is read");
        require(file.tensor_count == 2 && file.tensors.size() == 2,
                "tensor count and descriptors are read");
        require(file.metadata_count == 3 && file.metadata.size() == 3,
                "metadata count and values are read");
        require(file.alignment == 64, "declared alignment is applied");
        require(file.get_string("general.architecture") == "qwen3_5",
                "architecture metadata is available");
        require(file.get_unsigned("general.alignment") == 64,
                "unsigned metadata is available");
        require(file.tensors[0].name == "token_embd.weight"
                    && file.tensors[0].dimensions == std::vector<std::uint64_t>{1024, 8}
                    && file.tensors[0].element_count == 8192
                    && file.tensors[0].ggml_type == 1
                    && file.tensors[0].byte_size == 16384,
                "tensor name, dimensions and storage type are preserved");
        require(file.tensor_ranges_validated && file.tensors[1].offset == 16384
                    && file.tensors[1].absolute_file_offset == file.tensor_data_offset + 16384
                    && file.tensors[1].byte_size == 4096,
                "tensor offsets are resolved against the aligned data section");
        const auto* tokens = file.find_metadata("tokenizer.ggml.tokens");
        require(tokens && tokens->is_array() && tokens->array()->size() == 3
                    && tokens->array_element_type == 8,
                "tokenizer token array is retained");
        require(std::get<std::string>((*tokens->array())[1]) == "hello",
                "tokenizer token contents are retained");
    } catch (...) {
        std::filesystem::remove(path);
        throw;
    }
    std::filesystem::remove(path);
}

void test_rejects_invalid_magic_and_version() {
    const auto path = fixture_path();
    bool rejected = false;
    write_fixture(path, 64, {'B', 'A', 'D', '!'});
    try {
        (void)inference::GGUFReader{}.read(path);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    require(rejected, "invalid GGUF magic is rejected");

    rejected = false;
    write_fixture(path, 64, {'G', 'G', 'U', 'F'}, 1);
    try {
        (void)inference::GGUFReader{}.read(path);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    std::filesystem::remove(path);
    require(rejected, "unsupported GGUF version is rejected");
}

void test_rejects_tensor_offset_outside_file() {
    const auto path = fixture_path();
    write_fixture(path, 65536);
    bool rejected = false;
    try {
        (void)inference::GGUFReader{}.read(path);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    std::filesystem::remove(path);
    require(rejected, "tensor offsets outside the file are rejected");
}

void test_rejects_overlapping_known_tensor_ranges() {
    const auto path = fixture_path();
    write_fixture(path, 64);
    bool rejected = false;
    try {
        (void)inference::GGUFReader{}.read(path);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    std::filesystem::remove(path);
    require(rejected, "overlapping tensor payload ranges are rejected");
}

void test_reports_unknown_tensor_storage_without_claiming_full_validation() {
    const auto path = fixture_path();
    write_fixture(path, 16384, {'G', 'G', 'U', 'F'}, 3, {1024, 8}, 999);
    try {
        const auto file = inference::GGUFReader{}.read(path);
        require(!file.tensor_ranges_validated && !file.tensors[1].byte_size,
                "unknown tensor encodings remain inspectable but are not marked validated");
    } catch (...) {
        std::filesystem::remove(path);
        throw;
    }
    std::filesystem::remove(path);
}

void test_reports_target_quantization_layouts() {
    const auto q4_k = inference::get_ggml_type_info(12);
    const auto q5_k = inference::get_ggml_type_info(13);
    const auto q6_k = inference::get_ggml_type_info(14);
    const auto q8_0 = inference::get_ggml_type_info(8);
    require(q4_k && q4_k->block_elements == 256 && q4_k->bytes_per_block == 144,
            "Q4_K block layout");
    require(q5_k && q5_k->block_elements == 256 && q5_k->bytes_per_block == 176,
            "Q5_K block layout");
    require(q6_k && q6_k->block_elements == 256 && q6_k->bytes_per_block == 210,
            "Q6_K block layout");
    require(q8_0 && q8_0->block_elements == 32 && q8_0->bytes_per_block == 34,
            "Q8_0 block layout");
    require(!inference::get_ggml_type_info(999), "unknown GGML type is not guessed");
    require(inference::get_ggml_type_name(12) == "Q4_K"
                && inference::get_ggml_type_name(999) == "UNKNOWN",
            "GGML type names are stable and unknown types are explicit");
}

void test_rejects_quantized_first_dimension_misalignment() {
    const auto path = fixture_path();
    write_fixture(path, 16384, {'G', 'G', 'U', 'F'}, 3, {1023, 8}, 0, 12);
    bool rejected = false;
    try {
        (void)inference::GGUFReader{}.read(path);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    std::filesystem::remove(path);
    require(rejected, "quantized tensors reject first dimensions not divisible by block size");
}

void test_rejects_tensor_dimension_product_overflow() {
    const auto path = fixture_path();
    write_fixture(path, 64, {'G', 'G', 'U', 'F'}, 3,
                  {std::numeric_limits<std::uint64_t>::max(), 2});
    bool rejected = false;
    try {
        (void)inference::GGUFReader{}.read(path);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    std::filesystem::remove(path);
    require(rejected, "tensor dimension products that overflow are rejected");
}

} // namespace

int main() {
    try {
        test_reads_header_metadata_arrays_and_tensor_info();
        test_rejects_invalid_magic_and_version();
        test_rejects_tensor_offset_outside_file();
        test_rejects_overlapping_known_tensor_ranges();
        test_reports_unknown_tensor_storage_without_claiming_full_validation();
        test_rejects_tensor_dimension_product_overflow();
        test_reports_target_quantization_layouts();
        test_rejects_quantized_first_dimension_misalignment();
        std::cout << "All GGUF reader tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GGUF reader test failure: " << error.what() << '\n';
        return 1;
    }
}
