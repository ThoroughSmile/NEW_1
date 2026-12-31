#include "inference/model/gguf_model.hpp"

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
    if constexpr (std::is_floating_point_v<T>) bits = std::bit_cast<Bits>(value);
    else bits = static_cast<Bits>(value);
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        output.put(static_cast<char>((bits >> (i * 8U)) & 0xffU));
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
    return std::filesystem::temp_directory_path() / "new1_gguf_model_loader_test.gguf";
}

void write_fixture(const std::filesystem::path& path, std::uint32_t second_type = 1) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(output), "could not create model fixture");
    output.write("GGUF", 4);
    write_little_endian(output, std::uint32_t{3});
    write_little_endian(output, std::uint64_t{2});
    write_little_endian(output, std::uint64_t{1});

    write_string(output, "general.alignment");
    write_little_endian(output, std::uint32_t{4});
    write_little_endian(output, std::uint32_t{32});

    write_tensor(output, "token_embd.weight", {2, 4}, 0, 0);
    write_tensor(output, "output_norm.weight", {4}, second_type, 32);

    const auto position = static_cast<std::uint64_t>(output.tellp());
    const auto aligned = (position + 31U) & ~std::uint64_t{31U};
    for (auto i = position; i < aligned; ++i) output.put('\0');

    for (std::uint32_t i = 1; i <= 8; ++i) {
        write_little_endian(output, static_cast<float>(i));
    }
    for (const std::uint16_t half : std::array<std::uint16_t, 4>{0x3e00, 0xc000, 0x0000, 0x3c00}) {
        write_little_endian(output, half);
    }
    output.close();
    require(static_cast<bool>(output), "could not finish model fixture");
}

void test_loads_tensor_data_and_resolves_names() {
    const auto path = fixture_path();
    write_fixture(path);
    try {
        const auto model = inference::GGUFModelLoader{}.load(path);
        require(model.file.tensors.size() == 2, "both tensor descriptors loaded");
        require(model.tensor_storage.size() == 40, "only tensor data region loaded");
        const auto* embedding = model.find_tensor("token_embd.weight");
        require(embedding != nullptr, "tensor name lookup");
        const auto payload = model.tensor_payload(*embedding);
        require(payload.size() == 32, "embedding payload size");
        require(std::bit_cast<float>(static_cast<std::uint32_t>(
                    std::to_integer<unsigned char>(payload[0])
                    | (std::to_integer<unsigned char>(payload[1]) << 8U)
                    | (std::to_integer<unsigned char>(payload[2]) << 16U)
                    | (std::to_integer<unsigned char>(payload[3]) << 24U))) == 1.0F,
                "tensor payload byte offsets resolve relative to tensor data");
        require(model.tensor_payload("output_norm.weight").size() == 8,
                "name-based payload lookup");
    } catch (...) {
        std::filesystem::remove(path);
        throw;
    }
    std::filesystem::remove(path);
}

void test_rejects_unknown_tensor_storage() {
    const auto path = fixture_path();
    write_fixture(path, 999);
    bool rejected = false;
    try {
        (void)inference::GGUFModelLoader{}.load(path);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    std::filesystem::remove(path);
    require(rejected, "model loader refuses tensors without verified storage sizes");
}

void test_enforces_load_limit_and_descriptor_identity() {
    const auto path = fixture_path();
    write_fixture(path);
    bool rejected = false;
    try {
        inference::GGUFModelLoader loader({}, inference::GGUFModelLoadLimits{16});
        (void)loader.load(path);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    require(rejected, "configured tensor storage limit enforced");

    const auto model = inference::GGUFModelLoader{}.load(path);
    auto forged = model.file.tensors.front();
    forged.offset = 1;
    rejected = false;
    try {
        (void)model.tensor_payload(forged);
    } catch (const inference::GGUFError&) {
        rejected = true;
    }
    std::filesystem::remove(path);
    require(rejected, "foreign or altered tensor descriptors are rejected");
}

} // namespace

int main() {
    try {
        test_loads_tensor_data_and_resolves_names();
        test_rejects_unknown_tensor_storage();
        test_enforces_load_limit_and_descriptor_identity();
        std::cout << "All GGUF model loader tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GGUF model loader test failure: " << error.what() << '\n';
        return 1;
    }
}
