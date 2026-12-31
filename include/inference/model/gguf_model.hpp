#pragma once

#include "inference/model/gguf_reader.hpp"

#include <cstddef>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace inference {

struct GGUFModelLoadLimits {
    // A defensive ceiling for the in-memory tensor payload. The target 0.8B
    // Q4_K_M model is well below this default.
    std::uint64_t max_tensor_storage_bytes{8ULL * 1024ULL * 1024ULL * 1024ULL};
};

class GGUFLoadedModel {
public:
    GGUFFile file;
    std::vector<std::byte> tensor_storage;

    [[nodiscard]] const GGUFTensorInfo* find_tensor(std::string_view name) const noexcept;
    [[nodiscard]] std::span<const std::byte> tensor_payload(
        const GGUFTensorInfo& tensor) const;
    [[nodiscard]] std::span<const std::byte> tensor_payload(
        std::string_view tensor_name) const;
};

class GGUFModelLoader {
public:
    explicit GGUFModelLoader(
        GGUFReadLimits read_limits = {},
        GGUFModelLoadLimits load_limits = {});

    [[nodiscard]] GGUFLoadedModel load(const std::filesystem::path& path) const;
    // Read and validate GGUF metadata/tensor ranges without copying the
    // encoded model payload into NEW_1-managed memory. Used by the upstream
    // llama.cpp runtime, which maps and owns the tensor data itself.
    [[nodiscard]] GGUFLoadedModel load_metadata(const std::filesystem::path& path) const;

private:
    GGUFReader reader_;
    GGUFModelLoadLimits load_limits_;
};

} // namespace inference
