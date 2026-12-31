#include "inference/model/gguf_model.hpp"

#include <fstream>
#include <limits>
#include <string>
#include <stdexcept>

namespace inference {
namespace {

void read_exact(std::istream& input, std::byte* destination, std::size_t size) {
    if (size == 0) return;
    input.read(reinterpret_cast<char*>(destination), static_cast<std::streamsize>(size));
    if (!input || static_cast<std::size_t>(input.gcount()) != size) {
        throw GGUFError("Unexpected end of file while loading GGUF tensor data.");
    }
}

} // namespace

const GGUFTensorInfo* GGUFLoadedModel::find_tensor(std::string_view name) const noexcept {
    for (const auto& tensor : file.tensors) {
        if (tensor.name == name) return &tensor;
    }
    return nullptr;
}

std::span<const std::byte> GGUFLoadedModel::tensor_payload(
    const GGUFTensorInfo& tensor) const {
    const auto* known = find_tensor(tensor.name);
    if (!known || known->offset != tensor.offset
        || known->byte_size != tensor.byte_size || known->ggml_type != tensor.ggml_type) {
        throw GGUFError("Tensor descriptor does not belong to this loaded GGUF model.");
    }
    if (!tensor.byte_size) {
        throw GGUFError("Tensor payload size is unknown; the GGUF file is not fully validated.");
    }
    if (tensor.offset > tensor_storage.size()
        || *tensor.byte_size > tensor_storage.size() - static_cast<std::size_t>(tensor.offset)) {
        throw GGUFError("Tensor payload range falls outside the loaded tensor storage.");
    }
    return std::span<const std::byte>(
        tensor_storage.data() + static_cast<std::size_t>(tensor.offset),
        static_cast<std::size_t>(*tensor.byte_size));
}

std::span<const std::byte> GGUFLoadedModel::tensor_payload(
    std::string_view tensor_name) const {
    const auto* tensor = find_tensor(tensor_name);
    if (!tensor) {
        throw GGUFError("GGUF tensor was not found: " + std::string(tensor_name));
    }
    return tensor_payload(*tensor);
}

GGUFModelLoader::GGUFModelLoader(
    GGUFReadLimits read_limits,
    GGUFModelLoadLimits load_limits)
    : reader_(read_limits), load_limits_(load_limits) {
    if (load_limits_.max_tensor_storage_bytes == 0) {
        throw std::invalid_argument("GGUF tensor storage limit must be non-zero.");
    }
}

GGUFLoadedModel GGUFModelLoader::load_metadata(const std::filesystem::path& path) const {
    GGUFLoadedModel model;
    model.file = reader_.read(path);

    if (!model.file.tensor_ranges_validated) {
        throw GGUFError("GGUF contains unknown tensor storage types; refusing to load unvalidated ranges.");
    }
    for (const auto& tensor : model.file.tensors) {
        if (!tensor.byte_size) {
            throw GGUFError("GGUF tensor has no validated encoded byte size: " + tensor.name);
        }
    }

    // tensor_storage intentionally remains empty. The native llama.cpp model
    // object maps the original GGUF file and owns all tensor reads.
    return model;
}

GGUFLoadedModel GGUFModelLoader::load(const std::filesystem::path& path) const {
    GGUFLoadedModel model;
    model.file = reader_.read(path);

    if (!model.file.tensor_ranges_validated) {
        throw GGUFError("GGUF contains unknown tensor storage types; refusing to load unvalidated ranges.");
    }
    for (const auto& tensor : model.file.tensors) {
        if (!tensor.byte_size) {
            throw GGUFError("GGUF tensor has no validated encoded byte size: " + tensor.name);
        }
    }

    const std::uint64_t storage_size =
        model.file.file_size - model.file.tensor_data_offset;
    if (storage_size > load_limits_.max_tensor_storage_bytes) {
        throw GGUFError("GGUF tensor storage exceeds the configured in-memory load limit.");
    }
    if (storage_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())
        || storage_size > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        throw GGUFError("GGUF tensor storage is too large for this process.");
    }

    model.tensor_storage.resize(static_cast<std::size_t>(storage_size));
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw GGUFError("Could not reopen GGUF file for tensor data loading.");
    }
    input.seekg(static_cast<std::streamoff>(model.file.tensor_data_offset), std::ios::beg);
    if (!input) {
        throw GGUFError("Could not seek to the GGUF tensor data section.");
    }
    read_exact(input, model.tensor_storage.data(), model.tensor_storage.size());
    return model;
}

} // namespace inference
