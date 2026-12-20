#include "inference/model/gguf_reader.hpp"
#include "inference/model/qwen35_config.hpp"
#include "inference/model/qwen35_tensor_schema.hpp"
#include "inference/model/qwen35_tokenizer.hpp"

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

namespace {

struct TypeTotals {
    std::uint64_t tensors{0};
    std::uint64_t encoded_bytes{0};
    bool has_unknown_size{false};
};

void print_metadata_value(const inference::GGUFScalar& value) {
    std::visit([](const auto& item) {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, std::string>) {
            std::cout << item;
        } else if constexpr (std::is_same_v<T, bool>) {
            std::cout << (item ? "true" : "false");
        } else {
            std::cout << item;
        }
    }, value);
}

void print_metadata(const inference::GGUFFile& file, std::string_view key,
                    std::string_view label) {
    const auto* metadata = file.find_metadata(key);
    if (!metadata || metadata->is_array()) return;
    const auto* value = metadata->scalar();
    if (!value) return;
    std::cout << label << ": ";
    print_metadata_value(*value);
    std::cout << '\n';
}

void print_architecture_setting(const inference::GGUFFile& file,
                                std::string_view architecture,
                                std::string_view suffix,
                                std::string_view label) {
    if (architecture.empty()) return;
    const std::string key = std::string(architecture) + "." + std::string(suffix);
    const auto value = file.get_unsigned(key);
    if (value) std::cout << label << ": " << *value << '\n';
}

void print_tensor_shape(const inference::GGUFTensorInfo& tensor) {
    std::cout << '[';
    for (std::size_t index = 0; index < tensor.dimensions.size(); ++index) {
        if (index != 0) std::cout << ", ";
        std::cout << tensor.dimensions[index];
    }
    std::cout << ']';
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3
        || (argc == 3 && std::string_view(argv[2]) != "--tensors")) {
        std::cerr << "Usage: inference_model_inspect <model.gguf> [--tensors]\n";
        return 2;
    }

    const std::filesystem::path path(argv[1]);
    try {
        const auto file = inference::GGUFReader{}.read(path);
        const auto architecture = file.get_string("general.architecture").value_or("");

        std::map<std::uint32_t, TypeTotals> type_totals;
        std::uint64_t known_tensor_bytes = 0;
        std::uint64_t unknown_type_count = 0;

        for (const auto& tensor : file.tensors) {
            auto& totals = type_totals[tensor.ggml_type];
            ++totals.tensors;
            if (tensor.byte_size) {
                totals.encoded_bytes += *tensor.byte_size;
                known_tensor_bytes += *tensor.byte_size;
            } else {
                totals.has_unknown_size = true;
                ++unknown_type_count;
            }
        }

        std::cout << "GGUF model manifest\n";
        std::cout << "File: " << path.string() << '\n';
        std::cout << "Size: " << file.file_size << " bytes\n";
        std::cout << "Version: " << file.version << '\n';
        std::cout << "Tensor data offset: " << file.tensor_data_offset << '\n';
        print_metadata(file, "general.name", "Name");
        print_metadata(file, "general.architecture", "Architecture");
        print_metadata(file, "general.file_type", "File quantization type");
        print_metadata(file, "general.quantization_version", "Quantization version");

        print_architecture_setting(file, architecture, "context_length", "Context length");
        print_architecture_setting(file, architecture, "embedding_length", "Embedding length");
        print_architecture_setting(file, architecture, "block_count", "Layer count");
        print_architecture_setting(file, architecture, "feed_forward_length", "Feed-forward length");

        std::cout << "\nTokenizer\n";
        print_metadata(file, "tokenizer.ggml.model", "Model");
        const auto* tokens = file.find_metadata("tokenizer.ggml.tokens");
        const auto* merges = file.find_metadata("tokenizer.ggml.merges");
        if (tokens && tokens->is_array()) std::cout << "Vocabulary entries: " << tokens->array()->size() << '\n';
        if (merges && merges->is_array()) std::cout << "Merge entries: " << merges->array()->size() << '\n';
        print_metadata(file, "tokenizer.ggml.bos_token_id", "BOS token ID");
        print_metadata(file, "tokenizer.ggml.eos_token_id", "EOS token ID");
        print_metadata(file, "tokenizer.ggml.unknown_token_id", "Unknown token ID");
        print_metadata(file, "tokenizer.ggml.add_bos_token", "Add BOS token");

        if (architecture == "qwen35") {
            const auto config = inference::Qwen35Config::from_gguf(file);
            const auto tokenizer = inference::Qwen35Tokenizer::from_gguf(file);
            const auto validation = inference::Qwen35TensorSchema::validate(file, config);
            std::cout << "\nQwen3.5-0.8B compatibility\n";
            std::cout << "Embedding size: " << config.embedding_length << '\n';
            std::cout << "Layers: " << config.block_count << '\n';
            std::cout << "Vocabulary: " << tokenizer.vocabulary_size() << '\n';
            std::cout << "Tokenizer: loaded\n";
            std::cout << "Tensor schema: " << (validation.ok() ? "valid" : "invalid") << '\n';
            for (const auto& warning : validation.warnings) {
                std::cout << "Warning: " << warning << '\n';
            }
            for (const auto& error : validation.errors) {
                std::cerr << "Schema error: " << error << '\n';
            }
            if (!validation.ok()) return 1;
        }

        std::cout << "\nTensors\n";
        std::cout << "Tensor count: " << file.tensors.size() << '\n';
        std::cout << "Known encoded bytes: " << known_tensor_bytes << '\n';
        std::cout << "Tensor range validation: "
                  << (file.tensor_ranges_validated ? "complete for recognized types" : "incomplete; unknown tensor types present")
                  << '\n';
        for (const auto& [type, totals] : type_totals) {
            std::cout << "  " << inference::get_ggml_type_name(type)
                      << " (type " << type << "): " << totals.tensors
                      << " tensors, " << totals.encoded_bytes << " bytes";
            if (totals.has_unknown_size) std::cout << " (size not validated)";
            std::cout << '\n';
        }

        if (argc == 3) {
            std::cout << "\nTensor descriptors\n";
            for (const auto& tensor : file.tensors) {
                std::cout << tensor.name << " ";
                print_tensor_shape(tensor);
                std::cout << " " << inference::get_ggml_type_name(tensor.ggml_type)
                          << " offset=" << tensor.offset << " bytes=";
                if (tensor.byte_size) std::cout << *tensor.byte_size;
                else std::cout << "unknown";
                std::cout << '\n';
            }
        }

        if (!file.tensor_ranges_validated || unknown_type_count != 0) {
            std::cerr << "\nWarning: at least one tensor encoding is not recognized; "
                         "the manifest is not fully byte-range validated.\n";
            return 1;
        }
        return 0;
    } catch (const inference::GGUFError& error) {
        std::cerr << "Invalid or unsupported GGUF file: " << error.what() << '\n';
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "Could not inspect model: " << error.what() << '\n';
        return 1;
    }
}
