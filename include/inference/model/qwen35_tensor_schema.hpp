#pragma once

#include "inference/model/gguf_reader.hpp"
#include "inference/model/qwen35_config.hpp"

#include <string>
#include <vector>

namespace inference {

struct Qwen35ModelValidation {
    bool mtp_available{false};
    std::vector<std::string> errors;
    std::vector<std::string> warnings;

    [[nodiscard]] bool ok() const noexcept { return errors.empty(); }
};

class Qwen35TensorSchema {
public:
    [[nodiscard]] static Qwen35ModelValidation validate(
        const GGUFFile& file,
        const Qwen35Config& config);
};

} // namespace inference
