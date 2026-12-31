#pragma once

#include <cstdint>

namespace inference {

enum class OperationKind {
    MatrixMultiply,
    QuantizedMatrixMultiply,
    EmbeddingLookup,
    Normalization,
    Attention,
    GatedDeltaNet,
    Elementwise
};

enum class ExecutionPhase { Prefill, Decode };
enum class ScalarType { F32, F16, BF16, I8, Q4, Q5, Q8 };

struct KernelShape {
    // Matrix interpretation: [rows, reduction] x [reduction, columns].
    std::uint64_t rows{0};
    std::uint64_t reduction{0};
    std::uint64_t columns{0};
    std::uint64_t batch{1};

    bool operator==(const KernelShape&) const = default;
};

struct KernelRequest {
    OperationKind operation{OperationKind::MatrixMultiply};
    ExecutionPhase phase{ExecutionPhase::Decode};
    ScalarType activation_type{ScalarType::F32};
    ScalarType weight_type{ScalarType::F32};
    KernelShape shape;

    bool operator==(const KernelRequest&) const = default;
};

} // namespace inference
