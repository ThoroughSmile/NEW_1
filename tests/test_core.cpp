#include "inference/core/kernel_request.hpp"
#include "inference/core/device.hpp"
#include "inference/cpu/matmul_f32.hpp"
#include "inference/planning/cost_model.hpp"

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void test_reference_matmul() {
    const float lhs[] = {1, 2, 3, 4, 5, 6};       // 2x3
    const float rhs[] = {7, 8, 9, 10, 11, 12};   // 3x2
    float output[] = {-1, -1, -1, -1};

    inference::matmul_f32_reference(
        {lhs, 2, 3, 3}, {rhs, 3, 2, 2}, {output, 2, 2, 2});

    require(std::fabs(output[0] - 58.0F) < 1e-5F, "matmul [0,0]");
    require(std::fabs(output[1] - 64.0F) < 1e-5F, "matmul [0,1]");
    require(std::fabs(output[2] - 139.0F) < 1e-5F, "matmul [1,0]");
    require(std::fabs(output[3] - 154.0F) < 1e-5F, "matmul [1,1]");
}

void test_matmul_rejects_invalid_dimensions() {
    const float lhs[] = {1, 2, 3, 4};
    const float rhs[] = {1, 2, 3};
    float output[] = {0, 0};
    bool threw = false;
    try {
        inference::matmul_f32_reference(
            {lhs, 2, 2, 2}, {rhs, 3, 1, 1}, {output, 2, 1, 1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "matmul must reject mismatched dimensions");
}

void test_device_names() {
    require(std::string(inference::to_string(inference::DeviceKind::Cpu)) == "CPU",
            "CPU device label");
    require(std::string(inference::to_string(inference::DeviceKind::Vulkan)) == "Vulkan",
            "Vulkan device label");
}

inference::KernelRequest sample_request() {
    inference::KernelRequest request;
    request.operation = inference::OperationKind::MatrixMultiply;
    request.phase = inference::ExecutionPhase::Decode;
    request.activation_type = inference::ScalarType::F32;
    request.weight_type = inference::ScalarType::F32;
    request.shape = {1, 1024, 4096, 1};
    return request;
}

void test_cost_model_residency_and_exact_matching() {
    inference::CostModel model;
    const auto request = sample_request();

    model.record({request, "cpu:host", 100.0, 125.0, 3.0, 0.0, 0.0});
    model.record({request, "vulkan:0", 60.0, 75.0, 12.0, 20.0, 15.0});

    const auto resident = model.estimate(request, "vulkan:0", true, true);
    require(resident.has_value(), "exact GPU profile found");
    require(std::fabs(resident->total_us - 72.0) < 1e-9,
            "resident estimate excludes transfer times");

    const auto transferred = model.estimate(request, "vulkan:0", false, false);
    require(transferred.has_value(), "GPU profile with transfers found");
    require(std::fabs(transferred->total_us - 107.0) < 1e-9,
            "non-resident estimate includes measured transfers");

    auto unknown_shape = request;
    unknown_shape.shape.rows = 2;
    require(!model.estimate(unknown_shape, "vulkan:0", true, true).has_value(),
            "unmeasured shapes do not receive invented costs");
    require(model.profile_count() == 2, "profile count");
}

void test_cost_model_rejects_invalid_measurements() {
    inference::CostModel model;
    const auto request = sample_request();
    bool threw = false;
    try {
        model.record({request, "cpu:host", 0.0, 1.0, 0.0, 0.0, 0.0});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "zero median execution time must be rejected");
}

} // namespace

int main() {
    try {
        test_reference_matmul();
        test_matmul_rejects_invalid_dimensions();
        test_device_names();
        test_cost_model_residency_and_exact_matching();
        test_cost_model_rejects_invalid_measurements();
        std::cout << "All inference core tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failure: " << error.what() << '\n';
        return 1;
    }
}
