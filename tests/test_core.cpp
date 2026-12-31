#include "inference/core/kernel_request.hpp"
#include "inference/core/device.hpp"
#include "inference/cpu/cpu_backend.hpp"
#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/matmul_f32.hpp"
#include "inference/planning/cost_model.hpp"
#include "inference/vulkan/vulkan_backend.hpp"
#include "inference/vulkan/vulkan_matmul.hpp"
#include "inference/vulkan/weight_pool_allocator.hpp"

#include <algorithm>
#include <array>

#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void test_reference_matmul() {
    const float lhs[] = {1, 2, 3, 4, 5, 6};
    const float rhs[] = {7, 8, 9, 10, 11, 12};
    float output[] = {-1, -1, -1, -1};
    inference::matmul_f32_reference(
        {lhs, 2, 3, 3}, {rhs, 3, 2, 2}, {output, 2, 2, 2});
    require(std::fabs(output[0] - 58.0F) < 1e-5F, "reference [0,0]");
    require(std::fabs(output[1] - 64.0F) < 1e-5F, "reference [0,1]");
    require(std::fabs(output[2] - 139.0F) < 1e-5F, "reference [1,0]");
    require(std::fabs(output[3] - 154.0F) < 1e-5F, "reference [1,1]");
}

void test_optimized_matmul_matches_reference_with_tails() {
    constexpr std::size_t rows = 7, reduction = 19, columns = 11;
    std::vector<float> lhs(rows * reduction);
    std::vector<float> rhs(reduction * columns);
    std::vector<float> reference(rows * columns);
    std::vector<float> optimized(rows * columns);

    for (std::size_t i = 0; i < lhs.size(); ++i) {
        lhs[i] = static_cast<float>((i * 7U) % 31U) / 17.0F - 0.5F;
    }
    for (std::size_t i = 0; i < rhs.size(); ++i) {
        rhs[i] = static_cast<float>((i * 11U) % 37U) / 19.0F - 0.5F;
    }

    const inference::ConstMatrixViewF32 a{lhs.data(), rows, reduction, reduction};
    const inference::ConstMatrixViewF32 b{rhs.data(), reduction, columns, columns};
    inference::matmul_f32_reference(
        a, b, {reference.data(), rows, columns, columns});
    inference::matmul_f32_optimized(
        a, b, {optimized.data(), rows, columns, columns});

    for (std::size_t i = 0; i < reference.size(); ++i) {
        require(std::fabs(reference[i] - optimized[i]) < 1e-4F,
                "optimized matmul must match the reference kernel");
    }
}


void test_optimized_matmul_single_token_decode_path() {
    constexpr std::size_t rows = 13;
    constexpr std::size_t reduction = 257;
    constexpr std::size_t lhs_stride = 263;
    constexpr std::size_t output_stride = 2;

    std::vector<float> lhs(rows * lhs_stride, -77.0F);
    std::vector<float> rhs(reduction);
    std::vector<float> expected(rows * output_stride, -99.0F);
    std::vector<float> actual(rows * output_stride, -99.0F);

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < reduction; ++column) {
            lhs[row * lhs_stride + column] =
                static_cast<float>((row * 17U + column * 5U) % 41U) / 23.0F - 0.7F;
        }
    }
    for (std::size_t column = 0; column < reduction; ++column) {
        rhs[column] = static_cast<float>((column * 7U) % 29U) / 19.0F - 0.4F;
    }

    const inference::ConstMatrixViewF32 a{lhs.data(), rows, reduction, lhs_stride};
    const inference::ConstMatrixViewF32 b{rhs.data(), reduction, 1, 1};
    inference::matmul_f32_reference(
        a, b, {expected.data(), rows, 1, output_stride});
    inference::matmul_f32_optimized(
        a, b, {actual.data(), rows, 1, output_stride});

    for (std::size_t row = 0; row < rows; ++row) {
        require(std::fabs(actual[row * output_stride] - expected[row * output_stride]) < 2e-4F,
                "single-token GEMV matches the reference for non-vector-aligned dimensions");
        require(actual[row * output_stride + 1] == -99.0F,
                "single-token GEMV preserves output row padding");
    }
}

void test_optimized_matmul_parallel_shape() {
    // This workload crosses the dispatcher threshold and exercises row-parallel execution.
    constexpr std::size_t rows = 64, reduction = 512, columns = 128;
    std::vector<float> lhs(rows * reduction, 0.25F);
    std::vector<float> rhs(reduction * columns, 0.5F);
    std::vector<float> output(rows * columns);
    inference::matmul_f32_optimized(
        {lhs.data(), rows, reduction, reduction},
        {rhs.data(), reduction, columns, columns},
        {output.data(), rows, columns, columns});

    const float expected = static_cast<float>(reduction) * 0.125F;
    for (const auto value : output) {
        require(std::fabs(value - expected) < 1e-3F,
                "parallel optimized matmul result");
    }
}

void test_empty_matmul_shapes_are_safe() {
    const float lhs[] = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const float* no_rhs = nullptr;
    float* no_output = nullptr;

    // A non-empty row count with zero columns must not perform null-pointer arithmetic.
    inference::matmul_f32_reference(
        {lhs, 2, 3, 3}, {no_rhs, 3, 0, 0}, {no_output, 2, 0, 0});
    inference::matmul_f32_blocked(
        {lhs, 2, 3, 3}, {no_rhs, 3, 0, 0}, {no_output, 2, 0, 0});
    inference::matmul_f32_optimized(
        {lhs, 2, 3, 3}, {no_rhs, 3, 0, 0}, {no_output, 2, 0, 0});

    // An empty reduction produces a correctly zero-filled output.
    float zero_output[] = {9.0F, 9.0F, 9.0F, 9.0F};
    inference::matmul_f32_reference(
        {nullptr, 2, 0, 0}, {nullptr, 0, 2, 2}, {zero_output, 2, 2, 2});
    for (const auto value : zero_output) {
        require(value == 0.0F, "zero-length reduction produces zeros");
    }
}

void test_matmul_rejects_invalid_dimensions() {
    const float lhs[] = {1, 2, 3, 4};
    const float rhs[] = {1, 2, 3};
    float output[] = {0, 0};
    bool threw = false;
    try {
        inference::matmul_f32_optimized(
            {lhs, 2, 2, 2}, {rhs, 3, 1, 1}, {output, 2, 1, 1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "optimized matmul must reject mismatched dimensions");
}

void test_cpu_backend() {
    inference::CpuBackend backend;
    const auto devices = backend.enumerate_devices();

    require(backend.kind() == inference::DeviceKind::Cpu, "CPU backend kind");
    require(devices.size() == 1, "host CPU device is enumerated");
    require(devices.front().logical_processors > 0, "logical processor count");
    require(!devices.front().vendor.empty(), "CPU vendor string");

    inference::KernelRequest request;
    request.operation = inference::OperationKind::MatrixMultiply;
    request.activation_type = inference::ScalarType::F32;
    request.weight_type = inference::ScalarType::F32;
    require(backend.supports(request), "F32 matrix multiplication is supported");

    request.operation = inference::OperationKind::QuantizedMatrixMultiply;
    require(!backend.supports(request), "unimplemented quantized matmul is not advertised");
}

void test_buffer_pool_allocator_alignment_release_and_growth() {
    inference::BufferPoolAllocator allocator;
    allocator.reset(256);
    inference::BufferPoolAllocation first{}, second{}, third{};
    require(allocator.allocate(32, 64, first), "first pool allocation succeeds");
    require(allocator.allocate(48, 64, second), "second pool allocation succeeds");
    require(allocator.allocate(80, 128, third), "third pool allocation succeeds");
    require(first.offset % 64 == 0 && second.offset % 64 == 0
                && third.offset % 128 == 0,
            "pool offsets satisfy requested alignments");
    require(first.offset == 0 && second.offset == 64 && third.offset == 128,
            "aligned allocations do not overlap");

    auto stats = allocator.stats();
    require(stats.capacity_bytes == 256 && stats.live_bytes == 160
                && stats.free_bytes == 96 && stats.allocation_count == 3,
            "pool reports capacity, live bytes, free bytes, and allocation count");
    require(!allocator.release({second.offset, second.size + 1}),
            "pool rejects a release with the wrong allocation size");
    require(allocator.release(second), "pool releases a known allocation");
    require(allocator.release(first), "pool releases another known allocation");
    require(!allocator.release(first), "pool rejects a double release");
    require(allocator.release(third), "pool releases its final allocation");
    stats = allocator.stats();
    require(stats.live_bytes == 0 && stats.free_bytes == 256
                && stats.largest_free_block_bytes == 256
                && stats.allocation_count == 0,
            "adjacent released ranges coalesce into one free block");

    inference::BufferPoolAllocation retained{};
    require(allocator.allocate(32, 64, retained),
            "allocate a live slot before pool growth");
    const auto retained_offset = retained.offset;
    require(allocator.grow(512), "pool grows its capacity");
    require(!allocator.grow(512), "pool rejects no-op growth");
    inference::BufferPoolAllocation large{};
    require(allocator.allocate(200, 256, large), "grown pool satisfies larger allocation");
    require(large.offset % 256 == 0, "grown pool preserves large alignment");
    require(retained.offset == retained_offset
                && allocator.stats().allocation_count == 2,
            "growing the pool preserves existing live allocation offsets");
    require(allocator.release(large), "grown allocation can be released");
    require(allocator.release(retained), "pre-growth allocation can be released");
    stats = allocator.stats();
    require(stats.free_bytes == 512 && stats.largest_free_block_bytes == 512,
            "free ranges also coalesce across the original pool boundary");
    require(!allocator.allocate(1, 0, large), "pool rejects zero alignment");
    require(!allocator.allocate(0, 1, large), "pool rejects zero-sized allocation");
}

void test_buffer_pool_allocator_randomized_stress() {
    inference::BufferPoolAllocator allocator;
    allocator.reset(4096);

    std::vector<inference::BufferPoolAllocation> live;
    std::uint64_t expected_live_bytes = 0;
    std::uint64_t random_state = 0x9E3779B97F4A7C15ULL;
    const auto next_random = [&random_state]() {
        random_state ^= random_state << 13U;
        random_state ^= random_state >> 7U;
        random_state ^= random_state << 17U;
        return random_state;
    };
    constexpr std::array<std::uint64_t, 5> alignments{1, 4, 16, 64, 256};

    for (std::size_t operation = 0; operation < 25000; ++operation) {
        const auto choice = next_random();
        if (!live.empty() && choice % 3U == 0U) {
            const auto index = static_cast<std::size_t>(
                next_random() % static_cast<std::uint64_t>(live.size()));
            const auto allocation = live[index];
            require(allocator.release(allocation),
                    "random stress operation releases a live allocation");
            expected_live_bytes -= allocation.size;
            live[index] = live.back();
            live.pop_back();
        } else {
            const auto size = 1U + next_random() % 192U;
            const auto alignment = alignments[
                static_cast<std::size_t>(next_random() % alignments.size())];
            inference::BufferPoolAllocation allocation{};
            if (allocator.allocate(size, alignment, allocation)) {
                require(allocation.size == size && allocation.offset % alignment == 0,
                        "random allocation preserves size and alignment");
                require(allocation.offset <= allocator.capacity_bytes()
                            && allocation.size <= allocator.capacity_bytes() - allocation.offset,
                        "random allocation remains inside pool capacity");
                for (const auto& existing : live) {
                    const bool disjoint =
                        allocation.offset + allocation.size <= existing.offset
                        || existing.offset + existing.size <= allocation.offset;
                    require(disjoint, "random live allocations never overlap");
                }
                live.push_back(allocation);
                expected_live_bytes += size;
            }
        }

        if (operation != 0 && operation % 997U == 0U) {
            const auto new_capacity = allocator.capacity_bytes() + 1024U;
            require(allocator.grow(new_capacity),
                    "random stress pool grows while allocations remain live");
        }

        const auto stats = allocator.stats();
        require(stats.live_bytes == expected_live_bytes
                    && stats.allocation_count == live.size()
                    && stats.capacity_bytes == allocator.capacity_bytes()
                    && stats.free_bytes == stats.capacity_bytes - stats.live_bytes,
                "randomized allocator statistics match tracked live allocations");
        require(stats.largest_free_block_bytes <= stats.free_bytes,
                "randomized largest free block does not exceed total free space");
    }

    for (const auto& allocation : live) {
        require(allocator.release(allocation),
                "all randomized allocations can be released");
    }
    const auto final_stats = allocator.stats();
    require(final_stats.live_bytes == 0
                && final_stats.allocation_count == 0
                && final_stats.free_bytes == final_stats.capacity_bytes
                && final_stats.largest_free_block_bytes == final_stats.capacity_bytes,
            "randomized release sequence coalesces the entire pool");
}

void test_vulkan_discovery_contract() {
    inference::VulkanBackend backend;
    const auto report = backend.discover_devices();

    require(backend.kind() == inference::DeviceKind::Vulkan, "Vulkan backend kind");
    require(report.compiled_with_vulkan == inference::VulkanBackend::compiled_with_vulkan(),
            "compiled state is consistent");
    require(!report.diagnostic.empty(), "Vulkan probe always provides a diagnostic");
    require(backend.enumerate_devices().size() == report.devices.size(),
            "device enumeration matches the diagnostic report");

    inference::KernelRequest request;
    request.operation = inference::OperationKind::MatrixMultiply;
    require(backend.supports(request) == inference::VulkanBackend::matmul_shader_available(),
            "Vulkan backend advertises F32 matmul only when its shader is built");
}

void test_vulkan_matmul_when_available() {
    if (!inference::VulkanBackend::matmul_shader_available()) {
        std::cout << "Vulkan matmul integration skipped: Vulkan shader is not built.\n";
        return;
    }

    inference::VulkanBackend backend;
    const auto discovery = backend.discover_devices();
    const auto selected = std::find_if(discovery.devices.begin(), discovery.devices.end(),
        [](const inference::DeviceInfo& device) {
            return device.has_compute_queue;
        });
    if (selected == discovery.devices.end()) {
        std::cout << "Vulkan matmul integration skipped: no compute-capable device.\n";
        return;
    }

    inference::VulkanMatmulExecutor executor;
    std::string diagnostic;
    require(executor.initialize(selected->id, diagnostic),
            "Vulkan executor initialization: " + diagnostic);

    constexpr std::uint32_t rows = 5, reduction = 7, columns = 3;
    std::vector<float> lhs(rows * reduction);
    std::vector<float> rhs(reduction * columns);
    std::vector<float> expected(rows * columns);
    std::vector<float> actual(rows * columns);

    for (std::size_t i = 0; i < lhs.size(); ++i) {
        lhs[i] = static_cast<float>((i * 3U) % 13U) / 7.0F - 0.5F;
    }
    for (std::size_t i = 0; i < rhs.size(); ++i) {
        rhs[i] = static_cast<float>((i * 5U) % 17U) / 9.0F - 0.5F;
    }

    inference::matmul_f32_reference(
        {lhs.data(), rows, reduction, reduction},
        {rhs.data(), reduction, columns, columns},
        {expected.data(), rows, columns, columns});

    const auto result = executor.multiply(lhs, rhs, actual, rows, reduction, columns);
    require(result.success, "Vulkan matmul execution: " + result.diagnostic);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require(std::fabs(actual[i] - expected[i]) < 1e-4F,
                "Vulkan matmul must match CPU reference");
    }
    require(result.timings.total_us > 0.0, "Vulkan operation reports non-zero total time");
    require(result.timings.buffers_reallocated,
            "first Vulkan execution allocates its working buffers");

    std::fill(actual.begin(), actual.end(), 0.0F);
    const auto reused_result = executor.multiply(lhs, rhs, actual, rows, reduction, columns);
    require(reused_result.success, "second Vulkan execution: " + reused_result.diagnostic);
    require(!reused_result.timings.buffers_reallocated,
            "same-size repeated Vulkan execution reuses device and staging buffers");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require(std::fabs(actual[i] - expected[i]) < 1e-4F,
                "reused Vulkan buffers preserve output correctness");
    }

    // Exercise the tiled shader at and around its 8x8 workgroup boundaries.
    // The three dimensions independently cover row, column, and reduction tails.
    constexpr std::array<std::array<std::uint32_t, 3>, 7> tiled_shapes{{
        {1, 1, 1},
        {7, 7, 7},
        {8, 8, 8},
        {9, 9, 9},
        {15, 17, 16},
        {17, 15, 9},
        {9, 17, 15}
    }};
    for (std::size_t case_index = 0; case_index < tiled_shapes.size(); ++case_index) {
        const auto [case_rows, case_reduction, case_columns] = tiled_shapes[case_index];
        std::vector<float> case_lhs(
            static_cast<std::size_t>(case_rows) * case_reduction);
        std::vector<float> case_rhs(
            static_cast<std::size_t>(case_reduction) * case_columns);
        std::vector<float> case_expected(
            static_cast<std::size_t>(case_rows) * case_columns);
        std::vector<float> case_actual(case_expected.size());

        for (std::size_t i = 0; i < case_lhs.size(); ++i) {
            case_lhs[i] = static_cast<float>((i * 11U + case_index * 3U) % 29U)
                / 31.0F - 0.45F;
        }
        for (std::size_t i = 0; i < case_rhs.size(); ++i) {
            case_rhs[i] = static_cast<float>((i * 7U + case_index * 5U) % 23U)
                / 27.0F - 0.4F;
        }

        inference::matmul_f32_reference(
            {case_lhs.data(), case_rows, case_reduction, case_reduction},
            {case_rhs.data(), case_reduction, case_columns, case_columns},
            {case_expected.data(), case_rows, case_columns, case_columns});
        const auto tiled_result = executor.multiply(
            case_lhs, case_rhs, case_actual,
            case_rows, case_reduction, case_columns);
        require(tiled_result.success,
                "tiled Vulkan shape " + std::to_string(case_index)
                    + " executes: " + tiled_result.diagnostic);
        for (std::size_t i = 0; i < case_actual.size(); ++i) {
            require(std::fabs(case_actual[i] - case_expected[i]) < 1e-4F,
                    "tiled Vulkan shape " + std::to_string(case_index)
                        + " matches the CPU reference across tile boundaries");
        }
    }

    // Upload the fixed RHS once, then invoke the resident-weight path repeatedly.
    const auto weight_upload = executor.upload_rhs(rhs, reduction, columns);
    require(weight_upload.success, "resident RHS upload: " + weight_upload.diagnostic);
    require(weight_upload.total_us > 0.0, "resident RHS upload reports elapsed time");

    const auto resident_first = executor.multiply_with_resident_rhs(
        lhs, actual, rows, reduction, columns);
    require(resident_first.success,
            "first resident-RHS multiply: " + resident_first.diagnostic);
    require(resident_first.timings.gpu_timestamps_available
                == resident_first.timings.gpu_timing_valid
                && std::isfinite(resident_first.timings.device_execution_us)
                && resident_first.timings.device_execution_us >= 0.0,
            "one-shot resident-RHS API propagates device execution timing");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require(std::fabs(actual[i] - expected[i]) < 1e-4F,
                "resident-RHS first output matches CPU reference");
    }

    const auto resident_second = executor.multiply_with_resident_rhs(
        lhs, actual, rows, reduction, columns);
    require(resident_second.success,
            "second resident-RHS multiply: " + resident_second.diagnostic);
    require(!resident_second.timings.buffers_reallocated,
            "resident-RHS steady-state multiply reuses all working buffers");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require(std::fabs(actual[i] - expected[i]) < 1e-4F,
                "resident-RHS repeated output matches CPU reference");
    }

    auto changed_rhs = rhs;
    for (auto& value : changed_rhs) value *= 0.5F;
    const auto updated_weight_upload = executor.upload_rhs(changed_rhs, reduction, columns);
    require(updated_weight_upload.success,
            "resident RHS can be updated: " + updated_weight_upload.diagnostic);
    inference::matmul_f32_reference(
        {lhs.data(), rows, reduction, reduction},
        {changed_rhs.data(), reduction, columns, columns},
        {expected.data(), rows, columns, columns});
    const auto changed_weight_result = executor.multiply_with_resident_rhs(
        lhs, actual, rows, reduction, columns);
    require(changed_weight_result.success,
            "multiply after resident RHS update: " + changed_weight_result.diagnostic);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require(std::fabs(actual[i] - expected[i]) < 1e-4F,
                "updated resident RHS is used by the next operation");
    }

    const auto mismatched_resident = executor.multiply_with_resident_rhs(
        lhs, actual, rows, reduction + 1U, columns);
    require(!mismatched_resident.success,
            "resident RHS rejects an incompatible reduction dimension");


    // Keep multiple projections resident simultaneously and select them by handle.
    const auto missing_activation = executor.multiply_resident(columns);
    require(!missing_activation.success,
            "resident multiply rejects a missing initial activation");

    constexpr std::uint32_t chained_columns = 4;
    std::vector<float> second_rhs(columns * chained_columns);
    std::vector<float> intermediate(rows * columns);
    std::vector<float> chained_expected(rows * chained_columns);
    std::vector<float> chained_actual(rows * chained_columns);
    for (std::size_t i = 0; i < second_rhs.size(); ++i) {
        second_rhs[i] = static_cast<float>((i * 7U) % 19U) / 11.0F - 0.4F;
    }

    inference::matmul_f32_reference(
        {lhs.data(), rows, reduction, reduction},
        {rhs.data(), reduction, columns, columns},
        {intermediate.data(), rows, columns, columns});
    inference::matmul_f32_reference(
        {intermediate.data(), rows, columns, columns},
        {second_rhs.data(), columns, chained_columns, chained_columns},
        {chained_expected.data(), rows, chained_columns, chained_columns});

    const auto activation_upload = executor.upload_lhs(lhs, rows, reduction);
    require(activation_upload.success,
            "initial resident activation upload: " + activation_upload.diagnostic);

    std::vector<float> incompatible_rhs((reduction - 1U) * columns, 0.25F);
    const auto incompatible_weight = executor.upload_weight(
        incompatible_rhs, reduction - 1U, columns);
    require(incompatible_weight.success && incompatible_weight.handle != 0,
            "upload independent incompatible weight slot: " + incompatible_weight.diagnostic);
    const auto incompatible_step = executor.multiply_resident(
        incompatible_weight.handle, columns);
    require(!incompatible_step.success,
            "selected resident weight rejects incompatible activation dimensions");

    const auto first_weight = executor.upload_weight(rhs, reduction, columns);
    require(first_weight.success && first_weight.handle != 0,
            "upload first independent resident weight: " + first_weight.diagnostic);
    const auto second_weight = executor.upload_weight(
        second_rhs, columns, chained_columns);
    require(second_weight.success && second_weight.handle != 0,
            "upload second independent resident weight: " + second_weight.diagnostic);
    require(first_weight.handle != second_weight.handle
                && first_weight.handle != incompatible_weight.handle
                && second_weight.handle != incompatible_weight.handle,
            "each resident weight receives a unique handle");
    const auto pool_stats = executor.weight_pool_stats();
    require(pool_stats.resident_tensor_count == 4
                && pool_stats.resident_weight_count == 4
                && pool_stats.live_bytes >= rhs.size() * sizeof(float)
                && pool_stats.capacity_bytes >= pool_stats.live_bytes
                && pool_stats.largest_free_block_bytes <= pool_stats.free_bytes,
            "shared tensor pool tracks the active activation and all weight slots");

    const std::array<std::uint32_t, 3> generic_shape{2, 3, 4};
    const std::vector<float> generic_values(24, 0.25F);
    const auto generic_tensor = executor.upload_tensor_f32(generic_values, generic_shape);
    require(generic_tensor.success && generic_tensor.handle != 0,
            "generic rank-three F32 tensor uploads: " + generic_tensor.diagnostic);
    inference::VulkanTensorInfo generic_info;
    require(executor.tensor_info(generic_tensor.handle, generic_info),
            "generic resident tensor metadata can be queried");
    require(generic_info.element_type == inference::VulkanTensorElementType::Float32
                && generic_info.shape == std::vector<std::uint32_t>({2, 3, 4})
                && generic_info.element_count == 24
                && generic_info.byte_size == 24 * sizeof(float),
            "generic tensor metadata preserves shape, type, count, and byte size");
    std::string tensor_release_diagnostic;
    require(executor.release_tensor(generic_tensor.handle, tensor_release_diagnostic),
            "generic tensor can be released: " + tensor_release_diagnostic);
    require(!executor.tensor_info(generic_tensor.handle, generic_info),
            "released tensor metadata is no longer available");
    require(!executor.release_tensor(generic_tensor.handle, tensor_release_diagnostic),
            "generic tensor cannot be released twice");
    require(executor.tensor_pool_stats().resident_tensor_count == 4,
            "releasing generic tensor returns its allocation to the common pool");

    const std::array<std::uint32_t, 0> empty_shape{};
    const std::array<std::uint32_t, 2> zero_shape{2, 0};
    const std::array<std::uint32_t, 9> excessive_rank_shape{
        1, 1, 1, 1, 1, 1, 1, 1, 1
    };
    const std::array<std::uint32_t, 2> too_large_shape{5, 5};
    const auto invalid_rank = executor.upload_tensor_f32(generic_values, empty_shape);
    const auto invalid_dimension = executor.upload_tensor_f32(generic_values, zero_shape);
    const auto excessive_rank = executor.upload_tensor_f32(generic_values, excessive_rank_shape);
    const auto insufficient_data = executor.upload_tensor_f32(generic_values, too_large_shape);
    require(!invalid_rank.success && !invalid_dimension.success
                && !excessive_rank.success && !insufficient_data.success,
            "invalid tensor rank, dimensions, rank limit, and data size are rejected");
    require(executor.tensor_pool_stats().resident_tensor_count == 4,
            "invalid tensor uploads do not consume pool allocations");

    // Force the backing VkBuffer to grow while the first three handles remain live.
    const auto original_pool_capacity = pool_stats.capacity_bytes;
    std::vector<float> growth_weights(1024U * 1025U, 0.125F);
    const auto growth_weight = executor.upload_weight(growth_weights, 1024, 1025);
    require(growth_weight.success,
            "shared weight pool grows while existing weights remain resident: "
                + growth_weight.diagnostic);
    const auto grown_pool_stats = executor.weight_pool_stats();
    require(grown_pool_stats.capacity_bytes > original_pool_capacity
                && grown_pool_stats.resident_tensor_count == 5
                && grown_pool_stats.resident_weight_count == 5,
            "pool growth preserves the active activation and all weight handles");
    std::string growth_release_diagnostic;
    require(executor.release_weight(growth_weight.handle, growth_release_diagnostic),
            "large growth-test weight can be released: " + growth_release_diagnostic);
    const auto after_growth_release = executor.weight_pool_stats();
    require(after_growth_release.resident_tensor_count == 4
                && after_growth_release.resident_weight_count == 4,
            "releasing the growth-test weight returns its range to the shared pool");

    const auto first_chain_step = executor.multiply_resident(
        first_weight.handle, columns);
    require(first_chain_step.success,
            "first handle-selected resident operation: " + first_chain_step.diagnostic);
    require(first_chain_step.timings.readback_us == 0.0
                && first_chain_step.timings.upload_us == 0.0,
            "handle-selected resident operation has no host activation transfer");
    require(first_chain_step.timings.gpu_timestamps_available
                == first_chain_step.timings.gpu_timing_valid
                && std::isfinite(first_chain_step.timings.device_execution_us)
                && first_chain_step.timings.device_execution_us >= 0.0,
            "device timestamp availability and measured duration are reported consistently");
    const auto after_first_chain = executor.tensor_pool_stats();
    require(after_first_chain.resident_tensor_count == 4
                && after_first_chain.resident_weight_count == 4,
            "first generated activation occupies the shared pool and retires its input slot");

    const auto second_chain_step = executor.multiply_resident(
        second_weight.handle, chained_columns);
    require(second_chain_step.success,
            "second handle-selected resident operation: " + second_chain_step.diagnostic);
    require(second_chain_step.timings.readback_us == 0.0
                && second_chain_step.timings.upload_us == 0.0,
            "second handle-selected operation has no host activation transfer");
    require(second_chain_step.timings.gpu_timestamps_available
                == second_chain_step.timings.gpu_timing_valid
                && std::isfinite(second_chain_step.timings.device_execution_us)
                && second_chain_step.timings.device_execution_us >= 0.0,
            "second operation reports valid device timing or an explicit unsupported state");
    const auto after_second_chain = executor.tensor_pool_stats();
    require(after_second_chain.resident_tensor_count == 4
                && after_second_chain.resident_weight_count == 4,
            "second generated activation replaces the first without leaking pool slots");

    const auto chain_readback = executor.download_lhs(chained_actual);
    require(chain_readback.success,
            "final chain activation download: " + chain_readback.diagnostic);
    for (std::size_t i = 0; i < chained_actual.size(); ++i) {
        require(std::fabs(chained_actual[i] - chained_expected[i]) < 1e-4F,
                "two-operation chain using separately resident weights matches CPU reference");
    }

    std::string release_diagnostic;
    require(executor.release_weight(first_weight.handle, release_diagnostic),
            "first resident weight can be released: " + release_diagnostic);
    require(!executor.release_weight(first_weight.handle, release_diagnostic),
            "a resident weight cannot be released more than once");
    const auto released_weight_step = executor.multiply_resident(
        first_weight.handle, columns);
    require(!released_weight_step.success,
            "released resident weight handles cannot be reused");

    const auto remaining_activation = executor.upload_lhs(intermediate, rows, columns);
    require(remaining_activation.success,
            "new activation upload after releasing one weight: " + remaining_activation.diagnostic);
    const auto remaining_weight_step = executor.multiply_resident(
        second_weight.handle, chained_columns);
    require(remaining_weight_step.success,
            "independent second weight remains usable after releasing the first: "
                + remaining_weight_step.diagnostic);
    std::vector<float> remaining_output(rows * chained_columns);
    const auto remaining_readback = executor.download_lhs(remaining_output);
    require(remaining_readback.success,
            "remaining weight result readback: " + remaining_readback.diagnostic);
    for (std::size_t i = 0; i < remaining_output.size(); ++i) {
        require(std::fabs(remaining_output[i] - chained_expected[i]) < 1e-4F,
                "retained second weight still produces the expected output");
    }

    std::vector<float> undersized_output(remaining_output.size() - 1);
    const auto undersized_readback = executor.download_lhs(undersized_output);
    require(!undersized_readback.success,
            "resident activation readback rejects undersized output spans");

}

void test_feature_unknown_is_not_reported_as_unsupported() {
    inference::DeviceFeatures features;
    require(features.fp16_arithmetic == inference::FeatureSupport::Unknown,
            "unqueried FP16 support remains unknown");
    require(features.cooperative_matrix == inference::FeatureSupport::Unknown,
            "unqueried cooperative-matrix support remains unknown");
    require(std::string(inference::to_string(features.bf16_arithmetic)) == "unknown",
            "unknown capability has an explicit display value");
}

void test_cost_model_residency_and_exact_matching() {
    inference::CostModel model;
    inference::KernelRequest request;
    request.operation = inference::OperationKind::MatrixMultiply;
    request.phase = inference::ExecutionPhase::Decode;
    request.activation_type = inference::ScalarType::F32;
    request.weight_type = inference::ScalarType::F32;
    request.shape = {1, 1024, 4096, 1};

    model.record({request, "cpu:host", 100.0, 125.0, 3.0, 0.0, 0.0});
    // GPU profile: execution 60, launch 12, transfers 20+15,
    // synchronization 4, and cooperative merge 6 microseconds.
    model.record({request, "vulkan:0", 60.0, 75.0, 12.0, 20.0, 15.0, 4.0, 6.0});

    const auto resident = model.estimate(request, "vulkan:0", true, true);
    require(resident.has_value(), "exact GPU profile found");
    require(std::fabs(resident->total_us - 82.0) < 1e-9,
            "resident estimate includes synchronization and merge but excludes transfers");
    require(std::fabs(resident->p90_total_us - 97.0) < 1e-9,
            "resident p90 estimate preserves execution tail latency");

    const auto transferred = model.estimate(request, "vulkan:0", false, false);
    require(transferred.has_value(), "GPU profile with transfers found");
    require(std::fabs(transferred->total_us - 117.0) < 1e-9,
            "non-resident estimate includes measured transfers, synchronization, and merge");
    require(std::fabs(transferred->p90_total_us - 132.0) < 1e-9,
            "non-resident p90 estimate includes the same measured overheads");

    auto unknown_shape = request;
    unknown_shape.shape.rows = 2;
    require(!model.estimate(unknown_shape, "vulkan:0", true, true).has_value(),
            "unmeasured shapes do not receive invented costs");
}

void test_cost_model_rejects_invalid_measurements() {
    inference::CostModel model;
    inference::KernelRequest request;
    bool threw = false;
    try {
        model.record({request, "cpu:host", 0.0, 1.0, 0.0, 0.0, 0.0});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "zero median execution time must be rejected");

    threw = false;
    try {
        model.record({request, "cpu:host", 5.0, 6.0, 0.0, 0.0, 0.0, -1.0, 0.0});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "negative synchronization time must be rejected");
}

} // namespace

int main() {
    try {
        test_reference_matmul();
        test_optimized_matmul_matches_reference_with_tails();
        test_optimized_matmul_single_token_decode_path();
        test_optimized_matmul_parallel_shape();
        test_empty_matmul_shapes_are_safe();
        test_matmul_rejects_invalid_dimensions();
        test_cpu_backend();
        test_buffer_pool_allocator_alignment_release_and_growth();
        test_buffer_pool_allocator_randomized_stress();
        test_vulkan_discovery_contract();
        test_vulkan_matmul_when_available();
        test_feature_unknown_is_not_reported_as_unsupported();
        test_cost_model_residency_and_exact_matching();
        test_cost_model_rejects_invalid_measurements();
        require(std::string(inference::to_string(inference::DeviceKind::Vulkan)) == "Vulkan",
                "Vulkan device label");
        std::cout << "All inference core tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failure: " << error.what() << '\n';
        return 1;
    }
}
