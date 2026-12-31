#include "inference/cpu/cpu_backend.hpp"
#include "inference/cpu/matmul_f32.hpp"
#include "inference/vulkan/vulkan_backend.hpp"
#include "inference/vulkan/vulkan_matmul.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <span>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Workload {
    std::string_view name;
    std::uint32_t rows;
    std::uint32_t reduction;
    std::uint32_t columns;
};

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

bool benchmark_workload(
    inference::VulkanMatmulExecutor& gpu,
    const Workload& workload,
    std::span<const float> rhs,
    inference::VulkanWeightHandle weight_handle
) {
    const std::size_t lhs_count =
        static_cast<std::size_t>(workload.rows) * workload.reduction;
    const std::size_t rhs_count =
        static_cast<std::size_t>(workload.reduction) * workload.columns;
    const std::size_t output_count =
        static_cast<std::size_t>(workload.rows) * workload.columns;

    if (rhs.size() < rhs_count) {
        std::cerr << "Resident RHS span is too small for " << workload.name << '\n';
        return false;
    }

    std::vector<float> lhs(lhs_count);
    std::vector<float> base_lhs(lhs_count);
    std::vector<float> cpu_output(output_count);
    std::vector<float> gpu_output(output_count);

    for (std::size_t i = 0; i < lhs.size(); ++i) {
        lhs[i] = static_cast<float>((i * 13U) % 101U) / 101.0F - 0.5F;
    }
    base_lhs = lhs;

    const inference::ConstMatrixViewF32 a{
        lhs.data(), workload.rows, workload.reduction, workload.reduction};
    const inference::ConstMatrixViewF32 b{
        rhs.data(), workload.reduction, workload.columns, workload.columns};
    const inference::MatrixViewF32 cpu_result{
        cpu_output.data(), workload.rows, workload.columns, workload.columns};

    // Warm both implementations. The pooled RHS was uploaded once by main().
    inference::matmul_f32_optimized(a, b, cpu_result);
    const auto warmup_upload = gpu.upload_lhs(lhs, workload.rows, workload.reduction);
    if (!warmup_upload.success) {
        std::cerr << "GPU activation warm-up failed for " << workload.name
                  << ": " << warmup_upload.diagnostic << '\n';
        return false;
    }
    const auto warmup_compute = gpu.multiply_resident(weight_handle, workload.columns);
    if (!warmup_compute.success) {
        std::cerr << "GPU resident-pool warm-up failed for " << workload.name
                  << ": " << warmup_compute.diagnostic << '\n';
        return false;
    }
    const auto warmup_readback = gpu.download_lhs(gpu_output);
    if (!warmup_readback.success) {
        std::cerr << "GPU warm-up readback failed for " << workload.name
                  << ": " << warmup_readback.diagnostic << '\n';
        return false;
    }

    constexpr std::size_t repetitions = 5;
    std::vector<double> cpu_times;
    std::vector<double> gpu_total_times;
    std::vector<double> gpu_dispatch_times;
    std::vector<double> gpu_device_execution_times;
    std::vector<double> gpu_activation_upload_times;
    bool gpu_timestamps_supported = false;
    bool gpu_timestamp_support_initialized = false;
    bool gpu_device_timing_valid = true;
    std::vector<double> gpu_readback_times;
    cpu_times.reserve(repetitions);
    gpu_total_times.reserve(repetitions);
    gpu_dispatch_times.reserve(repetitions);
    gpu_device_execution_times.reserve(repetitions);
    gpu_activation_upload_times.reserve(repetitions);
    gpu_readback_times.reserve(repetitions);

    for (std::size_t repeat = 0; repeat < repetitions; ++repeat) {
        // Emulate changing activations while keeping model weights resident.
        const float scale = 1.0F + static_cast<float>(repeat) * 0.01F;
        for (std::size_t i = 0; i < lhs.size(); ++i) {
            lhs[i] = base_lhs[i] * scale;
        }

        const auto cpu_start = Clock::now();
        inference::matmul_f32_optimized(a, b, cpu_result);
        const auto cpu_stop = Clock::now();
        cpu_times.push_back(
            std::chrono::duration<double, std::micro>(cpu_stop - cpu_start).count());

        const auto activation_upload = gpu.upload_lhs(
            lhs, workload.rows, workload.reduction);
        if (!activation_upload.success) {
            std::cerr << "GPU activation upload failed for " << workload.name
                      << ": " << activation_upload.diagnostic << '\n';
            return false;
        }
        const auto gpu_compute = gpu.multiply_resident(weight_handle, workload.columns);
        if (!gpu_compute.success) {
            std::cerr << "GPU resident-pool matrix execution failed for " << workload.name
                      << ": " << gpu_compute.diagnostic << '\n';
            return false;
        }
        const auto readback = gpu.download_lhs(gpu_output);
        if (!readback.success) {
            std::cerr << "GPU output readback failed for " << workload.name
                      << ": " << readback.diagnostic << '\n';
            return false;
        }
        gpu_total_times.push_back(
            activation_upload.total_us + gpu_compute.timings.total_us + readback.timings.total_us);
        gpu_dispatch_times.push_back(gpu_compute.timings.dispatch_wait_us);
        if (!gpu_timestamp_support_initialized) {
            gpu_timestamps_supported = gpu_compute.timings.gpu_timestamps_available;
            gpu_timestamp_support_initialized = true;
        } else if (gpu_timestamps_supported != gpu_compute.timings.gpu_timestamps_available) {
            std::cerr << "GPU timestamp support changed during a single benchmark workload.\n";
            return false;
        }
        if (gpu_compute.timings.gpu_timing_valid) {
            gpu_device_execution_times.push_back(gpu_compute.timings.device_execution_us);
        } else {
            gpu_device_timing_valid = false;
        }
        gpu_activation_upload_times.push_back(activation_upload.upload_us);
        gpu_readback_times.push_back(readback.timings.readback_us);
        if (activation_upload.buffers_reallocated
            || gpu_compute.timings.buffers_reallocated
            || readback.timings.buffers_reallocated) {
            std::cerr << "Unexpected GPU allocation or pool growth during steady-state benchmark.\n";
            return false;
        }
    }

    float max_absolute_error = 0.0F;
    for (std::size_t i = 0; i < output_count; ++i) {
        max_absolute_error = std::max(max_absolute_error,
            std::fabs(cpu_output[i] - gpu_output[i]));
    }
    if (max_absolute_error > 1e-3F) {
        std::cerr << "CPU/GPU result mismatch for " << workload.name
                  << "; max absolute error = " << max_absolute_error << '\n';
        return false;
    }

    const double cpu_median = median(cpu_times);
    const double gpu_median = median(gpu_total_times);
    const double speedup = gpu_median > 0.0 ? cpu_median / gpu_median : 0.0;
    const bool device_timing_valid = gpu_timestamps_supported
        && gpu_device_timing_valid
        && gpu_device_execution_times.size() == repetitions;
    const double device_execution_median = device_timing_valid
        ? median(gpu_device_execution_times) : 0.0;
    const char* timestamp_status = !gpu_timestamps_supported
        ? "unsupported" : (device_timing_valid ? "valid" : "unavailable");

    std::cout << workload.name << ','
              << workload.rows << ','
              << workload.reduction << ','
              << workload.columns << ','
              << std::fixed << std::setprecision(2)
              << cpu_median << ','
              << gpu_median << ','
              << median(gpu_activation_upload_times) << ','
              << median(gpu_dispatch_times) << ','
              << device_execution_median << ','
              << timestamp_status << ','
              << median(gpu_readback_times) << ','
              << speedup << ','
              << max_absolute_error << '\n';
    return true;
}

} // namespace

int main() {
    inference::VulkanBackend backend;
    const auto discovery = backend.discover_devices();

    if (!inference::VulkanBackend::matmul_shader_available()) {
        std::cerr << "Vulkan shader is not available in this build.\n";
        return 2;
    }

    const auto selected_discrete = std::find_if(discovery.devices.begin(), discovery.devices.end(),
        [](const inference::DeviceInfo& device) {
            return device.has_compute_queue && device.discrete_device;
        });
    const auto selected_gpu = selected_discrete == discovery.devices.end()
        ? std::find_if(discovery.devices.begin(), discovery.devices.end(),
            [](const inference::DeviceInfo& device) {
                return device.has_compute_queue && device.integrated_device;
            })
        : selected_discrete;
    if (selected_gpu == discovery.devices.end()) {
        std::cerr << "No physical integrated or discrete Vulkan GPU was discovered.\n";
        return 2;
    }

    inference::VulkanMatmulExecutor gpu;
    std::string diagnostic;
    if (!gpu.initialize(selected_gpu->id, diagnostic)) {
        std::cerr << "Could not initialize Vulkan executor: " << diagnostic << '\n';
        return 1;
    }

    constexpr std::uint32_t weight_reduction = 1024;
    constexpr std::uint32_t weight_columns = 3584;
    std::vector<float> resident_rhs(
        static_cast<std::size_t>(weight_reduction) * weight_columns);
    for (std::size_t i = 0; i < resident_rhs.size(); ++i) {
        resident_rhs[i] = static_cast<float>((i * 29U) % 97U) / 97.0F - 0.5F;
    }

    const auto weight_upload = gpu.upload_weight(
        resident_rhs, weight_reduction, weight_columns);
    if (!weight_upload.success) {
        std::cerr << "GPU resident-weight upload failed: "
                  << weight_upload.diagnostic << '\n';
        return 1;
    }

    inference::CpuBackend cpu;
    const auto cpu_devices = cpu.enumerate_devices();
    std::cout << "# cpu=" << cpu_devices.front().vendor << ' '
              << cpu_devices.front().architecture
              << ", logical_processors=" << cpu_devices.front().logical_processors
              << ", gpu=" << selected_gpu->name
              << ", gpu_type=" << selected_gpu->physical_device_type << '\n';
    std::cout << "# median of 5 steady-state runs; one pooled weight tensor is uploaded once and reused across both workloads\n";
    std::cout << "# pooled weight allocation=" << weight_upload.allocation_us
              << " us, upload=" << weight_upload.upload_us
              << " us, total=" << weight_upload.total_us << " us\n";
    std::cout << "workload,rows,reduction,columns,cpu_median_us,gpu_pooled_weight_total_median_us,"
                 "gpu_activation_upload_median_us,gpu_dispatch_wait_median_us,"
                 "gpu_device_execution_median_us,gpu_timestamp_status,"
                 "gpu_readback_median_us,cpu_over_gpu_speedup,max_abs_error\n";

    const Workload workloads[] = {
        {"decode_projection", 1, weight_reduction, weight_columns},
        {"prefill_projection", 16, weight_reduction, weight_columns}
    };

    for (const auto& workload : workloads) {
        if (!benchmark_workload(gpu, workload, resident_rhs, weight_upload.handle)) {
            return 1;
        }
    }
    return 0;
}
