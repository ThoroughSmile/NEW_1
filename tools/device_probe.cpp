#include "inference/cpu/cpu_backend.hpp"
#include "inference/cpu/matmul_f32.hpp"
#include "inference/vulkan/vulkan_backend.hpp"
#include "inference/vulkan/vulkan_matmul.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::string format_bytes(std::uint64_t bytes) {
    if (bytes == 0) return "unknown";
    constexpr double mib = 1024.0 * 1024.0;
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    if (bytes >= static_cast<std::uint64_t>(gib)) {
        return std::to_string(static_cast<double>(bytes) / gib) + " GiB";
    }
    return std::to_string(static_cast<double>(bytes) / mib) + " MiB";
}

std::string format_api_version(std::uint32_t version) {
    const auto major = (version >> 22U) & 0x7FU;
    const auto minor = (version >> 12U) & 0x3FFU;
    const auto patch = version & 0xFFFU;
    return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
}

bool run_vulkan_matmul_diagnostic(const inference::VulkanDiscoveryResult& report) {
    if (!inference::VulkanBackend::matmul_shader_available()) {
        std::cout << "\nVulkan F32 matmul: shader was not built.\n";
        return true;
    }

    const auto selected = std::find_if(report.devices.begin(), report.devices.end(),
        [](const inference::DeviceInfo& device) {
            return device.has_compute_queue;
        });
    if (selected == report.devices.end()) {
        std::cout << "\nVulkan F32 matmul: no compute-capable device was found.\n";
        return true;
    }

    inference::VulkanMatmulExecutor executor;
    std::string diagnostic;
    if (!executor.initialize(selected->id, diagnostic)) {
        std::cerr << "\nVulkan F32 matmul initialization failed: " << diagnostic << '\n';
        return false;
    }

    // An odd-sized workload checks bounds handling in the shader dispatch.
    constexpr std::uint32_t rows = 5;
    constexpr std::uint32_t reduction = 7;
    constexpr std::uint32_t columns = 3;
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
    if (!result.success) {
        std::cerr << "\nVulkan F32 matmul failed: " << result.diagnostic << '\n';
        return false;
    }

    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (std::fabs(actual[i] - expected[i]) > 1e-4F) {
            std::cerr << "\nVulkan F32 matmul mismatch at output element " << i
                      << ": expected " << expected[i] << ", got " << actual[i] << '\n';
            return false;
        }
    }

    std::cout << "\nVulkan F32 matmul: CPU reference comparison passed on "
              << selected->name << " (" << selected->physical_device_type << ").\n"
              << std::fixed << std::setprecision(2)
              << "  buffers: " << (result.timings.buffers_reallocated ? "allocated/grown" : "reused") << "\n"
              << "  allocation: " << result.timings.allocation_us << " us\n"
              << "  upload/staging: " << result.timings.upload_us << " us\n"
              << "  dispatch + fence wait: " << result.timings.dispatch_wait_us << " us\n";
    if (result.timings.gpu_timing_valid) {
        std::cout << "  device execution (timestamp): "
                  << result.timings.device_execution_us << " us\n";
    } else if (result.timings.gpu_timestamps_available) {
        std::cout << "  device execution (timestamp): unavailable (query result invalid)\n";
    } else {
        std::cout << "  device execution (timestamp): unsupported by selected queue\n";
    }
    std::cout << "  readback: " << result.timings.readback_us << " us\n"
              << "  total: " << result.timings.total_us << " us\n";
    return true;
}

} // namespace

int main() {
    inference::CpuBackend cpu;
    const auto cpu_devices = cpu.enumerate_devices();
    std::cout << "CPU backend: " << cpu.name() << '\n';
    for (const auto& device : cpu_devices) {
        std::cout << "  " << device.name << " (" << device.vendor << ", "
                  << device.architecture << ")"
                  << " | logical processors: " << device.logical_processors << '\n'
                  << "    AVX2: " << inference::to_string(device.features.cpu_avx2) << '\n'
                  << "    FMA: " << inference::to_string(device.features.cpu_fma) << '\n'
                  << "    AVX-512F: " << inference::to_string(device.features.cpu_avx512f) << '\n'
                  << "    NEON: " << inference::to_string(device.features.cpu_neon) << '\n'
                  << "    SVE: " << inference::to_string(device.features.cpu_sve) << '\n';
    }

    inference::VulkanBackend vulkan;
    const auto report = vulkan.discover_devices();
    std::cout << "\nVulkan backend: "
              << (report.compiled_with_vulkan ? "compiled in" : "not compiled in") << '\n';
    if (report.loader_api_version != 0) {
        std::cout << "  loader API: " << format_api_version(report.loader_api_version) << '\n';
    }
    std::cout << "  " << report.diagnostic << '\n';

    for (const auto& device : report.devices) {
        std::cout << "\n  Device: " << device.name << '\n'
                  << "    vendor: " << device.vendor << '\n'
                  << "    type: " << device.physical_device_type << '\n'
                  << "    API version: " << format_api_version(device.api_version) << '\n'
                  << "    driver version: " << device.driver_version << '\n'
                  << "    compute queue: " << (device.has_compute_queue ? "yes" : "no");
        if (device.has_compute_queue) {
            std::cout << " (family " << device.compute_queue_family_index
                      << ", count " << device.compute_queue_count << ')';
        }
        std::cout << '\n'
                  << "    device-local heap capacity: "
                  << format_bytes(device.memory.capacity_bytes) << '\n'
                  << "    estimated available budget: "
                  << format_bytes(device.memory.available_bytes);
        if (device.memory.available_is_budget_estimate) std::cout << " (estimate)";
        std::cout << '\n'
                  << "    unified with system memory: "
                  << (device.memory.unified_with_system_memory ? "yes" : "no/unknown") << '\n'
                  << "    subgroup operations: "
                  << inference::to_string(device.features.subgroup_operations)
                  << " (subgroup size " << device.features.subgroup_size << ")\n";
    }

    return run_vulkan_matmul_diagnostic(report) ? 0 : 1;
}
