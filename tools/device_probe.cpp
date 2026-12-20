#include "inference/cpu/cpu_backend.hpp"
#include "inference/vulkan/vulkan_backend.hpp"

#include <cstdint>
#include <iostream>
#include <string>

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

    std::cout << "\nGPU inference kernels: not implemented yet.\n";
    return 0;
}
