#include "inference/cpu/cpu_backend.hpp"
#include "inference/vulkan/vulkan_backend.hpp"

#include <iomanip>
#include <iostream>
#include <string>

namespace {

std::string format_bytes(std::uint64_t bytes) {
    if (bytes == 0) {
        return "unknown";
    }
    constexpr double mib = 1024.0 * 1024.0;
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    if (bytes >= static_cast<std::uint64_t>(gib)) {
        return std::to_string(static_cast<double>(bytes) / gib) + " GiB";
    }
    return std::to_string(static_cast<double>(bytes) / mib) + " MiB";
}

} // namespace

int main() {
    inference::CpuBackend cpu;
    const auto cpu_devices = cpu.enumerate_devices();
    std::cout << "CPU backend: " << cpu.name() << '\n';
    for (const auto& device : cpu_devices) {
        std::cout << "  " << device.name
                  << " | logical processors: " << device.logical_processors << '\n';
    }

    inference::VulkanBackend vulkan;
    const auto report = vulkan.discover_devices();
    std::cout << "\nVulkan backend: "
              << (report.compiled_with_vulkan ? "compiled in" : "not compiled in") << '\n';
    if (report.loader_api_version != 0) {
        std::cout << "  loader API: "
                  << VK_VERSION_MAJOR(report.loader_api_version) << '.'
                  << VK_VERSION_MINOR(report.loader_api_version) << '.'
                  << VK_VERSION_PATCH(report.loader_api_version) << '\n';
    }
    std::cout << "  " << report.diagnostic << '\n';

    for (const auto& device : report.devices) {
        std::cout << "\n  Device: " << device.name << '\n'
                  << "    vendor: " << device.vendor << '\n'
                  << "    type: " << device.physical_device_type << '\n'
                  << "    API version: " << device.api_version << '\n'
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
        if (device.memory.available_is_budget_estimate) {
            std::cout << " (estimate)";
        }
        std::cout << '\n'
                  << "    unified with system memory: "
                  << (device.memory.unified_with_system_memory ? "yes" : "no/unknown") << '\n'
                  << "    subgroup operations: "
                  << (device.features.subgroup_operations ? "yes" : "not reported")
                  << " (size " << device.features.subgroup_size << ")\n";
    }

    // A compute queue alone is not enough: the backend advertises no GPU
    // inference operations until a corresponding kernel is implemented.
    std::cout << "\nGPU inference kernels: not implemented yet.\n";
    return 0;
}
