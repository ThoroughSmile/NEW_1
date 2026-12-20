#include "inference/vulkan/vulkan_backend.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifndef INFERENCE_HAS_VULKAN
#define INFERENCE_HAS_VULKAN 0
#endif

#if INFERENCE_HAS_VULKAN
#include <vulkan/vulkan.h>
#endif

namespace inference {
namespace {

#if INFERENCE_HAS_VULKAN

std::string vendor_name(std::uint32_t vendor_id) {
    switch (vendor_id) {
    case 0x1002: return "AMD";
    case 0x10DE: return "NVIDIA";
    case 0x8086: return "Intel";
    case 0x13B5: return "Arm";
    case 0x5143: return "Qualcomm";
    case 0x1010: return "ImgTec";
    case 0x106B: return "Apple";
    case 0x144D: return "Samsung";
    case 0x10005: return "Mesa";
    default: {
        std::ostringstream stream;
        stream << "Vendor 0x" << std::hex << vendor_id;
        return stream.str();
    }
    }
}

std::string physical_type_name(VkPhysicalDeviceType type) {
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "Integrated GPU";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "Discrete GPU";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "Virtual GPU";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "CPU / software device";
    case VK_PHYSICAL_DEVICE_TYPE_OTHER: return "Other";
    default: return "Unknown";
    }
}

bool has_device_extension(VkPhysicalDevice device, const char* extension_name) {
    std::uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr) != VK_SUCCESS
        || count == 0) {
        return false;
    }

    std::vector<VkExtensionProperties> extensions(count);
    if (vkEnumerateDeviceExtensionProperties(device, nullptr, &count, extensions.data()) != VK_SUCCESS) {
        return false;
    }

    return std::any_of(extensions.begin(), extensions.end(),
        [extension_name](const VkExtensionProperties& extension) {
            return std::string(extension.extensionName) == extension_name;
        });
}

void add_saturated(std::uint64_t& total, std::uint64_t amount) {
    if (amount > std::numeric_limits<std::uint64_t>::max() - total) {
        total = std::numeric_limits<std::uint64_t>::max();
    } else {
        total += amount;
    }
}

void fill_memory_info(
    VkPhysicalDevice physical_device,
    VkPhysicalDeviceType device_type,
    VkInstance instance,
    DeviceMemoryInfo& output
) {
    VkPhysicalDeviceMemoryProperties memory_properties{};
    vkGetPhysicalDeviceMemoryProperties(physical_device, &memory_properties);

    for (std::uint32_t heap_index = 0; heap_index < memory_properties.memoryHeapCount; ++heap_index) {
        const auto& heap = memory_properties.memoryHeaps[heap_index];
        if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            add_saturated(output.capacity_bytes, static_cast<std::uint64_t>(heap.size));
        }
    }

    output.unified_with_system_memory =
        device_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;

    for (std::uint32_t type_index = 0; type_index < memory_properties.memoryTypeCount; ++type_index) {
        const auto& memory_type = memory_properties.memoryTypes[type_index];
        if ((memory_type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
            continue;
        }
        const auto heap_index = memory_type.heapIndex;
        if (heap_index < memory_properties.memoryHeapCount
            && (memory_properties.memoryHeaps[heap_index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            output.unified_with_system_memory = true;
            break;
        }
    }

    if (!has_device_extension(physical_device, "VK_EXT_memory_budget")) {
        return;
    }

    const auto get_memory_properties2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceMemoryProperties2"));
    if (get_memory_properties2 == nullptr) {
        return;
    }

    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;

    VkPhysicalDeviceMemoryProperties2 properties2{};
    properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    properties2.pNext = &budget;
    get_memory_properties2(physical_device, &properties2);

    std::uint64_t estimated_available = 0;
    for (std::uint32_t heap_index = 0; heap_index < properties2.memoryProperties.memoryHeapCount; ++heap_index) {
        const auto& heap = properties2.memoryProperties.memoryHeaps[heap_index];
        if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) {
            continue;
        }

        const auto heap_budget = static_cast<std::uint64_t>(budget.heapBudget[heap_index]);
        const auto heap_usage = static_cast<std::uint64_t>(budget.heapUsage[heap_index]);
        if (heap_budget > heap_usage) {
            add_saturated(estimated_available, heap_budget - heap_usage);
        }
    }

    output.available_bytes = estimated_available;
    output.available_is_budget_estimate = true;
}

void fill_compute_queue_info(VkPhysicalDevice physical_device, DeviceInfo& output) {
    std::uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &count, nullptr);
    if (count == 0) {
        return;
    }

    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &count, families.data());

    std::uint32_t first_compute = 0xFFFFFFFFU;
    std::uint32_t first_dedicated_compute = 0xFFFFFFFFU;

    for (std::uint32_t index = 0; index < count; ++index) {
        const auto& family = families[index];
        if (family.queueCount == 0 || (family.queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) {
            continue;
        }

        if (first_compute == 0xFFFFFFFFU) {
            first_compute = index;
        }
        if ((family.queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) {
            first_dedicated_compute = index;
            break;
        }
    }

    const auto selected = first_dedicated_compute != 0xFFFFFFFFU
        ? first_dedicated_compute
        : first_compute;
    if (selected == 0xFFFFFFFFU) {
        return;
    }

    output.has_compute_queue = true;
    output.compute_queue_family_index = selected;
    output.compute_queue_count = families[selected].queueCount;
}

void fill_subgroup_properties(VkPhysicalDevice physical_device, VkInstance instance,
                              std::uint32_t device_api_version, DeviceFeatures& output) {
    if (device_api_version < VK_API_VERSION_1_1) {
        return;
    }

    const auto get_properties2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties2"));
    if (get_properties2 == nullptr) {
        return;
    }

    VkPhysicalDeviceSubgroupProperties subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

    VkPhysicalDeviceProperties2 properties2{};
    properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties2.pNext = &subgroup;
    get_properties2(physical_device, &properties2);

    output.subgroup_operations = subgroup.supportedOperations != 0
        ? FeatureSupport::Supported
        : FeatureSupport::Unsupported;
    output.subgroup_size = subgroup.subgroupSize;
}

#endif // INFERENCE_HAS_VULKAN

} // namespace

std::string_view VulkanBackend::name() const noexcept {
    return "Vulkan";
}

DeviceKind VulkanBackend::kind() const noexcept {
    return DeviceKind::Vulkan;
}

bool VulkanBackend::compiled_with_vulkan() noexcept {
#if INFERENCE_HAS_VULKAN
    return true;
#else
    return false;
#endif
}

VulkanDiscoveryResult VulkanBackend::discover_devices() const {
    VulkanDiscoveryResult result;
#if !INFERENCE_HAS_VULKAN
    result.diagnostic =
        "This build does not include Vulkan support. Install the Vulkan SDK/development package and reconfigure.";
    return result;
#else
    result.compiled_with_vulkan = true;

    std::uint32_t loader_version = VK_API_VERSION_1_0;
    const auto enumerate_instance_version =
        reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
            vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    if (enumerate_instance_version != nullptr) {
        const VkResult version_result = enumerate_instance_version(&loader_version);
        if (version_result != VK_SUCCESS) {
            loader_version = VK_API_VERSION_1_0;
        }
    }
    result.loader_api_version = loader_version;

    VkApplicationInfo application_info{};
    application_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application_info.pApplicationName = "Custom Inference Engine Device Probe";
    application_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    application_info.pEngineName = "Custom Inference Engine";
    application_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    application_info.apiVersion = std::min(loader_version, VK_API_VERSION_1_1);

    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &application_info;

    VkInstance instance = VK_NULL_HANDLE;
    const VkResult create_result = vkCreateInstance(&instance_info, nullptr, &instance);
    if (create_result != VK_SUCCESS) {
        std::ostringstream diagnostic;
        diagnostic << "Vulkan loader was found but instance creation failed (VkResult "
                   << static_cast<int>(create_result) << ").";
        result.diagnostic = diagnostic.str();
        return result;
    }

    result.loader_available = true;

    std::uint32_t physical_device_count = 0;
    const VkResult count_result =
        vkEnumeratePhysicalDevices(instance, &physical_device_count, nullptr);
    if (count_result != VK_SUCCESS) {
        std::ostringstream diagnostic;
        diagnostic << "Vulkan instance created, but physical-device enumeration failed (VkResult "
                   << static_cast<int>(count_result) << ").";
        result.diagnostic = diagnostic.str();
        vkDestroyInstance(instance, nullptr);
        return result;
    }

    if (physical_device_count == 0) {
        result.diagnostic = "Vulkan loader is available, but no Vulkan physical devices were reported.";
        vkDestroyInstance(instance, nullptr);
        return result;
    }

    std::vector<VkPhysicalDevice> physical_devices(physical_device_count);
    const VkResult enumerate_result =
        vkEnumeratePhysicalDevices(instance, &physical_device_count, physical_devices.data());
    if (enumerate_result != VK_SUCCESS) {
        std::ostringstream diagnostic;
        diagnostic << "Vulkan physical-device enumeration failed (VkResult "
                   << static_cast<int>(enumerate_result) << ").";
        result.diagnostic = diagnostic.str();
        vkDestroyInstance(instance, nullptr);
        return result;
    }

    result.devices.reserve(physical_devices.size());
    for (std::size_t index = 0; index < physical_devices.size(); ++index) {
        const VkPhysicalDevice physical_device = physical_devices[index];

        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physical_device, &properties);

        DeviceInfo device;
        device.id = "vulkan:" + std::to_string(index);
        device.name = properties.deviceName;
        device.vendor = vendor_name(properties.vendorID);
        device.physical_device_type = physical_type_name(properties.deviceType);
        device.kind = DeviceKind::Vulkan;
        device.api_version = properties.apiVersion;
        device.driver_version = properties.driverVersion;
        device.vendor_id = properties.vendorID;
        device.device_id = properties.deviceID;
        device.integrated_device =
            properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        device.discrete_device =
            properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;

        fill_compute_queue_info(physical_device, device);
        fill_memory_info(physical_device, properties.deviceType, instance, device.memory);
        fill_subgroup_properties(physical_device, instance, properties.apiVersion, device.features);

        result.devices.push_back(std::move(device));
    }

    std::ostringstream diagnostic;
    diagnostic << "Vulkan loader initialized; discovered " << result.devices.size()
               << " physical device(s). Device-memory availability is reported only when "
                  "VK_EXT_memory_budget is supported.";
    result.diagnostic = diagnostic.str();
    vkDestroyInstance(instance, nullptr);
    return result;
#endif
}

std::vector<DeviceInfo> VulkanBackend::enumerate_devices() const {
    return discover_devices().devices;
}

bool VulkanBackend::supports(const KernelRequest& request) const noexcept {
    (void)request;
    // Discovery is implemented, but no Vulkan inference kernel is registered yet.
    return false;
}

} // namespace inference
