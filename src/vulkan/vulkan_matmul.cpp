#include "inference/vulkan/vulkan_matmul.hpp"
#include "inference/vulkan/vulkan_backend.hpp"
#include "inference/vulkan/weight_pool_allocator.hpp"

#include <array>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef INFERENCE_HAS_VULKAN
#define INFERENCE_HAS_VULKAN 0
#endif
#ifndef INFERENCE_HAS_VULKAN_MATMUL
#define INFERENCE_HAS_VULKAN_MATMUL 0
#endif

#if INFERENCE_HAS_VULKAN && INFERENCE_HAS_VULKAN_MATMUL
#include <vulkan/vulkan.h>
#include "matmul_f32_shader.hpp"
#endif

namespace inference {

struct VulkanMatmulExecutor::Impl {
    bool initialized{false};
    std::string selected_device_id;
#if INFERENCE_HAS_VULKAN && INFERENCE_HAS_VULKAN_MATMUL
    VkInstance instance{VK_NULL_HANDLE};
    VkPhysicalDevice physical_device{VK_NULL_HANDLE};
    VkDevice device{VK_NULL_HANDLE};
    VkQueue queue{VK_NULL_HANDLE};
    std::uint32_t queue_family_index{0};
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory_properties{};
    PFN_vkGetPhysicalDeviceMemoryProperties2 get_memory_properties2{nullptr};
    bool memory_budget_enabled{false};
    VkDeviceSize storage_buffer_offset_alignment{1};
    VkCommandPool command_pool{VK_NULL_HANDLE};
    VkCommandBuffer command_buffer{VK_NULL_HANDLE};
    VkFence fence{VK_NULL_HANDLE};
    VkDescriptorSetLayout descriptor_set_layout{VK_NULL_HANDLE};
    VkDescriptorPool descriptor_pool{VK_NULL_HANDLE};
    VkDescriptorSet descriptor_set{VK_NULL_HANDLE};
    VkPipelineLayout pipeline_layout{VK_NULL_HANDLE};
    VkPipeline pipeline{VK_NULL_HANDLE};
    VkDeviceSize max_storage_buffer_range{0};
    bool resident_rhs_valid{false};
    std::uint32_t resident_rhs_reduction{0};
    std::uint32_t resident_rhs_columns{0};
    bool resident_lhs_valid{false};
    bool resident_lhs_shader_written{false};
    std::uint32_t resident_lhs_rows{0};
    std::uint32_t resident_lhs_columns{0};

    struct Buffer {
        VkBuffer handle{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        VkDeviceSize capacity_bytes{0};
        bool host_coherent{false};
        std::uint32_t memory_type_index{0xFFFFFFFFU};
    };

    struct ResidentTensor {
        BufferPoolAllocation allocation;
        std::vector<std::uint32_t> shape;
        std::uint64_t element_count{0};
    };

    // These buffers remain allocated for the lifetime of the executor and grow
    // independently when a larger workload arrives.
    Buffer device_a, device_b, device_c;
    Buffer staging_a, staging_b, staging_c;
    Buffer tensor_pool;
    BufferPoolAllocator tensor_allocator;
    std::unordered_map<VulkanTensorHandle, ResidentTensor> resident_tensors;
    VulkanTensorHandle next_tensor_handle{1};

    ~Impl() {
        cleanup();
    }

    static void check(VkResult result, const char* operation) {
        if (result != VK_SUCCESS) {
            throw std::runtime_error(
                std::string(operation) + " failed with VkResult " + std::to_string(result));
        }
    }

    void cleanup_buffer(Buffer& buffer) noexcept {
        if (device != VK_NULL_HANDLE) {
            if (buffer.handle != VK_NULL_HANDLE) {
                vkDestroyBuffer(device, buffer.handle, nullptr);
            }
            if (buffer.memory != VK_NULL_HANDLE) {
                vkFreeMemory(device, buffer.memory, nullptr);
            }
        }
        buffer = {};
    }

    void cleanup() noexcept {
        if (device != VK_NULL_HANDLE) {
            (void)vkDeviceWaitIdle(device);
            cleanup_buffer(staging_c);
            cleanup_buffer(staging_b);
            cleanup_buffer(staging_a);
            resident_tensors.clear();
            tensor_allocator.reset();
            cleanup_buffer(tensor_pool);
            cleanup_buffer(device_c);
            cleanup_buffer(device_b);
            cleanup_buffer(device_a);
            if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
            if (pipeline_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
            if (descriptor_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            if (descriptor_set_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, descriptor_set_layout, nullptr);
            if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
            if (command_pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, command_pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
        }
        instance = VK_NULL_HANDLE;
        physical_device = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
        command_pool = VK_NULL_HANDLE;
        command_buffer = VK_NULL_HANDLE;
        fence = VK_NULL_HANDLE;
        descriptor_set_layout = VK_NULL_HANDLE;
        descriptor_pool = VK_NULL_HANDLE;
        descriptor_set = VK_NULL_HANDLE;
        pipeline_layout = VK_NULL_HANDLE;
        pipeline = VK_NULL_HANDLE;
        resident_rhs_valid = false;
        resident_rhs_reduction = 0;
        resident_rhs_columns = 0;
        resident_lhs_valid = false;
        resident_lhs_shader_written = false;
        resident_lhs_rows = 0;
        resident_lhs_columns = 0;
        memory_budget_enabled = false;
        get_memory_properties2 = nullptr;
        storage_buffer_offset_alignment = 1;
        next_tensor_handle = 1;
        initialized = false;
    }

    std::uint32_t choose_memory_type(
        std::uint32_t type_bits,
        VkMemoryPropertyFlags required,
        VkMemoryPropertyFlags preferred
    ) const {
        std::uint32_t fallback = 0xFFFFFFFFU;
        for (std::uint32_t index = 0; index < memory_properties.memoryTypeCount; ++index) {
            if ((type_bits & (1U << index)) == 0) continue;
            const auto flags = memory_properties.memoryTypes[index].propertyFlags;
            if ((flags & required) != required) continue;
            if ((flags & preferred) == preferred) return index;
            if (fallback == 0xFFFFFFFFU) fallback = index;
        }
        if (fallback == 0xFFFFFFFFU) {
            throw std::runtime_error("No compatible Vulkan memory type was found.");
        }
        return fallback;
    }

    void create_buffer(
        Buffer& output,
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags required,
        VkMemoryPropertyFlags preferred
    ) {
        VkBufferCreateInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = size;
        buffer_info.usage = usage;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device, &buffer_info, nullptr, &output.handle), "vkCreateBuffer");

        try {
            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device, output.handle, &requirements);
            const auto memory_type = choose_memory_type(requirements.memoryTypeBits, required, preferred);

            VkMemoryAllocateInfo allocate_info{};
            allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocate_info.allocationSize = requirements.size;
            allocate_info.memoryTypeIndex = memory_type;
            check(vkAllocateMemory(device, &allocate_info, nullptr, &output.memory), "vkAllocateMemory");
            output.capacity_bytes = size;
            output.memory_type_index = memory_type;
            output.host_coherent =
                (memory_properties.memoryTypes[memory_type].propertyFlags
                    & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            check(vkBindBufferMemory(device, output.handle, output.memory, 0), "vkBindBufferMemory");
        } catch (...) {
            cleanup_buffer(output);
            throw;
        }
    }

    bool ensure_buffer(
        Buffer& buffer,
        VkDeviceSize required_size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags required,
        VkMemoryPropertyFlags preferred
    ) {
        if (buffer.handle != VK_NULL_HANDLE && buffer.capacity_bytes >= required_size) {
            return false;
        }
        cleanup_buffer(buffer);
        create_buffer(buffer, required_size, usage, required, preferred);
        return true;
    }

    bool supports_device_extension(const char* requested_name) const {
        std::uint32_t count = 0;
        if (vkEnumerateDeviceExtensionProperties(
                physical_device, nullptr, &count, nullptr) != VK_SUCCESS || count == 0) {
            return false;
        }
        std::vector<VkExtensionProperties> extensions(count);
        if (vkEnumerateDeviceExtensionProperties(
                physical_device, nullptr, &count, extensions.data()) != VK_SUCCESS) {
            return false;
        }
        return std::any_of(extensions.begin(), extensions.end(),
            [requested_name](const VkExtensionProperties& extension) {
                return std::strcmp(extension.extensionName, requested_name) == 0;
            });
    }

    [[nodiscard]] bool query_heap_budget(
        std::uint32_t heap_index,
        std::uint64_t& budget_bytes,
        std::uint64_t& usage_bytes
    ) const noexcept {
        if (!memory_budget_enabled || get_memory_properties2 == nullptr
            || heap_index >= memory_properties.memoryHeapCount) {
            return false;
        }
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 properties2{};
        properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        properties2.pNext = &budget;
        get_memory_properties2(physical_device, &properties2);
        budget_bytes = static_cast<std::uint64_t>(budget.heapBudget[heap_index]);
        usage_bytes = static_cast<std::uint64_t>(budget.heapUsage[heap_index]);
        return true;
    }

    VulkanTensorPoolStats tensor_pool_stats() const noexcept {
        const auto allocator_stats = tensor_allocator.stats();
        VulkanTensorPoolStats output;
        output.capacity_bytes = allocator_stats.capacity_bytes;
        output.live_bytes = allocator_stats.live_bytes;
        output.free_bytes = allocator_stats.free_bytes;
        output.largest_free_block_bytes = allocator_stats.largest_free_block_bytes;
        output.resident_tensor_count = allocator_stats.allocation_count;
        output.resident_weight_count = output.resident_tensor_count;

        std::uint32_t heap_index = 0xFFFFFFFFU;
        if (tensor_pool.memory_type_index != 0xFFFFFFFFU
            && tensor_pool.memory_type_index < memory_properties.memoryTypeCount) {
            heap_index = memory_properties.memoryTypes[tensor_pool.memory_type_index].heapIndex;
        }

        std::uint64_t budget_bytes = 0;
        std::uint64_t usage_bytes = 0;
        if (heap_index != 0xFFFFFFFFU
            && query_heap_budget(heap_index, budget_bytes, usage_bytes)) {
            output.estimated_budget_available_bytes =
                budget_bytes > usage_bytes ? budget_bytes - usage_bytes : 0;
            output.has_memory_budget_estimate = true;
        }
        return output;
    }

    void create_tensor_pool_buffer(Buffer& output, VkDeviceSize size) {
        VkBufferCreateInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = size;
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device, &buffer_info, nullptr, &output.handle),
              "vkCreateBuffer(weight pool)");

        try {
            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device, output.handle, &requirements);
            const auto memory_type = choose_memory_type(
                requirements.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            const auto heap_index = memory_properties.memoryTypes[memory_type].heapIndex;

            std::uint64_t budget_bytes = 0;
            std::uint64_t usage_bytes = 0;
            if (query_heap_budget(heap_index, budget_bytes, usage_bytes)) {
                const auto available = budget_bytes > usage_bytes ? budget_bytes - usage_bytes : 0;
                const auto reserve = available / 10U;
                if (requirements.size > available - reserve) {
                    throw std::runtime_error(
                        "Shared Vulkan weight pool growth exceeds current memory-budget headroom.");
                }
            }

            VkMemoryAllocateInfo allocate_info{};
            allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocate_info.allocationSize = requirements.size;
            allocate_info.memoryTypeIndex = memory_type;
            check(vkAllocateMemory(device, &allocate_info, nullptr, &output.memory),
                  "vkAllocateMemory(weight pool)");
            output.capacity_bytes = size;
            output.memory_type_index = memory_type;
            output.host_coherent = false;
            check(vkBindBufferMemory(device, output.handle, output.memory, 0),
                  "vkBindBufferMemory(weight pool)");
        } catch (...) {
            cleanup_buffer(output);
            throw;
        }
    }

    bool ensure_tensor_pool(VkDeviceSize minimum_capacity) {
        if (tensor_pool.handle != VK_NULL_HANDLE
            && tensor_pool.capacity_bytes >= minimum_capacity) {
            return false;
        }

        const auto old_capacity = tensor_pool.capacity_bytes;
        VkDeviceSize target_capacity = minimum_capacity;
        if (old_capacity == 0) {
            constexpr VkDeviceSize initial_pool_bytes = 4U * 1024U * 1024U;
            target_capacity = std::max(target_capacity, initial_pool_bytes);
        } else if (old_capacity <= std::numeric_limits<VkDeviceSize>::max() / 2U) {
            target_capacity = std::max(target_capacity, old_capacity * 2U);
        }
        const auto copy_alignment = static_cast<VkDeviceSize>(4);
        const auto remainder = target_capacity % copy_alignment;
        if (remainder != 0) {
            const auto padding = copy_alignment - remainder;
            if (padding > std::numeric_limits<VkDeviceSize>::max() - target_capacity) {
                throw std::runtime_error("Shared Vulkan weight-pool alignment overflows VkDeviceSize.");
            }
            target_capacity += padding;
        }

        Buffer replacement;
        try {
            try {
                create_tensor_pool_buffer(replacement, target_capacity);
            } catch (const std::exception&) {
                if (target_capacity == minimum_capacity) throw;
                cleanup_buffer(replacement);
                target_capacity = minimum_capacity;
                const auto fallback_remainder = target_capacity % copy_alignment;
                if (fallback_remainder != 0) target_capacity += copy_alignment - fallback_remainder;
                create_tensor_pool_buffer(replacement, target_capacity);
            }

            auto updated_allocator = tensor_allocator;
            if (!updated_allocator.grow(static_cast<std::uint64_t>(target_capacity))) {
                throw std::runtime_error("Shared Vulkan weight-pool allocator could not grow.");
            }

            if (tensor_pool.handle != VK_NULL_HANDLE && old_capacity != 0) {
                try {
                    submit([&](VkCommandBuffer command) {
                        VkBufferMemoryBarrier source_barrier{};
                        source_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                        source_barrier.srcAccessMask =
                            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                        source_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                        source_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        source_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        source_barrier.buffer = tensor_pool.handle;
                        source_barrier.offset = 0;
                        source_barrier.size = VK_WHOLE_SIZE;
                        vkCmdPipelineBarrier(command,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 0, nullptr, 1, &source_barrier, 0, nullptr);
                        VkBufferCopy copy{0, 0, old_capacity};
                        vkCmdCopyBuffer(command, tensor_pool.handle, replacement.handle, 1, &copy);
                    });
                } catch (...) {
                    cleanup_buffer(replacement);
                    cleanup();
                    throw;
                }
            }

            Buffer previous = tensor_pool;
            tensor_pool = replacement;
            replacement = {};
            cleanup_buffer(previous);
            tensor_allocator = std::move(updated_allocator);
            return true;
        } catch (...) {
            cleanup_buffer(replacement);
            throw;
        }
    }

    void map_and_write(Buffer& buffer, const float* source, VkDeviceSize byte_count) {
        void* mapped = nullptr;
        check(vkMapMemory(device, buffer.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory(input)");
        std::memcpy(mapped, source, static_cast<std::size_t>(byte_count));
        if (!buffer.host_coherent) {
            VkMappedMemoryRange range{};
            range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            range.memory = buffer.memory;
            range.offset = 0;
            range.size = VK_WHOLE_SIZE;
            const auto flush_result = vkFlushMappedMemoryRanges(device, 1, &range);
            vkUnmapMemory(device, buffer.memory);
            check(flush_result, "vkFlushMappedMemoryRanges");
            return;
        }
        vkUnmapMemory(device, buffer.memory);
    }

    void map_and_read(Buffer& buffer, float* destination, VkDeviceSize byte_count) {
        void* mapped = nullptr;
        check(vkMapMemory(device, buffer.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory(output)");
        if (!buffer.host_coherent) {
            VkMappedMemoryRange range{};
            range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            range.memory = buffer.memory;
            range.offset = 0;
            range.size = VK_WHOLE_SIZE;
            const auto invalidate_result = vkInvalidateMappedMemoryRanges(device, 1, &range);
            if (invalidate_result != VK_SUCCESS) {
                vkUnmapMemory(device, buffer.memory);
                check(invalidate_result, "vkInvalidateMappedMemoryRanges");
            }
        }
        std::memcpy(destination, mapped, static_cast<std::size_t>(byte_count));
        vkUnmapMemory(device, buffer.memory);
    }

    template<typename Recorder>
    void submit(Recorder&& recorder) {
        check(vkResetCommandBuffer(command_buffer, 0), "vkResetCommandBuffer");

        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(command_buffer, &begin_info), "vkBeginCommandBuffer");

        recorder(command_buffer);

        check(vkEndCommandBuffer(command_buffer), "vkEndCommandBuffer");
        check(vkResetFences(device, 1, &fence), "vkResetFences");

        VkSubmitInfo submit_info{};
        submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &command_buffer;
        check(vkQueueSubmit(queue, 1, &submit_info, fence), "vkQueueSubmit");
        check(vkWaitForFences(device, 1, &fence, VK_TRUE,
                              std::numeric_limits<std::uint64_t>::max()),
              "vkWaitForFences");
    }

    bool initialize(const std::string& device_id, std::string& diagnostic) {
        if (initialized) {
            diagnostic = "Vulkan matmul executor is already initialized.";
            return selected_device_id == device_id;
        }

        try {
            if (device_id.rfind("vulkan:", 0) != 0) {
                throw std::invalid_argument("Device id must have the form vulkan:<index>.");
            }
            const auto index_text = device_id.substr(7);
            std::size_t parsed_characters = 0;
            const auto selected_index = std::stoul(index_text, &parsed_characters);
            if (parsed_characters != index_text.size()
                || selected_index > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("Vulkan device index is invalid.");
            }

            std::uint32_t loader_version = VK_API_VERSION_1_0;
            const auto enumerate_version =
                reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
                    vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
            if (enumerate_version != nullptr) {
                const auto version_result = enumerate_version(&loader_version);
                if (version_result != VK_SUCCESS) loader_version = VK_API_VERSION_1_0;
            }

            VkApplicationInfo app_info{};
            app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
            app_info.pApplicationName = "Custom Inference Engine";
            app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
            app_info.pEngineName = "Custom Inference Engine";
            app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
            app_info.apiVersion = std::min(loader_version, VK_API_VERSION_1_1);

            VkInstanceCreateInfo instance_info{};
            instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
            instance_info.pApplicationInfo = &app_info;
            check(vkCreateInstance(&instance_info, nullptr, &instance), "vkCreateInstance");

            std::uint32_t device_count = 0;
            check(vkEnumeratePhysicalDevices(instance, &device_count, nullptr),
                  "vkEnumeratePhysicalDevices(count)");
            if (device_count == 0 || selected_index >= device_count) {
                throw std::runtime_error("Requested Vulkan device was not found.");
            }
            std::vector<VkPhysicalDevice> physical_devices(device_count);
            check(vkEnumeratePhysicalDevices(instance, &device_count, physical_devices.data()),
                  "vkEnumeratePhysicalDevices(list)");
            physical_device = physical_devices[static_cast<std::size_t>(selected_index)];

            vkGetPhysicalDeviceProperties(physical_device, &properties);
            if (properties.limits.maxPushConstantsSize < 3U * sizeof(std::uint32_t)) {
                throw std::runtime_error("Vulkan device push-constant limit is too small.");
            }
            if (properties.limits.maxComputeWorkGroupInvocations < 64
                || properties.limits.maxComputeWorkGroupSize[0] < 8
                || properties.limits.maxComputeWorkGroupSize[1] < 8) {
                throw std::runtime_error("Vulkan device does not support the shader workgroup size.");
            }
            max_storage_buffer_range = properties.limits.maxStorageBufferRange;
            const auto storage_alignment = std::max<VkDeviceSize>(
                1, properties.limits.minStorageBufferOffsetAlignment);
            storage_buffer_offset_alignment =
                (storage_alignment / std::gcd(storage_alignment, VkDeviceSize{4})) * 4;
            vkGetPhysicalDeviceMemoryProperties(physical_device, &memory_properties);

            std::uint32_t family_count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &family_count, nullptr);
            std::vector<VkQueueFamilyProperties> queue_families(family_count);
            vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &family_count, queue_families.data());

            std::uint32_t chosen_family = 0xFFFFFFFFU;
            for (std::uint32_t i = 0; i < family_count; ++i) {
                if (queue_families[i].queueCount > 0
                    && (queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0
                    && (queue_families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                    chosen_family = i;
                    break;
                }
            }
            if (chosen_family == 0xFFFFFFFFU) {
                for (std::uint32_t i = 0; i < family_count; ++i) {
                    if (queue_families[i].queueCount > 0
                        && (queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                        chosen_family = i;
                        break;
                    }
                }
            }
            if (chosen_family == 0xFFFFFFFFU) {
                throw std::runtime_error("Selected Vulkan device has no compute-capable queue.");
            }
            queue_family_index = chosen_family;

            const float queue_priority = 1.0F;
            VkDeviceQueueCreateInfo queue_info{};
            queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            queue_info.queueFamilyIndex = queue_family_index;
            queue_info.queueCount = 1;
            queue_info.pQueuePriorities = &queue_priority;

            VkPhysicalDeviceFeatures enabled_features{};
            VkDeviceCreateInfo device_info{};
            device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            device_info.queueCreateInfoCount = 1;
            device_info.pQueueCreateInfos = &queue_info;
            device_info.pEnabledFeatures = &enabled_features;
            std::vector<const char*> enabled_device_extensions;
            if (app_info.apiVersion >= VK_API_VERSION_1_1
                && properties.apiVersion >= VK_API_VERSION_1_1
                && supports_device_extension(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
                enabled_device_extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
                device_info.enabledExtensionCount =
                    static_cast<std::uint32_t>(enabled_device_extensions.size());
                device_info.ppEnabledExtensionNames = enabled_device_extensions.data();
                memory_budget_enabled = true;
            }
            check(vkCreateDevice(physical_device, &device_info, nullptr, &device), "vkCreateDevice");
            if (memory_budget_enabled) {
                get_memory_properties2 =
                    reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
                        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceMemoryProperties2"));
                if (get_memory_properties2 == nullptr) memory_budget_enabled = false;
            }
            vkGetDeviceQueue(device, queue_family_index, 0, &queue);

            VkCommandPoolCreateInfo command_pool_info{};
            command_pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            command_pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            command_pool_info.queueFamilyIndex = queue_family_index;
            check(vkCreateCommandPool(device, &command_pool_info, nullptr, &command_pool),
                  "vkCreateCommandPool");

            VkCommandBufferAllocateInfo command_allocate_info{};
            command_allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            command_allocate_info.commandPool = command_pool;
            command_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            command_allocate_info.commandBufferCount = 1;
            check(vkAllocateCommandBuffers(device, &command_allocate_info, &command_buffer),
                  "vkAllocateCommandBuffers");

            VkFenceCreateInfo fence_info{};
            fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            check(vkCreateFence(device, &fence_info, nullptr, &fence), "vkCreateFence");

            VkDescriptorSetLayoutBinding bindings[3]{};
            for (std::uint32_t i = 0; i < 3; ++i) {
                bindings[i].binding = i;
                bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bindings[i].descriptorCount = 1;
                bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }

            VkDescriptorSetLayoutCreateInfo set_layout_info{};
            set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            set_layout_info.bindingCount = 3;
            set_layout_info.pBindings = bindings;
            check(vkCreateDescriptorSetLayout(device, &set_layout_info, nullptr,
                                              &descriptor_set_layout),
                  "vkCreateDescriptorSetLayout");

            VkDescriptorPoolSize pool_size{};
            pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            pool_size.descriptorCount = 3;
            VkDescriptorPoolCreateInfo pool_info{};
            pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pool_info.maxSets = 1;
            pool_info.poolSizeCount = 1;
            pool_info.pPoolSizes = &pool_size;
            check(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool),
                  "vkCreateDescriptorPool");

            VkDescriptorSetAllocateInfo set_allocate_info{};
            set_allocate_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            set_allocate_info.descriptorPool = descriptor_pool;
            set_allocate_info.descriptorSetCount = 1;
            set_allocate_info.pSetLayouts = &descriptor_set_layout;
            check(vkAllocateDescriptorSets(device, &set_allocate_info, &descriptor_set),
                  "vkAllocateDescriptorSets");

            VkPushConstantRange push_range{};
            push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            push_range.offset = 0;
            push_range.size = 3U * sizeof(std::uint32_t);
            VkPipelineLayoutCreateInfo pipeline_layout_info{};
            pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pipeline_layout_info.setLayoutCount = 1;
            pipeline_layout_info.pSetLayouts = &descriptor_set_layout;
            pipeline_layout_info.pushConstantRangeCount = 1;
            pipeline_layout_info.pPushConstantRanges = &push_range;
            check(vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &pipeline_layout),
                  "vkCreatePipelineLayout");

            VkShaderModuleCreateInfo shader_info{};
            shader_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            shader_info.codeSize = sizeof(detail::kMatmulF32ShaderSpirv);
            shader_info.pCode = detail::kMatmulF32ShaderSpirv;
            VkShaderModule shader_module = VK_NULL_HANDLE;
            check(vkCreateShaderModule(device, &shader_info, nullptr, &shader_module),
                  "vkCreateShaderModule");

            VkPipelineShaderStageCreateInfo stage_info{};
            stage_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stage_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            stage_info.module = shader_module;
            stage_info.pName = "main";

            VkComputePipelineCreateInfo pipeline_info{};
            pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            pipeline_info.stage = stage_info;
            pipeline_info.layout = pipeline_layout;
            const auto pipeline_result =
                vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline);
            vkDestroyShaderModule(device, shader_module, nullptr);
            check(pipeline_result, "vkCreateComputePipelines");

            initialized = true;
            selected_device_id = device_id;
            diagnostic = "Vulkan F32 matrix multiplication executor initialized.";
            return true;
        } catch (const std::exception& error) {
            diagnostic = error.what();
            cleanup();
            return false;
        }
    }

    VulkanBufferUploadResult upload_rhs(
        std::span<const float> rhs,
        std::uint32_t reduction,
        std::uint32_t columns
    ) {
        VulkanBufferUploadResult result;
        if (!initialized) {
            result.diagnostic = "Vulkan executor is not initialized.";
            return result;
        }
        if (reduction == 0 || columns == 0) {
            result.diagnostic = "Resident RHS dimensions must be non-zero.";
            return result;
        }
        if (static_cast<std::size_t>(reduction)
            > std::numeric_limits<std::size_t>::max() / columns) {
            result.diagnostic = "Resident RHS element count overflows size_t.";
            return result;
        }

        const std::size_t rhs_count = static_cast<std::size_t>(reduction) * columns;
        if (rhs.size() < rhs_count) {
            result.diagnostic = "RHS span is smaller than the requested matrix shape.";
            return result;
        }
        if (rhs_count > std::numeric_limits<VkDeviceSize>::max() / sizeof(float)) {
            result.diagnostic = "RHS byte size overflows VkDeviceSize.";
            return result;
        }

        const VkDeviceSize rhs_bytes = static_cast<VkDeviceSize>(rhs_count * sizeof(float));
        if (rhs_bytes > max_storage_buffer_range) {
            result.diagnostic = "RHS exceeds this Vulkan device's maxStorageBufferRange.";
            return result;
        }

        const auto start_total = std::chrono::steady_clock::now();
        try {
            const auto start_allocation = std::chrono::steady_clock::now();
            const auto host_visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            const auto host_preferred = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

            bool reallocated = false;
            reallocated |= ensure_buffer(device_b, rhs_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            reallocated |= ensure_buffer(staging_b, rhs_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                host_visible, host_preferred);
            result.buffers_reallocated = reallocated;
            result.allocation_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_allocation).count();

            const auto start_upload = std::chrono::steady_clock::now();
            map_and_write(staging_b, rhs.data(), rhs_bytes);
            submit([&](VkCommandBuffer command) {
                VkBufferMemoryBarrier host_barrier{};
                host_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                host_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                host_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                host_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barrier.buffer = staging_b.handle;
                host_barrier.offset = 0;
                host_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 1, &host_barrier, 0, nullptr);

                VkBufferMemoryBarrier destination_barrier{};
                destination_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                destination_barrier.srcAccessMask =
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                destination_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                destination_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                destination_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                destination_barrier.buffer = device_b.handle;
                destination_barrier.offset = 0;
                destination_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 1, &destination_barrier, 0, nullptr);

                VkBufferCopy copy{0, 0, rhs_bytes};
                vkCmdCopyBuffer(command, staging_b.handle, device_b.handle, 1, &copy);
            });
            result.upload_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_upload).count();

            resident_rhs_reduction = reduction;
            resident_rhs_columns = columns;
            resident_rhs_valid = true;
            result.total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_total).count();
            result.success = true;
            result.diagnostic = "RHS uploaded and retained in Vulkan device memory.";
            return result;
        } catch (const std::exception& error) {
            result.total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_total).count();
            result.diagnostic = error.what();
            cleanup();
            return result;
        }
    }



    VulkanTensorUploadResult upload_tensor_f32(
        std::span<const float> values,
        std::span<const std::uint32_t> shape
    ) {
        VulkanTensorUploadResult result;
        if (!initialized) {
            result.diagnostic = "Vulkan executor is not initialized.";
            return result;
        }
        if (shape.empty() || shape.size() > 8) {
            result.diagnostic = "Tensor rank must be between one and eight.";
            return result;
        }
        std::size_t count = 1;
        for (const auto dimension : shape) {
            if (dimension == 0) {
                result.diagnostic = "Tensor dimensions must be non-zero.";
                return result;
            }
            if (count > std::numeric_limits<std::size_t>::max() / dimension) {
                result.diagnostic = "Tensor element count overflows size_t.";
                return result;
            }
            count *= dimension;
        }
        if (values.size() < count) {
            result.diagnostic = "Tensor data span is smaller than its requested shape.";
            return result;
        }
        if (count > std::numeric_limits<VkDeviceSize>::max() / sizeof(float)) {
            result.diagnostic = "Tensor byte size overflows VkDeviceSize.";
            return result;
        }

        const VkDeviceSize byte_count = static_cast<VkDeviceSize>(count * sizeof(float));
        if (byte_count > max_storage_buffer_range) {
            result.diagnostic = "Tensor exceeds this Vulkan device's maxStorageBufferRange.";
            return result;
        }
        if (next_tensor_handle == 0) {
            result.diagnostic = "Resident tensor handle space is exhausted.";
            return result;
        }

        const auto start_total = std::chrono::steady_clock::now();
        const VulkanTensorHandle handle = next_tensor_handle;
        BufferPoolAllocation allocation{};
        bool allocation_reserved = false;
        bool tensor_inserted = false;
        bool submission_started = false;
        try {
            const auto start_allocation = std::chrono::steady_clock::now();
            const auto host_visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            const auto host_preferred = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            const bool staging_reallocated = ensure_buffer(
                staging_b, byte_count, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                host_visible, host_preferred);

            allocation_reserved = tensor_allocator.allocate(
                static_cast<std::uint64_t>(byte_count),
                static_cast<std::uint64_t>(storage_buffer_offset_alignment),
                allocation);
            bool pool_reallocated = false;
            if (!allocation_reserved) {
                const auto current_capacity =
                    static_cast<VkDeviceSize>(tensor_allocator.capacity_bytes());
                const auto alignment_padding = storage_buffer_offset_alignment - 1U;
                if (byte_count > std::numeric_limits<VkDeviceSize>::max() - current_capacity
                    || alignment_padding > std::numeric_limits<VkDeviceSize>::max()
                        - current_capacity - byte_count) {
                    throw std::runtime_error("Shared Vulkan tensor-pool capacity overflows VkDeviceSize.");
                }
                const auto minimum_capacity =
                    current_capacity + byte_count + alignment_padding;
                pool_reallocated = ensure_tensor_pool(minimum_capacity);
                allocation_reserved = tensor_allocator.allocate(
                    static_cast<std::uint64_t>(byte_count),
                    static_cast<std::uint64_t>(storage_buffer_offset_alignment),
                    allocation);
                if (!allocation_reserved) {
                    throw std::runtime_error(
                        "Shared Vulkan tensor pool could not fit a new aligned tensor slot.");
                }
            }

            result.buffers_reallocated = staging_reallocated || pool_reallocated;
            result.allocation_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_allocation).count();

            const auto [entry, inserted] = resident_tensors.emplace(
                handle,
                ResidentTensor{
                    allocation,
                    std::vector<std::uint32_t>(shape.begin(), shape.end()),
                    static_cast<std::uint64_t>(count)
                });
            (void)entry;
            if (!inserted) throw std::runtime_error("Resident tensor handle collision.");
            tensor_inserted = true;

            const auto start_upload = std::chrono::steady_clock::now();
            map_and_write(staging_b, values.data(), byte_count);
            submission_started = true;
            submit([&](VkCommandBuffer command) {
                VkBufferMemoryBarrier host_barrier{};
                host_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                host_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                host_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                host_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barrier.buffer = staging_b.handle;
                host_barrier.offset = 0;
                host_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 1, &host_barrier, 0, nullptr);

                VkBufferMemoryBarrier destination_barrier{};
                destination_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                destination_barrier.srcAccessMask =
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                destination_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                destination_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                destination_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                destination_barrier.buffer = tensor_pool.handle;
                destination_barrier.offset = static_cast<VkDeviceSize>(allocation.offset);
                destination_barrier.size = static_cast<VkDeviceSize>(allocation.size);
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 1, &destination_barrier, 0, nullptr);

                VkBufferCopy copy{0, static_cast<VkDeviceSize>(allocation.offset), byte_count};
                vkCmdCopyBuffer(command, staging_b.handle, tensor_pool.handle, 1, &copy);
            });
            result.upload_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_upload).count();

            result.handle = handle;
            ++next_tensor_handle;
            result.total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_total).count();
            result.success = true;
            result.diagnostic = "F32 tensor uploaded into the shared Vulkan device-memory pool.";
            return result;
        } catch (const std::exception& error) {
            result.total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_total).count();
            result.diagnostic = error.what();
            if (submission_started) {
                cleanup();
            } else {
                if (tensor_inserted) resident_tensors.erase(handle);
                if (allocation_reserved) (void)tensor_allocator.release(allocation);
            }
            return result;
        }
    }

    VulkanWeightUploadResult upload_weight(
        std::span<const float> weights,
        std::uint32_t reduction,
        std::uint32_t columns
    ) {
        const std::array<std::uint32_t, 2> shape{reduction, columns};
        const auto tensor = upload_tensor_f32(weights, shape);
        VulkanWeightUploadResult result;
        result.success = tensor.success;
        result.handle = tensor.handle;
        result.buffers_reallocated = tensor.buffers_reallocated;
        result.diagnostic = tensor.diagnostic;
        result.allocation_us = tensor.allocation_us;
        result.upload_us = tensor.upload_us;
        result.total_us = tensor.total_us;
        return result;
    }

    bool tensor_info(VulkanTensorHandle tensor, VulkanTensorInfo& output) const {
        if (!initialized) return false;
        const auto found = resident_tensors.find(tensor);
        if (found == resident_tensors.end()) return false;
        output.element_type = VulkanTensorElementType::Float32;
        output.shape = found->second.shape;
        output.element_count = found->second.element_count;
        output.byte_size = found->second.allocation.size;
        return true;
    }

    VulkanBufferUploadResult upload_lhs(
        std::span<const float> lhs,
        std::uint32_t rows,
        std::uint32_t columns
    ) {
        VulkanBufferUploadResult result;
        if (!initialized) {
            result.diagnostic = "Vulkan executor is not initialized.";
            return result;
        }
        if (rows == 0 || columns == 0) {
            result.diagnostic = "Resident activation dimensions must be non-zero.";
            return result;
        }

        const auto max_size = std::numeric_limits<std::size_t>::max();
        if (static_cast<std::size_t>(rows) > max_size / columns) {
            result.diagnostic = "Resident activation element count overflows size_t.";
            return result;
        }
        const std::size_t lhs_count = static_cast<std::size_t>(rows) * columns;
        if (lhs.size() < lhs_count) {
            result.diagnostic = "Activation span is smaller than the requested matrix shape.";
            return result;
        }
        if (lhs_count > std::numeric_limits<VkDeviceSize>::max() / sizeof(float)) {
            result.diagnostic = "Resident activation byte size overflows VkDeviceSize.";
            return result;
        }

        const VkDeviceSize lhs_bytes = static_cast<VkDeviceSize>(lhs_count * sizeof(float));
        if (lhs_bytes > max_storage_buffer_range) {
            result.diagnostic = "Resident activation exceeds this Vulkan device's maxStorageBufferRange.";
            return result;
        }

        const auto start_total = std::chrono::steady_clock::now();
        try {
            resident_lhs_valid = false;
            const auto start_allocation = std::chrono::steady_clock::now();
            const auto host_visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            const auto host_preferred = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

            bool reallocated = false;
            reallocated |= ensure_buffer(device_a, lhs_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            reallocated |= ensure_buffer(staging_a, lhs_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                host_visible, host_preferred);
            result.buffers_reallocated = reallocated;
            result.allocation_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_allocation).count();

            const auto start_upload = std::chrono::steady_clock::now();
            map_and_write(staging_a, lhs.data(), lhs_bytes);
            submit([&](VkCommandBuffer command) {
                VkBufferMemoryBarrier host_barrier{};
                host_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                host_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                host_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                host_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barrier.buffer = staging_a.handle;
                host_barrier.offset = 0;
                host_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 1, &host_barrier, 0, nullptr);

                VkBufferMemoryBarrier destination_barrier{};
                destination_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                destination_barrier.srcAccessMask =
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                destination_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                destination_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                destination_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                destination_barrier.buffer = device_a.handle;
                destination_barrier.offset = 0;
                destination_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 1, &destination_barrier, 0, nullptr);

                VkBufferCopy copy{0, 0, lhs_bytes};
                vkCmdCopyBuffer(command, staging_a.handle, device_a.handle, 1, &copy);
            });
            result.upload_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_upload).count();

            resident_lhs_rows = rows;
            resident_lhs_columns = columns;
            resident_lhs_shader_written = false;
            resident_lhs_valid = true;
            result.total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_total).count();
            result.success = true;
            result.diagnostic = "Activation uploaded and retained in Vulkan device memory.";
            return result;
        } catch (const std::exception& error) {
            result.total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_total).count();
            result.diagnostic = error.what();
            cleanup();
            return result;
        }
    }

    VulkanMatmulResult multiply_resident_with_weight(
        VkBuffer weight_buffer,
        VkDeviceSize weight_offset,
        std::uint32_t weight_reduction,
        std::uint32_t weight_columns,
        std::uint32_t columns
    ) {
        VulkanMatmulResult result;
        if (!initialized) {
            result.diagnostic = "Vulkan executor is not initialized.";
            return result;
        }
        if (!resident_lhs_valid) {
            result.diagnostic = "No device-resident activation is available.";
            return result;
        }
        if (weight_buffer == VK_NULL_HANDLE) {
            result.diagnostic = "Selected resident weight handle is no longer valid.";
            return result;
        }
        if (columns == 0 || resident_lhs_rows == 0 || resident_lhs_columns == 0
            || resident_lhs_columns != weight_reduction
            || columns != weight_columns) {
            result.diagnostic =
                "Resident activation and RHS dimensions do not match the requested output.";
            return result;
        }

        const auto max_size = std::numeric_limits<std::size_t>::max();
        const auto rows = resident_lhs_rows;
        const auto reduction = resident_lhs_columns;
        if (static_cast<std::size_t>(rows) > max_size / reduction
            || static_cast<std::size_t>(reduction) > max_size / columns
            || static_cast<std::size_t>(rows) > max_size / columns) {
            result.diagnostic = "Resident matrix element count overflows size_t.";
            return result;
        }

        const std::size_t lhs_count = static_cast<std::size_t>(rows) * reduction;
        const std::size_t rhs_count = static_cast<std::size_t>(reduction) * columns;
        const std::size_t output_count = static_cast<std::size_t>(rows) * columns;
        if (lhs_count > std::numeric_limits<VkDeviceSize>::max() / sizeof(float)
            || rhs_count > std::numeric_limits<VkDeviceSize>::max() / sizeof(float)
            || output_count > std::numeric_limits<VkDeviceSize>::max() / sizeof(float)) {
            result.diagnostic = "Resident matrix byte size overflows VkDeviceSize.";
            return result;
        }

        const VkDeviceSize lhs_bytes = static_cast<VkDeviceSize>(lhs_count * sizeof(float));
        const VkDeviceSize rhs_bytes = static_cast<VkDeviceSize>(rhs_count * sizeof(float));
        const VkDeviceSize output_bytes = static_cast<VkDeviceSize>(output_count * sizeof(float));
        if (lhs_bytes > max_storage_buffer_range || rhs_bytes > max_storage_buffer_range
            || output_bytes > max_storage_buffer_range) {
            result.diagnostic = "Resident matrix exceeds this Vulkan device's maxStorageBufferRange.";
            return result;
        }

        const auto dispatch_x = (static_cast<std::uint64_t>(columns) + 7ULL) / 8ULL;
        const auto dispatch_y = (static_cast<std::uint64_t>(rows) + 7ULL) / 8ULL;
        if (dispatch_x > properties.limits.maxComputeWorkGroupCount[0]
            || dispatch_y > properties.limits.maxComputeWorkGroupCount[1]) {
            result.diagnostic = "Resident matrix exceeds this Vulkan device's compute dispatch limits.";
            return result;
        }

        const auto start_total = std::chrono::steady_clock::now();
        try {
            const auto start_allocation = std::chrono::steady_clock::now();
            const bool reallocated = ensure_buffer(device_c, output_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            result.timings.buffers_reallocated = reallocated;
            result.timings.allocation_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_allocation).count();

            VkDescriptorBufferInfo buffer_infos[3]{};
            buffer_infos[0] = {device_a.handle, 0, lhs_bytes};
            buffer_infos[1] = {weight_buffer, weight_offset, rhs_bytes};
            buffer_infos[2] = {device_c.handle, 0, output_bytes};

            VkWriteDescriptorSet writes[3]{};
            for (std::uint32_t i = 0; i < 3; ++i) {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = descriptor_set;
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo = &buffer_infos[i];
            }
            vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

            const auto start_compute = std::chrono::steady_clock::now();
            submit([&](VkCommandBuffer command) {
                VkBufferMemoryBarrier activation_barrier{};
                activation_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                activation_barrier.srcAccessMask = resident_lhs_shader_written
                    ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
                activation_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                activation_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                activation_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                activation_barrier.buffer = device_a.handle;
                activation_barrier.offset = 0;
                activation_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    resident_lhs_shader_written
                        ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                        : VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 1, &activation_barrier, 0, nullptr);

                VkBufferMemoryBarrier rhs_barrier{};
                rhs_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                rhs_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                rhs_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                rhs_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                rhs_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                rhs_barrier.buffer = weight_buffer;
                rhs_barrier.offset = weight_offset;
                rhs_barrier.size = rhs_bytes;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 1, &rhs_barrier, 0, nullptr);

                VkBufferMemoryBarrier output_barrier{};
                output_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                output_barrier.srcAccessMask =
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                output_barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                output_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                output_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                output_barrier.buffer = device_c.handle;
                output_barrier.offset = 0;
                output_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 1, &output_barrier, 0, nullptr);

                vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);

                const std::uint32_t shape[3] = {rows, reduction, columns};
                vkCmdPushConstants(command, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                    0, sizeof(shape), shape);
                vkCmdDispatch(command,
                    static_cast<std::uint32_t>(dispatch_x),
                    static_cast<std::uint32_t>(dispatch_y), 1);
            });
            result.timings.dispatch_wait_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_compute).count();

            std::swap(device_a, device_c);
            resident_lhs_columns = columns;
            resident_lhs_shader_written = true;
            result.timings.total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_total).count();
            result.success = true;
            result.diagnostic = "Resident Vulkan matrix operation completed without host transfer.";
            return result;
        } catch (const std::exception& error) {
            result.timings.total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_total).count();
            result.diagnostic = error.what();
            cleanup();
            return result;
        }
    }


    VulkanMatmulResult multiply_resident(std::uint32_t columns) {
        if (!resident_rhs_valid) {
            VulkanMatmulResult result;
            result.diagnostic = "No resident RHS weights are available.";
            return result;
        }
        return multiply_resident_with_weight(
            device_b.handle, 0, resident_rhs_reduction, resident_rhs_columns, columns);
    }

    VulkanMatmulResult multiply_resident(
        VulkanWeightHandle weight,
        std::uint32_t columns
    ) {
        const auto found = resident_tensors.find(weight);
        if (found == resident_tensors.end()) {
            VulkanMatmulResult result;
            result.diagnostic = "Unknown or released resident weight handle.";
            return result;
        }
        if (found->second.shape.size() != 2) {
            VulkanMatmulResult result;
            result.diagnostic = "Selected tensor is not a rank-two matrix.";
            return result;
        }
        return multiply_resident_with_weight(
            tensor_pool.handle,
            static_cast<VkDeviceSize>(found->second.allocation.offset),
            found->second.shape[0],
            found->second.shape[1],
            columns);
    }

    bool release_tensor(VulkanTensorHandle tensor, std::string& diagnostic) {
        if (!initialized) {
            diagnostic = "Vulkan executor is not initialized.";
            return false;
        }
        const auto found = resident_tensors.find(tensor);
        if (found == resident_tensors.end()) {
            diagnostic = "Unknown or already released resident tensor handle.";
            return false;
        }
        const auto wait_result = vkDeviceWaitIdle(device);
        if (wait_result != VK_SUCCESS) {
            diagnostic = "vkDeviceWaitIdle failed while releasing resident tensor (VkResult "
                + std::to_string(wait_result) + ").";
            return false;
        }
        const auto allocation = found->second.allocation;
        if (!tensor_allocator.release(allocation)) {
            diagnostic = "Resident tensor allocator rejected the selected handle's allocation.";
            return false;
        }
        resident_tensors.erase(found);
        diagnostic = "Resident tensor released.";
        return true;
    }

    bool release_weight(VulkanWeightHandle weight, std::string& diagnostic) {
        return release_tensor(weight, diagnostic);
    }

    VulkanMatmulResult download_lhs(std::span<float> output) {
        VulkanMatmulResult result;
        if (!initialized) {
            result.diagnostic = "Vulkan executor is not initialized.";
            return result;
        }
        if (!resident_lhs_valid) {
            result.diagnostic = "No device-resident activation is available.";
            return result;
        }

        const auto max_size = std::numeric_limits<std::size_t>::max();
        if (resident_lhs_rows == 0 || resident_lhs_columns == 0
            || static_cast<std::size_t>(resident_lhs_rows) > max_size / resident_lhs_columns) {
            result.diagnostic = "Resident activation shape is invalid or overflows size_t.";
            return result;
        }
        const std::size_t element_count =
            static_cast<std::size_t>(resident_lhs_rows) * resident_lhs_columns;
        if (output.size() < element_count) {
            result.diagnostic = "Output span is smaller than the resident activation.";
            return result;
        }
        if (element_count > std::numeric_limits<VkDeviceSize>::max() / sizeof(float)) {
            result.diagnostic = "Resident activation byte size overflows VkDeviceSize.";
            return result;
        }

        const VkDeviceSize byte_count = static_cast<VkDeviceSize>(element_count * sizeof(float));
        const auto start_total = std::chrono::steady_clock::now();
        try {
            const auto start_allocation = std::chrono::steady_clock::now();
            const auto host_visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            const auto host_preferred = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            result.timings.buffers_reallocated = ensure_buffer(
                staging_c, byte_count, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                host_visible, host_preferred);
            result.timings.allocation_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_allocation).count();

            const auto start_readback = std::chrono::steady_clock::now();
            submit([&](VkCommandBuffer command) {
                VkBufferMemoryBarrier activation_barrier{};
                activation_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                activation_barrier.srcAccessMask = resident_lhs_shader_written
                    ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
                activation_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                activation_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                activation_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                activation_barrier.buffer = device_a.handle;
                activation_barrier.offset = 0;
                activation_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    resident_lhs_shader_written
                        ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                        : VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 1, &activation_barrier, 0, nullptr);

                VkBufferMemoryBarrier staging_reuse_barrier{};
                staging_reuse_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                staging_reuse_barrier.srcAccessMask = VK_ACCESS_HOST_READ_BIT;
                staging_reuse_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                staging_reuse_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                staging_reuse_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                staging_reuse_barrier.buffer = staging_c.handle;
                staging_reuse_barrier.offset = 0;
                staging_reuse_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 1, &staging_reuse_barrier, 0, nullptr);

                VkBufferCopy copy{0, 0, byte_count};
                vkCmdCopyBuffer(command, device_a.handle, staging_c.handle, 1, &copy);

                VkBufferMemoryBarrier host_barrier{};
                host_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                host_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                host_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                host_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barrier.buffer = staging_c.handle;
                host_barrier.offset = 0;
                host_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0, 0, nullptr, 1, &host_barrier, 0, nullptr);
            });
            map_and_read(staging_c, output.data(), byte_count);
            result.timings.readback_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_readback).count();
            result.timings.total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_total).count();
            result.success = true;
            result.diagnostic = "Final resident activation copied to host memory.";
            return result;
        } catch (const std::exception& error) {
            result.timings.total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_total).count();
            result.diagnostic = error.what();
            cleanup();
            return result;
        }
    }

    VulkanMatmulResult multiply_with_resident_rhs(
        std::span<const float> lhs,
        std::span<float> output,
        std::uint32_t rows,
        std::uint32_t reduction,
        std::uint32_t columns
    ) {
        VulkanMatmulResult result;
        if (!initialized) {
            result.diagnostic = "Vulkan executor is not initialized.";
            return result;
        }
        if (!resident_rhs_valid || reduction != resident_rhs_reduction
            || columns != resident_rhs_columns) {
            result.diagnostic = "No resident RHS matches the requested reduction and column dimensions.";
            return result;
        }
        if (rows == 0 || reduction == 0 || columns == 0) {
            result.diagnostic = "Matrix dimensions must be non-zero.";
            return result;
        }

        const auto max_size = std::numeric_limits<std::size_t>::max();
        if (static_cast<std::size_t>(rows) > max_size / reduction
            || static_cast<std::size_t>(rows) > max_size / columns) {
            result.diagnostic = "Matrix element count overflows size_t.";
            return result;
        }

        const std::size_t lhs_count = static_cast<std::size_t>(rows) * reduction;
        const std::size_t rhs_count = static_cast<std::size_t>(reduction) * columns;
        const std::size_t output_count = static_cast<std::size_t>(rows) * columns;
        if (lhs.size() < lhs_count || output.size() < output_count) {
            result.diagnostic = "LHS or output span is smaller than the requested matrix shape.";
            return result;
        }
        if (lhs_count > std::numeric_limits<VkDeviceSize>::max() / sizeof(float)
            || rhs_count > std::numeric_limits<VkDeviceSize>::max() / sizeof(float)
            || output_count > std::numeric_limits<VkDeviceSize>::max() / sizeof(float)) {
            result.diagnostic = "Matrix byte size overflows VkDeviceSize.";
            return result;
        }

        const VkDeviceSize lhs_bytes = static_cast<VkDeviceSize>(lhs_count * sizeof(float));
        const VkDeviceSize rhs_bytes = static_cast<VkDeviceSize>(rhs_count * sizeof(float));
        const VkDeviceSize output_bytes = static_cast<VkDeviceSize>(output_count * sizeof(float));
        if (lhs_bytes > max_storage_buffer_range || rhs_bytes > max_storage_buffer_range
            || output_bytes > max_storage_buffer_range) {
            result.diagnostic = "Matrix exceeds this Vulkan device's maxStorageBufferRange.";
            return result;
        }

        const auto dispatch_x = (static_cast<std::uint64_t>(columns) + 7ULL) / 8ULL;
        const auto dispatch_y = (static_cast<std::uint64_t>(rows) + 7ULL) / 8ULL;
        if (dispatch_x > properties.limits.maxComputeWorkGroupCount[0]
            || dispatch_y > properties.limits.maxComputeWorkGroupCount[1]) {
            result.diagnostic = "Matrix exceeds this Vulkan device's compute dispatch limits.";
            return result;
        }

        const auto start_total = std::chrono::steady_clock::now();
        try {
            resident_lhs_valid = false;
            const auto start_allocation = std::chrono::steady_clock::now();
            const auto host_visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            const auto host_preferred = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

            bool reallocated = false;
            reallocated |= ensure_buffer(device_a, lhs_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            reallocated |= ensure_buffer(device_c, output_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            reallocated |= ensure_buffer(staging_a, lhs_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                host_visible, host_preferred);
            reallocated |= ensure_buffer(staging_c, output_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                host_visible, host_preferred);
            result.timings.buffers_reallocated = reallocated;
            result.timings.allocation_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_allocation).count();

            const auto start_upload = std::chrono::steady_clock::now();
            map_and_write(staging_a, lhs.data(), lhs_bytes);

            VkDescriptorBufferInfo buffer_infos[3]{};
            buffer_infos[0] = {device_a.handle, 0, lhs_bytes};
            buffer_infos[1] = {device_b.handle, 0, rhs_bytes};
            buffer_infos[2] = {device_c.handle, 0, output_bytes};

            VkWriteDescriptorSet writes[3]{};
            for (std::uint32_t i = 0; i < 3; ++i) {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = descriptor_set;
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo = &buffer_infos[i];
            }
            vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

            submit([&](VkCommandBuffer command) {
                VkBufferMemoryBarrier host_barrier{};
                host_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                host_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                host_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                host_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barrier.buffer = staging_a.handle;
                host_barrier.offset = 0;
                host_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 1, &host_barrier, 0, nullptr);

                VkBufferMemoryBarrier destination_barrier{};
                destination_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                destination_barrier.srcAccessMask =
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                destination_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                destination_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                destination_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                destination_barrier.buffer = device_a.handle;
                destination_barrier.offset = 0;
                destination_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 1, &destination_barrier, 0, nullptr);

                VkBufferCopy copy{0, 0, lhs_bytes};
                vkCmdCopyBuffer(command, staging_a.handle, device_a.handle, 1, &copy);
            });
            result.timings.upload_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_upload).count();

            const auto start_compute = std::chrono::steady_clock::now();
            submit([&](VkCommandBuffer command) {
                VkBufferMemoryBarrier input_barriers[2]{};
                const VkBuffer device_inputs[2] = {device_a.handle, device_b.handle};
                for (std::uint32_t i = 0; i < 2; ++i) {
                    input_barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                    input_barriers[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    input_barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    input_barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    input_barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    input_barriers[i].buffer = device_inputs[i];
                    input_barriers[i].offset = 0;
                    input_barriers[i].size = VK_WHOLE_SIZE;
                }
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 2, input_barriers, 0, nullptr);

                VkBufferMemoryBarrier output_dependency{};
                output_dependency.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                output_dependency.srcAccessMask =
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                output_dependency.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                output_dependency.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                output_dependency.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                output_dependency.buffer = device_c.handle;
                output_dependency.offset = 0;
                output_dependency.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 1, &output_dependency, 0, nullptr);

                vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);

                const std::uint32_t shape[3] = {rows, reduction, columns};
                vkCmdPushConstants(command, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                    0, sizeof(shape), shape);
                vkCmdDispatch(command,
                    static_cast<std::uint32_t>(dispatch_x),
                    static_cast<std::uint32_t>(dispatch_y), 1);

                VkBufferMemoryBarrier output_barrier{};
                output_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                output_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                output_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                output_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                output_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                output_barrier.buffer = device_c.handle;
                output_barrier.offset = 0;
                output_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 1, &output_barrier, 0, nullptr);
            });
            result.timings.dispatch_wait_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_compute).count();

            const auto start_readback = std::chrono::steady_clock::now();
            submit([&](VkCommandBuffer command) {
                VkBufferMemoryBarrier staging_reuse_barrier{};
                staging_reuse_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                staging_reuse_barrier.srcAccessMask = VK_ACCESS_HOST_READ_BIT;
                staging_reuse_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                staging_reuse_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                staging_reuse_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                staging_reuse_barrier.buffer = staging_c.handle;
                staging_reuse_barrier.offset = 0;
                staging_reuse_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 1, &staging_reuse_barrier, 0, nullptr);

                VkBufferCopy copy{0, 0, output_bytes};
                vkCmdCopyBuffer(command, device_c.handle, staging_c.handle, 1, &copy);

                VkBufferMemoryBarrier host_barrier{};
                host_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                host_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                host_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                host_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barrier.buffer = staging_c.handle;
                host_barrier.offset = 0;
                host_barrier.size = VK_WHOLE_SIZE;
                vkCmdPipelineBarrier(command,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0, 0, nullptr, 1, &host_barrier, 0, nullptr);
            });
            map_and_read(staging_c, output.data(), output_bytes);
            result.timings.readback_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_readback).count();

            result.timings.total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_total).count();
            result.success = true;
            result.diagnostic = "Vulkan F32 matrix multiplication using resident RHS completed.";
            return result;
        } catch (const std::exception& error) {
            result.timings.total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_total).count();
            result.diagnostic = error.what();
            cleanup();
            return result;
        }
    }

    VulkanMatmulResult multiply(
        std::span<const float> lhs,
        std::span<const float> rhs,
        std::span<float> output,
        std::uint32_t rows,
        std::uint32_t reduction,
        std::uint32_t columns
    ) {
        const auto rhs_upload = upload_rhs(rhs, reduction, columns);
        if (!rhs_upload.success) {
            VulkanMatmulResult failed;
            failed.diagnostic = rhs_upload.diagnostic;
            failed.timings.buffers_reallocated = rhs_upload.buffers_reallocated;
            failed.timings.allocation_us = rhs_upload.allocation_us;
            failed.timings.upload_us = rhs_upload.upload_us;
            failed.timings.total_us = rhs_upload.total_us;
            return failed;
        }

        auto result = multiply_with_resident_rhs(lhs, output, rows, reduction, columns);
        result.timings.buffers_reallocated =
            result.timings.buffers_reallocated || rhs_upload.buffers_reallocated;
        result.timings.allocation_us += rhs_upload.allocation_us;
        result.timings.upload_us += rhs_upload.upload_us;
        result.timings.total_us += rhs_upload.total_us;
        return result;
    }

#else
    VulkanTensorUploadResult upload_tensor_f32(
        std::span<const float>, std::span<const std::uint32_t>
    ) {
        VulkanTensorUploadResult result;
        result.diagnostic = "Vulkan F32 shader execution is not included in this build.";
        return result;
    }

    bool tensor_info(VulkanTensorHandle, VulkanTensorInfo&) const {
        return false;
    }

    bool release_tensor(VulkanTensorHandle, std::string& diagnostic) {
        diagnostic = "Vulkan F32 shader execution is not included in this build.";
        return false;
    }

    VulkanWeightUploadResult upload_weight(
        std::span<const float>, std::uint32_t, std::uint32_t
    ) {
        VulkanWeightUploadResult result;
        result.diagnostic = "Vulkan F32 shader execution is not included in this build.";
        return result;
    }

    VulkanMatmulResult multiply_resident(VulkanWeightHandle, std::uint32_t) {
        VulkanMatmulResult result;
        result.diagnostic = "Vulkan F32 shader execution is not included in this build.";
        return result;
    }

    bool release_weight(VulkanWeightHandle, std::string& diagnostic) {
        diagnostic = "Vulkan F32 shader execution is not included in this build.";
        return false;
    }

    VulkanTensorPoolStats tensor_pool_stats() const noexcept {
        return {};
    }

    VulkanBufferUploadResult upload_lhs(
        std::span<const float>, std::uint32_t, std::uint32_t
    ) {
        VulkanBufferUploadResult result;
        result.diagnostic = "Vulkan F32 shader execution is not included in this build.";
        return result;
    }

    VulkanMatmulResult multiply_resident(std::uint32_t) {
        VulkanMatmulResult result;
        result.diagnostic = "Vulkan F32 shader execution is not included in this build.";
        return result;
    }

    VulkanMatmulResult download_lhs(std::span<float>) {
        VulkanMatmulResult result;
        result.diagnostic = "Vulkan F32 shader execution is not included in this build.";
        return result;
    }

    bool initialize(const std::string&, std::string& diagnostic) {
        diagnostic = "Vulkan F32 shader execution is not included in this build.";
        return false;
    }

    VulkanBufferUploadResult upload_rhs(
        std::span<const float>, std::uint32_t, std::uint32_t
    ) {
        VulkanBufferUploadResult result;
        result.diagnostic = "Vulkan F32 shader execution is not included in this build.";
        return result;
    }

    VulkanMatmulResult multiply_with_resident_rhs(
        std::span<const float>, std::span<float>,
        std::uint32_t, std::uint32_t, std::uint32_t
    ) {
        VulkanMatmulResult result;
        result.diagnostic = "Vulkan F32 shader execution is not included in this build.";
        return result;
    }

    VulkanMatmulResult multiply(
        std::span<const float>, std::span<const float>, std::span<float>,
        std::uint32_t, std::uint32_t, std::uint32_t
    ) {
        VulkanMatmulResult result;
        result.diagnostic = "Vulkan F32 shader execution is not included in this build.";
        return result;
    }
#endif
};

VulkanMatmulExecutor::VulkanMatmulExecutor() : impl_(std::make_unique<Impl>()) {}
VulkanMatmulExecutor::~VulkanMatmulExecutor() = default;
VulkanMatmulExecutor::VulkanMatmulExecutor(VulkanMatmulExecutor&&) noexcept = default;
VulkanMatmulExecutor& VulkanMatmulExecutor::operator=(VulkanMatmulExecutor&&) noexcept = default;

bool VulkanMatmulExecutor::initialize(const std::string& device_id, std::string& diagnostic) {
    return impl_->initialize(device_id, diagnostic);
}

bool VulkanMatmulExecutor::ready() const noexcept {
    return impl_ && impl_->initialized;
}

VulkanTensorUploadResult VulkanMatmulExecutor::upload_tensor_f32(
    std::span<const float> values,
    std::span<const std::uint32_t> shape
) {
    return impl_->upload_tensor_f32(values, shape);
}

bool VulkanMatmulExecutor::tensor_info(
    VulkanTensorHandle tensor,
    VulkanTensorInfo& output
) const {
    return impl_ && impl_->tensor_info(tensor, output);
}

bool VulkanMatmulExecutor::release_tensor(
    VulkanTensorHandle tensor,
    std::string& diagnostic
) {
    return impl_->release_tensor(tensor, diagnostic);
}

VulkanWeightUploadResult VulkanMatmulExecutor::upload_weight(
    std::span<const float> weights,
    std::uint32_t reduction,
    std::uint32_t columns
) {
    return impl_->upload_weight(weights, reduction, columns);
}

VulkanMatmulResult VulkanMatmulExecutor::multiply_resident(
    VulkanWeightHandle weight,
    std::uint32_t columns
) {
    return impl_->multiply_resident(weight, columns);
}

bool VulkanMatmulExecutor::release_weight(
    VulkanWeightHandle weight,
    std::string& diagnostic
) {
    return impl_->release_weight(weight, diagnostic);
}

VulkanTensorPoolStats VulkanMatmulExecutor::tensor_pool_stats() const noexcept {
    return impl_ ? impl_->tensor_pool_stats() : VulkanTensorPoolStats{};
}

VulkanWeightPoolStats VulkanMatmulExecutor::weight_pool_stats() const noexcept {
    return tensor_pool_stats();
}

VulkanBufferUploadResult VulkanMatmulExecutor::upload_lhs(
    std::span<const float> lhs,
    std::uint32_t rows,
    std::uint32_t columns
) {
    return impl_->upload_lhs(lhs, rows, columns);
}

VulkanMatmulResult VulkanMatmulExecutor::multiply_resident(std::uint32_t columns) {
    return impl_->multiply_resident(columns);
}

VulkanMatmulResult VulkanMatmulExecutor::download_lhs(std::span<float> output) {
    return impl_->download_lhs(output);
}

VulkanBufferUploadResult VulkanMatmulExecutor::upload_rhs(
    std::span<const float> rhs,
    std::uint32_t reduction,
    std::uint32_t columns
) {
    return impl_->upload_rhs(rhs, reduction, columns);
}

VulkanMatmulResult VulkanMatmulExecutor::multiply_with_resident_rhs(
    std::span<const float> lhs,
    std::span<float> output,
    std::uint32_t rows,
    std::uint32_t reduction,
    std::uint32_t columns
) {
    return impl_->multiply_with_resident_rhs(lhs, output, rows, reduction, columns);
}

VulkanMatmulResult VulkanMatmulExecutor::multiply(
    std::span<const float> lhs,
    std::span<const float> rhs,
    std::span<float> output,
    std::uint32_t rows,
    std::uint32_t reduction,
    std::uint32_t columns
) {
    return impl_->multiply(lhs, rhs, output, rows, reduction, columns);
}

} // namespace inference
