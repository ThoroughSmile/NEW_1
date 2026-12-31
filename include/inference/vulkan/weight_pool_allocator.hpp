#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>

namespace inference {

struct BufferPoolAllocation {
    std::uint64_t offset{0};
    std::uint64_t size{0};
};

struct BufferPoolAllocatorStats {
    std::uint64_t capacity_bytes{0};
    std::uint64_t live_bytes{0};
    std::uint64_t free_bytes{0};
    std::uint64_t largest_free_block_bytes{0};
    std::uint64_t allocation_count{0};
};

// Backend-independent allocator so suballocation policy can be unit-tested
// without a physical GPU or Vulkan runtime.
class BufferPoolAllocator {
public:
    void reset(std::uint64_t capacity_bytes = 0) {
        free_ranges_.clear();
        allocations_.clear();
        capacity_bytes_ = 0;
        live_bytes_ = 0;
        if (capacity_bytes != 0) {
            free_ranges_.emplace(0, capacity_bytes);
            capacity_bytes_ = capacity_bytes;
        }
    }

    [[nodiscard]] bool grow(std::uint64_t new_capacity_bytes) {
        if (new_capacity_bytes <= capacity_bytes_) return false;
        insert_free_range(capacity_bytes_, new_capacity_bytes - capacity_bytes_);
        capacity_bytes_ = new_capacity_bytes;
        return true;
    }

    [[nodiscard]] bool allocate(
        std::uint64_t size_bytes, std::uint64_t alignment, BufferPoolAllocation& output
    ) {
        output = {};
        if (size_bytes == 0 || alignment == 0) return false;

        for (auto it = free_ranges_.begin(); it != free_ranges_.end(); ++it) {
            const auto block_offset = it->first;
            const auto block_size = it->second;
            const auto remainder = block_offset % alignment;
            const auto padding = remainder == 0 ? 0 : alignment - remainder;
            if (padding > std::numeric_limits<std::uint64_t>::max() - block_offset) continue;

            const auto aligned_offset = block_offset + padding;
            if (size_bytes > std::numeric_limits<std::uint64_t>::max() - aligned_offset
                || block_size > std::numeric_limits<std::uint64_t>::max() - block_offset) {
                continue;
            }
            const auto allocation_end = aligned_offset + size_bytes;
            const auto block_end = block_offset + block_size;
            if (allocation_end > block_end) continue;

            free_ranges_.erase(it);
            if (aligned_offset > block_offset) {
                free_ranges_.emplace(block_offset, aligned_offset - block_offset);
            }
            if (allocation_end < block_end) {
                free_ranges_.emplace(allocation_end, block_end - allocation_end);
            }
            allocations_.emplace(aligned_offset, size_bytes);
            live_bytes_ += size_bytes;
            output = {aligned_offset, size_bytes};
            return true;
        }
        return false;
    }

    [[nodiscard]] bool release(const BufferPoolAllocation& allocation) {
        const auto found = allocations_.find(allocation.offset);
        if (found == allocations_.end() || found->second != allocation.size) return false;
        allocations_.erase(found);
        live_bytes_ -= allocation.size;
        insert_free_range(allocation.offset, allocation.size);
        return true;
    }

    [[nodiscard]] BufferPoolAllocatorStats stats() const noexcept {
        BufferPoolAllocatorStats output;
        output.capacity_bytes = capacity_bytes_;
        output.live_bytes = live_bytes_;
        output.free_bytes = capacity_bytes_ - live_bytes_;
        output.allocation_count = static_cast<std::uint64_t>(allocations_.size());
        for (const auto& range : free_ranges_) {
            output.largest_free_block_bytes =
                std::max(output.largest_free_block_bytes, range.second);
        }
        return output;
    }

    [[nodiscard]] std::uint64_t capacity_bytes() const noexcept { return capacity_bytes_; }

private:
    void insert_free_range(std::uint64_t offset, std::uint64_t size) {
        if (size == 0) return;
        auto next = free_ranges_.lower_bound(offset);
        if (next != free_ranges_.begin()) {
            auto previous = std::prev(next);
            if (previous->first <= std::numeric_limits<std::uint64_t>::max() - previous->second
                && previous->first + previous->second == offset) {
                offset = previous->first;
                size += previous->second;
                free_ranges_.erase(previous);
            }
        }
        next = free_ranges_.lower_bound(offset);
        if (next != free_ranges_.end()
            && offset <= std::numeric_limits<std::uint64_t>::max() - size
            && offset + size == next->first) {
            size += next->second;
            free_ranges_.erase(next);
        }
        free_ranges_.emplace(offset, size);
    }

    std::uint64_t capacity_bytes_{0};
    std::uint64_t live_bytes_{0};
    std::map<std::uint64_t, std::uint64_t> free_ranges_;
    std::map<std::uint64_t, std::uint64_t> allocations_;
};

} // namespace inference
