#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace inference {

// Process-wide persistent workers for row-parallel CPU kernels. The caller
// participates in every dispatch, and workers are reused across projections.
class CpuThreadPool {
public:
    static CpuThreadPool& instance();

    CpuThreadPool(const CpuThreadPool&) = delete;
    CpuThreadPool& operator=(const CpuThreadPool&) = delete;

    [[nodiscard]] std::size_t concurrency() const noexcept;

    void parallel_for(
        std::size_t count,
        std::size_t grain_size,
        std::function<void(std::size_t, std::size_t)> task);

private:
    CpuThreadPool();
    ~CpuThreadPool();

    void worker_loop();
    void execute_chunks() noexcept;

    mutable std::mutex dispatch_mutex_;
    std::mutex state_mutex_;
    std::condition_variable work_ready_;
    std::condition_variable work_finished_;
    std::vector<std::thread> workers_;

    std::function<void(std::size_t, std::size_t)> task_;
    std::atomic<std::size_t> next_chunk_{0};
    std::size_t item_count_{0};
    std::size_t grain_size_{1};
    std::size_t chunk_count_{0};
    std::size_t active_workers_{0};
    std::uint64_t generation_{0};
    bool stopping_{false};

    std::mutex exception_mutex_;
    std::exception_ptr task_exception_;
};

} // namespace inference
