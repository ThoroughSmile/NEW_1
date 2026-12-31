#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace inference {

CpuThreadPool& CpuThreadPool::instance() {
    static CpuThreadPool pool;
    return pool;
}

CpuThreadPool::CpuThreadPool() {
    const auto detected = std::max(1U, std::thread::hardware_concurrency());
    // Keep the first-release CPU runtime aligned with the four-thread target
    // used for low-power laptop inference and the llama.cpp comparison.
    const auto total_threads = std::min<std::size_t>(4, detected);
    workers_.reserve(total_threads > 0 ? total_threads - 1 : 0);
    try {
        for (std::size_t i = 1; i < total_threads; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    } catch (...) {
        {
            std::lock_guard lock(state_mutex_);
            stopping_ = true;
        }
        work_ready_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
        throw;
    }
}

CpuThreadPool::~CpuThreadPool() {
    {
        std::lock_guard lock(state_mutex_);
        stopping_ = true;
    }
    work_ready_.notify_all();
    for (auto& worker : workers_) {
        if (worker.joinable()) worker.join();
    }
}

std::size_t CpuThreadPool::concurrency() const noexcept {
    return workers_.size() + 1;
}

void CpuThreadPool::parallel_for(
    std::size_t count,
    std::size_t grain_size,
    std::function<void(std::size_t, std::size_t)> task) {
    if (count == 0) return;
    if (!task) throw std::invalid_argument("CPU thread-pool task must be callable.");
    if (grain_size == 0) throw std::invalid_argument("CPU thread-pool grain size must be non-zero.");

    const auto chunks = 1U + (count - 1U) / grain_size;
    if (workers_.empty() || chunks < 2) {
        task(0, count);
        return;
    }

    // Only one model projection is dispatched at a time. This also protects
    // the shared task descriptor from replacement while workers are active.
    std::lock_guard dispatch_lock(dispatch_mutex_);
    {
        std::lock_guard state_lock(state_mutex_);
        task_ = std::move(task);
        item_count_ = count;
        grain_size_ = grain_size;
        chunk_count_ = chunks;
        next_chunk_.store(0, std::memory_order_relaxed);
        active_workers_ = workers_.size();
        {
            std::lock_guard exception_lock(exception_mutex_);
            task_exception_ = nullptr;
        }
        ++generation_;
    }

    work_ready_.notify_all();
    execute_chunks();

    {
        std::unique_lock state_lock(state_mutex_);
        work_finished_.wait(state_lock, [this] { return active_workers_ == 0; });
        task_ = {};
    }

    std::exception_ptr error;
    {
        std::lock_guard exception_lock(exception_mutex_);
        error = task_exception_;
    }
    if (error) std::rethrow_exception(error);
}

void CpuThreadPool::worker_loop() {
    std::uint64_t observed_generation = 0;
    for (;;) {
        {
            std::unique_lock lock(state_mutex_);
            work_ready_.wait(lock, [this, observed_generation] {
                return stopping_ || generation_ != observed_generation;
            });
            if (stopping_) return;
            observed_generation = generation_;
        }

        execute_chunks();

        {
            std::lock_guard lock(state_mutex_);
            if (--active_workers_ == 0) work_finished_.notify_one();
        }
    }
}

void CpuThreadPool::execute_chunks() noexcept {
    for (;;) {
        const auto chunk = next_chunk_.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= chunk_count_) return;
        const auto begin = chunk * grain_size_;
        const auto end = begin + std::min(grain_size_, item_count_ - begin);
        try {
            task_(begin, end);
        } catch (...) {
            {
                std::lock_guard lock(exception_mutex_);
                if (!task_exception_) task_exception_ = std::current_exception();
            }
            next_chunk_.store(chunk_count_, std::memory_order_relaxed);
            return;
        }
    }
}

} // namespace inference
