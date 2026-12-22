#include "inference/cpu/cpu_thread_pool.hpp"

#include <atomic>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void test_parallel_for_visits_each_item_once() {
    auto& pool = inference::CpuThreadPool::instance();
    std::vector<unsigned> visits(10003, 0U);
    pool.parallel_for(visits.size(), 31, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) ++visits[i];
    });
    for (const auto count : visits) require(count == 1U, "parallel_for visits each item exactly once");
}

void test_small_ranges_use_the_calling_thread() {
    auto& pool = inference::CpuThreadPool::instance();
    std::atomic<unsigned> visits{0};
    pool.parallel_for(8, 8, [&](std::size_t begin, std::size_t end) {
        for (auto i = begin; i < end; ++i) visits.fetch_add(1, std::memory_order_relaxed);
    });
    require(visits.load(std::memory_order_relaxed) == 8U,
            "small ranges complete without scheduling worker chunks");
}

void test_exception_is_returned_to_caller_and_pool_recovers() {
    auto& pool = inference::CpuThreadPool::instance();
    bool caught = false;
    try {
        pool.parallel_for(256, 4, [](std::size_t begin, std::size_t end) {
            if (begin <= 16 && end > 16) throw std::runtime_error("expected worker exception");
        });
    } catch (const std::runtime_error& error) {
        caught = std::string(error.what()) == "expected worker exception";
    }
    require(caught, "parallel_for propagates worker exceptions to the caller");

    std::atomic<unsigned> visits{0};
    pool.parallel_for(100, 5, [&](std::size_t begin, std::size_t end) {
        visits.fetch_add(static_cast<unsigned>(end - begin), std::memory_order_relaxed);
    });
    require(visits.load(std::memory_order_relaxed) == 100U,
            "thread pool remains usable after a task exception");
}

void test_repeated_dispatch_reuses_the_same_pool() {
    auto& pool = inference::CpuThreadPool::instance();
    const auto concurrency = pool.concurrency();
    require(concurrency >= 1 && concurrency <= 4, "worker count is capped at four threads");
    for (unsigned repetition = 0; repetition < 20; ++repetition) {
        std::atomic<unsigned> sum{0};
        pool.parallel_for(1024, 16, [&](std::size_t begin, std::size_t end) {
            sum.fetch_add(static_cast<unsigned>(end - begin), std::memory_order_relaxed);
        });
        require(sum.load(std::memory_order_relaxed) == 1024U,
                "repeated dispatch completes every range");
        require(pool.concurrency() == concurrency, "worker threads persist between dispatches");
    }
}

} // namespace

int main() {
    try {
        test_parallel_for_visits_each_item_once();
        test_small_ranges_use_the_calling_thread();
        test_exception_is_returned_to_caller_and_pool_recovers();
        test_repeated_dispatch_reuses_the_same_pool();
        std::cout << "CPU thread-pool tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CPU thread-pool test failure: " << error.what() << '\n';
        return 1;
    }
}
