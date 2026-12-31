#include "inference/cpu/cpu_backend.hpp"
#include "inference/cpu/cpu_features.hpp"
#include "inference/cpu/matmul_f32.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct BenchmarkCase {
    std::string_view name;
    std::string_view phase;
    std::size_t rows;
    std::size_t reduction;
    std::size_t columns;
};

struct Summary {
    double median_us;
    double p90_us;
    double minimum_us;
    double gflops;
};

Summary run_case(const BenchmarkCase& test_case) {
    const auto a_count = test_case.rows * test_case.reduction;
    const auto b_count = test_case.reduction * test_case.columns;
    const auto c_count = test_case.rows * test_case.columns;

    std::vector<float> a(a_count);
    std::vector<float> b(b_count);
    std::vector<float> c(c_count);

    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<float>((i * 13U) % 101U) / 101.0F - 0.5F;
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
        b[i] = static_cast<float>((i * 29U) % 97U) / 97.0F - 0.5F;
    }

    const inference::ConstMatrixViewF32 lhs{
        a.data(), test_case.rows, test_case.reduction, test_case.reduction};
    const inference::ConstMatrixViewF32 rhs{
        b.data(), test_case.reduction, test_case.columns, test_case.columns};
    const inference::MatrixViewF32 output{
        c.data(), test_case.rows, test_case.columns, test_case.columns};

    constexpr std::size_t warmup_runs = 2;
    constexpr std::size_t measured_runs = 9;

    for (std::size_t i = 0; i < warmup_runs; ++i) {
        inference::matmul_f32_optimized(lhs, rhs, output);
    }

    std::vector<double> timings;
    timings.reserve(measured_runs);
    for (std::size_t i = 0; i < measured_runs; ++i) {
        const auto start = Clock::now();
        inference::matmul_f32_optimized(lhs, rhs, output);
        const auto stop = Clock::now();
        timings.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
    }

    std::sort(timings.begin(), timings.end());
    const double median = timings[timings.size() / 2];
    const auto p90_index = static_cast<std::size_t>(
        std::ceil(0.90 * static_cast<double>(timings.size()))) - 1U;
    const double operations = 2.0
        * static_cast<double>(test_case.rows)
        * static_cast<double>(test_case.reduction)
        * static_cast<double>(test_case.columns);
    const double gflops = operations / (median * 1000.0);

    return {median, timings[p90_index], timings.front(), gflops};
}

} // namespace

int main() {
    inference::CpuBackend backend;
    const auto devices = backend.enumerate_devices();
    const auto& cpu = devices.front();
    const auto capabilities = inference::detect_cpu_capabilities();

    std::cout << "# cpu_vendor=" << cpu.vendor
              << ", architecture=" << cpu.architecture
              << ", logical_processors=" << cpu.logical_processors
              << ", avx2=" << inference::to_string(cpu.features.cpu_avx2)
              << ", fma=" << inference::to_string(cpu.features.cpu_fma)
              << ", f16c=" << inference::to_string(capabilities.f16c)
              << ", avx512f=" << inference::to_string(cpu.features.cpu_avx512f)
              << ", kernel=runtime_dispatched_f32_matmul, warmup=2, samples=9\n";
    std::cout << "case,phase,rows,reduction,columns,median_us,p90_us,min_us,gflops\n";

    const BenchmarkCase cases[] = {
        {"decode_small", "decode", 512, 1024, 1},
        {"decode_wide", "decode", 2048, 1024, 1},
        {"prefill_medium", "prefill", 1024, 1024, 32},
        {"prefill_large", "prefill", 2048, 1024, 32}
    };

    for (const auto& test_case : cases) {
        const auto result = run_case(test_case);
        std::cout << test_case.name << ','
                  << test_case.phase << ','
                  << test_case.rows << ','
                  << test_case.reduction << ','
                  << test_case.columns << ','
                  << std::fixed << std::setprecision(2)
                  << result.median_us << ','
                  << result.p90_us << ','
                  << result.minimum_us << ','
                  << result.gflops << '\n';
    }

    return 0;
}
