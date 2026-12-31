#include "inference/cpu/cpu_features.hpp"

#include <thread>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__i386__) || defined(__x86_64__))
#include <cpuid.h>
#include <cstring>
#endif

#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif

namespace inference {
namespace {

void detect_x86(CpuCapabilities& capabilities) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int registers[4]{};
    __cpuid(registers, 0);
    char vendor[13]{};
    std::memcpy(vendor, &registers[1], 4);
    std::memcpy(vendor + 4, &registers[3], 4);
    std::memcpy(vendor + 8, &registers[2], 4);
    capabilities.vendor = vendor;
    capabilities.architecture = sizeof(void*) == 8 ? "x86_64" : "x86";

    __cpuidex(registers, 1, 0);
    const bool osxsave = (registers[2] & (1 << 27)) != 0;
    const bool avx_cpu = (registers[2] & (1 << 28)) != 0;
    const bool fma_cpu = (registers[2] & (1 << 12)) != 0;
    const bool f16c_cpu = (registers[2] & (1 << 29)) != 0;
    const bool ymm_state_enabled = osxsave && avx_cpu && ((_xgetbv(0) & 0x6) == 0x6);

    __cpuidex(registers, 7, 0);
    const bool avx2_cpu = (registers[1] & (1 << 5)) != 0;
    const bool avx512_cpu = (registers[1] & (1 << 16)) != 0;
    const bool zmm_state_enabled = ymm_state_enabled && ((_xgetbv(0) & 0xE6) == 0xE6);

    capabilities.avx2 = avx2_cpu && ymm_state_enabled
        ? FeatureSupport::Supported : FeatureSupport::Unsupported;
    capabilities.fma = fma_cpu && ymm_state_enabled
        ? FeatureSupport::Supported : FeatureSupport::Unsupported;
    capabilities.f16c = f16c_cpu && ymm_state_enabled
        ? FeatureSupport::Supported : FeatureSupport::Unsupported;
    capabilities.avx512f = avx512_cpu && zmm_state_enabled
        ? FeatureSupport::Supported : FeatureSupport::Unsupported;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__i386__) || defined(__x86_64__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx)) {
        char vendor[13]{};
        std::memcpy(vendor, &ebx, 4);
        std::memcpy(vendor + 4, &edx, 4);
        std::memcpy(vendor + 8, &ecx, 4);
        capabilities.vendor = vendor;
    }
#if defined(__x86_64__)
    capabilities.architecture = "x86_64";
#else
    capabilities.architecture = "x86";
#endif
    __builtin_cpu_init();
    capabilities.avx2 = __builtin_cpu_supports("avx2")
        ? FeatureSupport::Supported : FeatureSupport::Unsupported;
    capabilities.fma = __builtin_cpu_supports("fma")
        ? FeatureSupport::Supported : FeatureSupport::Unsupported;
    capabilities.f16c = __builtin_cpu_supports("f16c")
        ? FeatureSupport::Supported : FeatureSupport::Unsupported;
    capabilities.avx512f = __builtin_cpu_supports("avx512f")
        ? FeatureSupport::Supported : FeatureSupport::Unsupported;
#endif
}

} // namespace

CpuCapabilities detect_cpu_capabilities() {
    CpuCapabilities capabilities;
    const auto thread_count = std::thread::hardware_concurrency();
    capabilities.logical_processors = thread_count == 0 ? 1 : thread_count;

#if defined(_M_X64) || defined(_M_IX86) || defined(__i386__) || defined(__x86_64__)
    detect_x86(capabilities);
#elif defined(_M_ARM64) || defined(__aarch64__)
    capabilities.architecture = "aarch64";
#if defined(_M_ARM64) || defined(__ARM_NEON) || defined(__aarch64__)
    capabilities.neon = FeatureSupport::Supported;
#endif
#if defined(__linux__) && defined(__aarch64__) && defined(HWCAP_SVE)
    capabilities.sve = (getauxval(AT_HWCAP) & HWCAP_SVE) != 0
        ? FeatureSupport::Supported : FeatureSupport::Unsupported;
#endif
#endif

    return capabilities;
}

} // namespace inference
