cmake_minimum_required(VERSION 3.24)

project(CustomInferenceEngine VERSION 0.1.0
    DESCRIPTION "Native heterogeneous CPU/GPU inference engine"
    LANGUAGES CXX
)

option(INFERENCE_BUILD_TESTS "Build engine unit tests" ON)
option(INFERENCE_BUILD_BENCHMARKS "Build benchmark and diagnostic tools" ON)
option(INFERENCE_ENABLE_VULKAN "Build the Vulkan discovery backend when the SDK is available" ON)
option(INFERENCE_ENABLE_AVX2 "Build the runtime-dispatched AVX2 CPU kernel on x86" ON)

set(Vulkan_FOUND FALSE)
if(INFERENCE_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
endif()

set(INFERENCE_HAS_AVX2_KERNEL 0)
set(INFERENCE_CPU_SOURCES)
if(INFERENCE_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i[3-6]86|X86")
    if(MSVC OR CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        list(APPEND INFERENCE_CPU_SOURCES src/cpu/matmul_f32_avx2.cpp src/cpu/matmul_f32_avx2_fma.cpp)
        set(INFERENCE_HAS_AVX2_KERNEL 1)
        if(MSVC)
            set_source_files_properties(src/cpu/matmul_f32_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
            set_source_files_properties(src/cpu/matmul_f32_avx2_fma.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        else()
            set_source_files_properties(src/cpu/matmul_f32_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
            set_source_files_properties(src/cpu/matmul_f32_avx2_fma.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
        endif()
    endif()
endif()

add_library(inference_core
    src/core/device.cpp
    src/cpu/cpu_features.cpp
    src/cpu/cpu_backend.cpp
    src/cpu/matmul_f32.cpp
    src/cpu/matmul_f32_dispatch.cpp
    src/planning/cost_model.cpp
    src/vulkan/vulkan_backend.cpp
    ${INFERENCE_CPU_SOURCES}
)
add_library(inference::core ALIAS inference_core)

target_include_directories(inference_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_compile_features(inference_core PUBLIC cxx_std_20)
target_compile_definitions(inference_core PRIVATE
    INFERENCE_HAS_VULKAN=$<BOOL:${Vulkan_FOUND}>
    INFERENCE_HAS_AVX2_KERNEL=${INFERENCE_HAS_AVX2_KERNEL}
    INFERENCE_HAS_AVX2_FMA_KERNEL=${INFERENCE_HAS_AVX2_KERNEL}
)

if(Vulkan_FOUND)
    target_link_libraries(inference_core PRIVATE Vulkan::Vulkan)
    message(STATUS "Vulkan backend: enabled")
else()
    message(STATUS "Vulkan backend: disabled (Vulkan SDK/loader development files not found)")
endif()

if(INFERENCE_HAS_AVX2_KERNEL)
    message(STATUS "AVX2 CPU kernel: compiled (runtime capability check remains enabled)")
else()
    message(STATUS "AVX2 CPU kernel: not compiled; portable blocked kernel will be used")
endif()

if(MSVC)
    target_compile_options(inference_core PRIVATE /W4 /permissive- /EHsc)
else()
    target_compile_options(inference_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(INFERENCE_BUILD_TESTS)
    include(CTest)
    enable_testing()
    add_executable(inference_core_tests tests/test_core.cpp)
    target_link_libraries(inference_core_tests PRIVATE inference::core)
    target_compile_features(inference_core_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_core_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_core_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_core_tests COMMAND inference_core_tests)
endif()

if(INFERENCE_BUILD_BENCHMARKS)
    add_executable(inference_cpu_microbench tools/cpu_microbench.cpp)
    target_link_libraries(inference_cpu_microbench PRIVATE inference::core)
    target_compile_features(inference_cpu_microbench PRIVATE cxx_std_20)

    add_executable(inference_device_probe tools/device_probe.cpp)
    target_link_libraries(inference_device_probe PRIVATE inference::core)
    target_compile_features(inference_device_probe PRIVATE cxx_std_20)
endif()
