cmake_minimum_required(VERSION 3.24)

project(CustomInferenceEngine VERSION 0.1.0
    DESCRIPTION "Native heterogeneous CPU/GPU inference engine"
    LANGUAGES CXX
)

option(INFERENCE_BUILD_TESTS "Build engine unit tests" ON)
option(INFERENCE_BUILD_BENCHMARKS "Build benchmark and diagnostic tools" ON)
option(INFERENCE_ENABLE_VULKAN "Build the Vulkan discovery backend when the SDK is available" ON)

set(Vulkan_FOUND FALSE)
if(INFERENCE_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
endif()

add_library(inference_core
    src/core/device.cpp
    src/cpu/cpu_backend.cpp
    src/cpu/matmul_f32.cpp
    src/planning/cost_model.cpp
    src/vulkan/vulkan_backend.cpp
)
add_library(inference::core ALIAS inference_core)

target_include_directories(inference_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_compile_features(inference_core PUBLIC cxx_std_20)

if(Vulkan_FOUND)
    target_link_libraries(inference_core PRIVATE Vulkan::Vulkan)
    target_compile_definitions(inference_core PRIVATE INFERENCE_HAS_VULKAN=1)
    message(STATUS "Vulkan backend: enabled")
else()
    target_compile_definitions(inference_core PRIVATE INFERENCE_HAS_VULKAN=0)
    message(STATUS "Vulkan backend: disabled (Vulkan SDK/loader development files not found)")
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
