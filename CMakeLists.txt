cmake_minimum_required(VERSION 3.24)
cmake_policy(SET CMP0091 NEW)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

project(CustomInferenceEngine VERSION 0.1.0
    DESCRIPTION "Native heterogeneous CPU/GPU inference engine"
    LANGUAGES C CXX
)

option(INFERENCE_BUILD_TESTS "Build engine unit tests" ON)
option(INFERENCE_BUILD_BENCHMARKS "Build benchmark and diagnostic tools" ON)
option(INFERENCE_BUILD_RUNTIME "Build the native model-inference runtime and CLI" ON)
option(INFERENCE_ENABLE_VULKAN "Build the Vulkan discovery backend when the SDK is available" ON)
option(INFERENCE_ENABLE_AVX2 "Build the runtime-dispatched AVX2 CPU kernel on x86" ON)
option(INFERENCE_ENABLE_WEIGHT_PROFILING "Collect per-projection timing for CPU kernel analysis" OFF)
option(INFERENCE_ENABLE_Q6K_CONV_FUSION "Fuse recurrent Q6_K QKV projection with causal convolution and SiLU" OFF)
option(INFERENCE_ENABLE_PARALLEL_CONV_SILU "Parallelize recurrent decode convolution and SiLU over AVX2 channel groups" OFF)
option(INFERENCE_ENABLE_PARALLEL_ATTENTION_HEAD_GROUPS "Split grouped attention decode into four two-query-head CPU tasks" OFF)
option(INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE "Parallelize independent full-attention prefill preparation and pair query positions for KV reuse" OFF)
option(INFERENCE_ENABLE_NATIVE_Q4_BACKEND "Build the optional legacy external-checkpoint Qwen3.5 backend (not used by production runtime packages)" OFF)
option(INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS "Build pinned llama.cpp only for explicit CPU reference benchmarks" OFF)
if(INFERENCE_BUILD_RUNTIME AND INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS)
    message(FATAL_ERROR "The NEW_1 runtime and llama.cpp reference benchmarks must use separate build directories. The production runtime never links or packages the reference engine.")
endif()
option(INFERENCE_ENABLE_NATIVE_Q4_NL_PROFILE "Instrument IQ4_NL weight decode versus DOT4 compute in diagnostic builds only" OFF)
if(INFERENCE_ENABLE_NATIVE_Q4_NL_PROFILE AND NOT INFERENCE_ENABLE_NATIVE_Q4_BACKEND)
    message(FATAL_ERROR "INFERENCE_ENABLE_NATIVE_Q4_NL_PROFILE requires INFERENCE_ENABLE_NATIVE_Q4_BACKEND=ON.")
endif()


set(Vulkan_FOUND FALSE)
if(INFERENCE_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
endif()

set(INFERENCE_HAS_VULKAN_MATMUL 0)
if(Vulkan_FOUND)
    find_program(INFERENCE_GLSLC NAMES glslc
        HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/Bin32")
    find_program(INFERENCE_GLSLANG_VALIDATOR NAMES glslangValidator
        HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/Bin32")

    if(INFERENCE_GLSLC OR INFERENCE_GLSLANG_VALIDATOR)
        set(INFERENCE_SHADER_SOURCE "${PROJECT_SOURCE_DIR}/shaders/matmul_f32.comp")
        set(INFERENCE_SHADER_BINARY "${CMAKE_CURRENT_BINARY_DIR}/shaders/matmul_f32.comp.spv")
        set(INFERENCE_SHADER_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/matmul_f32_shader.hpp")

        if(INFERENCE_GLSLC)
            add_custom_command(
                OUTPUT "${INFERENCE_SHADER_BINARY}"
                COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
                COMMAND "${INFERENCE_GLSLC}" --target-env=vulkan1.1 -O
                        -o "${INFERENCE_SHADER_BINARY}" "${INFERENCE_SHADER_SOURCE}"
                DEPENDS "${INFERENCE_SHADER_SOURCE}"
                VERBATIM
            )
        else()
            add_custom_command(
                OUTPUT "${INFERENCE_SHADER_BINARY}"
                COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
                COMMAND "${INFERENCE_GLSLANG_VALIDATOR}" -V --target-env vulkan1.1
                        -S comp -o "${INFERENCE_SHADER_BINARY}" "${INFERENCE_SHADER_SOURCE}"
                DEPENDS "${INFERENCE_SHADER_SOURCE}"
                VERBATIM
            )
        endif()

        add_custom_command(
            OUTPUT "${INFERENCE_SHADER_HEADER}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
            COMMAND ${CMAKE_COMMAND}
                -DINPUT_FILE="${INFERENCE_SHADER_BINARY}"
                -DOUTPUT_FILE="${INFERENCE_SHADER_HEADER}"
                -P "${PROJECT_SOURCE_DIR}/cmake/EmbedSpirv.cmake"
            DEPENDS "${INFERENCE_SHADER_BINARY}" "${PROJECT_SOURCE_DIR}/cmake/EmbedSpirv.cmake"
            VERBATIM
        )
        add_custom_target(inference_shaders DEPENDS "${INFERENCE_SHADER_HEADER}")
        set(INFERENCE_HAS_VULKAN_MATMUL 1)
        message(STATUS "Vulkan F32 shader: will be compiled and embedded")
    else()
        message(STATUS "Vulkan F32 shader: disabled (glslc/glslangValidator not found)")
    endif()
endif()

set(INFERENCE_HAS_AVX2_KERNEL 0)
set(INFERENCE_CPU_SOURCES)
if(INFERENCE_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i[3-6]86|X86")
    if(MSVC OR CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        list(APPEND INFERENCE_CPU_SOURCES
            src/cpu/matmul_f32_avx2.cpp
            src/cpu/matmul_f32_avx2_fma.cpp
            src/cpu/q4k_matvec_avx2.cpp
            src/cpu/q5k_matvec_avx2.cpp
            src/cpu/q6k_matvec_avx2.cpp
            src/cpu/qk_tiled_matmul_avx2.cpp
            src/cpu/q8_0_matvec_avx2.cpp
            src/cpu/qwen35_recurrent_avx2.cpp
            src/cpu/operators_f32_avx2_fma.cpp
            src/cpu/qwen35_attention_avx2.cpp
            src/cpu/qwen35_attention_tiled_avx2.cpp)
        set(INFERENCE_HAS_AVX2_KERNEL 1)
        if(MSVC)
            set_source_files_properties(
                src/cpu/matmul_f32_avx2.cpp
                src/cpu/matmul_f32_avx2_fma.cpp
                src/cpu/q4k_matvec_avx2.cpp
                src/cpu/q5k_matvec_avx2.cpp
                src/cpu/q6k_matvec_avx2.cpp
                src/cpu/qk_tiled_matmul_avx2.cpp
                src/cpu/q8_0_matvec_avx2.cpp
                src/cpu/qwen35_recurrent_avx2.cpp
                src/cpu/operators_f32_avx2_fma.cpp
                src/cpu/qwen35_attention_avx2.cpp
                src/cpu/qwen35_attention_tiled_avx2.cpp
                PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        else()
            set_source_files_properties(
                src/cpu/matmul_f32_avx2.cpp
                src/cpu/matmul_f32_avx2_fma.cpp
                src/cpu/q4k_matvec_avx2.cpp
                src/cpu/q5k_matvec_avx2.cpp
                src/cpu/q6k_matvec_avx2.cpp
                src/cpu/qk_tiled_matmul_avx2.cpp
                src/cpu/q8_0_matvec_avx2.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
            set_source_files_properties(
                src/cpu/qwen35_recurrent_avx2.cpp
                src/cpu/operators_f32_avx2_fma.cpp
                src/cpu/qwen35_attention_avx2.cpp
                src/cpu/qwen35_attention_tiled_avx2.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
            set_source_files_properties(src/cpu/matmul_f32_avx2_fma.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
        endif()
    endif()
endif()


add_library(inference_core
    src/cpu/operators_f32.cpp
    src/cpu/qwen35_recurrent.cpp
    src/cpu/qwen35_layer.cpp
    src/cpu/qwen35_attention.cpp
    src/cpu/qwen35_executor.cpp
    src/cpu/native_q4_runtime.cpp
    src/cpu/qwen35_mtp.cpp
    src/core/device.cpp
    src/model/gguf_reader.cpp
    src/model/dequantize.cpp
    src/model/gguf_model.cpp
    src/model/qwen35_config.cpp
    src/model/qwen35_model.cpp
    src/model/qwen35_tokenizer.cpp
    src/model/qwen35_tensor_schema.cpp
    src/model/qwen35_weights.cpp
    src/cpu/cpu_features.cpp
    src/cpu/cpu_backend.cpp
    src/cpu/cpu_thread_pool.cpp
    src/cpu/matmul_f32.cpp
    src/cpu/sampling.cpp
    src/cpu/matmul_f32_dispatch.cpp
    src/planning/cost_model.cpp
    src/vulkan/vulkan_backend.cpp
    src/vulkan/vulkan_matmul.cpp
    src/vulkan/ggml_vulkan_linear.cpp
    src/vulkan/device_policy.cpp
    ${INFERENCE_CPU_SOURCES}
)
add_library(inference::core ALIAS inference_core)

target_include_directories(inference_core PUBLIC ${PROJECT_SOURCE_DIR}/include)

# The in-house GGUF tokenizer uses utf8proc for validated UTF-8 iteration and
# Unicode NFC normalization. Keep this tokenizer dependency available when the
# optional external-checkpoint runtime is disabled.
if(NOT INFERENCE_ENABLE_NATIVE_Q4_BACKEND)
    include(FetchContent)
    FetchContent_Declare(utf8proc
        URL https://codeload.github.com/JuliaStrings/utf8proc/tar.gz/refs/tags/v2.10.0
        URL_HASH SHA256=6f4f1b639daa6dca9f80bc5db1233e9cbaa31a67790887106160b33ef743f136
        SOURCE_SUBDIR unused)
    FetchContent_MakeAvailable(utf8proc)
    add_library(qwen35_utf8proc STATIC ${utf8proc_SOURCE_DIR}/utf8proc.c)
    target_include_directories(qwen35_utf8proc PUBLIC ${utf8proc_SOURCE_DIR})
    target_compile_definitions(qwen35_utf8proc PUBLIC UTF8PROC_STATIC PRIVATE UTF8PROC_EXPORTS)
    target_link_libraries(inference_core PRIVATE qwen35_utf8proc)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/licenses")
    configure_file("${utf8proc_SOURCE_DIR}/LICENSE.md"
        "${CMAKE_CURRENT_BINARY_DIR}/licenses/utf8proc.txt" COPYONLY)
endif()

# Production packages use the in-house GGUF loader, tensor validators,
# quantization decoders, and Qwen3.5 CPU executor. The external checkpoint
# implementation is optional research code and remains disabled in production.
if(INFERENCE_ENABLE_NATIVE_Q4_BACKEND)
    set(QWEN35_BUILD_SERVER OFF CACHE BOOL "Do not build the upstream standalone server" FORCE)
    set(QWEN35_BUILD_WASM OFF CACHE BOOL "Do not build the upstream browser runtime" FORCE)
    set(_native_q4_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/qwen35-cpu")
    if(NOT EXISTS "${_native_q4_source_dir}/CMakeLists.txt")
        message(FATAL_ERROR "Missing pinned qwen35-cpu submodule. Initialize the pinned third_party/qwen35-cpu submodule.")
    endif()
    # Apply checked, exact-anchor source transformations to the pinned native engine.
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(_native_q4_prefill_script
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/apply_native_q4_prefill_panel_reuse.py")
    if(NOT EXISTS "${_native_q4_prefill_script}")
        message(FATAL_ERROR "Missing native Q4 AVX2 panel-reuse script: ${_native_q4_prefill_script}")
    endif()
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${_native_q4_prefill_script}"
                "${_native_q4_source_dir}/src/cpu/q4_dot4_simd.inl"
        WORKING_DIRECTORY "${_native_q4_source_dir}"
        RESULT_VARIABLE _native_q4_patch_apply
        OUTPUT_VARIABLE _native_q4_patch_output
        ERROR_VARIABLE _native_q4_patch_error)
    if(NOT _native_q4_patch_apply EQUAL 0)
        message(FATAL_ERROR
            "Could not apply native Q4 AVX2 prefill panel-reuse transformation. ${_native_q4_patch_output}${_native_q4_patch_error}")
    endif()
    message(STATUS "${_native_q4_patch_output}")
    set(_native_q4_nl_prefill_script
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/apply_native_q4_nl_prefill_reuse.py")
    if(NOT EXISTS "${_native_q4_nl_prefill_script}")
        message(FATAL_ERROR "Missing native IQ4_NL prefill-reuse script: ${_native_q4_nl_prefill_script}")
    endif()
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${_native_q4_nl_prefill_script}"
                "${_native_q4_source_dir}/src/cpu/q4_dot4_simd.inl"
        WORKING_DIRECTORY "${_native_q4_source_dir}"
        RESULT_VARIABLE _native_q4_nl_patch_apply
        OUTPUT_VARIABLE _native_q4_nl_patch_output
        ERROR_VARIABLE _native_q4_nl_patch_error)
    if(NOT _native_q4_nl_patch_apply EQUAL 0)
        message(FATAL_ERROR
            "Could not apply native IQ4_NL AVX2 predecoded-panel reuse transformation. ${_native_q4_nl_patch_output}${_native_q4_nl_patch_error}")
    endif()
    message(STATUS "${_native_q4_nl_patch_output}")
    add_subdirectory("${_native_q4_source_dir}" EXCLUDE_FROM_ALL)
    target_link_libraries(inference_core PRIVATE qwen35x_core qwen35_utf8proc)
    target_compile_definitions(inference_core PRIVATE INFERENCE_HAS_NATIVE_Q4_BACKEND=1)
    if(INFERENCE_ENABLE_NATIVE_Q4_NL_PROFILE)
        target_compile_definitions(inference_core PRIVATE INFERENCE_HAS_NATIVE_Q4_NL_PROFILE=1)
        message(STATUS "Native IQ4_NL weight-decode/DOT4 subprofiling enabled (diagnostic build only)")
    endif()
    message(STATUS "NEW_1 execution backend: native Qwen3.5 H128/Q4-G32-DOT4 CPU")

    # The upstream project is intentionally added EXCLUDE_FROM_ALL. Visual
    # Studio omits its subdirectory test projects from the top-level solution,
    # so expose only the selected CPU correctness tests through explicit
    # top-level wrapper targets.
    foreach(_native_test IN ITEMS
        q4_dot4 q4_h128_artifact full_attention_tiled delta_net prefill_chunk tokenizer_cache)
        add_executable(inference_native_q4_test_${_native_test} EXCLUDE_FROM_ALL
            "${_native_q4_source_dir}/tests/${_native_test}_test.cpp")
        target_link_libraries(inference_native_q4_test_${_native_test} PRIVATE qwen35x_core)
        target_compile_features(inference_native_q4_test_${_native_test} PRIVATE cxx_std_20)
        add_test(NAME native_q4_${_native_test}
            COMMAND inference_native_q4_test_${_native_test})
    endforeach()
else()
    target_compile_definitions(inference_core PRIVATE INFERENCE_HAS_NATIVE_Q4_BACKEND=0)
endif()
if(INFERENCE_HAS_VULKAN_MATMUL)
    target_include_directories(inference_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    add_dependencies(inference_core inference_shaders)
endif()
target_compile_features(inference_core PUBLIC cxx_std_20)
target_compile_definitions(inference_core PRIVATE
    INFERENCE_HAS_VULKAN=$<BOOL:${Vulkan_FOUND}>
    INFERENCE_HAS_AVX2_KERNEL=${INFERENCE_HAS_AVX2_KERNEL}
    INFERENCE_HAS_AVX2_FMA_KERNEL=${INFERENCE_HAS_AVX2_KERNEL}
    INFERENCE_HAS_VULKAN_MATMUL=${INFERENCE_HAS_VULKAN_MATMUL}
    INFERENCE_ENABLE_WEIGHT_PROFILING=$<BOOL:${INFERENCE_ENABLE_WEIGHT_PROFILING}>
    INFERENCE_ENABLE_Q6K_CONV_FUSION=$<BOOL:${INFERENCE_ENABLE_Q6K_CONV_FUSION}>
    INFERENCE_ENABLE_PARALLEL_CONV_SILU=$<BOOL:${INFERENCE_ENABLE_PARALLEL_CONV_SILU}>
    INFERENCE_ENABLE_PARALLEL_ATTENTION_HEAD_GROUPS=$<BOOL:${INFERENCE_ENABLE_PARALLEL_ATTENTION_HEAD_GROUPS}>
    INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE=$<BOOL:${INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE}>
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

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(
            NAME inference_http_server_tests
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_inference_server.py
        )
        add_test(
            NAME inference_package_builder_tests
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_package_runtime.py
        )
    endif()
    add_executable(inference_cpu_thread_pool_tests tests/test_cpu_thread_pool.cpp)
    target_link_libraries(inference_cpu_thread_pool_tests PRIVATE inference::core)
    target_compile_features(inference_cpu_thread_pool_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_cpu_thread_pool_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_cpu_thread_pool_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_cpu_thread_pool_tests COMMAND inference_cpu_thread_pool_tests)

    add_executable(inference_core_tests tests/test_core.cpp)
    target_link_libraries(inference_core_tests PRIVATE inference::core)
    target_compile_features(inference_core_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_core_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_core_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_core_tests COMMAND inference_core_tests)

    add_executable(inference_gguf_tests tests/test_gguf_reader.cpp)
    target_link_libraries(inference_gguf_tests PRIVATE inference::core)
    target_compile_features(inference_gguf_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_gguf_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_gguf_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_gguf_tests COMMAND inference_gguf_tests)

    add_executable(inference_dequantize_tests tests/test_dequantize.cpp)
    target_link_libraries(inference_dequantize_tests PRIVATE inference::core)
    target_compile_features(inference_dequantize_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_dequantize_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_dequantize_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_dequantize_tests COMMAND inference_dequantize_tests)

    add_executable(inference_model_loader_tests tests/test_gguf_model.cpp)
    target_link_libraries(inference_model_loader_tests PRIVATE inference::core)
    target_compile_features(inference_model_loader_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_model_loader_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_model_loader_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_model_loader_tests COMMAND inference_model_loader_tests)

    add_executable(inference_qwen35_config_tests tests/test_qwen35_config.cpp)
    target_link_libraries(inference_qwen35_config_tests PRIVATE inference::core)
    target_compile_features(inference_qwen35_config_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_qwen35_config_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_qwen35_config_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_qwen35_config_tests COMMAND inference_qwen35_config_tests)

    add_executable(inference_qwen35_tokenizer_tests tests/test_qwen35_tokenizer.cpp)
    target_link_libraries(inference_qwen35_tokenizer_tests PRIVATE inference::core)
    target_compile_features(inference_qwen35_tokenizer_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_qwen35_tokenizer_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_qwen35_tokenizer_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_qwen35_tokenizer_tests COMMAND inference_qwen35_tokenizer_tests)

    add_executable(inference_qwen35_schema_tests tests/test_qwen35_tensor_schema.cpp)
    target_link_libraries(inference_qwen35_schema_tests PRIVATE inference::core)
    target_compile_features(inference_qwen35_schema_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_qwen35_schema_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_qwen35_schema_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_qwen35_schema_tests COMMAND inference_qwen35_schema_tests)

    add_executable(inference_qwen35_weights_tests tests/test_qwen35_weights.cpp)
    target_link_libraries(inference_qwen35_weights_tests PRIVATE inference::core)
    target_compile_features(inference_qwen35_weights_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_qwen35_weights_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_qwen35_weights_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_qwen35_weights_tests COMMAND inference_qwen35_weights_tests)

    add_executable(inference_cpu_operator_tests tests/test_operators_f32.cpp)
    target_link_libraries(inference_cpu_operator_tests PRIVATE inference::core)
    target_compile_features(inference_cpu_operator_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_cpu_operator_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_cpu_operator_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_cpu_operator_tests COMMAND inference_cpu_operator_tests)

    add_executable(inference_sampling_tests tests/test_sampling.cpp)
    target_link_libraries(inference_sampling_tests PRIVATE inference::core)
    target_compile_features(inference_sampling_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_sampling_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_sampling_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_sampling_tests COMMAND inference_sampling_tests)

    add_executable(inference_qwen35_recurrent_tests tests/test_qwen35_recurrent.cpp)
    target_link_libraries(inference_qwen35_recurrent_tests PRIVATE inference::core)
    target_compile_features(inference_qwen35_recurrent_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_qwen35_recurrent_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_qwen35_recurrent_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_qwen35_recurrent_tests COMMAND inference_qwen35_recurrent_tests)

    add_executable(inference_qwen35_model_tests tests/test_qwen35_model.cpp)
    target_link_libraries(inference_qwen35_model_tests PRIVATE inference::core)
    target_compile_features(inference_qwen35_model_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_qwen35_model_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_qwen35_model_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_qwen35_model_tests COMMAND inference_qwen35_model_tests)

    add_executable(inference_qwen35_layer_tests tests/test_qwen35_layer.cpp)
    target_link_libraries(inference_qwen35_layer_tests PRIVATE inference::core)
    target_compile_features(inference_qwen35_layer_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_qwen35_layer_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_qwen35_layer_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_qwen35_layer_tests COMMAND inference_qwen35_layer_tests)

    add_executable(inference_qwen35_attention_tests tests/test_qwen35_attention.cpp)
    target_link_libraries(inference_qwen35_attention_tests PRIVATE inference::core)
    target_compile_features(inference_qwen35_attention_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_qwen35_attention_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_qwen35_attention_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_qwen35_attention_tests COMMAND inference_qwen35_attention_tests)

    add_executable(inference_qwen35_executor_tests tests/test_qwen35_executor.cpp)
    target_link_libraries(inference_qwen35_executor_tests PRIVATE inference::core)
    target_compile_features(inference_qwen35_executor_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_qwen35_executor_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_qwen35_executor_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_qwen35_executor_tests COMMAND inference_qwen35_executor_tests)

    add_executable(inference_vulkan_device_policy_tests tests/test_vulkan_device_policy.cpp)
    target_link_libraries(inference_vulkan_device_policy_tests PRIVATE inference::core)
    target_compile_features(inference_vulkan_device_policy_tests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_vulkan_device_policy_tests PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_vulkan_device_policy_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME inference_vulkan_device_policy_tests COMMAND inference_vulkan_device_policy_tests)
endif()

if(INFERENCE_BUILD_RUNTIME)
    add_executable(inference_daemon tools/inference_daemon.cpp)
    target_link_libraries(inference_daemon PRIVATE inference::core)
    target_compile_features(inference_daemon PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_daemon PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_daemon PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_executable(inference_native_q4_bench tools/benchmark_native_q4.cpp)
    target_link_libraries(inference_native_q4_bench PRIVATE inference::core)
    target_compile_features(inference_native_q4_bench PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_native_q4_bench PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_native_q4_bench PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    if(INFERENCE_ENABLE_NATIVE_Q4_BACKEND)
        add_executable(inference_capture_prompt_tokens tools/capture_prompt_tokens.cpp)
        target_link_libraries(inference_capture_prompt_tokens PRIVATE inference::core)
        target_compile_features(inference_capture_prompt_tokens PRIVATE cxx_std_20)
        if(MSVC)
            target_compile_options(inference_capture_prompt_tokens PRIVATE /W4 /permissive- /EHsc)
        else()
            target_compile_options(inference_capture_prompt_tokens PRIVATE -Wall -Wextra -Wpedantic)
        endif()
    endif()

    if(INFERENCE_BUILD_TESTS)
        # Separate-process smoke testing for the packaged HTTP server.
        add_executable(inference_fake_daemon tests/fake_inference_daemon.cpp)
        target_compile_features(inference_fake_daemon PRIVATE cxx_std_20)
        if(MSVC)
            target_compile_options(inference_fake_daemon PRIVATE /W4 /permissive- /EHsc)
        else()
            target_compile_options(inference_fake_daemon PRIVATE -Wall -Wextra -Wpedantic)
        endif()
    endif()

    install(TARGETS inference_daemon
        RUNTIME DESTINATION bin
    )
    install(FILES tools/inference_server.py
        DESTINATION share/inference
    )
endif()

if(INFERENCE_BUILD_BENCHMARKS)
    add_executable(inference_model_inspect tools/model_inspect.cpp)
    target_link_libraries(inference_model_inspect PRIVATE inference::core)
    target_compile_features(inference_model_inspect PRIVATE cxx_std_20)

    add_executable(inference_cpu_microbench tools/cpu_microbench.cpp)
    target_link_libraries(inference_cpu_microbench PRIVATE inference::core)
    target_compile_features(inference_cpu_microbench PRIVATE cxx_std_20)

    add_executable(inference_device_probe tools/device_probe.cpp)
    target_link_libraries(inference_device_probe PRIVATE inference::core)
    target_compile_features(inference_device_probe PRIVATE cxx_std_20)

    add_executable(inference_gpu_microbench tools/gpu_microbench.cpp)
    target_link_libraries(inference_gpu_microbench PRIVATE inference::core)
    target_compile_features(inference_gpu_microbench PRIVATE cxx_std_20)
endif()


# Pinned llama.cpp is available only to separately invoked CPU reference benchmarks.
# It is never linked into inference_core, inference_daemon, or any NEW_1 runtime package.
if(INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS)
    set(_llama_cpp_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp")
    if(NOT EXISTS "${_llama_cpp_source_dir}/CMakeLists.txt")
        message(FATAL_ERROR "The pinned llama.cpp reference submodule is missing. It is needed only for explicit CPU baseline benchmarks.")
    endif()
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build reference libraries statically" FORCE)
    set(LLAMA_BUILD_IS_DEV OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_USE_SYSTEM_GGML OFF CACHE BOOL "" FORCE)
    set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
    set(GGML_CPU ON CACHE BOOL "" FORCE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_OPENMP ON CACHE BOOL "" FORCE)
    set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
    set(GGML_CUDA OFF CACHE BOOL "" FORCE)
    set(GGML_METAL OFF CACHE BOOL "" FORCE)
    set(GGML_SYCL OFF CACHE BOOL "" FORCE)
    set(GGML_BLAS OFF CACHE BOOL "" FORCE)
    set(GGML_RPC OFF CACHE BOOL "" FORCE)
    set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)
    add_subdirectory("${_llama_cpp_source_dir}" EXCLUDE_FROM_ALL)
    add_executable(inference_llama_cpp_matched_bench EXCLUDE_FROM_ALL tools/benchmark_llama_cpp_ik_matched.cpp)
    target_link_libraries(inference_llama_cpp_matched_bench PRIVATE llama)
    target_compile_features(inference_llama_cpp_matched_bench PRIVATE cxx_std_20)
    add_executable(inference_llama_cpp_token_ids_bench EXCLUDE_FROM_ALL tools/benchmark_llama_cpp_matched.cpp)
    target_link_libraries(inference_llama_cpp_token_ids_bench PRIVATE llama)
    target_compile_features(inference_llama_cpp_token_ids_bench PRIVATE cxx_std_17)
    add_custom_target(inference_llama_cpp_cpu_reference_benchmarks
        DEPENDS inference_llama_cpp_matched_bench inference_llama_cpp_token_ids_bench)
endif()
