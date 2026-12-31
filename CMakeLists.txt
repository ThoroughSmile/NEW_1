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
option(INFERENCE_USE_GGML_CPU_MATMUL "Use upstream ggml CPU kernels for quantized projections in the custom Qwen3.5 graph" OFF)
option(INFERENCE_USE_GGML_CPU_GDN "Use upstream ggml CPU Gated DeltaNet for Qwen3.5 prompt prefill" OFF)
option(INFERENCE_BUILD_LLAMA_CPP_BACKEND "Build and use the pinned upstream llama.cpp CPU runtime" ON)
option(INFERENCE_BUILD_LLAMA_CPP_SERVER "Build the general GGUF-compatible upstream llama-server for model fallback" OFF)
option(INFERENCE_ENABLE_NATIVE_Q4_BACKEND "Build the optional Qwen3.5 native H128/Q4-G32-DOT4 CPU runtime" OFF)
option(INFERENCE_ENABLE_NATIVE_Q4_NL_PROFILE "Instrument IQ4_NL weight decode versus DOT4 compute in diagnostic builds only" OFF)
if(INFERENCE_ENABLE_NATIVE_Q4_NL_PROFILE AND NOT INFERENCE_ENABLE_NATIVE_Q4_BACKEND)
    message(FATAL_ERROR "INFERENCE_ENABLE_NATIVE_Q4_NL_PROFILE requires INFERENCE_ENABLE_NATIVE_Q4_BACKEND=ON.")
endif()
option(INFERENCE_ENABLE_LLAMA_CPP_VULKAN "Build upstream ggml Vulkan for AMD Radeon / Intel GPU execution" OFF)
option(INFERENCE_LLAMA_CPP_D3D11 "Use the pinned Direct3D 11 llama.cpp backend on Windows instead of Vulkan" OFF)
option(INFERENCE_LLAMA_CPP_NATIVE "Build llama.cpp for the host-native CPU ISA" ON)
option(INFERENCE_LLAMA_CPP_CPU_REPACK "Enable upstream llama.cpp CPU weight repacking" ON)

if(INFERENCE_LLAMA_CPP_D3D11)
    if(NOT WIN32)
        message(FATAL_ERROR "INFERENCE_LLAMA_CPP_D3D11 is available only on Windows.")
    endif()
    if(INFERENCE_ENABLE_LLAMA_CPP_VULKAN)
        message(FATAL_ERROR "Select one GPU backend: D3D11 or Vulkan, not both.")
    endif()
    if(NOT INFERENCE_BUILD_LLAMA_CPP_BACKEND)
        message(FATAL_ERROR "INFERENCE_LLAMA_CPP_D3D11 requires INFERENCE_BUILD_LLAMA_CPP_BACKEND=ON.")
    endif()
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

set(INFERENCE_HAS_GGML_VULKAN 0)
if(INFERENCE_BUILD_LLAMA_CPP_BACKEND AND INFERENCE_ENABLE_LLAMA_CPP_VULKAN)
    set(INFERENCE_HAS_GGML_VULKAN 1)
elseif(INFERENCE_ENABLE_LLAMA_CPP_VULKAN)
    message(FATAL_ERROR "INFERENCE_ENABLE_LLAMA_CPP_VULKAN requires INFERENCE_BUILD_LLAMA_CPP_BACKEND=ON")
endif()

add_library(inference_core
    src/cpu/operators_f32.cpp
    src/cpu/qwen35_recurrent.cpp
    src/cpu/qwen35_layer.cpp
    src/cpu/qwen35_attention.cpp
    src/cpu/qwen35_executor.cpp
    src/cpu/llama_cpp_runtime.cpp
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

# Optional CPU-first Qwen3.5 runtime. The pinned llama.cpp CPU runtime remains
# the standard fallback; this candidate consumes NEW_1's exact prompt token IDs.
if(INFERENCE_ENABLE_NATIVE_Q4_BACKEND)
    set(QWEN35_BUILD_SERVER OFF CACHE BOOL "Do not build the upstream standalone server" FORCE)
    set(QWEN35_BUILD_WASM OFF CACHE BOOL "Do not build the upstream browser runtime" FORCE)
    set(_native_q4_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/qwen35-cpu")
    if(NOT EXISTS "${_native_q4_source_dir}/CMakeLists.txt")
        message(FATAL_ERROR "Missing pinned qwen35-cpu submodule. Run git submodule update --init --recursive.")
    endif()
    # Apply a checked, exact-anchor source transformation only to this optional
    # pinned native backend. The default llama.cpp build remains untouched.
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
    target_link_libraries(inference_core PRIVATE qwen35x_core)
    target_compile_definitions(inference_core PRIVATE INFERENCE_HAS_NATIVE_Q4_BACKEND=1)
    if(INFERENCE_ENABLE_NATIVE_Q4_NL_PROFILE)
        target_compile_definitions(inference_core PRIVATE INFERENCE_HAS_NATIVE_Q4_NL_PROFILE=1)
        message(STATUS "Native IQ4_NL weight-decode/DOT4 subprofiling enabled (diagnostic build only)")
    endif()
    message(STATUS "Optional CPU backend: native Qwen3.5 H128/Q4-G32-DOT4 enabled")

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
    INFERENCE_HAS_LLAMA_CPP_RUNTIME=$<BOOL:${INFERENCE_BUILD_LLAMA_CPP_BACKEND}>
    INFERENCE_HAS_VULKAN_MATMUL=${INFERENCE_HAS_VULKAN_MATMUL}
    INFERENCE_HAS_GGML_VULKAN=${INFERENCE_HAS_GGML_VULKAN}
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

    add_executable(inference_generate tools/inference_generate.cpp)
    target_link_libraries(inference_generate PRIVATE inference::core)
    target_compile_features(inference_generate PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(inference_generate PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(inference_generate PRIVATE -Wall -Wextra -Wpedantic)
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

    install(TARGETS inference_daemon inference_generate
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


# Default CPU execution backend: complete pinned llama.cpp runtime. It owns
# the model graph, memory scheduler, quantized kernels and CPU thread execution;
# NEW_1 supplies prompt, sampling, daemon and package integration.
if(INFERENCE_BUILD_LLAMA_CPP_BACKEND)
    set(_llama_cpp_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp")

    if(INFERENCE_LLAMA_CPP_D3D11)
        # This pinned fork adds a full ggml D3D11 compute backend to llama.cpp.
        # D3D11 feature level 11_0 is the compatibility target for older Windows
        # GPUs where Vulkan/ROCm are absent or unreliable. The fork is MIT licensed.
        include(FetchContent)
        FetchContent_Declare(inference_llama_cpp_d3d11
            GIT_REPOSITORY https://github.com/koza-coder/llama.cpp-directx11.git
            GIT_TAG 5c7087e4484287aa795db6ad51e0ce90eb59331a
        )
    else()
        if(NOT EXISTS "${_llama_cpp_source_dir}/CMakeLists.txt")
            message(FATAL_ERROR
                "The pinned llama.cpp source is missing. Run: git submodule update --init --recursive")
        endif()
    endif()

    # Match the target machine's available ISA and include upstream CPU
    # repacking and kernels. D3D11 builds avoid OpenMP's extra runtime DLL.
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build llama.cpp libraries statically" FORCE)
    set(LLAMA_BUILD_IS_DEV OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
    if(INFERENCE_LLAMA_CPP_D3D11 OR INFERENCE_BUILD_LLAMA_CPP_SERVER)
        # The generic GGUF fallback uses the official upstream OpenAI-compatible server.
        set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_SERVER ON CACHE BOOL "" FORCE)
    else()
        # Benchmark-only CPU builds link libllama directly and omit the server.
        set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    endif()
    set(LLAMA_USE_SYSTEM_GGML OFF CACHE BOOL "" FORCE)
    # The packaged server must not depend on host-installed libllama/ggml DLLs.
    # Build upstream libraries statically and disable optional HTTPS and
    # dynamically loaded backend modules; CPU OpenMP remains explicitly enabled.
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)

    set(GGML_CPU ON CACHE BOOL "" FORCE)
    set(GGML_NATIVE ${INFERENCE_LLAMA_CPP_NATIVE} CACHE BOOL "" FORCE)
    set(GGML_CPU_REPACK ${INFERENCE_LLAMA_CPP_CPU_REPACK} CACHE BOOL "" FORCE)
    set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)
    if(INFERENCE_LLAMA_CPP_D3D11)
        set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
        set(GGML_D3D11 ON CACHE BOOL "" FORCE)
        set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
    else()
        set(GGML_OPENMP ON CACHE BOOL "" FORCE)
        set(GGML_D3D11 OFF CACHE BOOL "" FORCE)
        set(GGML_VULKAN ${INFERENCE_ENABLE_LLAMA_CPP_VULKAN} CACHE BOOL "" FORCE)
    endif()
    set(GGML_CUDA OFF CACHE BOOL "" FORCE)
    set(GGML_METAL OFF CACHE BOOL "" FORCE)
    set(GGML_SYCL OFF CACHE BOOL "" FORCE)
    set(GGML_BLAS OFF CACHE BOOL "" FORCE)
    set(GGML_RPC OFF CACHE BOOL "" FORCE)

    if(INFERENCE_LLAMA_CPP_D3D11)
        FetchContent_MakeAvailable(inference_llama_cpp_d3d11)
        set(_llama_cpp_source_dir "${inference_llama_cpp_d3d11_SOURCE_DIR}")
        message(STATUS "Inference backend: llama.cpp full-graph D3D11 (Radeon-compatible Windows path)")
    else()
        add_subdirectory("${_llama_cpp_source_dir}" EXCLUDE_FROM_ALL)

        # Standard NEW_1 inference is linked to the complete pinned libllama.
        target_include_directories(inference_core PRIVATE
            "${_llama_cpp_source_dir}/include")
        target_link_libraries(inference_core PRIVATE llama)
    endif()

    # The matched benchmark tools are retained for CPU/Vulkan research, but the
    # D3D11 runtime uses upstream llama-server and llama-bench directly.
    set(_llama_cpp_research_targets)
    if(NOT INFERENCE_LLAMA_CPP_D3D11)
        add_executable(inference_llama_cpp_matched_bench EXCLUDE_FROM_ALL tools/benchmark_llama_cpp_ik_matched.cpp)
        target_link_libraries(inference_llama_cpp_matched_bench PRIVATE llama)
        target_compile_features(inference_llama_cpp_matched_bench PRIVATE cxx_std_20)
        list(APPEND _llama_cpp_research_targets inference_llama_cpp_matched_bench)

        add_executable(inference_llama_cpp_token_ids_bench EXCLUDE_FROM_ALL tools/benchmark_llama_cpp_matched.cpp)
        target_link_libraries(inference_llama_cpp_token_ids_bench PRIVATE llama)
        target_compile_features(inference_llama_cpp_token_ids_bench PRIVATE cxx_std_17)
        list(APPEND _llama_cpp_research_targets inference_llama_cpp_token_ids_bench)

        add_executable(inference_llama_cpp_vulkan_bench EXCLUDE_FROM_ALL tools/benchmark_llama_cpp_vulkan.cpp)
        target_link_libraries(inference_llama_cpp_vulkan_bench PRIVATE llama)
        target_include_directories(inference_llama_cpp_vulkan_bench PRIVATE
            "${_llama_cpp_source_dir}/ggml/include")
        target_compile_features(inference_llama_cpp_vulkan_bench PRIVATE cxx_std_17)
        list(APPEND _llama_cpp_research_targets inference_llama_cpp_vulkan_bench)
    endif()

    set(_llama_cpp_bin_dir "${CMAKE_BINARY_DIR}/llama_cpp_bin")
    if(INFERENCE_LLAMA_CPP_D3D11)
        set(_llama_cpp_runtime_targets llama-cli llama-server llama-bench)
    else()
        set(_llama_cpp_runtime_targets ${_llama_cpp_research_targets})
        if(INFERENCE_BUILD_LLAMA_CPP_SERVER)
            list(APPEND _llama_cpp_runtime_targets llama-server)
        endif()
    endif()
    foreach(_target IN LISTS _llama_cpp_runtime_targets)
        if(NOT TARGET ${_target})
            message(FATAL_ERROR "Expected upstream CPU runtime target '${_target}' was not created")
        endif()
        set_target_properties(${_target} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${_llama_cpp_bin_dir}")
        foreach(_config IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
            set_target_properties(${_target} PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY_${_config} "${_llama_cpp_bin_dir}")
        endforeach()
    endforeach()

    if(INFERENCE_LLAMA_CPP_D3D11)
        add_custom_target(inference_llama_cpp_d3d11_runtime
            DEPENDS llama-cli llama-server llama-bench)
    else()
        add_custom_target(inference_llama_cpp_cpu_runtime
            DEPENDS llama ${_llama_cpp_research_targets})
        if(INFERENCE_BUILD_LLAMA_CPP_SERVER)
            add_custom_target(inference_llama_cpp_server_runtime DEPENDS llama-server)
        endif()
    endif()

    if(INFERENCE_ENABLE_LLAMA_CPP_VULKAN)
        if(NOT TARGET ggml-vulkan)
            message(FATAL_ERROR
                "INFERENCE_ENABLE_LLAMA_CPP_VULKAN is ON, but upstream ggml-vulkan was not built")
        endif()
        target_include_directories(inference_core PRIVATE
            "${_llama_cpp_source_dir}/ggml/include")
        target_link_libraries(inference_core PRIVATE ggml ggml-vulkan)
        message(STATUS "Hybrid GPU path: upstream quantized ggml Vulkan backend enabled")
        if(INFERENCE_BUILD_RUNTIME)
            add_custom_target(inference_hybrid_vulkan_runtime
                DEPENDS
                    inference_generate
                    inference_daemon
                    inference_llama_cpp_matched_bench
                    inference_llama_cpp_vulkan_bench
                    llama-cli
                    llama-server
                    llama-bench)
        endif()
    endif()
endif()


# Optional upstream ggml CPU operations embedded under NEW_1's custom graph.
# Matrix projections and Gated DeltaNet are independent switches so benchmarks
# can isolate their contribution rather than conflating two unlike code paths.
if(INFERENCE_USE_GGML_CPU_MATMUL OR INFERENCE_USE_GGML_CPU_GDN)
    if(NOT INFERENCE_BUILD_LLAMA_CPP_BACKEND OR NOT TARGET ggml-cpu)
        message(FATAL_ERROR
            "Upstream ggml CPU operations require INFERENCE_BUILD_LLAMA_CPP_BACKEND=ON with the CPU backend enabled")
    endif()
    target_sources(inference_core PRIVATE src/cpu/ggml_cpu_matmul.cpp)
    target_include_directories(inference_core PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/include")
    target_link_libraries(inference_core PRIVATE ggml ggml-cpu)
endif()
target_compile_definitions(inference_core PRIVATE
    INFERENCE_HAS_GGML_CPU_MATMUL=$<BOOL:${INFERENCE_USE_GGML_CPU_MATMUL}>
    INFERENCE_HAS_GGML_CPU_GDN=$<BOOL:${INFERENCE_USE_GGML_CPU_GDN}>
)
