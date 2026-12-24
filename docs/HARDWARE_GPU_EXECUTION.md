# Hardware-targeted GPU execution

## Hardware strategy

### Primary Windows GPU backend: full-graph Direct3D 11

The Windows target now has a complete upstream llama.cpp D3D11 runtime path. It is a full ggml backend, not a NEW_1 projection adapter. The backend is pinned to `koza-coder/llama.cpp-directx11` commit `5c7087e4484287aa795db6ad51e0ce90eb59331a`.

The D3D11 path is selected with:

```powershell
-DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON
-DINFERENCE_LLAMA_CPP_D3D11=ON
-DINFERENCE_ENABLE_LLAMA_CPP_VULKAN=OFF
```

At runtime, `GGML_D3D11_ONLY=Radeon` restricts adapter enumeration to the Radeon adapter. The full ggml scheduler owns model-weight placement, graph execution and synchronization. Operators unsupported by the GPU backend remain eligible for the CPU backend, so recurrent operations and other graph nodes do not need to be reimplemented in NEW_1 before the runtime can execute a model.

This backend targets Direct3D 11 feature level 11_0 and uses Windows' D3D11/DXGI APIs. It does not require Vulkan, ROCm, CUDA or a vendor compute SDK. The target Radeon R7 M460 has not yet been validated with this backend; compilation and API compatibility are not performance or correctness proof on that physical device.

### Protected CPU runtime

The custom NEW_1 Qwen3.5 executor and the pinned llama.cpp CPU runtime remain available. The CPU-only llama.cpp runtime is the fallback reference and does not initialize Vulkan. The D3D11 runtime is an optional complete inference engine selected separately; it does not replace the existing CPU default until real-model output correctness and target-hardware stability are confirmed.

### Experimental Vulkan path

The previous NEW_1 Vulkan adapter offloaded individual quantized linear projections and copied activations/results between CPU and GPU around each graph submission. It initialized Vulkan during model construction and has now demonstrated a native access violation on the target Windows/Radeon setup. It is not the primary Windows GPU path and must not be used as the qualification gate for the D3D11 runtime.

The complete upstream llama.cpp Vulkan backend remains available as a separate research comparison when built explicitly, but it is disabled in the D3D11 configuration.

## Benchmark output

The generation benchmark reports the selected device class, selected device, minimum eligible batch, resident weight bytes, upload cost, graph submissions, matrix calls, activation upload, graph compute, result readback, skipped calls and failures. It also reports prefill latency, full decode latency and model-only decode throughput.

Each benchmark run performs one warmup and five measured repetitions. Greedy output must be identical across repetitions. A result is not accepted as a speed improvement unless it is compared against the pinned llama.cpp CPU runtime using the same GGUF file, prompt token IDs, context, generation length and CPU thread settings.

## Full-graph Vulkan reference benchmark

The build also includes the complete upstream llama.cpp runtime with Vulkan enabled. This provides a full-model graph-scheduler comparison rather than only NEW_1's experimental per-projection adapter.

The matched benchmark accepts a final `gpu_layers` argument:

- `0` runs the pinned llama.cpp CPU backend.
- `-1` requests all model layers on both explicitly selected target GPUs.
- `-2` requests all layers on the Radeon discrete GPU only.
- `-3` requests all layers on the Intel integrated GPU only.

The benchmark explicitly passes the selected device pointers to llama.cpp. The CPU baseline does not request GPU layers.

Run both commands against the same model and token-ID file, for example:

```powershell
.\build-hardware-gpu\llama_cpp_bin\inference_llama_cpp_vulkan_bench.exe model.gguf prompt_ids.txt 4 128 5 0
.\build-hardware-gpu\llama_cpp_bin\inference_llama_cpp_vulkan_bench.exe model.gguf prompt_ids.txt 4 128 5 -1
.\build-hardware-gpu\llama_cpp_bin\inference_llama_cpp_vulkan_bench.exe model.gguf prompt_ids.txt 4 128 5 -2
.\build-hardware-gpu\llama_cpp_bin\inference_llama_cpp_vulkan_bench.exe model.gguf prompt_ids.txt 4 128 5 -3
```

The runner reports median prompt-processing and decode throughput over five measured repetitions after warmup. The model, token IDs, thread count, context length and generation steps are held constant. This benchmark exercises the complete ggml graph scheduler with layer-resident weights, avoiding the separate one-graph-per-projection submission pattern used by the initial NEW_1 adapter. The three GPU runs isolate the Radeon, Intel iGPU and combined layer split, so the faster profile can be selected from measured results rather than assumed.

This is the first GPU candidate to qualify for end-to-end comparison. It is not a performance claim: a result only qualifies when measured on the target device and compared against the CPU run.

## Validation status

The policy is unit-tested and the Vulkan runtime is build-tested in CI. CI does not contain a Radeon 530 or UHD 620, so those checks validate device selection policy and compilation, not GPU throughput. No performance claim is made until matched model benchmarks report a repeatable improvement over the pinned llama.cpp CPU baseline.

## One-run Windows benchmark

The prepared script configures the local Vulkan build, builds the NEW_1 generator and full-graph Vulkan runner plus the focused regression tests, then measures NEW_1 and four matched llama.cpp profiles using the exact same prompt token IDs. It records a summary and packages all logs into a ZIP.

Before launching it, re-enable the AMD Radeon adapter in Device Manager. The script pauses and requires an explicit READY confirmation.

Run from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\run_hardware_gpu_benchmark.ps1
```

The script automatically checks `VULKAN_SDK` / `VK_SDK_PATH` and the standard `C:\VulkanSDK\<version>` install directory. If it reports no usable SDK, install the Windows x64 Vulkan SDK from [LunarG](https://vulkan.lunarg.com/sdk/home) (the SDK, not only the Vulkan runtime), then reopen PowerShell and run the script again. The installer normally sets `VULKAN_SDK` automatically.

Choose the GGUF file and enter a prompt when asked. The results are written under `build-hardware-gpu\results-<timestamp>`, with a ZIP beside that folder. The comparison profiles are llama.cpp CPU, Radeon-only, Intel-only and dual-GPU. A GPU profile that cannot initialize is retained as a failed log rather than aborting the remaining profiles.

## Windows build

With the Vulkan SDK and the AMD or Intel graphics driver installed, build the hardware-aware runtime:

```powershell
git submodule update --init --recursive
cmake -S . -B build-hardware-gpu -DCMAKE_BUILD_TYPE=Release -DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON -DINFERENCE_ENABLE_LLAMA_CPP_VULKAN=ON -DINFERENCE_BUILD_TESTS=ON -DINFERENCE_BUILD_RUNTIME=ON -DINFERENCE_BUILD_BENCHMARKS=OFF -DINFERENCE_ENABLE_VULKAN=OFF
cmake --build build-hardware-gpu --config Release --parallel 4 --target inference_hybrid_vulkan_runtime inference_vulkan_device_policy_tests
ctest --test-dir build-hardware-gpu -C Release -R inference_vulkan_device_policy_tests --output-on-failure
```
