# Hardware-targeted GPU execution

## Hardware strategy

### Primary candidate: full-graph multi-GPU Vulkan

The full upstream ggml scheduler is the primary GPU candidate. The matched benchmark explicitly enumerates the backend devices and passes the selected device list to the model loader. It does not rely on upstream's default device selection, because upstream's default layer-split path omits integrated GPUs when it finds a discrete GPU.

The benchmark exposes three hardware profiles: Radeon-only, Intel-only, and Radeon-plus-Intel. In the dual-GPU profile both adapters are passed explicitly. With `tensor_split=nullptr`, upstream's layer loader allocates model weights according to each selected device's reported free memory. The scheduler owns weight placement, activation transfers and graph execution. This avoids NEW_1's initial one-graph-per-projection dispatch pattern.

The selected Radeon discrete GPU contributes its dedicated graphics-memory heap and compute path. The UHD 620 contributes a separate integrated-GPU execution device. Their layer allocation is handled by the scheduler rather than assigning the same percentage of work to each device.

### Secondary experiment: NEW_1 direct-projection adapter

The custom adapter is retained as an experiment, not yet the primary performance path. It selects one device: AMD discrete Radeon first, then Intel integrated graphics. Its profiles are:

- **AMD discrete:** Q8_0, Q4_K, Q5_K and Q6_K projections; weight cache based on free dedicated VRAM, reserving 512 MiB and capped at 3 GiB; eligible from batch size 1.
- **Intel integrated:** the same supported projection types; weight cache capped at 768 MiB; eligible from batch size 32.

Software Vulkan devices are rejected. Unsupported operations and cache misses return to the CPU path.

The projection-granular adapter still submits most matrix operations as separate graphs, which is why the full-graph scheduler remains the primary GPU candidate. The custom Qwen3.5 step path now joins split QKV/gate and beta/alpha projections when they share the same normalized activation. The Vulkan dispatch is attempted before the narrower CPU fusion checks, so all backend-supported Q8_0, Q4_K, Q5_K and Q6_K pairs (including Q6_K + Q6_K) can use one graph and one activation upload. The custom CPU fusion remains limited to its measured Q4_K/Q6_K kernels. Prefill already joins QKV/gate and now also joins beta/alpha. This reduces dispatch overhead without changing model weights or recurrent math, but it is not yet a measured end-to-end speedup. We will not promote the adapter unless the matched benchmark proves it is faster.

## Why this hardware split

The AMD Radeon adapter is treated as a discrete GPU with its own graphics-memory heap. The Intel UHD 620 is an integrated GPU that shares system memory. Keeping both visible to the full-graph scheduler gives it the option to distribute layers across their separate compute and memory resources.

Both profiles use the pinned upstream ggml Vulkan implementation for quantized matrix operations. NEW_1 continues to own its model loader, Qwen3.5 execution, CPU fallback, sampling and runtime.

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

The script automatically checks `VULKAN_SDK` / `VK_SDK_PATH` and the standard `C:\\VulkanSDK\\<version>` install directory. If it reports no usable SDK, install the Windows x64 Vulkan SDK from [LunarG](https://vulkan.lunarg.com/sdk/home) (the SDK, not only the Vulkan runtime), then reopen PowerShell and run the script again. The installer normally sets `VULKAN_SDK` automatically.

Choose the GGUF file and enter a prompt when asked. The results are written under `build-hardware-gpu\results-<timestamp>`, with a ZIP beside that folder. The comparison profiles are llama.cpp CPU, Radeon-only, Intel-only and dual-GPU. A GPU profile that cannot initialize is retained as a failed log rather than aborting the remaining profiles.

## Windows build

With the Vulkan SDK and the AMD or Intel graphics driver installed, build the hardware-aware runtime:

```powershell
git submodule update --init --recursive
cmake -S . -B build-hardware-gpu -DCMAKE_BUILD_TYPE=Release -DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON -DINFERENCE_ENABLE_LLAMA_CPP_VULKAN=ON -DINFERENCE_BUILD_TESTS=ON -DINFERENCE_BUILD_RUNTIME=ON -DINFERENCE_BUILD_BENCHMARKS=OFF -DINFERENCE_ENABLE_VULKAN=OFF
cmake --build build-hardware-gpu --config Release --parallel 4 --target inference_hybrid_vulkan_runtime inference_vulkan_device_policy_tests
ctest --test-dir build-hardware-gpu -C Release -R inference_vulkan_device_policy_tests --output-on-failure
```
