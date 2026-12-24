# Hardware-targeted GPU execution

## Device priority

The hybrid runtime uses this order when multiple supported Vulkan devices are present:

1. **AMD discrete Radeon GPU** — preferred. The Radeon 530 is the target device. Quantized Q8_0, Q4_K, Q5_K and Q6_K projections are eligible during both prefill and single-token decode. Packed weights remain resident in dedicated VRAM. The cache policy reserves 512 MiB and allows up to 3 GiB for model weights when the driver reports sufficient memory.
2. **Intel integrated GPU** — fallback when no supported AMD discrete Radeon is present. Quantized projections are eligible from a 32-token batch. The shared-memory weight cache is capped at 768 MiB.

Software Vulkan devices are never selected. If neither target is present, the CPU execution path remains active.

## Why the two profiles differ

The Radeon 530 is a discrete GCN GPU with its own graphics-memory heap. Its execution profile therefore keeps quantized projection weights resident and allows batch-one decode dispatch.

The UHD 620 is an integrated Gen9.5 GPU that shares system memory. Its profile is limited to larger prefill batches. It is not treated as equivalent to the Radeon discrete adapter.

Both profiles use the pinned upstream ggml Vulkan implementation for quantized matrix operations. The engine continues to own the model loader, Qwen3.5 execution, CPU fallback, sampling and runtime.

## Current execution scope

- Q8_0, Q4_K, Q5_K and Q6_K quantized matrix projections.
- AMD discrete profile: batch size 1 and above, subject to upstream operation support and the VRAM cache budget.
- Intel integrated profile: batch size 32 and above.
- Gated DeltaNet, attention, normalization and sampling remain on the CPU.
- Unsupported operations, weights that do not fit the configured cache, and failed dispatches return to the CPU path.

## Benchmark output

The generation benchmark reports the selected device class, selected device, minimum eligible batch, resident weight bytes, upload cost, graph submissions, matrix calls, activation upload, graph compute, result readback, skipped calls and failures. It also reports prefill latency, full decode latency and model-only decode throughput.

Each benchmark run performs one warmup and five measured repetitions. Greedy output must be identical across repetitions. A result is not accepted as a speed improvement unless it is compared against the pinned llama.cpp CPU runtime using the same GGUF file, prompt token IDs, context, generation length and CPU thread settings.

## Full-graph Vulkan reference benchmark

The build also includes the complete upstream llama.cpp runtime with Vulkan enabled. This provides a full-model graph-scheduler comparison rather than only NEW_1's experimental per-projection adapter.

The matched benchmark accepts a final `gpu_layers` argument:

- `0` runs the pinned llama.cpp CPU backend.
- `-1` requests all model layers on all available GPU devices. The benchmark passes a null device list and uses layer-split scheduling, so when both the Radeon 530 and UHD 620 are enabled, both are included automatically. When only one is available, it uses that device.

Run both commands against the same model and token-ID file, for example:

```powershell
.\build-hardware-gpu\llama_cpp_bin\inference_llama_cpp_matched_bench.exe model.gguf prompt_ids.txt 4 128 5 0
.\build-hardware-gpu\llama_cpp_bin\inference_llama_cpp_matched_bench.exe model.gguf prompt_ids.txt 4 128 5 -1
```

The runner reports median prompt-processing and decode throughput over five measured repetitions after warmup. The model, token IDs, thread count, context length and generation steps are held constant. This benchmark exercises the complete ggml graph scheduler with layer-resident weights, avoiding the separate one-graph-per-projection submission pattern used by the initial NEW_1 adapter. It also exercises multi-GPU layer splitting when both graphics devices are enabled.

This is the first GPU candidate to qualify for end-to-end comparison. It is not a performance claim: a result only qualifies when measured on the target device and compared against the CPU run.

## Validation status

The policy is unit-tested and the Vulkan runtime is build-tested in CI. CI does not contain a Radeon 530 or UHD 620, so those checks validate device selection policy and compilation, not GPU throughput. No performance claim is made until matched model benchmarks report a repeatable improvement over the pinned llama.cpp CPU baseline.

## Windows build

With the Vulkan SDK and the AMD or Intel graphics driver installed, build the hardware-aware runtime:

```powershell
git submodule update --init --recursive
cmake -S . -B build-hardware-gpu -DCMAKE_BUILD_TYPE=Release -DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON -DINFERENCE_ENABLE_LLAMA_CPP_VULKAN=ON -DINFERENCE_BUILD_TESTS=ON -DINFERENCE_BUILD_RUNTIME=ON -DINFERENCE_BUILD_BENCHMARKS=OFF -DINFERENCE_ENABLE_VULKAN=OFF
cmake --build build-hardware-gpu --config Release --parallel 4 --target inference_hybrid_vulkan_runtime inference_vulkan_device_policy_tests
ctest --test-dir build-hardware-gpu -C Release -R inference_vulkan_device_policy_tests --output-on-failure
```
