# Intel UHD 620 selective Vulkan backend

## Current implementation

This is the first hardware-specific GPU execution path in NEW_1. It uses the
pinned upstream llama.cpp/ggml Vulkan backend as a kernel library while
leaving NEW_1's GGUF loader, Qwen3.5 model, layer executor and runtime in
control.

The backend selects an Intel integrated Vulkan device only. It intentionally
does not select the discrete Radeon adapter or a software Vulkan device. It
supports quantized Q8_0, Q4_K, Q5_K and Q6_K matrix projections when the
input batch has at least 32 tokens. Packed model weights are uploaded once
and cached up to 768 MiB, further limited by reported GPU memory headroom.

Only one- or two-projection graphs are currently submitted. Gated DeltaNet,
attention, normalization, sampling and batch-one decode stay on CPU. Unsupported
shapes or types fall back to NEW_1's current CPU implementation. A Vulkan
execution error disables further GPU execution for the process.

## Why this split

The UHD 620 is an older integrated GPU with shared system memory. It has Vulkan
support, but that does not make every model operator a good GPU workload.
Large recurrent-state and attention submissions can be especially sensitive to
older integrated-GPU drivers. The initial candidate is quantized projection
work with a batch large enough to expose matrix parallelism. The implementation
measures activation upload, graph execution, and result readback separately
so the next decision is based on total cost.

Krafla contributes ideas to preserve on the CPU side: packed row layouts,
prefill batching and cache-aware execution. IK_llama's CPU-side quantization
and scheduling ideas remain relevant to the CPU fallback. The GPU projection
kernels are taken from the pinned upstream ggml Vulkan implementation rather
than reimplemented as F32-only shaders.

## Windows build

Install the Vulkan SDK and an Intel graphics driver that exposes Vulkan. Then:

```powershell
git submodule update --init --recursive
cmake -S . -B build-uhd620 -DCMAKE_BUILD_TYPE=Release -DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON -DINFERENCE_ENABLE_LLAMA_CPP_VULKAN=ON -DINFERENCE_BUILD_TESTS=OFF -DINFERENCE_BUILD_RUNTIME=ON -DINFERENCE_BUILD_BENCHMARKS=OFF -DINFERENCE_ENABLE_VULKAN=OFF
cmake --build build-uhd620 --config Release --parallel 4 --target inference_hybrid_vulkan_runtime
```

To compare the custom CPU path, build a separate directory with
`-DINFERENCE_ENABLE_LLAMA_CPP_VULKAN=OFF`. Keep the model file, prompt,
context, thread count and generation parameters identical.

## Measurements emitted by inference_generate

- `VULKAN_COMPILED`, `VULKAN_AVAILABLE`, `VULKAN_DEVICE` and diagnostic.
- Packed-weight cache capacity, bytes resident, bytes uploaded and upload time.
- Measured graph submissions and matrix calls, excluding the warmup pass.
- Activation upload bytes/time and output readback bytes/time, excluding warmup.
- Synchronous ggml Vulkan graph-compute wall time, excluding warmup. This
  includes dispatch and queue completion; it is not a hardware timestamp.
- Skipped and failed dispatch counts.

Weight-upload metrics include warmup because the warmup primes the persistent
weight cache. If no Intel integrated Vulkan device is found, the diagnostic
states why and the CPU implementation continues to run.

## Acceptance

Do not call this path faster based only on device discovery or non-zero GPU
calls. Compare identical Qwen3.5 GGUF model files and prompt token IDs on the
same laptop. Report prefill throughput, decode throughput, model output parity,
weight-upload cost, activation-upload cost, compute wall time, readback cost,
and cache occupancy. Keep GPU dispatch only for shapes where total prefill
latency improves and generated output remains correct.
