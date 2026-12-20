# Custom Inference Engine

A standalone native inference engine focused on high-performance CPU execution and intelligent heterogeneous CPU/GPU inference.

This project is developed independently from the AI Workspace application and MCP projects. It will be integrated only after the standalone engine is stable and benchmarked.

## Goals

- Beat llama.cpp in matched CPU-only and GPU-accelerated benchmarks.
- Treat CPU and GPU as first-class execution devices from the beginning.
- Support CPU execution, GPU execution, graph placement, and cooperative operation partitioning where measurements show a benefit.
- Optimize prompt prefill and autoregressive decode separately.
- Keep weights and intermediate tensors resident where they are most efficiently consumed.
- Base placement on measured execution, transfer, and synchronization costs—not fixed layer-offload counts.
- Begin with Qwen3.5 text inference and expand from there.
- Keep the core portable across Windows, Linux, and macOS.

## Status

**Early execution stage.** The standalone CPU core and a Vulkan F32 diagnostic matrix path are implemented. A GGUF metadata/tensor manifest reader, bounded in-memory tensor loader, CPU block dequantizers, Qwen3.5 configuration validator and byte-level BPE tokenizer are implemented as the first model-ingestion components. The tokenizer, configuration profile, and tensor schema are checked by the inspector; they still need validation against the actual target GGUF. Full-model inference is not implemented yet.

## Build

Requires CMake 3.24+ and a C++20 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
./build/inference_device_probe
./build/inference_model_inspect path/to/model.gguf --tensors
./build/inference_gpu_microbench
```

The device probe reports Vulkan devices and capabilities when the Vulkan SDK is available. When both Vulkan and a GLSL-to-SPIR-V compiler are available, the engine builds a shared-memory-tiled F32 matrix shader and exposes a standalone Vulkan execution test that compares results with the CPU reference. The Vulkan executor supports one-shot operations, resident weights with changing host activations, and an explicit device-resident activation chain. Activation inputs, uploaded tensors, and shader-generated matrix outputs now use slices from one aligned device-local tensor pool. Each chain step writes to a separate output slice, then retires the previous internal activation after compute completion; only explicit final readback copies activation data through host-visible staging memory. The 8×8 shader tiles the reduction dimension in shared memory and handles non-multiple-of-eight matrix tails. Compute-queue timestamp queries report device execution separately from host submit-to-fence time when supported. The tiled shader is implemented but its performance has not yet been verified against the prior shader on physical GPUs. Arbitrary-rank F32 tensors can be uploaded, queried, and released, while the matrix shader accepts rank-two tensors through the backward-compatible weight API. Released ranges coalesce, pool growth preserves existing handles, and optional VK_EXT_memory_budget checks protect available headroom. This is still a diagnostic matrix path, not a complete graph executor or full-model memory manager. The GPU microbenchmark uses one pooled resident projection weight across decode-like and prefill-like shapes and reports activation upload, dispatch/fence wait, device execution (when timestamp queries are supported), and readback separately; it requires a physical integrated or discrete GPU and exits with code 2 when none is available. It does not count software Vulkan devices as GPUs. These are diagnostic matrix kernels, not a model inference runtime.

## Documentation

- [Architecture and heterogeneous execution](docs/ARCHITECTURE.md)
- [First-model completion plan and acceptance gates](docs/COMPLETION_PLAN.md)
- [Development roadmap](docs/ROADMAP.md)

The project is not a wrapper or fork of llama.cpp, LM Studio, Ollama, or another inference runtime. The AI Workspace and MCP repositories are not development dependencies and will not be modified during standalone engine development.
