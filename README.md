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

**Early execution stage.** The standalone CPU core and a Vulkan F32 diagnostic matrix path are implemented. Model loading and full-model inference are not implemented yet.

## Build

Requires CMake 3.24+ and a C++20 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
./build/inference_device_probe
./build/inference_gpu_microbench
```

The device probe reports Vulkan devices and capabilities when the Vulkan SDK is available. When both Vulkan and a GLSL-to-SPIR-V compiler are available, the engine builds a baseline F32 matrix shader and exposes a standalone Vulkan execution test that compares results with the CPU reference. The Vulkan executor also exposes a resident-RHS path: fixed weights can be uploaded once, then reused while new activation matrices are uploaded for subsequent operations. The GPU microbenchmark uses one resident projection weight across decode-like and prefill-like shapes; it requires a physical integrated or discrete GPU and exits with code 2 when none is available. It does not count software Vulkan devices as GPUs. These are diagnostic matrix kernels, not a model inference runtime. The current path still reads each output back to host memory; persistent device-to-device graph execution remains future work.

## Documentation

- [Architecture and heterogeneous execution](docs/ARCHITECTURE.md)
- [Development roadmap](docs/ROADMAP.md)

The project is not a wrapper or fork of llama.cpp, LM Studio, Ollama, or another inference runtime. The AI Workspace and MCP repositories are not development dependencies and will not be modified during standalone engine development.
