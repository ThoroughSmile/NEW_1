# Custom Inference Engine

A standalone native inference engine focused on high-performance CPU execution and intelligent heterogeneous CPU/GPU inference.

The inference core is developed and packaged independently from the AI Workspace and MCP projects. AI Workspace has an opt-in, experimental Manage Inference integration for importing and selecting the native runtime; llama.cpp remains the default until real-model correctness and benchmark gates are passed.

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

**First CPU inference path implemented; correctness validation remains open.** The repository contains a Qwen3.5 0.8B text-generation path for GGUF models: metadata/tensor loading, block dequantization, tokenizer and chat formatting, recurrent and full-attention layer execution, sampling, a persistent native daemon, and a loopback OpenAI-compatible HTTP server. The first release is deliberately limited to CPU model execution. Qwen3.5 GGUF advertises a 262,144-token model context; this CPU runtime conservatively exposes up to 32,768 tokens because its float32 full-attention KV cache grows with the selected context length. A clean Linux x86_64 Release build and all registered automated tests have passed locally. Windows packaging, real-model reference correctness, and a live package-to-Workspace smoke test remain outstanding. The Qwen3.5 engine now has an opt-in quantized projection path using the pinned upstream ggml Vulkan backend. It selects an AMD discrete GPU ahead of Intel integrated graphics and falls back to existing CPU kernels when a device or operation is unsupported. A separate full-graph Vulkan reference runner can test Radeon-only, Intel-only and combined GPU layer placement. The custom projection path still transfers activations at each eligible projection, so it remains experimental—not a measured speedup or a full graph-resident GPU executor. Keep llama.cpp CPU as the protected reference until target-hardware measurements prove a win. The opt-in AI Workspace Settings → Manage Inference integration is implemented, including verified package import, provider selection, shared GGUF storage, load/unload routing, and streaming chat. The protected CPU benchmark baseline reaches 74.09% of the pinned llama.cpp AVX2 reference across matched short/long prefill and decode measurements. The Windows GPU direction is now a separate full-graph upstream llama.cpp runtime using the Direct3D 11 backend. The default Windows package path consumes the pinned v0.8.3 release ZIP, verifies its SHA-256, includes the precompiled shader cache, and exposes the same local OpenAI-compatible server interface; an optional source build remains available. The runtime uses the Windows graphics driver and retains CPU fallback for unsupported graph operations. The previous NEW_1 per-projection Vulkan path remains experimental and is not the Windows GPU runtime. The D3D11 path is implemented in source but has not yet been verified on the target Radeon hardware. See [the hardware GPU execution notes](docs/HARDWARE_GPU_EXECUTION.md) and [the protected baseline record](docs/PROTECTED_BASELINE.md).

## Build

Requires CMake 3.24+ and a C++20 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
./build/inference_device_probe
./build/inference_model_inspect path/to/model.gguf --tensors
./build/inference_generate path/to/qwen3.5-0.8b.gguf "Hello" 64
python tools/inference_server.py --daemon build/inference_daemon --model path/to/qwen3.5-0.8b.gguf --port 8000
./build/inference_gpu_microbench
```

The device probe reports Vulkan devices and capabilities when the Vulkan SDK is available. When both Vulkan and a GLSL-to-SPIR-V compiler are available, the engine builds a shared-memory-tiled F32 matrix shader and exposes a standalone Vulkan execution test that compares results with the CPU reference. The Vulkan executor supports one-shot operations, resident weights with changing host activations, and an explicit device-resident activation chain. Activation inputs, uploaded tensors, and shader-generated matrix outputs now use slices from one aligned device-local tensor pool. Each chain step writes to a separate output slice, then retires the previous internal activation after compute completion; only explicit final readback copies activation data through host-visible staging memory. The 8×8 shader tiles the reduction dimension in shared memory and handles non-multiple-of-eight matrix tails. Compute-queue timestamp queries report device execution separately from host submit-to-fence time when supported. The tiled shader is implemented but its performance has not yet been verified against the prior shader on physical GPUs. Arbitrary-rank F32 tensors can be uploaded, queried, and released, while the matrix shader accepts rank-two tensors through the backward-compatible weight API. Released ranges coalesce, pool growth preserves existing handles, and optional VK_EXT_memory_budget checks protect available headroom. This is still a diagnostic matrix path, not a complete graph executor or full-model memory manager. The GPU microbenchmark uses one pooled resident projection weight across decode-like and prefill-like shapes and reports activation upload, dispatch/fence wait, device execution (when timestamp queries are supported), and readback separately; it requires a physical integrated or discrete GPU and exits with code 2 when none is available. It does not count software Vulkan devices as GPUs. These are diagnostic matrix kernels, not a model inference runtime.

## Runtime package

After a successful CMake build, assemble a portable CPU runtime package with:

```sh
python -m pip install pyinstaller
python tools/package_runtime.py --build-dir build --output-dir dist --version 0.1.0-preview.1
```

The output directory contains an extracted `package-<platform>-<version>` folder and a ZIP archive. The folder contains the native daemon, self-contained HTTP server executable, and `runtime-manifest.json` SHA-256 manifest. Build the package on its target operating system; a Windows package must be built on Windows. See [Local build and test workflow](docs/LOCAL_TESTING.md) for the repeatable local procedure. GitHub is used for source organization, not automated builds or tests.

On Windows, run the repeatable native build, test and package script from PowerShell:

```powershell
.\tools\build_windows_runtime.ps1 -Version 0.1.0-preview.9

The Windows package build also launches the frozen `inference_server.exe` with a compiled test daemon and verifies health, model inventory, and a chat completion. The combined Workspace release build then loads the selected real Qwen3.5 0.8B GGUF and generates a response before it creates the installer.
```

It configures an x64 Release build with Vulkan disabled, builds the native runtime, runs CTest, creates an isolated PyInstaller environment, assembles the package, and validates both executable hashes against the manifest. It requires CMake 3.24+, Visual Studio C++ x64 build tools, and Python 3.10+. The AI Workspace repository provides a one-click launcher that runs this engine build and then builds the app installer.

## Documentation

- [Architecture and heterogeneous execution](docs/ARCHITECTURE.md)
- [First-model completion plan and acceptance gates](docs/COMPLETION_PLAN.md)
- [Development roadmap](docs/ROADMAP.md)
- [Local build and test workflow](docs/LOCAL_TESTING.md)
- [Hardware GPU execution and benchmark modes](docs/HARDWARE_GPU_EXECUTION.md)
- [Complete llama.cpp CPU reference runtime](docs/LLAMA_CPP_FULL_CPU_BACKEND.md)

The native daemon and generator are built when `INFERENCE_BUILD_RUNTIME=ON` (the default), independently of the optional microbenchmarks. `cmake --install build --prefix <install-dir>` places the executables in `bin` and the HTTP bridge script in `share/inference`.

The project is not a wrapper or fork of llama.cpp, LM Studio, Ollama, or another inference runtime. The AI Workspace and MCP repositories are not build dependencies; Workspace consumes the native runtime only through its versioned package and local HTTP interface.
