# Custom Inference Engine

A standalone inference runtime that integrates the pinned upstream llama.cpp CPU engine behind NEW_1's model, daemon, and OpenAI-compatible HTTP interfaces.

## Import into Workspace (Windows x64)

Use GitHub **Code → Download ZIP** from the `main` branch. The Windows build workflow places the compiled NEW_1 engine executables, their required native DLL dependencies, and the Workspace manifests at the repository root (`workspace-runtime.json`, `runtime-manifest.json`, and `bin/...`). The Workspace Custom Engine importer recognizes GitHub's single top-level folder and extracts only files declared and SHA-256 verified by the manifest; it ignores the remainder of the source tree.

The repository Code ZIP is the intended import file. There is no separate runtime ZIP to download. The Qwen3.5 native-Q4 model snapshot remains a pinned model asset and is downloaded and SHA-256 verified by Workspace on first model load; it is not duplicated in the source archive.

The workflow builds and tests the Windows engine, checks every manifest-declared file, then commits those exact tested files to `main`. It does not publish a second runtime ZIP. The unrelated 76 MB IK benchmark bundle remains in Git history but is excluded from GitHub source archives to reduce the download size.

The normal CPU inference path links the complete llama.cpp source at commit `d0a75b311e636c2aee571ba7ef0b555a60370523`. NEW_1 retains its GGUF metadata validation, Qwen3.5 prompt formatting, sampling, daemon protocol, packaging, and HTTP API. The previous NEW_1-native recurrent, attention, and quantized kernels remain an experimental/legacy code path rather than the default CPU execution engine.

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

**CPU execution now uses the pinned upstream llama.cpp runtime.** The standard `inference_generate` and `inference_daemon` paths load the model with llama.cpp and execute prompt/decode through its native graph, recurrent/attention state management, quantized kernels, CPU dispatch, and thread pool. NEW_1's tokenizer and chat template supply the prompt token IDs; the same IDs are sent directly to the upstream runtime. The custom CPU executor is retained only for legacy correctness tests and the optional experimental MTP path. The matched four-phase benchmark has passed CPU parity at 101.26% geometric mean (all four phases at or above 100%) on the hosted Windows runner. The result confirms parity, not a material speed advantage; absolute local throughput remains hardware-dependent. GPU acceleration remains outside this CPU parity milestone.

The model is CPU-only in the default package. The context defaults to 4096 tokens; larger values are bounded by the model metadata and daemon/server limits. Build scripts initialize and verify the pinned llama.cpp submodule so fresh clones build the same runtime.
## Build

Requires CMake 3.24+ and a C++20 compiler.

```sh
git submodule update --init --recursive
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON -DINFERENCE_ENABLE_VULKAN=OFF
cmake --build build --config Release --parallel 4 --target inference_generate inference_daemon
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

The output directory contains an extracted `package-<platform>-<version>` folder and a ZIP archive. The folder contains the native daemon, self-contained HTTP server executable, and `runtime-manifest.json` SHA-256 manifest. Build the package on its target operating system; a Windows package must be built on Windows. See [Local build and test workflow](docs/LOCAL_TESTING.md) for the repeatable local procedure. The GitHub Actions workflow also builds, tests, and embeds the Windows engine payload in the repository Code ZIP.

For Workspace users, download the repository archive using GitHub **Code → Download ZIP** from the [NEW_1 main branch](https://github.com/ThoroughSmile/NEW_1). That ZIP contains the tested Windows engine executables, their manifest-declared native DLL dependencies, and the Workspace import manifest. No local PowerShell preparation or separate runtime ZIP is required. The PowerShell script below is retained only as a developer/CI build entry point:

```powershell
.\tools\build_windows_runtime.ps1 -Version 0.1.0-preview.14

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

NEW_1 is an integration and packaging layer over the pinned llama.cpp CPU engine, not a fork of llama.cpp. The previous custom CPU kernels remain in the repository for experimental comparison, not as the default inference route. The AI Workspace and MCP repositories are not build dependencies; Workspace consumes the runtime through its versioned package and local HTTP interface.


## Optional native Qwen3.5 Q4 CPU engine

The Workspace package now carries two CPU routes behind one engine selection: the native Qwen3.5 0.8B Q4 path is selected only when the complete GGUF architecture/metadata profile matches; otherwise Workspace starts the bundled pinned llama.cpp server for general GGUF compatibility. A model outside the native profile does not download the Qwen3.5-specific weight asset. This is automatic routing, not a per-model registration list.

The native Q4 Workspace route accepts only Qwen3.5 0.8B GGUF models (qwen35 architecture, 1024 embedding width, 24 decoder blocks, and 3584 feed-forward width). Other GGUF models remain available through the bundled llama.cpp runtime; Workspace checks these dimensions before downloading the native checkpoint or launching NEW_1.

An additional CPU-only engine based on the pinned
[qwen35-cpu source](https://github.com/Danmoreng/qwen35-cpu/tree/940cb16c11ac15ccf7eda855ae82a24d7cdacf67) is
available as an opt-in route. It uses a separately downloaded calibrated
H128/Q4-G32-DOT4 checkpoint; the existing llama.cpp runtime remains the
default and fallback. The latest matched CPU comparison measured 125.68%
four-phase geometric-mean throughput versus pinned llama.cpp: short/long
prefill were 109.0% / 107.8%, and short/long decode were 142.1% / 149.4%.
All four phases exceeded baseline, so this validated improvement is promoted
to main as an optional backend. The 150% target for each prefill phase remains
open; the native backend does not replace the default llama.cpp path.
See [Native Q4 CPU backend](docs/NATIVE_Q4_CPU_BACKEND.md).
