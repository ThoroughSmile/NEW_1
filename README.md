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

**First CPU inference path implemented; correctness validation remains open.** The repository contains a Qwen3.5 0.8B text-generation path for GGUF models: metadata/tensor loading, block dequantization, tokenizer and chat formatting, recurrent and full-attention layer execution, sampling, a persistent native daemon, and a loopback OpenAI-compatible HTTP server. The first release is deliberately limited to CPU model execution. Qwen3.5 GGUF advertises a 262,144-token model context; this CPU runtime conservatively exposes up to 32,768 tokens because its float32 full-attention KV cache grows with the selected context length. A clean Linux x86_64 Release build and all registered automated tests have passed locally. Windows packaging, real-model reference correctness, and a live package-to-Workspace smoke test remain outstanding. The Vulkan backend is currently a separate F32 matrix diagnostic path; it is not yet connected to Qwen model execution. The opt-in AI Workspace Settings → Manage Inference integration is implemented, including verified package import, provider selection, shared GGUF storage, load/unload routing, and streaming chat. The protected CPU benchmark baseline reaches 74.09% of the pinned llama.cpp AVX2 reference across matched short/long prefill and decode measurements. The next development phase is focused on wholesale inference-backend/runtime replacements rather than incremental kernel tuning. See [the protected baseline record](docs/PROTECTED_BASELINE.md).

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

The native daemon and generator are built when `INFERENCE_BUILD_RUNTIME=ON` (the default), independently of the optional microbenchmarks. `cmake --install build --prefix <install-dir>` places the executables in `bin` and the HTTP bridge script in `share/inference`.

The native NEW_1 engine is developed independently rather than as a fork of llama.cpp, LM Studio, or Ollama. For complete upstream CPU execution and direct comparison, the pinned llama.cpp source is included as an optional Git submodule and builds as a separate runtime. The AI Workspace and MCP repositories are not build dependencies.


## Full upstream CPU runtime

NEW_1 can build the complete, pinned llama.cpp runtime alongside its native
engine. This builds the actual upstream CPU backend and provides
`llama-cli`, `llama-server`, `llama-bench`, and a matched benchmark runner.
Initialize the source with `git submodule update --init --recursive`, then
enable `INFERENCE_BUILD_LLAMA_CPP_BACKEND`. See
[`docs/LLAMA_CPP_FULL_CPU_BACKEND.md`](docs/LLAMA_CPP_FULL_CPU_BACKEND.md).


## Intel UHD 620 selective Vulkan path

The hardware-specific hybrid backend is opt-in and currently targets an Intel
integrated Vulkan GPU. It uses the pinned upstream ggml Vulkan kernels for
quantized Q8_0, Q4_K, Q5_K and Q6_K matrix projections during prefill when the
activation batch contains at least 32 tokens. The original packed GGUF weights
are uploaded once and cached within a bounded GPU-memory budget.

The path intentionally leaves single-token decode, Gated DeltaNet, attention,
normalization and sampling on the CPU. It ignores discrete and software Vulkan
devices and automatically falls back to the native CPU kernels when a device,
format, shape or operation is unsupported. This is an initial measured
hybrid path, not a claim that GPU execution is already faster: input upload,
graph execution, output readback, weight upload and fallback counters are
reported by `inference_generate`.

On Windows, install the Vulkan SDK and a current Intel graphics driver, then
initialize the pinned upstream source and build:

```powershell
git submodule update --init --recursive
cmake -S . -B build-uhd620 -DCMAKE_BUILD_TYPE=Release -DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON -DINFERENCE_ENABLE_LLAMA_CPP_VULKAN=ON -DINFERENCE_BUILD_TESTS=OFF -DINFERENCE_BUILD_RUNTIME=ON -DINFERENCE_BUILD_BENCHMARKS=OFF -DINFERENCE_ENABLE_VULKAN=OFF
cmake --build build-uhd620 --config Release --parallel 4 --target inference_hybrid_vulkan_runtime
```

Run the custom engine with the same GGUF and prompt used for the CPU-only
baseline. Compare a build with `INFERENCE_ENABLE_LLAMA_CPP_VULKAN=OFF` against
one with it ON. Check `VULKAN_MEASURED_GRAPH_SUBMISSIONS`,
`VULKAN_MEASURED_GRAPH_COMPUTE_MS`, `VULKAN_MEASURED_ACTIVATION_UPLOAD_MS`,
`VULKAN_MEASURED_READBACK_MS`, and prefill throughput. A reported GPU device
or non-zero GPU call count is not itself a performance win.
