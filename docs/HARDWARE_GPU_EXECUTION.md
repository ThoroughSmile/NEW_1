# Hardware-targeted GPU execution

## Hardware strategy

### Primary Windows GPU backend: full-graph Direct3D 11

The Windows target now has a complete upstream llama.cpp D3D11 runtime path. It is a full ggml backend, not a NEW_1 projection adapter. The optional source build pins `koza-coder/llama.cpp-directx11` commit `5c7087e4484287aa795db6ad51e0ce90eb59331a`; the default portable package uses the maintainer's checksummed Windows x64 release `v0.8.3`.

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

## D3D11 runtime package

Build and package the Windows D3D11 runtime with:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\build_windows_d3d11_runtime.ps1
```

The default packaging path downloads the pinned `v0.8.3` Windows x64 release from the D3D11 backend maintainer, verifies the release SHA-256 digest (or the release checksum file), extracts the prebuilt `llama-server.exe` and precompiled `d3d11-shader-cache`, and freezes NEW_1's OpenAI-compatible local server bridge. It does not compile a second GPU executable, invoke the old Vulkan benchmark, or require CMake, Git or Visual Studio. Python 3.10+ and an internet connection are needed for packaging and the initial release download. The package itself uses the installed Windows graphics driver and does not require a Vulkan SDK.

The optional source build for engine development remains available as `tools/build_windows_d3d11_from_source.ps1`; it uses CMake, Git and Visual Studio C++ Build Tools.

To start the packaged runtime:

```powershell
.\bin\inference_server.exe --llama-server .\bin\llama-server.exe --model "D:\models\model.gguf" --gpu-device Radeon --max-context 4096
```

The bridge binds only to loopback by default. It starts llama.cpp as a child process, waits for its health endpoint, and forwards chat-completion requests to the upstream server. The `Radeon` filter is an adapter-name substring passed through `GGML_D3D11_ONLY`. GPU layer placement defaults to `auto`, with llama.cpp's memory-fit logic enabled and a 1 GiB VRAM safety margin; this avoids pinning the whole model to a small discrete GPU. Use `--gpu-layers 0` to force CPU-only operation or set a fixed layer count for controlled comparisons. If the D3D11 process exits or fails to become healthy during model startup, the bridge terminates that attempt and retries once with D3D11 disabled and the full model on the CPU, preserving a working local endpoint when the graphics backend cannot start. Unsupported graph operations remain on the CPU backend.

## Validation status

The D3D11 runtime integration and packaging source are committed. The pinned upstream Windows binaries are not compiled by NEW_1, and the resulting package has not yet been launched against the target Radeon R7 M460. No GPU speedup or hardware correctness claim is made until a real Qwen3.5 model completes inference and produces correct output on that machine. The previous custom Vulkan benchmark package is retired and is not part of the D3D11 runtime.


## December 26, 2026 — hosted D3D11 smoke result

The Windows D3D11 workflow completed and passed its bridge startup/fallback tests and a software-renderer Qwen3.5 smoke run ([run 51922206219](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922206219)). This hosted runner exposed only Microsoft Hyper-V video and the Microsoft Basic Render Driver (WARP), not a physical GPU. The shortened WARP sample produced 6.00 tok/s prefill and 0.46 tok/s decode, against 158.44 and 44.43 tok/s on CPU. The workflow intentionally skipped physical-GPU MUL_MAT correctness tests. This is **not** a Radeon R7 M460 performance result and does not validate that target GPU. The D3D11 full-graph route remains the intended Windows GPU path; physical R7 M460 validation is still open.
