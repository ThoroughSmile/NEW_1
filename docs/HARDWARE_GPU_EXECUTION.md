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


## Next qualification after CPU MTP closeout — physical Radeon D3D11

The full-graph upstream llama.cpp D3D11 runtime package and bridge are already implemented and documented above. The remaining unknown is the physical Radeon R7 M460: hosted Windows runners exposed only Hyper-V/WARP, and the WARP sample was dramatically slower than CPU. Do not infer target performance from that result, and do not run additional WARP-only benchmark cycles.

The required qualification is a local run on the actual Radeon adapter with strict evidence: the selected adapter must identify as the Radeon rather than Microsoft Basic Render Driver/WARP; the runtime log must prove nonzero GPU-layer placement; the pinned Qwen3.5-0.8B Q4_K_M model must load and generate; generated token IDs must match the CPU reference for the same short and long prompts; and prefill/decode must be measured against CPU using the same context, output count and repetition method. A fallback-to-CPU run is a reliability check, not a GPU performance result.

Only if the physical Radeon path is correct and materially faster is it worth adapting the complete graph/backend path into NEW_1. If the GPU cannot run the model correctly or fails to beat CPU after layer-placement tuning, close this hardware route rather than replacing it with another per-projection offload experiment.


## Strict GPU qualification mode

The packaged bridge supports `--require-gpu` for physical-device qualification. It requires a non-empty adapter-name filter (the default is `Radeon`), rejects WARP/software adapter filters and CPU-only layer placement, and does not attempt the normal CPU fallback if D3D11 startup fails. The server exits with the D3D11 startup log instead. Without this flag, the normal reliability behavior remains unchanged: a failed D3D11 startup retries once on CPU and reports `runtime_mode: cpu-fallback` from `/health`.

Use `--require-gpu --gpu-device Radeon` during R7 M460 qualification so a CPU fallback cannot be mistaken for a GPU result. This proves that the D3D11 server started with the Radeon adapter filter; the model log must still be checked for actual nonzero GPU-layer placement before accepting a performance measurement.


## Confirmed model-layer offload

The bridge requests llama.cpp log verbosity 3 (info) and parses the pinned backend's model-loader record `offloaded X/Y layers to GPU`. In strict `--require-gpu` mode, a healthy HTTP endpoint is not sufficient: startup is rejected unless the log confirms at least one offloaded model layer. The `/health` response reports `gpu_layers_offloaded` and `gpu_layers_total` when the model loader reports them. This is a stronger qualification check than merely observing `runtime_mode: d3d11`; actual device identity and performance still require the physical-device run.


## Strict offload check validated

The `--require-gpu` path now verifies more than process startup. On startup it reads the pinned llama.cpp model-loader summary `offloaded X/Y layers to GPU`, and refuses to report a successful strict GPU launch if the offloaded count is zero or the record is absent. The HTTP `/health` response includes `gpu_layers_offloaded` and `gpu_layers_total` when available. The log format is pinned to [the selected D3D11 backend source](https://github.com/koza-coder/llama.cpp-directx11/blob/5c7087e4484287aa795db6ad51e0ce90eb59331a/src/llama-model.cpp#L2183).

Focused Windows test workflow [52064371784](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064371784) passed 18/18 in 2.665 seconds, including parser and zero-offload rejection. Physical Radeon execution remains untested. A positive reported layer count is a necessary qualification signal, not proof of throughput or correctness.


## One-click strict Radeon launcher

D3D11 packages now include `bin/START-RADEON-D3D11.cmd`. Double-clicking prompts for the GGUF model path and starts the packaged server with `--gpu-device Radeon --gpu-layers auto --require-gpu`; passing the model path as the first argument skips the prompt. The launcher fails instead of falling back to CPU, and the server prints its active backend and confirmed offloaded/total layer count in the console. The `/health` endpoint provides the same telemetry. The package builder includes the launcher in the manifest and ZIP, with builder tests verifying the strict flags and archive contents.


## One-click Radeon package verification

The Windows package builder now includes a double-click launcher at `bin/START-RADEON-D3D11.cmd`. It prompts for a GGUF file, starts the packaged full-graph llama.cpp runtime with Radeon-only strict selection and fails instead of CPU fallback. The console and `/health` endpoint report confirmed model layer placement. The launcher is covered by manifest and ZIP tests.

Windows workflow [52064569507](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064569507) passed 18 bridge tests and 4 package-builder tests. This confirms package structure and bridge logic, not physical hardware. A ready-to-run Windows ZIP still needs to be assembled and tested on the Radeon R7 M460.


## Portable D3D11 artifact build

The repository includes a dedicated, opt-in [Windows packaging workflow](../.github/workflows/package-d3d11-runtime.yml). It runs the focused bridge/package tests, assembles the pinned v0.8.3 D3D11 runtime with the generated strict Radeon launcher, hashes the finished ZIP and uploads it as a short-lived Actions artifact. The workflow is gated by the `[d3d11-package]` commit marker (or manual dispatch) and does not run model benchmarks or use WARP as evidence.


## Runtime DLL packaging correction

The first artifact from run [52064703869](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064703869) was rejected before delivery. PE import inspection showed the 16 KB `llama-server.exe` imports `libllama-server-impl.dll`, while the first package included only the executable and shader cache. The maintainer's [v0.8.3 release notes](https://github.com/koza-coder/llama.cpp-directx11/releases/tag/v0.8.3) also explicitly describe the release ZIP as containing its own executables and DLLs. The packager now requires the companion DLL directory, copies every DLL beside the server into the package and manifest, requires `libllama-server-impl.dll`, verifies DLL hashes, and executes packaged `llama-server.exe --version` as a dependency-loader smoke test. The first artifact is not a valid runtime and must not be used.


## DLL-complete portable runtime — build and package verification passed (27 December 2026 UTC)

The corrected package workflow [52065023961](https://github.com/ThoroughSmile/NEW_1/actions/runs/52065023961) completed successfully from source commit [df6e416](https://github.com/ThoroughSmile/NEW_1/commit/df6e416f00d472c3668965a472b62a0f7abe4be2). The Windows job passed the focused bridge tests (18/18) and package-builder tests (4/4), assembled the package from pinned D3D11 release v0.8.3, verified the executable and companion DLL hashes, and successfully ran the packaged `llama-server.exe --version` dependency-loader smoke test.

The final portable ZIP contains the launcher, server executable, all 11 release DLLs, the shader cache and runtime manifest. Manifest verification matched **all 2,644 files** with no size or SHA-256 mismatches. An additional PE import-table audit over all 13 EXE/DLL files found no unresolved non-system DLL dependencies in the package. The original package artifact from run [52064703869](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064703869) remains rejected; only the corrected artifact below is valid.

- GitHub Actions artifact: [NEW1-Radeon-D3D11-runtime-v0.8.3](https://github.com/ThoroughSmile/NEW_1/actions/runs/52065023961) (artifact ID `17958385537`, 31,346,344 bytes, expires 10 January 2027 UTC).
- Portable runtime ZIP SHA-256: `c94db289ebcf3eb47468d36f1fd764247150d4e927ffba3e61ad22a3582d9c7f`.
- The runtime is a pinned upstream llama.cpp full-graph D3D11 backend. Its entrypoint is `bin/START-RADEON-D3D11.cmd`.

This closes package assembly and static/load-time dependency checks only. The physical Radeon R7 M460 has not been exercised. The acceptance gate remains: server startup on the real Radeon, positive `gpu_layers_offloaded` from `/health`, exact generated output match against CPU, then matched prefill/decode measurements. No D3D11 performance claim is made before those results.


## Strict physical-adapter identity (27 December 2026)

Strict `--require-gpu` qualification now requires the D3D11 backend's own startup banner, not only a positive layer-offload count. The bridge parses the pinned backend's `D3D11n = <adapter> | Direct3D 11 | driver <version> | feature level <hex>` line, verifies that the reported adapter name matches the requested filter, rejects WARP/software descriptions, and requires feature level 11_0 or newer. The `/health` endpoint and startup console report the backend device name, adapter description, driver version, feature level and offloaded/total layer count. The packaged launcher filters specifically for `Radeon R7 M460`, rather than accepting any Radeon adapter.

The format is grounded in the pinned upstream D3D11 implementation at [ggml-d3d11.cpp](https://github.com/koza-coder/llama.cpp-directx11/blob/5c7087e4484287aa795db6ad51e0ce90eb59331a/ggml/src/ggml-d3d11/ggml-d3d11.cpp#L6063). This proves which adapter the backend initialized; it does not prove that inference is correct or faster. The physical model-output and throughput test remains outstanding.


## Corrected portable package and validation (27 December 2026)

The strict adapter-identification change passed [21/21 bridge tests](https://github.com/ThoroughSmile/NEW_1/actions/runs/52077035418). The package workflow [52077035361](https://github.com/ThoroughSmile/NEW_1/actions/runs/52077035361) passed 21/21 bridge tests and 4/4 package-builder tests, built the Python bridge with PyInstaller, assembled the DLL-complete upstream D3D11 v0.8.3 package and uploaded the portable artifact.

Artifact [17962589193](https://github.com/ThoroughSmile/NEW_1/actions/runs/52077035361/artifacts/17962589193) contains 31,349,696 bytes and expires 10 January 2027 UTC. The embedded ZIP SHA-256 is `d9362d66314b274f143c9896abd9a8fd831a013a7ad8a030b49cb3e6a2ae518d`. Its generated launcher requests the exact `Radeon R7 M460` adapter and strict no-fallback mode.

This remains package and startup-gate validation only. Do not report GPU acceleration as complete until the physical R7 M460 reports its adapter/driver/feature level and positive layer offload, produces the same generated token IDs as CPU for the protected Q4_K_M model, and completes matched prefill/decode measurements.


## Exact-token hardware comparison and legacy-runner exclusion (27 December 2026)

The pinned D3D11 llama-server supports a direct token-ID correctness path without a custom executable: `POST /tokenize` returns integer token IDs; `POST /completion` accepts those IDs as its `prompt` array; setting `return_tokens: true` returns the generated integer token IDs in the non-OpenAI completion response. This behavior is covered in the pinned upstream [completion API tests](https://github.com/koza-coder/llama.cpp-directx11/blob/5c7087e4484287aa795db6ad51e0ce90eb59331a/tools/server/tests/unit/test_completion.py#L331) and implemented in [server-context.cpp](https://github.com/koza-coder/llama.cpp-directx11/blob/5c7087e4484287aa795db6ad51e0ce90eb59331a/tools/server/server-context.cpp#L2631). The target qualification can therefore tokenize each fixed short/long prompt once, send the same integer arrays to CPU and D3D11, and compare the returned generated-ID arrays exactly. Text equality alone is not sufficient.

The existing `tools/run_d3d11_cpu_comparison.ps1` / `d3d11-vs-cpu.yml` is a legacy hosted smoke comparison, **not** the target-device acceptance test: it downloads model SHA-256 `2c49cd8cb9c15a451dd6087b8ae9676f1fc2556501bb0717cc1ba3fcae413c27` instead of the protected `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, explicitly enables WARP enumeration, may select a different physical adapter, and reports llama-bench throughput without exact generated-token comparison. Do not use its output as evidence for the Radeon R7 M460 or for NEW_1's parity gate.

The valid physical test remains: protected model SHA-256, exact adapter banner and driver/feature-level capture, positive layer-offload count, same prompt token arrays, exact generated token-ID match, then matched short/long prefill and decode timing. No hosted runner or WARP result substitutes for that evidence.
