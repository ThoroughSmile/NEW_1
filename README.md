# NEW_1 — Native Q4 inference engine

NEW_1 is an independent CPU inference engine for Qwen3.5 0.8B. Production inference runs only through the pinned Qwen3.5 H128/Q4-G32-DOT4 Native Q4 implementation. llama.cpp is not a runtime backend, fallback, server, or packaged dependency.

## Runtime contract

The production daemon requires both Native Q4 model-directory and weight-file arguments. The Workspace manifest identifies the runtime as `new1-native-q4-cpu`, validates the exact supported GGUF profile and native asset checksums, and contains no fallback declaration. Any mismatch is a hard load failure. No alternate backend is attempted.

The standard Windows build initializes only the pinned `third_party/qwen35-cpu` source and builds Native Q4. llama.cpp is kept as an optional, separately configured CPU reference benchmark; it is excluded from runtime packages and standard build directories.

## Build and test

```powershell
.\tools\build_windows_runtime.ps1 -Version 0.1.0-preview.17 -Jobs 4
python .\tools\run_local_tests.py
```

The optional CMake option `INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS=ON` is for explicit baseline builds only and must use a separate build directory with `INFERENCE_BUILD_RUNTIME=OFF` and `INFERENCE_ENABLE_NATIVE_Q4_BACKEND=OFF`.

## Performance comparisons

llama.cpp may be selected explicitly as a CPU reference for matched prompt-token comparisons. It is never started by NEW_1, loaded after a Native Q4 error, or included in runtime ZIPs.
