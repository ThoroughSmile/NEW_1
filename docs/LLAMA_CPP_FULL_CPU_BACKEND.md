# Pinned llama.cpp CPU runtime (default NEW_1 engine)

## Runtime selection

The normal NEW_1 CPU inference path is the complete upstream llama.cpp runtime at pinned submodule commit:

`d0a75b311e636c2aee571ba7ef0b555a60370523`

This is not a selected-kernel transplant. NEW_1 links the upstream `llama` target and uses its model loader, quantized tensor handling, CPU repacking/dispatch, graph executor, recurrent and attention state handling, CPU thread pool, and decode APIs. The default command-line generator and persistent daemon both use this runtime.

NEW_1 remains responsible for GGUF metadata validation and the Qwen3.5 prompt/chat formatting layer. Prompt tokens are passed as token IDs to llama.cpp. The daemon's sampling interface and streaming protocol remain unchanged.

The old NEW_1-native recurrent/attention/quantized executor is retained for legacy correctness tests and the optional experimental MTP path; it is not used by normal CPU generation. GPU work remains disabled for this CPU parity milestone.

## Clean checkout and build

From a fresh clone, initialize the pinned source and verify the submodule revision:

```powershell
git submodule update --init --recursive
git -C third_party/llama.cpp rev-parse HEAD
```

The expected revision is `d0a75b311e636c2aee571ba7ef0b555a60370523`.

Build the standard NEW_1 CPU executables:

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON -DINFERENCE_ENABLE_VULKAN=OFF -DINFERENCE_BUILD_TESTS=ON -DINFERENCE_BUILD_RUNTIME=ON -DINFERENCE_BUILD_BENCHMARKS=OFF
cmake --build build --config Release --parallel 4 --target inference_generate inference_daemon
ctest --test-dir build -C Release --output-on-failure
```

The command-line generator uses the same upstream C API as the matched benchmark: four CPU threads, a 4096-token context, a 2048-token logical batch, a 512-token micro-batch, and one output-logit row per forward call. The normal CPU path explicitly sets `n_gpu_layers=0`.

## Matched parity acceptance

The authoritative comparison is `.github/workflows/custom-cpu-vs-llama.yml`. It:
- verifies the Qwen3.5 0.8B Q4_K_M GGUF SHA-256;
- captures prompt token IDs from NEW_1's Qwen3.5 formatter and passes those exact IDs to the reference;
- runs short and long prompts, four CPU threads, 32 decode forward calls, one warmup, and five timed repetitions;
- compares prompt prefill and single-token decode independently.

The result must show the NEW_1 adapter path selecting `pinned-llama.cpp` and must report all four phases. Do not infer parity from operator tests, source similarity, or the fact that the pinned runtime is linked. Only this matched end-to-end comparison establishes parity.

## Packaging

The standard CPU package's `inference_daemon` is linked to the pinned llama.cpp CPU runtime. The package manifest retains the existing `engine` identifier for importer compatibility and adds `cpu_engine: llama.cpp` plus `cpu_engine_revision` to identify the actual execution core. The optional separately packaged `llama-server` route remains an alternative server frontend, not the primary CPU engine.


## Latest measured CPU parity result

The pinned CPU integration passed the authoritative matched workflow [52243353785](https://github.com/ThoroughSmile/NEW_1/actions/runs/52243353785) on implementation commit `d053da7218e891b6994eb193c6f2a3a64a1de0d8`.

| Phase | Prompt tokens | NEW_1 | llama.cpp | Relative |
|---|---:|---:|---:|---:|
| Short prefill | 140 | 171.95 tok/s | 169.66 tok/s | **101.3%** |
| Long prefill | 1,036 | 174.79 tok/s | 173.85 tok/s | **100.5%** |
| Short decode | 140 | 44.81 tok/s | 43.94 tok/s | **102.0%** |
| Long decode | 1,036 | 41.20 tok/s | 40.73 tok/s | **101.1%** |

The four-phase geometric mean is **101.26%**, with all phases at or above parity. The Windows Release build and all five focused correctness suites passed; the protected model SHA and pinned runtime identity were verified. This is hosted-runner parity evidence, not a prediction of absolute throughput on a different CPU. Treat the small margins as parity rather than a material speedup. The archived raw logs and prompt IDs are available as [artifact 18029996057](https://github.com/ThoroughSmile/NEW_1/actions/runs/52243353785).



## Optional native Q4 CPU engine

The complete llama.cpp CPU runtime remains the normal/default backend and
fallback. An explicitly selected native Qwen3.5 H128/Q4-G32-DOT4 backend is
also available when built with `INFERENCE_ENABLE_NATIVE_Q4_BACKEND=ON`.
It uses source revision `940cb16c11ac15ccf7eda855ae82a24d7cdacf67` and a separate calibrated model file;
it does not replace or modify llama.cpp. See
[Native Q4 CPU backend](NATIVE_Q4_CPU_BACKEND.md) for source/model pins,
quantization-quality evidence and the four-phase 150% acceptance gate.
