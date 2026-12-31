# Native Q4 CPU runtime

Native Q4 is the only NEW_1 production execution engine. It uses the pinned `qwen35-cpu` source revision `940cb16c11ac15ccf7eda855ae82a24d7cdacf67` and the H128/Q4-G32-DOT4 checkpoint from `danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4`, revision `cf942cf357deac8ae012b5936edf9c25e007c0ee`.

The Native Q4 checkpoint SHA-256 is `6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a`. The supported Qwen3.5 0.8B GGUF SHA-256 is `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`.

Both the HTTP server and daemon require explicit Native Q4 model-directory and weight arguments. The daemon refuses to start without them. Workspace rejects a package that declares `fallback_engine` or `fallback_arguments`, validates the exact GGUF profile, and launches only the package's declared native command. A mismatch stops loading and reports an error. No alternate runtime is started.

## llama.cpp reference

Pinned llama.cpp revision `d0a75b311e636c2aee571ba7ef0b555a60370523` is retained only for an explicitly selected CPU benchmark baseline. It is not linked into `inference_core` or `inference_daemon`, is not a default build dependency, and is not included in runtime packages. Reference benchmarks require a separate build directory with `INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS=ON`, `INFERENCE_BUILD_RUNTIME=OFF`, and `INFERENCE_ENABLE_NATIVE_Q4_BACKEND=OFF`.

## Existing matched results

Earlier hosted Windows AVX2 reference comparisons on other CPUs measured Native Q4 decode at approximately 148–155% of pinned llama.cpp, with prefill near parity. These results establish performance on those tested hosts, not a guarantee for the target i7-8550U.

The previous Workspace local comparison cannot be accepted as a Native Q4 result because the old package allowed automatic llama.cpp fallback and did not clearly record the executing backend. Treat those local numbers as unverified and do not rerun the full historical test matrix. Retain valid kernel-correctness and matched benchmark history.

## Build integrity

The current GitHub `main` tree is missing `src/model/qwen35_weights.cpp` even though CMake requires it. A clean runtime build cannot be certified until this pre-existing source-tree omission is repaired.

GPU acceleration remains deferred until Native Q4 CPU is qualified.
