# 2026-12-31 — Native Q4-only runtime enforcement

## Required execution contract

NEW_1 has exactly one production inference implementation: its own Native Q4 CPU engine. The daemon accepts only the mandatory Native Q4 model directory and weights. There is no llama.cpp server bridge, no llama.cpp model route, no model-mismatch retry, and no alternate CPU fallback. Production CMake requires Native Q4 and prevents a runtime build from enabling the separate llama.cpp reference-benchmark option.

The pinned llama.cpp source is retained only for explicit comparison benchmarks in a separate build configuration. It is not linked into `inference_core`, the daemon, or the runtime package. The reference benchmark configuration cannot be combined with a production runtime build.

## Corrective changes in this commit

- Restored `src/model/qwen35_weights.cpp`, which CMake requires. Removed its upstream ggml CPU-matmul delegation so that the restored weight store uses NEW_1's own CPU kernels and native quantization/dequantization paths.
- Deleted the old `bin/inference_server.exe` and `bin/inference_daemon.exe` from the repository. Their hashes matched the executables from the previous dual-route build; retaining them would have left a runnable path to the old fallback-capable code.
- Updated the root manifests to mark the repository checkout as source-only and requiring a native rebuild. The old executable entries are removed. A checkout ZIP is not a runnable/importable runtime package until the Windows build script produces fresh executables.
- Kept all changes confined to NEW_1. UNIFIED_APP was not changed.

## Verification and remaining build step

The restored C++ source passed a local C++20 syntax-only compile with the ggml CPU delegation removed. The production source and CMake configuration contain no NEW_1 llama.cpp execution path. The old pre-cleanup Windows executables are no longer in the repository tree.

A fresh Windows Release build and packaged startup/generation check have **not** been completed here. The Windows build script is `tools/build_windows_runtime.ps1`; it builds with Native Q4 enabled and llama.cpp reference benchmarks disabled, runs the targeted correctness/package checks, and generates a new package manifest from the freshly built binaries. Until that build and its package verification succeed, do not import or benchmark a NEW_1 runtime.

No performance benchmark was run in this correction. Previously supplied 21.78 and 22.09 tok/s readings remain backend-unverified and must not be recorded as Native Q4 results.

GPU work remains deferred.
