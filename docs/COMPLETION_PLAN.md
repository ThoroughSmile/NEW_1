# First usable release: completion gates

This document is the authoritative checklist for the first usable engine release. Work is complete only when every required gate below is verified. Implementing code or adding a test does not count as passing that test.

## Fixed first-release scope

- One supported model family and size: Qwen3.5 0.8B text generation.
- Model format: GGUF, with the quantization types actually supported by the current decoder.
- Execution: CPU only for model inference, with a four-thread maximum for the first-release low-power laptop target. The Vulkan F32 backend remains diagnostic and is not connected to the Qwen graph.
- Context ceiling: 4096 tokens.
- Interface: local loopback OpenAI-compatible `/v1/chat/completions`, with streaming.
- Target package: Windows x64 first; Linux CPU build remains a CI target.
- Integration target: AI Workspace Settings → Runtime → Manage Inference.

No CUDA, Metal, multi-GPU, heterogeneous scheduling, 4B support, embeddings, vision, or speculative kernel tuning is required to meet this first-release scope.

## Implemented in source (not equivalent to validated)

- GGUF metadata and tensor loading, tensor schema and Qwen3.5 configuration checks.
- CPU block dequantization and Qwen3.5 weight access.
- Byte-level tokenizer, stop-token handling, and multi-message chat formatting.
- Qwen3.5 recurrent and full-attention layer steps with persistent per-request state.
- CPU per-token model execution, sampling, command-line generation, and a persistent native daemon.
- Loopback HTTP bridge with OpenAI-compatible model listing, non-streaming responses, SSE streaming, and usage reporting.
- CPU F32 kernels and separate Vulkan F32 diagnostics, including resident weights, tensor pooling, and timestamps.
- AI Workspace integration source: Manage Inference UI, manifest/hash-verified package import, persistent provider selection, shared GGUF inventory, provider-specific load/unload and streaming adapters, and native option limits.
- Workspace tests for native package validation, provider selection, model-load routing, and unsupported-option filtering.

The integration code has passed the Workspace backend suite and frontend build on both Windows and Ubuntu. That is not yet a live native-runtime test: the engine package has not been built or run.

## Required release gates

### Gate 1 — Reproducible build and tests
- [x] CMake configure/build succeeds on Windows x64 in CPU-only mode (latest full-model CI run).
- [x] CMake configure/build succeeds on Linux in CPU-only mode (latest full-model CI run).
- [x] All 18 CTest tests pass on both platforms (latest full-model CI run).
- [ ] A Vulkan-enabled build compiles the shader and passes its conditional correctness tests on a real Vulkan-capable runner. This is a separate backend gate, not a prerequisite for CPU model inference.
- [ ] CI failures are actionable and include logs; a job that fails before running steps is not evidence of a source failure or a pass.
- [x] GitHub Actions runner allocation is operational: the latest Windows and Linux full-model jobs completed configure, Release build, CTest, and Qwen3.5 model generation successfully.

### Gate 2 — Real-model correctness
- [x] Load the exact Qwen3.5 0.8B GGUF target in Windows and Linux Release CI; verify its SHA-256, enumerate tensor quantization types, and complete deterministic generation.
- [ ] Compare decoded tensor blocks with an independent reference for every target quantization type.
- [ ] Compare prompt token IDs and per-layer/intermediate values or final logits against a trusted reference runtime on fixed prompts.
- [ ] Specifically validate Gated DeltaNet log-A decay, recurrent state updates, attention/RoPE, normalization, output projection, and stop-token behavior.
- [ ] Compare deterministic greedy and seeded-sampling generations on fixed prompts. Record mismatches rather than treating plausible-looking text as proof.

### Gate 3 — Daemon and HTTP contract
- [x] Verify one model load, sequential greedy and sampled non-streaming HTTP requests, and a sampled SSE response using the real Qwen model on Windows and Linux.
- [ ] Verify cancellation/connection-loss behavior, daemon crash/restart, graceful shutdown, and stream disconnection recovery.
- [ ] Verify Workspace request fields and generation options are either honored or explicitly reported unsupported.
- [x] Record prompt/completion token counts, CLI decode speed, and real-model SSE time-to-first-token plus end-to-end request time.
- [ ] Add an independent steady-state decode measurement for the HTTP path and compare request timing against the CLI reference.
- [ ] Test invalid input, oversized bodies, malformed protocol frames, daemon crash/restart, and port conflicts.

### Gate 4 — Portable Windows package
- [x] Add a reproducible package assembler and Windows/Linux package workflow.
- [ ] Run the workflow successfully and publish a tested Windows x64 CPU package containing `inference_daemon.exe`, the self-contained `inference_server.exe`, package instructions, version metadata, and a SHA-256 manifest. The generator CLI is built separately and is not required by the Workspace-managed server.
- [ ] Verify the package on a clean Windows environment without relying on a developer build tree.
- [ ] Add an installable artifact/release with a documented upgrade and rollback path.

### Gate 5 — Workspace integration
The implementation is in the application source and its backend/frontend CI tests pass on Windows and Ubuntu. These release checks remain open until a real packaged native executable is imported and run:
- [x] Add Settings → Runtime → Manage Inference.
- [x] Allow importing/selecting the native engine without removing or altering the existing llama.cpp runtime.
- [x] Keep llama.cpp as the default until the native engine is explicitly selected.
- [x] Route model inventory, load/unload, chat streaming, usage metrics, and shutdown through the selected runtime.
- [x] Reuse the existing GGUF model folder and refuse provider changes while either managed runtime is running.
- [ ] Import a real Windows package, load the target GGUF, stream a response, unload it, and verify restart/ownership recovery on a clean install.
- [ ] Pass the existing Workspace chat, cancellation, and basic settings tests with each live runtime.

### Gate 6 — Matched performance evaluation
- [ ] Benchmark the same GGUF, prompt/context depth, output count, quantization, four-thread AVX2 build, and hardware against the pinned llama.cpp CPU baseline.
- [ ] Record model load time, prompt processing rate, time to first token, steady decode tokens/sec, end-to-end latency, memory use, and variance for both runtimes.
- [ ] Keep the native engine selectable as experimental until correctness is established; performance improvements are not assumed.
- [ ] Only implement optimizations that address a measured bottleneck and preserve correctness.

## Separate follow-on work (not first-release blockers)

- Connect Vulkan operations to the actual Qwen model graph and validate on physical hardware.
- Build a measured CPU/GPU operation planner and cooperative partitioning.
- Add quantized GPU kernels, SIMD variants, and kernel fusion.
- Add larger Qwen sizes, CUDA, Metal, and broader model families.
- Optimize prefill and decode after the matched baseline is available.

## Release definition of done

A clean Windows installation can install or select the native runtime in Workspace, load a supported Qwen3.5 0.8B GGUF, and generate correct streamed responses. The same model path passes fixed reference-correctness checks, all required tests pass, failures are diagnosable, and matched benchmark data is published. No claim that it beats llama.cpp is made unless the measured results support it.
