# Development roadmap

## Stage 0 — foundation
- [x] Separate repository from the application and MCP projects.
- [x] Record CPU/GPU-first architecture.
- [x] Define device and kernel request interfaces.
- [x] Add CPU reference matrix multiplication.
- [x] Add exact-match measured cost profiles.
- [x] Add Windows/Linux build-and-test CI.

## Stage 1 — benchmark laboratory
- [ ] CPU capability detection and runtime-dispatched kernel baseline.
- [ ] Workload generator for prefill-like and decode-like matrix shapes.
- [ ] Reproducible timing harness with warm-up and statistical summaries.
- [ ] CPU memory-bandwidth and quantized dot-product microbenchmarks.
- [ ] GPU capability and memory survey executable.

Exit condition: stable baseline reports from at least one CPU and one GPU configuration.

## Stage 2 — Vulkan backend
- [ ] Vulkan instance/device discovery.
- [ ] Capability negotiation and memory heap reporting.
- [ ] Device buffer allocator and residency tracking.
- [ ] Upload/download and synchronization tests.
- [ ] First F32 matrix multiplication shader.
- [ ] Differential correctness and dispatch/transfer microbenchmarks.

Exit condition: a real Vulkan compute kernel runs and passes tests on supported hardware. Device detection alone does not count.

## Stage 3 — graph and model ingestion
- [ ] Tensor metadata and storage abstractions.
- [ ] Engine-owned graph IR and graph executor.
- [ ] GGUF parser and tensor catalog.
- [ ] Safetensors reader for source-weight validation.
- [ ] Tokenizer and chat-template support.
- [ ] Elementary graph operations.

Exit condition: model tensors load and graph operations match reference calculations.

## Stage 4 — Qwen3.5 0.8B text inference
- [ ] Implement hybrid architecture operations.
- [ ] Implement Gated DeltaNet state and execution.
- [ ] Implement gated attention and RoPE.
- [ ] Implement FFN, embeddings, and output projection.
- [ ] Validate logits and deterministic generation.
- [ ] Support the existing Q4_K_M benchmark quantization.

Exit condition: correct, repeatable text generation without an external inference runtime.

## Stage 5 — measured heterogeneous planner
- [ ] Benchmark exact operation shapes per device.
- [ ] Add graph-level candidate placement.
- [ ] Add persistent tensor residency and memory budgeting.
- [ ] Add operation tiling and cooperative execution.
- [ ] Include synchronization and merge costs.
- [ ] Replan separately for prefill and decode.

Exit condition: at least one heterogeneous plan beats the best single-device plan end-to-end and passes correctness tests.

## Stage 6 — optimization and expansion
- [ ] AVX2 and additional x86 kernel variants.
- [ ] ARM NEON and later SVE variants.
- [ ] Quantized CPU matrix kernels.
- [ ] Specialized Vulkan kernels and fusion.
- [ ] CUDA backend.
- [ ] Metal backend.
- [ ] Qwen3.5 4B validation and benchmarking.

Exit condition: repeatable head-to-head improvement against llama.cpp on declared configurations.

## Stage 7 — product integration
- [ ] Define a versioned local engine protocol.
- [ ] Add cancellation, streaming, model lifecycle, and telemetry.
- [ ] Test the standalone engine under load.
- [ ] Integrate into AI Workspace only after standalone acceptance gates pass.

Early engine development does not depend on or modify the application.
