# Development roadmap

## Stage 0 — foundation
- [x] Standalone repository separate from application/MCP projects.
- [x] CPU/GPU-first architecture and backend contracts.
- [x] Portable CPU reference matrix multiplication.
- [x] Exact-match measured cost profiles.
- [x] Windows/Linux build-and-test workflow.

## Stage 1 — benchmark laboratory
- [x] CPU backend discovery and implemented-kernel reporting.
- [x] Repeatable F32 matrix microbenchmark for prefill-like and decode-like shapes.
- [x] Optional Vulkan SDK detection without making Vulkan mandatory for CPU builds.
- [x] Vulkan loader/device/compute-queue/memory-budget discovery.
- [x] Device capability probe executable.
- [ ] Runtime CPU feature detection and SIMD dispatch.
- [ ] Quantized CPU matrix microbenchmarks and memory-bandwidth measurement.
- [ ] Persist benchmark results with hardware/build metadata.

Exit condition: reproducible CPU baseline and Vulkan capability/transfer report from actual hardware.

## Stage 2 — Vulkan compute backend
- [ ] Vulkan instance/device discovery verified on physical hardware.
- [ ] Device buffer allocator and tensor-residency tracking.
- [ ] Upload/download/synchronization tests.
- [ ] First F32 matrix multiplication shader.
- [ ] Differential correctness and dispatch/transfer microbenchmarks.

Exit condition: a real Vulkan compute kernel runs and passes correctness tests. Device detection alone does not count.

## Stage 3 — graph and model ingestion
- [ ] Tensor metadata and storage abstractions.
- [ ] Engine-owned graph IR and graph executor.
- [ ] GGUF parser and tensor catalog.
- [ ] Safetensors reader for source-weight validation.
- [ ] Tokenizer and chat-template support.
- [ ] Elementary graph operations.

Exit condition: model tensors load and graph operations match reference calculations.

## Stage 4 — Qwen3.5 0.8B text inference
- [ ] Implement the hybrid architecture operations.
- [ ] Implement Gated DeltaNet recurrent state and execution.
- [ ] Implement gated attention and RoPE.
- [ ] Implement FFN, embeddings, and output projection.
- [ ] Validate logits and deterministic generation.
- [ ] Support the existing Q4_K_M benchmark quantization.

Exit condition: correct, repeatable text generation without an external inference runtime.

## Stage 5 — measured heterogeneous planner
- [ ] Benchmark exact operation shapes per device.
- [ ] Add graph-level candidate placement and persistent residency.
- [ ] Add memory budgeting and transfer/synchronization accounting.
- [ ] Add operation tiling and cooperative CPU/GPU execution.
- [ ] Include partition merge costs.
- [ ] Replan separately for prefill and decode.

Exit condition: a heterogeneous plan beats the best single-device plan end-to-end and passes correctness tests.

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

The application is not a development dependency and is not modified during early engine development.
