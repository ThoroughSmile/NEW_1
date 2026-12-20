# Development roadmap

The fixed first-model scope, gate order and release acceptance criteria are maintained in [COMPLETION_PLAN.md](COMPLETION_PLAN.md). That plan is authoritative for execution; this file retains the longer-term architecture roadmap.

## Stage 0 — foundation
- [x] Standalone repository separate from application/MCP projects.
- [x] CPU/GPU-first architecture and backend contracts.
- [x] Portable CPU reference matrix multiplication.
- [x] Exact-match measured cost profiles.

## Stage 1 — CPU and device baseline
- [x] CPU backend discovery and vendor/architecture reporting.
- [x] Runtime CPU feature detection.
- [x] Portable cache-blocked CPU F32 kernel.
- [x] Runtime-dispatched AVX2 and AVX2+FMA CPU F32 kernels.
- [x] Parallel row execution for sufficiently large F32 workloads.
- [x] CPU microbenchmark for prefill-like and decode-like shapes.
- [x] Vulkan loader/device/compute-queue/memory-budget discovery.
- [x] Device capability probe.
- [ ] Benchmark persistence with hardware/build metadata.

## Stage 2 — Vulkan compute backend
- [x] Baseline F32 matrix shader and optional SPIR-V build.
- [x] Persistent Vulkan context, pipeline and compute queue implementation.
- [x] Device/staging buffer allocation and host cache maintenance implementation.
- [x] Upload, compute dispatch, readback and explicit synchronization implementation.
- [x] Conditional CPU-reference comparison test added.
- [ ] Verify shader compilation and the end-to-end test on a real Vulkan device.
- [x] Reuse device buffers and staging allocations across repeated calls.
- [x] CPU-versus-GPU diagnostic benchmark for Qwen-sized projection shapes.
- [x] Explicit resident-RHS upload path for fixed model weights and changing activations.
- [x] Steady-state benchmark separates one-time weight upload from per-operation activation upload.
- [x] Add sequential F32 Vulkan matrix-operation chaining with intermediate activations kept resident and only the final result downloaded.
- [x] Move uploaded activations and generated outputs into the shared aligned tensor pool; retire prior internal activation slots after each completed operation.
- [x] Add independently addressable resident F32 weight slots with handle-based selection and explicit release.
- [x] Suballocate persistent F32 tensors from a shared aligned Vulkan buffer; retain shape metadata, coalesce released ranges, and grow with optional memory-budget headroom checks.
- [x] Add optional Vulkan timestamp queries to isolate device execution from host submit-to-fence time.
- [x] Add an 8×8 shared-memory-tiled F32 matrix kernel with reduction-tail handling.
- [ ] Add vectorized matrix kernels and compare kernel variants on physical GPUs.

Exit condition: real Vulkan compute passes correctness tests on physical hardware and timings are captured separately for allocation, upload (including host staging), device execution where timestamps are supported, host dispatch/fence completion, and readback.

## Stage 3 — graph and model ingestion
- [ ] Tensor metadata and storage abstractions.
- [ ] Engine-owned graph IR and graph executor.
- [ ] GGUF parser and tensor catalog.
- [ ] Safetensors reader for source-weight validation.
- [ ] Tokenizer and chat-template support.
- [ ] Elementary graph operations.

## Stage 4 — Qwen3.5 0.8B text inference
- [ ] Implement hybrid architecture operations.
- [ ] Implement Gated DeltaNet recurrent state and execution.
- [ ] Implement gated attention and RoPE.
- [ ] Implement FFN, embeddings, and output projection.
- [ ] Validate logits and deterministic generation.
- [ ] Support the existing Q4_K_M benchmark quantization.

## Stage 5 — measured heterogeneous planner
- [ ] Benchmark exact operation shapes per device.
- [ ] Add graph-level candidate placement and persistent residency.
- [ ] Add memory budgeting and transfer/synchronization accounting.
- [ ] Add operation tiling and cooperative CPU/GPU execution.
- [ ] Include partition merge costs.
- [ ] Replan separately for prefill and decode.

## Stage 6 — optimization and expansion
- [ ] Additional x86 SIMD and ARM NEON/SVE kernels.
- [ ] Quantized CPU matrix kernels.
- [ ] Optimized Vulkan kernels and fusion.
- [ ] CUDA backend.
- [ ] Metal backend.
- [ ] Qwen3.5 4B validation and benchmarking.

## Stage 7 — product integration
- [ ] Define a versioned local engine protocol.
- [ ] Add cancellation, streaming, model lifecycle, and telemetry.
- [ ] Test the standalone engine under load.
- [ ] Integrate into AI Workspace only after standalone acceptance gates pass.

The application is not a development dependency and is not modified during early engine development.
