# First-Model Completion Plan

This document freezes the scope and exit criteria for the first usable release. Work should advance through these gates in order. Do not add speculative kernel optimizations while a gate is blocked.

## Fixed first target

- Model: Qwen3.5-0.8B, text-generation path only.
- Format: GGUF, initially Q4_K_M weights; implement the underlying tensor storage types actually present in the selected file.
- Initial operating profile: one loaded model, batch size 1, practical context target of 4K tokens, CPU execution first, then Vulkan acceleration.
- Explicitly out of scope for the first usable release: image/video input, MTP/speculative decoding, multi-user serving, tensor parallelism, and million-token context.

The 4K initial context is an engineering starting point, not a model limitation. It can be raised after memory use and correctness are measured.

## Gate 1 — model file ingestion

Completed in the initial parser/inspection milestone:

- [x] Read GGUF v2/v3 headers, scalar metadata, typed arrays, tensor descriptors, alignment and data offsets.
- [x] Apply bounded reads and checked dimension/offset/byte-size arithmetic; validate known storage layouts and overlapping tensor ranges. Unknown types remain explicit and prevent a full-validation result.
- [x] Add a standalone `inference_model_inspect` command that reports architecture settings, tokenizer counts/special IDs, tensor shapes, storage-type totals and validation status.
- [x] Add focused parser tests for metadata arrays, known type sizes, overflow, alignment, out-of-file ranges, overlaps and unknown types.

Remaining before Gate 1 exits:

- [ ] Run the inspector against the actual Qwen3.5-0.8B Q4_K_M file and confirm every tensor type used by that file is supported.
- [x] Decode tokenizer vocabulary/merges, apply Qwen3.5 byte-level BPE and Unicode-aware pre-tokenization, split control/user-defined special tokens, and validate optional BOS/EOS IDs and token types. Unit fixtures cover merges, Unicode, whitespace, contractions, special tokens and malformed UTF-8.
- [ ] Validate tokenizer output against reference token IDs and special-token behavior using the actual Qwen3.5-0.8B GGUF and a trusted tokenizer reference.
- [x] Extend the GGUF inspector to instantiate the Qwen3.5 config and tokenizer, then validate all required trunk tensors before declaring the file compatible.
- [ ] Load and implement the model's embedded chat template for the initial text-only messages API.
- [ ] Produce a complete, machine-readable manifest covering all model dimensions, tensor names/types/shapes, per-tensor byte sizes and tokenizer metadata.
- [ ] Validate and run the new in-memory tensor loader against the actual Qwen3.5-0.8B Q4_K_M file.
- [x] Add a strict 24-layer tensor-schema validator for all required embedding, hybrid attention/GDN, FFN and output tensors. It accepts supported fused/split projections, optional tied output weights, validates exact dimensions, and rejects storage types without CPU dequantizers. Synthetic tests cover both projection layouts and missing/wrong/unsupported tensors.
- [x] Parse and strictly validate the Qwen3.5-0.8B metadata profile: dimensions, attention geometry, RoPE sections, Gated DeltaNet dimensions and 3-recurrent/1-full-attention schedule.

Exit: load the target GGUF and validate every required tensor range and metadata field without invoking a third-party inference runtime.

## Gate 2 — deterministic CPU model execution

An in-memory GGUF tensor loader is implemented. It retains the parsed descriptors, loads only the tensor-data section under a configurable memory ceiling, exposes named tensor byte spans, and rejects unknown or unvalidated payload ranges. A focused loader test fixture covers offsets, limits and invalid descriptors.

Initial CPU storage-decoder work is implemented for F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and Q6_K. A bounded lazy F32 weight store now decodes/cache-loads named tensors on demand, supports embedding row lookup and batched linear projections using GGUF weight layout, and rejects unsupported types or memory-limit overruns. Focused deterministic block-layout and weight-layout fixtures are included.

- [ ] Compile and run the dequantization tests in the full project CI.
- [ ] Verify the exact storage types present in the selected Qwen3.5-0.8B Q4_K_M file and add decoders for any remaining required types.
- [ ] Implement the remaining required F32/F16/BF16 and quantized CPU primitives.
- [ ] Implement the Qwen3.5 text graph: embeddings, normalization, Gated DeltaNet, gated attention/RoPE, FFN, residuals and tied output projection.
- [ ] Implement prefill and single-token decode, including recurrent convolution and DeltaNet state.
- [ ] Implement tokenizer encode/decode and the model chat template.
- [ ] Compare intermediate tensors and logits against a trusted reference on fixed test inputs.
- [ ] Verify greedy token generation on a small, fixed prompt set.

Exit: the standalone engine loads the target GGUF and produces repeatable, reference-matching logits and sensible text without llama.cpp or another runtime.

## Gate 3 — usable standalone runtime

- [ ] Add model lifecycle, context allocation, generation limits, cancellation and clean shutdown.
- [ ] Add a command-line smoke-test client.
- [ ] Expose a versioned local service API with OpenAI-compatible model listing and streaming chat completions.
- [ ] Add health, model inventory, active-model, backend/device and performance diagnostics.
- [ ] Test malformed requests, interrupted streams, unload/reload, and repeated prompts.

Exit: a user can start the runtime, load the model and chat with it using the documented API, independently of the desktop application.

## Gate 4 — Vulkan and heterogeneous execution

- [ ] Verify the existing Vulkan backend builds, shader-compiles and passes correctness tests.
- [ ] Add the quantized kernels and graph operations required by the target; do not route the full model through F32 diagnostic matrix multiplication.
- [ ] Keep weights and recurrent/KV state resident where possible.
- [ ] Measure transfer, dispatch, device execution, synchronization and readback separately.
- [ ] Select CPU, GPU or split execution from measured operation costs; retain CPU fallback for unsupported shapes.
- [ ] Compare prefill and decode separately and validate on actual hardware.

Exit: the same model passes correctness checks on CPU and Vulkan, and the selected device plan is backed by repeatable measurements.

## Gate 5 — application integration

The application remains unchanged until Gates 1–4 pass. Then integrate through the existing AI engine section in Settings:

- [ ] Add **Manage Inference** to install/update/select the custom engine and start/stop it.
- [ ] Keep the existing llama.cpp runtime available as a fallback.
- [ ] Have the custom runtime implement the app's existing OpenAI-compatible chat/model interface.
- [ ] Route model inventory, streaming, cancellation and telemetry through the existing runtime adapter boundary.
- [ ] Verify switching engines and models does not lose conversations, settings or MCP behavior.

Exit: the user can select the custom engine in Settings and use it from the existing chat UI without changing unrelated app behavior.

## Gate 6 — performance release decision

- [ ] Benchmark the same Qwen3.5-0.8B GGUF, prompt set, context, output length and hardware against llama.cpp.
- [ ] Report model load time, prefill throughput, time-to-first-token, decode throughput, p50/p90 latency, peak RAM/VRAM and energy/power data when available.
- [ ] Keep CPU-only, Vulkan-only and heterogeneous results separate.
- [ ] Fix correctness or stability regressions before performance changes.
- [ ] Only claim superiority for the matched configurations where repeatable results demonstrate it.

Exit: correctness, stability and matched performance data support a release decision. If a configuration is slower than llama.cpp, report that honestly and optimize only the measured bottleneck.

## Working rules

1. One gate at a time; no skipping ahead to app integration.
2. No new kernel tuning while model ingestion or correctness is blocked.
3. Every feature lands with focused tests and a build/CI result. A commit is not considered verified merely because it was pushed.
4. Keep this plan updated with completed evidence, not optimistic status.
5. Preserve the app, MCP projects and AdventureBot until the standalone acceptance gates permit integration.
