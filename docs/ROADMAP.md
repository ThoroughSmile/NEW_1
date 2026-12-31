# Development roadmap

The first-release scope and mandatory acceptance criteria are defined in [COMPLETION_PLAN.md](COMPLETION_PLAN.md). That document is authoritative; this roadmap separates implemented code from validated functionality.

## Stage 0 — foundation

- [x] Standalone repository separate from the application and MCP projects.
- [x] C++20/CMake project and CPU/GPU backend boundaries.
- [x] Portable and runtime-dispatched CPU F32 matrix kernels.
- [x] CPU feature discovery and CPU microbenchmark.
- [x] Vulkan device discovery and diagnostic compute infrastructure.

## Stage 1 — model ingestion

- [x] GGUF metadata reader and tensor catalog.
- [x] Bounded tensor payload access and Qwen3.5 configuration validation.
- [x] CPU dequantization for the quantization formats currently implemented.
- [x] Qwen3.5 tensor schema and weight access.
- [x] Tokenizer, stop-token handling, and multi-message chat formatting.
- [ ] Validate the supported tensor quantizations and tokenizer against the exact release GGUF and an independent implementation.

## Stage 2 — first CPU model execution

- [x] Qwen3.5 recurrent layer step and recurrent state.
- [x] Qwen3.5 full-attention layer step and attention state.
- [x] Per-token CPU execution context and output projection.
- [x] Greedy and seeded top-k/top-p token sampling.
- [x] Text-generation CLI.
- [x] Persistent native inference daemon.
- [x] Loopback OpenAI-compatible HTTP server with SSE streaming.
- [ ] Build and run the complete target model on Windows and Linux.
- [ ] Compare fixed prompt token IDs, intermediate values/logits, and generated outputs with a trusted reference runtime.
- [ ] Verify daemon lifecycle, sequential sessions, streaming, and resource behavior on the target machine.

Exit condition: real Qwen3.5 0.8B GGUF loads and passes repeatable reference-correctness tests, then generates through the daemon and HTTP API.

## Stage 3 — runtime packaging and Workspace integration

- [x] Add reproducible Windows x64 and Linux CPU package assembly, manifest hashing, and artifact workflow.
- [ ] Execute the package workflow, verify the produced artifacts, and test on a clean machine.
- [x] Add Settings → Runtime → Manage Inference to import and select the native runtime (source + frontend/backend tests).
- [x] Preserve llama.cpp as the default and independently selectable runtime.
- [x] Route shared GGUF inventory, model load/unload, streaming chat, usage metrics, and process shutdown through the selected runtime.
- [ ] Install a real package and complete a live Windows app-to-native-engine smoke test.

Exit condition: a clean install can import a published package, select the native provider, load the supported GGUF, and chat without manual server commands. The source integration is implemented; package execution remains blocked until NEW_1 runner allocation works.

## Stage 4 — matched benchmark and optimization

- [ ] Benchmark the same target GGUF and prompts against llama.cpp CPU.
- [ ] Record load, prefill, time-to-first-token, decode tokens/sec, memory, and variance.
- [ ] Profile actual CPU inference to identify the highest-impact bottlenecks.
- [ ] Screen the single MNN-inspired fused recurrent decode candidate (branch experiment/mnn-fused-gdn-conv-decode; default-off). One same-run exact-token paired screen is queued; no speed gain accepted yet. See docs/status/MNN_FUSED_GDN_CONV_DECODE.md.
- [ ] Implement only measured optimizations and rerun correctness gates after each change.
- [x] Run the one corrected real-model ordinary-greedy vs opt-in MTP-greedy pair. Focused Windows Release tests passed 3/3, but paired real-model run [52062722518](https://github.com/ThoroughSmile/NEW_1/actions/runs/52062722518) failed long token identity at index 3 after a 3-token common prefix. The short stream matched, but MTP decode was 19.879 vs. 36.142 tok/s ordinary (−45.0%). Classify this as a correctness failure with a separately decisive short-context performance loss; close CPU MTP and do not retest it. Ordinary greedy remains protected/default; MTP remains experimental and opt-in.
- [ ] Qualify the full-graph D3D11 runtime on the physical Radeon R7 M460. Require confirmation of the actual Radeon adapter and GPU layer placement, exact CPU/GPU output-token identity on the pinned Qwen3.5 model/prompts, and matched prefill/decode measurements. WARP/Basic Render Driver runs do not satisfy this gate. Only a successful physical result justifies adapting the graph backend into NEW_1.

Exit condition: repeatable, apples-to-apples results explain where the native runtime is faster or slower. No superiority claim is made without measured evidence.

## Stage 5 — GPU model execution (separate milestone)

- [x] Vulkan F32 diagnostic matrix kernel, resident tensors/weights, tensor pool, and optional device timestamps.
- [ ] Complete physical Radeon R7 M460 qualification of the full-graph D3D11 runtime (adapter identity, GPU layer placement, exact output correctness, matched prefill/decode).
- [ ] Decide whether a custom NEW_1 graph backend is justified by measured physical-GPU results; retain CPU fallback and the separate upstream runtime until then.
- [ ] Compare CPU, GPU, and cooperative execution across realistic prefill and decode shapes.

Exit condition: the actual model—not a standalone matrix microbenchmark—uses the GPU correctly and demonstrates a measured benefit.

## Stage 6 — expansion

- [ ] Additional quantized kernels and SIMD paths.
- [ ] Larger Qwen models and broader GGUF architecture support.
- [ ] CUDA and Metal backends.
- [ ] Measured heterogeneous placement and cooperative CPU/GPU execution.
