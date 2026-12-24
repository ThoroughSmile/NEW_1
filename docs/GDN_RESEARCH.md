# Gated Delta Network (GDN) CPU research

**Research snapshot:** 2026-12-23  
**Purpose:** preserve cross-engine GDN findings and turn them into measurable implementation work for the native Qwen3.5 CPU engine.  
**Status:** cross-engine research recorded; an IK-inspired AVX2 value-column tiling prototype now exists on the separate `experiment/gdn-avx2-row-tiles` branch and draft PR #3. Its CI checks have not run and no performance gain is claimed. The protected CPU baseline remains untouched.

## The important distinction: two different kinds of “32”

The engines use the number 32 for different axes:

- **IK llama: 32 state/value rows.** A long prefill is split into independent slices of 32 rows from a head's recurrent state. Each slice processes the sequence over time.
- **ZenDNN: 32 tokens.** Its chunked prefill transforms a 32-token segment into the WY/matrix form of the delta rule.
- **OpenVINO: value tiles.** The value dimension is split into runtime-specialized tiles; the tile size depends on precision and kernel configuration.

These are not interchangeable optimizations. State-row tiling is a way to parallelize a recurrent scan. Token chunking changes the prefill algorithm itself.

## Current engine: verified baseline and gap

The native Qwen3.5 GDN path is in:

- `src/cpu/qwen35_recurrent.cpp`
- `src/cpu/qwen35_recurrent_avx2.cpp`
- `src/cpu/qwen35_layer.cpp`
- `tests/test_qwen35_recurrent.cpp`

The AVX2 prefill currently schedules work across heads (`parallel_for(heads, 1U, ...)`). For each head it walks tokens in order, gathers Q/K/V for the token, then iterates all value-state columns to compute the prediction, update the state, and produce the output. With the Qwen3.5 0.8B shape (16 value heads, head dimension 128), this exposes 16 head jobs; the 128 value columns inside each head remain serial.

The layer path also performs causal convolution before the recurrent operator, then gated normalization and output projection afterwards. An improvement to the recurrent operator is not automatically an equal improvement to the complete layer or model.

### Correctness gate

The log-decay correction is already present in the project history. GGUF `ssm_a` is expected to contain the converted negative value `-exp(A_log)`; the gate is therefore `ssm_a * softplus(a + dt_bias)`, and the recurrence applies its exponential as the per-token decay. Do not apply `exp()` to the converted GGUF value a second time.

The remaining acceptance gap is independent real-model comparison: fixed prompt token IDs, intermediate GDN outputs and final recurrent state, then per-layer values/logits against a trusted runtime. Existing scalar-versus-AVX2 unit tests are useful but do not replace this gate. See [COMPLETION_PLAN.md](COMPLETION_PLAN.md), especially the reference-runtime checks.

## Cross-engine findings

| Engine | What the source shows | Relevance to this project |
|---|---|---|
| **IK llama** | AVX2-only (when AVX-512 is not enabled) row-tiled GDN prefill. For at least 32 prefill tokens and when per-step checkpoints are not requested, it creates work over (sequence, head, 32-row state slice). | Highest-priority implementation candidate: this exact path targets AVX2 and maps naturally to our state layout. |
| **Qwen35-CPU / current native path** | Separate decode and prefill code; AVX2 vector reductions and register-oriented convolution. The current GDN prefill still parallelizes by head rather than value-state slice. | Keep its optimized decode path. Use it as the before/after baseline for a prefill-only tiling experiment. |
| **ZenDNN** | Separate recurrent and chunked prefill algorithms. Recurrent work is scheduled by (sequence, value head, 32-column value tile). Long prefill can use a 32-token WY/chunked delta-rule path with custom GEMMs. It also estimates whether splitting a head into 2 or 4 value blocks is worth the repeated setup work. | Strong source of algorithm and scheduling ideas. Its native kernels require AVX-512 features, including AVX-512 BF16, so its intrinsics are not a direct fit for an AVX2 build. |
| **MNN** | CPU prefill has a channel-parallel causal-convolution pass over batch × channels, followed by a fused GDN pass parallel over batch × value heads. Each head still advances through tokens sequentially. | Useful reference for operator fusion and scratch-buffer organization; does not provide the same value-row sub-tiling seen in IK. |
| **OpenVINO** | CPU GDN uses a JIT executor specialized by data precision, key-head dimension and value tile. Its executor distributes work over batch × value heads × value tiles. F32 JIT supports AVX2 or AVX-512; FP16 and BF16 specializations require their corresponding AVX-512 feature sets. | Best additional AVX2 source to compare. A Qwen3.5-capable CPU plugin exists, but compatibility with our exact GGUF/quantized model path and useful F32 kernel coverage still needs testing. |
| **vLLM CPU** | The CPU path separates batched decode from variable-length prefill. Its prefill calls a chunked gated-delta-rule CPU operator; the CPU C++ path inspected is BF16-oriented and its x86 vector path uses AVX-512 BF16 instructions. | Valuable confirmation that chunked GDN prefill is a real CPU design, but not a drop-in AVX2 implementation. |
| **ONNX Runtime** | CPU recurrence schedules batch × value-head tasks and performs the token recurrence within each task. The `chunk_size` and state-update capture attributes should not be confused with ZenDNN's WY chunked-prefill algorithm. | Useful portable/reference implementation and correctness cross-check, not the leading performance candidate. |

## IK llama: the concrete mechanism worth porting

The relevant implementation is `iqk_fused_delta_net_rows` in [ik_llama.cpp / iqk_mul_mat.cpp](https://github.com/ikawrakow/ik_llama.cpp/blob/42998ef142799c66f7ef42e920228913e2786cf5/ggml/src/iqk/iqk_mul_mat.cpp#L2022-L2143).

The source makes the dispatch and data layout explicit:

1. It is compiled for AVX2 when AVX-512 is not enabled.
2. It dispatches when `n_tokens >= 32` and per-step saved states are not requested.
3. Each task owns one (sequence, head, 32-row slice) of the recurrent state.
4. For a 128-wide head, that slice is 128 × 32 FP32 values, or 16 KiB. It is copied into a contiguous local buffer before scanning the tokens and written back once after the scan.
5. The task count is `n_heads * n_seqs * (head_dim / 32)`, exposing four independent slices per 128-wide head.

The mathematical reason this is safe is that different value rows of the recurrent state are independent: each slice can process the full token sequence without another slice reading or modifying its state. The implementation also computes the output using the decomposed form of the updated state rather than writing a full updated matrix and then performing a separate output pass.

### Why this matters for our layout

Our state is stored with the value/output-row portion contiguous inside each key-column. A 32-row slice therefore maps to a contiguous 32 × head-dimension region in each column, just as the IK kernel expects. At the current 16-head, 128-wide shape, row tiling exposes 64 independent tasks instead of 16 whole-head tasks.

The expected benefits are better work granularity and a smaller per-task state working set (16 KiB instead of a 64 KiB whole-head matrix). The risks are duplicated Q/K gathering and dot-product setup across the four slices, scratch/register pressure, and a possible loss on shorter prefills. The current 16 whole-head tasks already keep four workers occupied; the value of tiling must therefore be demonstrated by state locality and better scheduling, not assumed from task count alone.


## Additional pipeline discovery: prefill convolution is serialized in the native layer

The cross-engine comparison exposed a second candidate outside the recurrent state operator itself.

In `src/cpu/qwen35_layer.cpp`, `qwen35_recurrent_block_prefill_f32` loops over prompt tokens. For each token it gathers all 6,144 QKV channels, calls the one-token causal convolution step, applies SiLU, and then performs Q/K normalization and gate preparation. The per-token AVX2 convolution vectorizes across channels, but the prefill driver does not distribute independent channels across the CPU thread pool. This leaves the entire convolution pass on the caller thread and imposes a serial token loop around it.

MNN's `CPULinearAttention::gated_delta_rule_mnn` does the opposite for prefill: its causal-convolution phase builds the channel histories and runs depthwise Conv1D + SiLU in a parallel loop over batch × channels, before dispatching the recurrent part over batch × value heads. This is a direct architectural match for the native layer's independent convolution channels.

### Candidate to evaluate separately

If stage profiling shows convolution is a significant portion of prefill time, prototype a bulk causal-convolution prefill routine:

- Input and output are feature/channel-major with contiguous token spans, matching the current `[feature][token]` buffers.
- Each independent channel (or a small block of channels) owns its history, convolution weights and output token span.
- Use a per-thread padded history buffer, vectorize across consecutive tokens, fuse SiLU, and write the final `kernel_size - 1` raw inputs back to the existing convolution state once.
- Preserve the single-token decode implementation unchanged.
- Parallelize Q/K normalization and beta/decay-gate preparation over (token, value-head) only if profiling shows that stage is also material.
- Test split-prefill equivalence, non-zero initial convolution history, sequence lengths below/equal/above the kernel width, and final convolution state—not only output values.

Keep this as a separate experiment from the GDN recurrent tiling PR. The two changes affect different phases and need independent benchmarks so their gains and regressions remain attributable. Do not implement both in one patch or assume convolution is dominant without stage measurements.



## Additional pipeline discovery: Qwen35-CPU's 16-token causal-convolution kernel

The independent `Danmoreng/qwen35-cpu` implementation has a useful AVX2 convolution kernel in `src/cpu/activation_avx2.cpp`. For the standard kernel width of four, it processes 16 consecutive tokens per channel tile. Eight channels are vectorized together; the four convolution weights and three history values remain in YMM registers across the token loop, and SiLU is fused into the convolution output. The final three history values are written back after the tile.

NEW_1 currently handles recurrent prefill by iterating over prompt tokens in `qwen35_recurrent_block_prefill_f32` and invoking the one-token `qwen35_ssm_conv_step_f32` for all 6,144 QKV channels. Its AVX2 convolution vectorizes across channels, but the prefill driver does not provide a multi-token kernel or parallel channel-block dispatch for the whole prompt.

This creates a separate, testable opportunity:

- Build a bulk kernel for the feature-major `[channel][token]` prefill buffers.
- Process small token tiles (start with the upstream 16-token tile) while keeping the four tap weights and three prior inputs in registers.
- Fuse SiLU and write the final three raw inputs back to the persistent convolution state once per channel block.
- Parallelize over channel blocks through the existing CPU thread pool.
- Preserve the current one-token decode operator unchanged.
- Compare outputs and final convolution history with repeated one-token calls for non-zero initial history and lengths around 15/16/17 and 31/32/33.

Treat this as a separate branch from the GDN recurrent row-tile experiments. It affects a different phase and should only be pursued after per-stage profiling confirms that convolution is a significant share of prefill time.

Source reference: `Danmoreng/qwen35-cpu`, `src/cpu/activation_avx2.cpp`, revision `940cb16c11ac15ccf7eda855ae82a24d7cdacf67` (MIT; notice retained in the experiment branches).



## Additional decode discovery: four-value-row fused state update

The native `qwen35_gated_delta_step_f32_avx2_unchecked` currently iterates heads and then all 128 value rows serially. It pre-scales K, computes each row's prediction dot product, then calls a separate row update/output helper. The update helper fuses state writeback with the output dot product, but Q and K vector loads are repeated for each value row and the GDN step itself does not use the CPU thread pool.

The qwen35x / Qwen35-CPU AVX2 decode kernel uses `update_value_rows<4>` instead:

- Four adjacent value-state rows are processed together.
- Each eight-element Q/K vector is loaded once and reused across all four rows.
- Four independent prediction accumulators hide FMA latency.
- A second pass updates all four state rows and accumulates their outputs before writing them back.
- The executor partitions the flattened head/value-row work across CPU workers; the kernel keeps the four-row grouping inside each worker's range.

A separate `experiment/gdn-ik-4row-decode` branch ports this structure to NEW_1 and schedules four-row tiles through the existing CPU thread pool. The test expands the wide-state scalar comparison to the actual 16-head, 128-wide shape. This should be evaluated independently from the prefill tile because it targets token-by-token generation rather than prompt processing.

Source reference: `Danmoreng/qwen35-cpu`, `src/cpu/delta_net_avx2.cpp`, revision `940cb16c11ac15ccf7eda855ae82a24d7cdacf67` (MIT; notice retained in the experiment branch).


## Priority order

### 1. Correctness before performance

- Compare the native layer's Q/K/V, gate, output and final SSM state against an independent trusted runtime on fixed inputs.
- Include non-zero initial state and variable prefill lengths.
- Validate the `ssm_a` conversion and log-decay sign separately from SIMD behavior.
- Keep the scalar implementation as the reference for any new AVX2 path.

### 2. First performance candidate: IK-style AVX2 value-row tiling

An isolated prototype has been added on `experiment/gdn-avx2-row-tiles` in `src/cpu/qwen35_recurrent_avx2.cpp`; draft PR: [#3](https://github.com/ThoroughSmile/NEW_1/pull/3). Do not replace decode or remove the current whole-head fallback.

Initial experiment:
- Tile width: 32 value rows, matching IK.
- Dispatch only for long enough prefill and dimensions divisible by 32; retain the existing path for short prompts and unsupported shapes.
- Give each task an independent state slice, keep that slice local through the token loop, and write it back once.
- Scalar-reference tests now cover non-zero initial state and sequence lengths 31, 32 and 33. CI has not yet reported a run; verify disjoint state/output ownership and compare both outputs and final state before accepting the candidate.
- Benchmark prefill lengths around the dispatch boundary (31, 32, 33) and longer lengths (64, 128, 256), with 1, 2 and 4 threads.
- Measure both the isolated GDN operator/layer and complete Qwen3.5 model prefill. Preserve decode performance and the protected 74.09% CPU baseline.

Only keep the candidate if it provides a material measured gain without a correctness or decode regression. If the additional task setup erases the benefit, retain the existing path.

### 3. Second algorithm candidate: chunked WY prefill

After the recurrent tiling result is known, measure whether GDN remains a meaningful fraction of long-prompt prefill. If it does, prototype the 32-token chunked WY form independently. It is a different algorithm from row tiling and must have its own numerical tolerance, state-boundary tests and crossover measurements. Do not add it merely because another engine has it.

### 4. Other engine comparisons

- Inspect OpenVINO's F32 AVX2 JIT as the next direct ISA-compatible reference.
- Use MNN's fused operator and scratch layout as a secondary comparison.
- Keep ZenDNN and vLLM as references for chunked-prefill design and optimized AVX-512 behavior.
- Use ONNX Runtime as a portable semantic cross-check.

## Benchmark and branch rules

- The protected `baseline/protected-cpu-74-09` branch is never modified by these experiments.
- Runtime replacement branches must be measured with the real Qwen3.5 0.8B Q4_K_M workload before being called wins.
- A green build/test workflow is not a performance result. The recent IK and llama replacement workflow runs passed build/tests, but their real-model benchmark jobs were skipped.
- Keep kernel microbenchmarks separate from full-model acceptance data. Report prompt processing, time to first token, decode throughput, memory and variance; do not substitute one metric for another.

## Source references

- IK llama AVX2 row-tiled GDN: [iqk_mul_mat.cpp](https://github.com/ikawrakow/ik_llama.cpp/blob/42998ef142799c66f7ef42e920228913e2786cf5/ggml/src/iqk/iqk_mul_mat.cpp#L2022-L2143)
- ZenDNN GDN operator design: [lowoha_gdn_operator.md](https://github.com/amd/ZenDNN/blob/62f6f54928b58ffea2bcda7a798b764a1f237cae/docs/operator/low_overhead_operator/lowoha_gdn_operator.md)
- ZenDNN recurrent/chunked scheduler: [gdn_prefill_avx512.cpp](https://github.com/amd/ZenDNN/blob/62f6f54928b58ffea2bcda7a798b764a1f237cae/zendnnl/src/lowoha_operators/gdn/kernel/gdn_prefill_avx512.cpp)
- MNN CPU GDN: [CPULinearAttention.cpp](https://github.com/alibaba/MNN/blob/3284597f7312b4ab14d2f2c8078224e0540bf6a3/source/backend/cpu/CPULinearAttention.cpp)
- OpenVINO CPU JIT: [gdn_jit_executor.cpp](https://github.com/openvinotoolkit/openvino/blob/8befa7546f2a7c22749949b0b4639e243e1a9d5d/src/plugins/intel_cpu/src/nodes/executors/x64/gdn_jit_executor.cpp) and [gdn_implementations.cpp](https://github.com/openvinotoolkit/openvino/blob/32c4d61e035803a28f5ee224f5ffefc61338fdd1/src/plugins/intel_cpu/src/nodes/executors/gdn_implementations.cpp)
- vLLM CPU GDN operator: [gdn.cpp](https://github.com/vllm-project/vllm/blob/b9b5544285efab34c6d2f1718a43e9923f561073/csrc/cpu/sgl-kernels/gdn.cpp) and [gdn_attention.py](https://github.com/vllm-project/vllm/blob/b9b5544285efab34c6d2f1718a43e9923f561073/vllm/model_executor/layers/mamba/ops/cpu/gdn_attention.py)
- ONNX Runtime CPU GDN recurrence: [gated_delta_net.cc](https://github.com/microsoft/onnxruntime/blob/5adf63100a6ed016228ba0257a5c63257354018b/onnxruntime/contrib_ops/cpu/bert/gated_delta_net.cc)
