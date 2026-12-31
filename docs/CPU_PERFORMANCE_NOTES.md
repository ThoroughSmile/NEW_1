# CPU inference performance notes

## Qwen3.5 0.8B Q4_K_M execution path

The CPU runtime now has direct single-token matrix-vector paths for the model's
main quantized weight formats:

- Q4_K: portable scalar and AVX2 implementations.
- Q5_K: portable scalar and AVX2 implementations.
- Q6_K: portable scalar and AVX2 implementations.
- Q8_0: portable scalar and AVX2 implementations.

These paths operate directly on packed GGUF blocks. They do not retain full
FP32 copies of those projection matrices. Multi-token prompt prefill uses
bounded row tiles, so quantized weights are not expanded into a persistent
model-sized FP32 cache.

The Qwen3.5 prompt path batches projection work across the prompt, while
recurrent convolution/state updates and causal attention KV updates are still
applied in token order. Sequential-versus-batched layer equivalence tests cover
both recurrent and full-attention layers.

A process-wide CPU worker pool reuses a bounded set of worker threads across
large projections. The calling thread participates in each dispatch.

RMSNorm and L2 normalization now combine finite-value validation with the
existing double-precision sum-of-squares pass, removing redundant full-vector
reads while preserving validation-before-output behavior. Regression tests
verify that non-finite inputs or weights are rejected without partially
modifying the output buffer.

The AVX2 Q4_K and Q5_K dot products now use separate accumulators for
alternating 64-value chunks, reducing the dependency depth of each partial
sum. Q8_0 processes its four 8-value groups independently before combining
the partial vectors. Q6_K similarly keeps one accumulator per quantized
substream. Its AVX2 dot product also combines the two adjacent 8-value
fragments that share a 16-value scale before applying that scale, reducing
vector multiplications in the inner loop. The operation order changes, but the
packed quantized values do not; the Q6_K direct-projection test compares the
result with the reference dequantizer.

The AVX2 Q4_K projection accumulates the quantized dot product and input
sum separately for each 32-value scale group, then applies the group as
`d * dot(q, x) - dmin * minimum * sum(x)`. This is algebraically equivalent
to applying `d * q - dmin * minimum` to every weight before multiplying by
the input, but avoids repeating both scale multiplications for each element.
A multi-superblock reference test includes nonzero minimum scales and compares
the direct projection with the reference dequantizer.

## Per-projection profiling

The opt-in profiling build records elapsed wall time for each linear projection,
separately for prompt prefill and generated-token decode. It reports calls,
average elapsed microseconds per measured run, and the logical encoded weight
bytes visited per run, grouped by tensor and GGML type. Elapsed time includes
any worker-pool dispatch and synchronization. Logical encoded bytes are not
hardware cache or DRAM traffic.

Enable it only for diagnostics with
`-DINFERENCE_ENABLE_WEIGHT_PROFILING=ON`. The default is OFF; normal runtime
builds do not execute the timing hooks or collect profile data.

## Cache measurement

On the verified Qwen3.5 0.8B Q4_K_M test model, the persistent decoded-weight
cache fell from approximately 79.9 MB across 178 tensors to 4.35 MB across
169 tensors after Q8_0 was moved to direct/bounded execution. The remaining
cached tensors are F32 parameters. This is the decoded-weight cache size, not
the model's total resident memory.

## Benchmark methodology and limits

The real-model benchmark loads the same verified Qwen3.5 0.8B Q4_K_M GGUF.
It performs one warmup generation, then five identical greedy generations and
reports median prefill and decode times plus their observed min/max values.
Decode timing includes greedy logit selection and model forward passes, but
excludes token-to-text conversion and console output.

The first per-projection profile identified Q6_K and Q4_K as the largest
decode costs. The tied Q6_K `token_embd.weight` output projection was the
single most expensive projection. The grouped-scale Q6_K change reduced that
projection's measured time on the Linux runner; Windows measurements varied
with the hosted CPU allocation, so no fixed cross-platform speedup is claimed.
The subsequent Q4_K scale-group accumulation change also reduced the Q4_K
share of decode time in the Intel Linux-hosted profile. Windows showed a
smaller relative change. The profiler and benchmark are retained for diagnosis;
the temporary workflow used to collect the full-model profile is removed after
each acceptance run.

Hosted GitHub Actions runners have four logical processors in these runs.
Measurements vary between separate hosted jobs, so comparisons should use
repeated runs and should not be treated as a prediction of local laptop
throughput. The target of 20 generated tokens/second has not yet been met.

The Gated DeltaNet recurrent step has a runtime-dispatched AVX2 path.
It vectorizes state decay and key-scaled state updates, and evaluates the
per-column key/query dot products using four independent SIMD accumulators.
The portable scalar implementation remains the fallback. A repeated
two-head, 128-dimensional reference test compares both outputs and updated
state against an independent scalar implementation.

Gated DeltaNet state objects also retain their per-token delta and decay
scratch buffers, avoiding two heap allocations for each recurrent update.
Decay factors are validated and populated before runtime dispatch, so both
the AVX2 implementation and portable scalar fallback use the same validated
scratch values.


The first full-model run with the AVX2 recurrent-state path completed on
both Linux and Windows with all native tests passing and deterministic greedy
output. On the Windows AMD AVX-512 hosted runner, decode measured 19.06
tokens/second versus 17.45 in the preceding run with a similar CPU feature
profile. Quantized projection timings were nearly unchanged, while the
unattributed remainder of decode time dropped. Hosted runner allocation
varies, so this is evidence of a useful improvement rather than a guaranteed
local throughput figure.


## Architecture-level decode acceleration: Qwen3.5 MTP speculative decoding

The next selected direction is a native MTP speculative decoder, not another low-level AVX2 kernel variant. The official [Qwen3.5-0.8B page](https://huggingface.co/Qwen/Qwen3.5-0.8B) documents an MTP serving configuration using two speculative tokens. The [vLLM MTP architecture notes](https://docs.vllm.ai/projects/speculators/en/v0.8.0/user_guide/algorithms/mtp/) describe drafting from target hidden states and token embeddings, followed by batched target verification.

A ~39 MiB, 15-tensor BF16 MTP sidecar reported as extracted from the official Qwen3.5-0.8B checkpoint is available at [guru87/Qwen3.5-0.8B-MTP](https://huggingface.co/guru87/Qwen3.5-0.8B-MTP). Its author reports roughly 54% draft acceptance in a quantized GPU setup and warns that the net gain can be marginal for the 0.8B size. This is not a CPU result and must not be assumed to transfer to Q4_K_M. A second F16 MTP1 package reports a 10–15% gain in tp906, but that result is engine-specific and is not an acceptance estimate for NEW_1.

Current NEW_1 lacks a speculative control loop, per-position verifier logits from `forward_tokens()`, and exact partial-accept state rollback. GDN recurrent state mutates in place; attention KV writes advance positions. The implementation must add a verifiable per-position checkpoint/restore path before any speed test. Start with greedy output equivalence and exactly two speculative tokens. Measure acceptance, verification, checkpoint and rollback costs alongside throughput.

The outer token executor still creates a handful of vectors per token, but hot recurrent/full-attention layer scratch is already retained in per-layer state. No allocation-only candidate has a measured route to ≥3%. Continuous batching may improve multi-request aggregate throughput but is not the current single-stream benchmark. GPU graph integration remains a separate milestone.



### Upstream architecture confirmation — Qwen3.5 MTP implementation details

The pinned design is now grounded in the upstream [vLLM Qwen3.5 MTP implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py), not an inferred generic draft head:

- The predictor applies separate RMSNorm to the target hidden state and token embedding, concatenates the two hidden-size vectors, projects the 2H input back to H, runs one ordinary **full-attention** Qwen3.5 decoder layer, then applies its final RMSNorm.
- The MTP model reuses the target's embedding table and LM head. The sidecar therefore holds the auxiliary MTP block weights, not another complete language model or a second copy of the vocabulary head.
- The upstream loader explicitly rejects a checkpoint when its `mtp.*` weights are missing. The Qwen3.5 end-to-end test suite includes a missing-MTP-weights failure test and a rejected-placeholder test that requires speculative output token IDs to match the non-speculative greedy baseline exactly.
- The official Qwen3.5 MTP API makes the configured prediction step select the corresponding MTP module; for this target, begin with the one-layer head and two speculative positions documented in the official model serving example.

Implementation implication: reuse NEW_1's existing embedding and output-head accessors, add a separately validated loader for the 15-tensor sidecar, and build the single auxiliary full-attention block. Do not load an unrelated "MTP model" GGUF as a second draft model. The primary hard work remains verifier-per-position outputs and exact state commit/rollback across the recurrent hybrid network.

## Current matched CPU reference and embedded MTP schema checkpoint

Run [52051588460](https://github.com/ThoroughSmile/NEW_1/actions/runs/52051588460) is the latest Windows Release/AVX2 custom CPU vs pinned llama.cpp comparison on the exact Qwen3.5-0.8B Q4_K_M SHA. Both use four CPU workers, 4096 context, identical prompts (140 and 1,036 tokens), and 32 decode forwards. The model hash and matched token IDs verified.

| Phase | NEW_1 | llama.cpp | Relative |
|---|---:|---:|---:|
| Short prefill (140 tokens) | 190.18 tok/s | 282.86 tok/s | 67.2% |
| Long prefill (1,036 tokens) | 190.39 tok/s | 276.81 tok/s | 68.8% |
| Short decode | 51.884 tok/s | 54.001 tok/s | 96.1% |
| Long decode | 48.294 tok/s | 50.597 tok/s | 95.4% |

Four-phase geometric mean: **80.70%**. These values are the refreshed same-run baseline for future MTP measurement, not an optimization gain. The earlier paired-candidate comparison used a different harness and should remain a separate historical gate result.

The exact benchmark GGUF embeds the Qwen3.5 MTP block at index 24. NEW_1 now exposes a fail-closed schema availability flag for that block. The focused schema test passed in [workflow 52051978647](https://github.com/ThoroughSmile/NEW_1/actions/runs/52051978647), CTest 1/1. The base autoregressive path remains unchanged. The next non-kernel work is MTP prediction and accepted-prefix handling, not another quantized-matmul variation.

## MTP predictor-context implementation checkpoint

Commit [ce5b3a1](https://github.com/ThoroughSmile/NEW_1/commit/ce5b3a17e7fcc0a273eb4a8b07e4bdb74d156156) adds the separate Qwen3.5 MTP KV context and predictor step. It reuses the full-attention/SwiGLU layer implementation after the 24-layer target trunk, and supports shifted-hidden prompt catch-up and rewind to an accepted KV frontier. It is not connected to normal generation. Focused Windows schema/executor tests [52053377857](https://github.com/ThoroughSmile/NEW_1/actions/runs/52053377857) are running; do not treat the predictor primitive as validated yet. Target per-position verification results and hybrid recurrent-state restore/replay remain required before any performance test.


## MTP predictor context: focused tests passed

The separate MTP predictor context passed its focused Windows Release workflow [52053377857](https://github.com/ThoroughSmile/NEW_1/actions/runs/52053377857): schema and executor tests both passed (2/2). Coverage exercises shifted-hidden batch catch-up, one-token prediction, separate KV rewind/reset, and shared target-weight fallback. The full engine build also passed in [52053378212](https://github.com/ThoroughSmile/NEW_1/actions/runs/52053378212). This is primitive-level correctness only. Target all-position verifier outputs and reversible hybrid-state handling remain unimplemented; no speculative throughput gain is claimed.


## MTP real-model A/B diagnostic (27 December 2026 UTC)

The first paired ordinary-greedy/MTP run [52057804804](https://github.com/ThoroughSmile/NEW_1/actions/runs/52057804804) rejected the pre-alignment implementation. Exact token IDs matched, but MTP acceptance was 0% short and 1.7% long; decode was −76.15% and −74.11% versus ordinary greedy. Source audit against pinned llama.cpp Qwen3.5 implementation found that NEW_1's prompt hidden rows were one position ahead, the target-sampled anchor was omitted, the target h_nextn was not output-normalized, and the MTP hidden row carried between draft steps was not final-normalized. These are now being corrected. Do not use the pre-fix acceptance/throughput result to close the MTP algorithm investigation. No performance change is promoted or enabled by default.


## Corrected MTP validation and removal of redundant prompt vocabulary projections (27 December 2026 UTC)

- The focused Windows Release alignment test [52060189271](https://github.com/ThoroughSmile/NEW_1/actions/runs/52060189271) passed 3/3. It validates Qwen3.5's preceding-target-hidden catch-up contract, normalized target/MTP hidden handoff, target anchor-token step and synthetic acceptance paths.
- Target MTP prompt prefill now computes output-normalized hidden rows for every prompt token but projects vocabulary logits only at the final prompt token. MTP catch-up can skip its own vocabulary projection when the next operation feeds the target anchor token through the predictor. Both optimizations are guarded by API span shape and have differential tests.
- The follow-up focused Release run [52060753278](https://github.com/ThoroughSmile/NEW_1/actions/runs/52060753278) passed the schema, model and executor suites (3/3) and built `inference_generate.exe`. This confirms correctness/build only; no corrected MTP throughput result is available yet.
- The earlier pre-alignment MTP run [52057804804](https://github.com/ThoroughSmile/NEW_1/actions/runs/52057804804) remains rejected at 0%/1.7% draft acceptance and severe decode loss; it must not be represented as a measurement of the corrected implementation.
- The next and only CPU MTP test is a corrected, paired ordinary-greedy vs MTP-greedy real-model run. Capture generated-token identity, acceptance, anchor forwards, verify batches and recovery forwards; apply the existing +3% both decode contexts and target_gain/5 per-other-category regression rule. No new AVX2/Q4_K/Q6_K tuning or profiling run.



## MTP accepted-prefix/anchor synchronization failure (27 December 2026 UTC)

Real-model run [52061064268](https://github.com/ThoroughSmile/NEW_1/actions/runs/52061064268) failed long token identity: the first 3 tokens matched, then token index 3 diverged; ordinary generated 32 tokens while MTP generated 18. Short token IDs matched, but MTP short decode was slower (21.07 vs 40.69 tok/s). The run stopped at the correctness gate; its long timing is not a valid comparison. Upstream MTP sequencing requires accepted tokens to be replayed into predictor KV with preceding target h_nextn rows, followed by a fresh target-sampled anchor through both contexts. Commit 4b498cf implements that transition and leaves ordinary forward code unchanged. Focused Windows Release tests must pass before the only remaining corrected real-model comparison.


## MTP accepted-prefix/anchor repair — focused validation passed (27 December 2026 UTC)

- The first corrected-real-model pair [52061064268](https://github.com/ThoroughSmile/NEW_1/actions/runs/52061064268) was a correctness failure: the short stream matched, but the long stream diverged after a 3-token common prefix. Upstream audit identified missing accepted target-hidden replay into MTP KV and a missing target-sampled anchor after a verification cycle.
- Commit [4b498cf](https://github.com/ThoroughSmile/NEW_1/commit/4b498cf6a1ce2da7ab93b42de1839984187e556e) implemented the replay/anchor state transition; [5f39b0f](https://github.com/ThoroughSmile/NEW_1/commit/5f39b0f605b7a43adf1a4bbda9dba59fcdadc324) moved its target-output method into the correct namespace.
- Corrected focused Windows Release run [52062443299](https://github.com/ThoroughSmile/NEW_1/actions/runs/52062443299) passed all three selected suites (3/3) and built `inference_generate.exe`. This is correctness/build progress only, not a speedup.
- The next and only CPU MTP experiment is one corrected ordinary-greedy vs MTP-greedy real-model pair with exact generated token identity, full acceptance/anchor/verify/recovery/replay telemetry and the existing +3% both-decode / independent target_gain/5 regression gate.
 

## Qwen3.5 MTP — final real-model closeout (27 December 2026 UTC)

The corrected paired run [52062722518](https://github.com/ThoroughSmile/NEW_1/actions/runs/52062722518) built the Windows AVX2 runtime and verified the exact benchmark model SHA-256. It used four workers, one warmup and five timed repetitions.

- Short prompt (140 tokens): ordinary and MTP output token IDs matched (9 tokens), but ordinary decode was 36.142 tok/s versus 19.879 tok/s for MTP (**MTP was 45.0% slower**). Prefill was 1,247.945 ms ordinary versus 1,321.322 ms MTP. MTP acceptance was 6/8 (75.0%); four verify batches, four target anchors, one recovery forward and five accepted-prefix replay tokens were recorded.
- Long prompt (1,036 tokens): ordinary emitted 32 tokens, MTP 18; the first three tokens matched and token index 3 (zero-based) diverged. The long measurements are not a valid speed comparison. MTP acceptance was 10/18 (55.6%); nine verify batches, nine anchors, two recovery forwards and eight accepted-prefix replay tokens were recorded.

The controller repair passed synthetic focused tests but did not establish long real-model correctness. The short-context result also shows that the two-token MTP path's overhead exceeds the saved target decode work on this 0.8B model. **Close CPU MTP; no further variants or repeats.** Keep ordinary greedy as the only supported path and leave MTP experimental/opt-in. No default-path performance change is claimed.

The next high-upside target is physical-device qualification of the complete D3D11 graph runtime on the Radeon R7 M460. The hosted WARP result is not relevant to target performance. First verify the real adapter, confirm GPU layer placement, compare CPU/GPU generated token IDs on the same pinned model/prompts, then measure throughput. Only a successful physical-device result justifies porting or adapting the graph backend into NEW_1.
