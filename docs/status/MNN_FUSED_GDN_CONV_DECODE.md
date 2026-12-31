# MNN-inspired fused Qwen3.5 recurrent decode

**State:** rejected by the final authorized paired Windows benchmark. Not merged to main; the default CPU runtime remains unchanged and the option stays OFF.

## External engine source and rationale

MNN 3.6.2 implements a gated_delta_rule_decode path in source/backend/cpu/CPULinearAttention.cpp that performs causal depthwise convolution, SiLU, Q/K normalization and Gated DeltaNet recurrence within a per-head task. NEW_1 previously performed recurrent convolution/SiLU as a separate operation, materialized a 6,144-float intermediate, then dispatched Gated DeltaNet separately.

The candidate adapts the dataflow/scheduling principle only. It does not copy MNN source code. The MNN GGUF converter's documented multimodal limitation also means this work does not depend on forcing the hybrid Qwen3.5 GGUF through an unsupported conversion route.

## Candidate change

New CMake option: INFERENCE_ENABLE_FUSED_GDN_CONV_DECODE, OFF by default.

When explicitly enabled for the supported Qwen3.5 recurrent shape (16 heads × 128 dimensions, 6,144 QKV channels, four-tap causal convolution, AVX2/FMA), one per-head CPU task now:
1. reads the three Q/K/V channel segments and computes their causal depthwise convolution;
2. advances that head's three-token convolution history;
3. applies SiLU and normalizes Q/K;
4. executes the existing four-row AVX2 Gated DeltaNet state update for that head.

The fast path avoids writing and rereading the complete convolved QKV intermediate. It performs convolution and GDN within the same per-head thread-pool dispatch; relative to main, this replaces the existing GDN-only dispatch with a fused dispatch and does not add a separate convolution prepass. Other shapes and builds without the flag retain the ordinary separate-operation fallback.

This is distinct from the previously rejected parallel-conv+SiLU experiment: that candidate added a separate parallel convolution pass before a second GDN dispatch. This candidate combines convolution and recurrent-state update within the same per-head task and eliminates the intermediate tensor. It does not change the underlying Q4_K/Q6_K projection kernels.

## Performance hypothesis and risk

The latest long-decode profile recorded recurrent convolution at 1.392 ms and Gated DeltaNet at 1.933 ms per model-forward step (summed across recurrent blocks). A +3% gain at 30.460 tok/s requires approximately 0.95 ms saved from a roughly 32.83 ms forward step. The candidate attempts to overlap convolution work with the already parallel per-head GDN tasks and remove the 6,144-float materialization. This is a credible route to the required saving, not a prediction that it will achieve it.

Risk: per-head work may increase memory traffic, affect cache locality or add enough scheduling cost to erase the savings. Whole-model paired measurements decide; no local microbenchmark is sufficient.

## Correctness and measurement

The new six-token recurrent differential test compares output values, the complete GDN state and convolution history with the established separate conv+SiLU then GDN reference. The paired Windows workflow must prove the fused activation marker before accepting timings.

One same-run Windows Release comparison is authorized:
- control source pinned to main at dac3f9bf6c49845390b585862c615d462f2f4bcd;
- candidate with only INFERENCE_ENABLE_FUSED_GDN_CONV_DECODE=ON;
- same exact Qwen3.5-0.8B Q4_K_M GGUF SHA-256 fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526;
- same short/long prompt token IDs and exact generated output token IDs;
- four workers, 32 forward decode steps, one warmup, five timed repetitions;
- pinned llama.cpp reference at d0a75b311e636c2aee571ba7ef0b555a60370523.

## Acceptance and kill rule

Long decode is the target category. Require at least +3.00% versus same-run main and combined negative percentage deltas in the other three phases no greater than target_gain / 5. Exact token identity and focused recurrent correctness are mandatory. The report will separately show the candidate/reference ratio; only a phase at or above 100% counts as parity.

If the gate fails, leave the option OFF, close the hypothesis and do not run alternate head/task-grain/vector-width variants. If the gate passes, review the patch and full artifacts before any decision about promotion. This hosted test does not ask the user to run a binary and is not proof of performance on the target laptop.


## Final paired result — rejection

Final authorized workflow: [52070496833](https://github.com/ThoroughSmile/NEW_1/actions/runs/52070496833); raw artifact ID `17960199019`. Both main-control and candidate Windows Release builds succeeded, the focused recurrent differential test passed, and the candidate activation marker was present only in the candidate log.

The evaluator's final step failed to parse generated-token telemetry because of its line delimiter. The raw artifact was recovered and independently checked. The exact Qwen3.5-0.8B Q4_K_M model SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526` matched. Short and long prompt token IDs matched exactly; generated output IDs also matched exactly (32 tokens per context). Both used four workers, 32 decode forwards, one warmup and five timed repetitions.

| Phase | Main control | Fused candidate | Candidate change |
|---|---:|---:|---:|
| Short prefill | 1,330.469 ms | 1,338.259 ms | -0.5821% throughput |
| Short decode | 26.507 tok/s | 27.046 tok/s | +2.0334% |
| Long prefill | 10,609.783 ms | 10,561.170 ms | +0.4603% throughput |
| Long decode | 25.572 tok/s | 26.010 tok/s | +1.7128% |

Long decode was the declared target. +1.7128% is below the +3% required gain. The proportional regression allowance is 0.3426%; the short-prefill regression of 0.5821% exceeds it. The candidate/reference ratios were 64.69% short prefill, 82.80% short decode, 59.70% long prefill and 84.13% long decode. No category reached parity.

**Decision: reject and close.** Keep `INFERENCE_ENABLE_FUSED_GDN_CONV_DECODE=OFF). Do not merge or rerun this candidate, repair the evaluator for another attempt, or test task-grain/SIMD/head-width variants. The failure was in final telemetry parsing; raw measurements are valid and do not justify another run. No performance improvement is claimed.

