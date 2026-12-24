# IK llama CPU kernel findings: row-interleaved quants and wider reuse tiles

**Research source:** `ikawrakow/ik_llama.cpp`, current source snapshot inspected 2026-12-23, plus historical upstream changes PR #138 (2024-12-12) and PR #157 (2024-12-22). These are algorithmic/source findings, not performance measurements on the NEW_1 target machine.

## Finding 1: R4 is a physical four-row layout, not just a different quality setting

IK llama's `IQ4_K_R4` stores four quantized matrix rows together in an interleaved representation. The AVX2 implementation in `ggml/src/iqk/iqk_gemm_iqk_quants.cpp`, `mul_mat_iq4_k_r4_q8_k`, asserts that the row count is divisible by four and advances through the matrix four rows at a time.

For each packed block it unpacks the four rows' nibble values and scales together, then computes their integer dot products against Q8_K activations. Each activation block is loaded once and used to accumulate all four output rows. The implementation supports multiple activation/output columns through `nrc_y`, keeping independent accumulators for them.

This is a data-layout + kernel co-design:

- four weight rows are stored so their data can be decoded as a group;
- activations are reused across those four rows;
- unpack/dequantization work is shared instead of repeated independently per output row;
- AVX2 integer-dot sequences accumulate multiple output rows at once.

The original PR #138 reports LLaMA 3.1 8B PP-512 on an AVX2 Ryzen 5975WX with 32 threads: regular IQ4_K = 206.43 ± 0.49 tokens/s, IQ4_K_R4 = 227.60 ± 0.46 tokens/s, or 1.103x. On a 16-thread Zen4 Ryzen 7950X it reports 182.20 → 232.63 tokens/s (1.277x). These are historical upstream results on other hardware/model/settings, not a promise of the same gain in NEW_1.

## Finding 2: reuse each unpacked weight tile across more activation columns

IK llama PR #157 explains that unpacking K/I quants is expensive. Its matrix multiply previously limited reuse to up to eight columns of the right-hand matrix so accumulators stayed in vector registers. For quant formats where unpacking cost is high enough, it can be faster to spill/reload accumulators and reuse the same unpacked quant tile across 16 activation columns.

The PR's AVX2 PP-512 table for LLaMA 3.1 8B reports:

- IQ4_K_R4: 249.11 → 264.23 tokens/s, 1.061x.
- IQ4_KS_R4: 245.37 → 250.76 tokens/s, 1.022x.
- IQ3_XXS_R4: 184.42 → 206.96 tokens/s, 1.122x.
- IQ2_XXS_R4: 195.72 → 221.85 tokens/s, 1.134x.

The PR explicitly omits format/platform combinations where the change did not improve performance. This is a workload- and format-dependent reuse heuristic, not a universal “16 is better than 8” rule.


## Finding 3: IK llama has a dedicated fused CPU GDN kernel with 32-row AVX2 prefill tiles

The exact CPU path is in `ggml/src/ggml.c` and `ggml/src/iqk/iqk_mul_mat.cpp`:

1. `ggml_compute_forward_delta_net_f32` first calls `iqk_fused_delta_net(...)`. If the specialized routine supports the head dimension, it returns immediately. The generic implementation is only the fallback.
2. `iqk_fused_delta_net` specializes head dimensions 64 and 128.
3. On AVX2 without AVX-512, `iqk_fused_delta_net_impl` selects `iqk_fused_delta_net_rows` when `n_tokens >= 32` and per-token state checkpoints (`saved_steps`) are not requested.
4. That prefill kernel uses `kRows = 32`. A work item is one (sequence, value head, 32-row block), giving `n_heads * n_seqs * (head_dim / 32)` tasks. For one Qwen3.5-0.8B sequence (16 heads, dimension 128), that is 64 independent tasks rather than 16 head tasks.
5. Each item copies a 32 × 128 FP32 state slice (16 KiB) into a compact worker-local tile. It processes the whole prompt in token order, computes Q·K once per tile/token, accumulates S·K and S·Q across the 32 independent rows, computes the delta and output, and updates the recurrent state with AVX2 vectors over eight rows. The tile is written back once after the sequence.
6. If the prompt is shorter than 32 tokens or saved per-step states are needed, the AVX2 implementation falls back to its whole-head path. AVX-512 also uses the separate whole-head vectorized path rather than this AVX2-only row split.

This is the actual IK llama prefill strategy; it is **32 rows**, not eight. The eight-row prefill experiment in PR #5 is adapted from qwen35x / Danmoreng/qwen35-cpu and is a separate alternative. The four-row decode experiment in PR #6 also comes from qwen35x, not IK llama's fused GDN implementation.

### Why NEW_1's first 32-row prototype only moved full-model prefill slightly

The first NEW_1 32-value prototype produced 778.1 ms versus 755.8 ms for protected best on the 140-token prompt (2.9% slower), and 5,593.5 ms versus 5,713.6 ms on the 1,036-token prompt (2.1% faster). It passed correctness checks but was not a meaningful enough win to merge.

One concrete structural difference is the recurrent-state layout. IK's tile copy reads 32 adjacent value rows directly from each key-column slice (`state[row + col * head_dim]`) into the compact tile. NEW_1's current state stores each value row's key vector contiguously, so its 32-row prototype transposes/repacks the state into the tile before scanning the prompt and transposes it back afterwards. That adds work and is an obvious fidelity gap to evaluate before concluding that the IK tile is ineffective.

A faithful follow-up would test a key-column-major recurrent-state layout, or another representation that exposes the 32 value rows contiguously without a per-prompt transpose. It must update the decode path and scalar reference consistently and preserve split-prefill/state-continuation correctness. This should be a separate experiment, not folded into the qwen35x 8-row or 4-row branches.


## Implications for NEW_1

This is a separate opportunity from the GDN row-tile work. NEW_1 already has AVX2 Q4_K matvec and Q4_K matmul paths, and Qwen3.5 prefill makes many activation columns available at once. The large potential win is to avoid repeatedly decoding/reading the same weight block for each output row and/or each small activation group.

Candidate experiments, ordered by leverage:

1. Audit current Q4_K prefill matmul: establish how many activation columns reuse a decoded weight tile and how the current output accumulators are tiled. Compare with IK's 4-row R4 and 8/16-column RHS reuse structure.
2. Prototype a four-row output kernel for the most heavily used Q4_K projections, sharing each quant block and activation slice across four rows.
3. Sweep the activation-column reuse width (e.g. 8 vs 16) only inside the new row-tiled kernel; retain an explicit dispatch threshold based on shape and CPU capabilities.
4. Benchmark the affected projection phase and full-model prompt processing against protected best and llama.cpp. Include decode separately to catch cache/register regressions.

Do not copy the IQ4_K_R4 bit layout blindly: NEW_1's Q4_K weight representation differs. The transferable part is the row-interleaved storage and compute schedule. A storage conversion or packed representation may be needed if a transient four-row layout cannot reuse the underlying GGUF bytes efficiently.

## Upstream references

- IK llama PR #138, initial IQ4_K_R4 row-interleaved quant: https://github.com/ikawrakow/ik_llama.cpp/pull/138
- IK llama PR #157, reuse unpacked quant tiles across 16 RHS columns: https://github.com/ikawrakow/ik_llama.cpp/pull/157
- Current implementation: https://github.com/ikawrakow/ik_llama.cpp/blob/main/ggml/src/iqk/iqk_gemm_iqk_quants.cpp
- The source is MIT-licensed. Any future code adaptation must preserve its notice and attribution.

