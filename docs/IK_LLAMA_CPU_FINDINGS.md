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

