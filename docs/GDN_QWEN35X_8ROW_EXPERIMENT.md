# Qwen35x-style 8-row GDN prefill experiment

## Goal

Evaluate the specific AVX2 state-tiling technique used by the Qwen35 CPU / qwen35x implementation against the native Qwen3.5 recurrent prefill. This is a separate experiment from the earlier 32-value tile, which was not retained as a performance candidate.

## Kernel structure

**Attribution correction:** this eight-row variant comes from the qwen35x CPU implementation as published in Danmoreng/qwen35-cpu. It is not the row-tile width used by IK llama's own AVX2 GDN path. IK llama uses 32-row state tiles for long AVX2 prefills when no per-step state checkpoints are requested; that implementation is documented separately in `docs/IK_LLAMA_CPU_FINDINGS.md` on the research branch.

The Qwen3.5 target uses 16 value heads with a 128 x 128 FP32 recurrent state per head. The native AVX2 prefill previously parallelized over heads, leaving 16 independent tasks.

The new long-prefill path creates one work item per (head, eight-value-row tile). It transposes the native [value row][key column] state block into a compact [key column][8 value lanes] tile:

- Each tile contains 8 x 128 FP32 state values (4 KiB), so it can remain in L1 while the sequence is processed.
- An in-register AVX2 8x8 transpose packs and restores the native state layout.
- Eight independent accumulation chains compute the prediction S @ k across eight value lanes at once.
- The second pass performs the rank-1 recurrent update and computes S_new @ q from the updated values before they leave the registers.
- Worker-local Q/K staging and the 4 KiB state tile are reused across work items.

This is the 8-row AVX2 prefill structure documented in qwen35x's CPU implementation, adapted to NEW_1's [head][value][key] recurrent-state storage and feature-major [feature][token] activation buffers.

## Validation

The new scalar-reference test uses the actual Qwen3.5 head shape (16 heads, dimension 128), starts from non-zero recurrent states, and checks both outputs and final state for prompt lengths 31, 32 and 33. This covers the old whole-head fallback and the new tiled path around its dispatch boundary.

The experimental branch is required to pass Windows and Linux builds/tests and the matched full-model Qwen3.5-0.8B Q4_K_M benchmark. Compare it against both the protected best-known engine and the pinned llama.cpp AVX2 baseline. Report prefill and decode separately. No performance claim or merge is justified by build/test success alone.

## Earlier 32-value prototype

The first tile prototype passed its Windows/Linux builds and correctness checks, but did not meet the project's meaningful-gain requirement:

- 140-token prefill: 778.1 ms versus 755.8 ms for protected best (2.9% slower).
- 1,036-token prefill: 5,593.5 ms versus 5,713.6 ms for protected best (2.1% faster).

It was not merged. The 8-row variant is designed to test the exact tile width, transpose and accumulation structure missing from that first adaptation.

## Source attribution

The AVX2 8-row state tiling and transpose/accumulation pattern were adapted from `Danmoreng/qwen35-cpu`, `src/cpu/delta_net_avx2.cpp`, at revision `940cb16c11ac15ccf7eda855ae82a24d7cdacf67`. That project identifies its CPU kernels as derived from qwen35x revision `f766837`. The MIT notice is retained in `licenses/qwen35-cpu-MIT.txt`.

- Source: https://github.com/Danmoreng/qwen35-cpu
- Pinned source revision: https://github.com/Danmoreng/qwen35-cpu/commit/940cb16c11ac15ccf7eda855ae82a24d7cdacf67
