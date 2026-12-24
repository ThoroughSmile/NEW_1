# Qwen35x-style four-row GDN decode experiment

## Goal

Evaluate the decode-side AVX2 technique used by qwen35x / Qwen35x-style CPU kernels independently of the GDN prefill work.

## Native path before this experiment

The native single-token AVX2 GDN step walks each head and each of its 128 value rows serially. For every row it computes the prediction dot product, then updates that row's state and computes its output. Q and K are reused conceptually but are loaded again for each value row.

## Experimental path

**Attribution correction:** the four-row decode kernel in this branch is adapted from qwen35x / Danmoreng/qwen35-cpu, not copied from IK llama's own GDN path. IK llama's AVX2 GDN prefill optimization is a distinct 32-row tile. Do not treat this branch as a direct reproduction of IK llama's implementation.

The new path creates one independent work item per (head, four-value-row tile). For Qwen3.5-0.8B, each of the 16 value heads contains 32 four-row tiles, exposing 512 independent work items across the layer.

Each tile performs:

1. Load each eight-element Q/K vector once and share it across four value-state rows.
2. Accumulate four independent state-dot-key chains in parallel.
3. Compute four delta values.
4. Load Q/K once per key block, update the four state rows, and accumulate all four output dot products while the updated state values are in registers.
5. Write each updated state value once.

The state and output rows are disjoint between work items. The unchanged decode fallback remains available to non-AVX2 and unsupported dimensions.

## Validation

The wide-state scalar-reference test now uses the Qwen3.5 target shape (16 heads, dimension 128) and applies multiple decode steps from non-zero initial state. Windows/Linux acceptance and matched full-model Qwen3.5-0.8B Q4_K_M measurements against protected best and pinned llama.cpp are required before any merge or performance claim.

## Source attribution

The four-row AVX2 GDN decode structure was adapted from `Danmoreng/qwen35-cpu`, `src/cpu/delta_net_avx2.cpp`, at revision `940cb16c11ac15ccf7eda855ae82a24d7cdacf67`. That project identifies its CPU kernels as derived from qwen35x revision `f766837`. The MIT notice is retained in `licenses/qwen35-cpu-MIT.txt`.

- Source: https://github.com/Danmoreng/qwen35-cpu
- Pinned source revision: https://github.com/Danmoreng/qwen35-cpu/commit/940cb16c11ac15ccf7eda855ae82a24d7cdacf67
