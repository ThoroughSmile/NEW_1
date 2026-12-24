# Whole-runtime replacement experiments

**Current direction:** pause incremental kernel tuning as the primary development track. Keep `main` as the known-good custom engine and test complete, already-working inference systems beside it.

## Protected baseline

- Custom engine commit: `5a66fe0edcf7516075c4a9f1a638aaed98507eae`
- Full-model score: **74.09%** of the pinned llama.cpp AVX2 CPU reference.
- Test model: Qwen3.5 0.8B Q4_K_M.
- Test conditions: Windows x64, four threads, AVX2, AVX512 disabled.
- Keep this branch/commit available as the fallback; do not mix replacement work into `main`.

## Experiment 1: replace the complete runtime with ik_llama.cpp

Candidate: [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)

Pinned revision: `42998ef142799c66f7ef42e920228913e2786cf5`.

Why this candidate:
- It is a complete llama.cpp-derived inference runtime, not an isolated kernel.
- Its current source explicitly includes dense Qwen3.5 support (PR 1326).
- It retains GGUF loading and an embeddable C API.
- It includes additional CPU quantization and matrix-multiplication work that can replace the current engine's whole execution stack in one experiment.

Implementation approach:
- Build the fork as a separate runtime; do not merge or replace custom engine source files.
- Use the exact token IDs emitted by the custom engine for both short and long prompt cases.
- Benchmark prefill and model-forward decode separately, with four threads and AVX2 only.
- Compare the fork with both the protected custom engine and the pinned llama.cpp reference.
- Preserve the fork's source revision and build settings in the benchmark output.

Acceptance:
- Require successful load and compute for the exact same Qwen3.5 GGUF.
- Require matched prompt token IDs, four-thread AVX2 settings, and short/long prefill and decode measurements.
- A major model-level improvement is the reason to pursue adoption. If this wholesale replacement does not materially improve the protected engine, reject it quickly rather than spending time porting it.

## Next experiments

After the first whole-runtime result, try other replacement boundaries rather than returning immediately to tiny tuning:
1. Swap the current custom CPU quantized projection backend wholesale for upstream ggml CPU execution while retaining the existing Qwen3.5 model loader and layer logic.
2. Run a second complete-runtime candidate only if it offers a genuinely different execution approach or a meaningful compatibility/performance advantage.

Experiments stay on isolated branches. Only measured, working improvements are eligible for promotion to `main`.

## Validation status

The branch-registration merge ran the ordinary Windows/Linux build and test checks, but its merge commit message did not contain the `[ik-runtime-swap]` and `[fullmodel]` workflow markers. Consequently, the complete-runtime benchmark and scoring steps were skipped; that run is not a performance result. The matched full-model benchmark must be run from this branch before this replacement can be accepted or rejected.
