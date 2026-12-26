# Inference engine status report — 26 December 2026

**Repository:** ThoroughSmile/NEW_1  
**Main HEAD before this report:** 84783b537d378e7c8d4e24301c2f91ddbb8d6cfc  
**Latest experimental commit:** 8eb17b82f0c74f1f35a0b675404cd22da2793384  
**Experimental branch:** experiment/q6k-r4-multiacc-20261226  
**Status:** Experimental optimization rejected. Main remains on the protected compact Q6_K R4 implementation.

## Current mainline baseline

The latest mainline matched result remains the Windows Actions run [51851654545](https://github.com/ThoroughSmile/NEW_1/actions/runs/51851654545), on code commit 4d8e78e, with 72.79% geometric-mean performance against pinned llama.cpp and 88.1% short decode. The status-report-only commit 84783b5 did not change runtime code.

Current-main projection profiling completed successfully in [run 51901523257](https://github.com/ThoroughSmile/NEW_1/actions/runs/51901523257). It measured 862.898 ms of projection time during a 1,352.133 ms prefill phase (63.82% of the phase), and 200.104 ms of projection time across the nine-step decode profile. The Q6_K tied output head token_embd.weight was 52.524 ms across nine measured calls, the largest individual decode projection. This motivated targeting the Q6_K R4 AVX2 output-head path.

## Experiment: four independent Q6_K R4 accumulation chains

Commit 8eb17b8 changed the R4 AVX2 kernel's single loop-carried FP32 accumulator into four independent partial accumulators. The quantized data layout, Q8_K activation quantization, dispatch, and fallback remained unchanged. The change applied to every eligible Q6_K single-token R4 projection, not only token_embd.weight.

Windows CI run [51905624729](https://github.com/ThoroughSmile/NEW_1/actions/runs/51905624729) completed the Release build, all five targeted correctness suites, model SHA-256 verification, and matched benchmark successfully.

| Matched phase | NEW_1 | llama.cpp | Relative |
|---|---:|---:|---:|
| Short prefill (140 tokens) | 103.77 t/s | 169.54 t/s | 61.20% |
| Short decode | 36.51 t/s | 43.94 t/s | 83.10% |
| Long prefill (1,036 tokens) | 109.80 t/s | 175.77 t/s | 62.47% |
| Long decode | 28.39 t/s | 40.89 t/s | 69.44% |

**Combined geometric mean: 68.54%.** The candidate did not improve the short-decode ratio and reduced the combined score versus the 72.79% mainline reference. The absolute runner throughput differs across runs, so the within-run ratios are the primary comparison.

**Decision: reject.** Do not merge 8eb17b8. It remains on its experimental branch for traceability. Main retains the original compact R4 accumulation path.

## Next work

1. Profile the experimental build by tensor to determine whether the four-accumulator change helps token_embd.weight but regresses the other Q6_K projections, or regresses all of them.
2. If the output head benefits independently, isolate that path by tensor name instead of changing every Q6_K R4 projection. Otherwise discard the multi-accumulator approach entirely.
3. Keep short-context decode as the nearest parity target. The requirement remains at least one category at or above 100% of llama.cpp; the current best measured short-decode result is 88.1%.
4. Promote only changes that pass the full Windows correctness and matched-throughput gates. Keep reports dated and include exact commit and run IDs.

## Follow-up profile: four-accumulator diagnosis

Candidate profile run [51906244874](https://github.com/ThoroughSmile/NEW_1/actions/runs/51906244874) completed successfully on the four-accumulator branch. Its nine-step decode profile recorded 274.852 ms total projection time, including 144.869 ms for Q6_K. The corresponding mainline profile in run 51901523257 recorded 200.104 ms total projection time, including 100.754 ms for Q6_K. These are separate hosted runner allocations, so the totals are diagnostic rather than a paired A/B.

The most relevant per-tensor readings were also worse on the candidate: token_embd.weight measured 69.386 ms vs. 52.524 ms on main, and blk.0.attn_qkv.weight measured 2.519 ms vs. 1.813 ms. This supports rejecting the dynamic four-entry vector-accumulator array; the candidate likely caused register spills or extra indexed vector traffic. Do not isolate or merge this implementation.

## Next experiment

Commit c7e4c23 on experiment/q6k-r4-twoacc-20261226 replaces the indexed four-element vector array with two named vector accumulators and a predictable even/odd group split. The Windows matched acceptance run is [51906564741](https://github.com/ThoroughSmile/NEW_1/actions/runs/51906564741). It remains experimental until the correctness suites and full-model ratios complete.

## Paired A/B: two named Q6_K R4 accumulators

To remove hosted-runner variance from the two-accumulator candidate result, workflow [51907391506](https://github.com/ThoroughSmile/NEW_1/actions/runs/51907391506) built current main and the experimental candidate in separate build directories on the same Windows runner, loaded the same SHA-256 verified model, verified identical prompt token IDs, and benchmarked both against the same pinned llama.cpp run.

| Engine | Short prefill | vs llama.cpp | Short decode | vs llama.cpp |
|---|---:|---:|---:|---:|
| Main control | 131.42 t/s | 60.27% | 44.276 t/s | 87.66% |
| Two-accumulator candidate | 132.30 t/s | 60.67% | 44.460 t/s | 88.02% |

**Paired short-decode gain: +0.42%.** This is not a material optimization and remains well below the 100% target. Decision: reject the two-accumulator change; do not merge commit c7e4c23. Preserve main's original Q6_K R4 implementation.

## Next direction

Stop iterating on the Q6_K R4 accumulator chain. The paired test showed that the hand-scheduled two-chain variant is effectively neutral. The next work should target a larger layer-execution scheduling bottleneck, especially recurrent Gated DeltaNet decode: compare the current per-head scheduling against the existing independent four-row tile scheduling experiment, with a fresh matched full-model benchmark on current main as the control.

## Final paired two-accumulator decision

The corrected same-run A/B workflow [51907391506](https://github.com/ThoroughSmile/NEW_1/actions/runs/51907391506) completed successfully. It built current main and the experimental candidate independently on one Windows runner, verified identical prompt-token IDs, used the same Qwen GGUF and four-thread AVX2/FMA settings, and compared both against one pinned llama.cpp run.

| Engine | Short prefill | vs llama.cpp | Short decode | vs llama.cpp |
|---|---:|---:|---:|---:|
| Main control | 131.42 t/s | 60.27% | 44.276 t/s | 87.66% |
| Two-accumulator candidate | 132.30 t/s | 60.67% | 44.460 t/s | 88.02% |

**Paired short-decode improvement: +0.42%.** This is too small to be a useful performance win, and the category remains below 100%. Decision: reject commit c7e4c23 and leave it off main.

## Next experiment: recurrent decode work scheduling

Stop tuning the Q6_K R4 accumulator chain. The next isolated candidate changes only Gated DeltaNet decode scheduling from one task per head (16 tasks for the target shape) to one task per independent four-value-row tile (512 tasks). The kernel math remains unchanged. This exposes more scheduling granularity but may add overhead; paired full-model short-decode measurement is required before promotion.

## Paired A/B: four-row Gated DeltaNet decode scheduling

Workflow [51907947224](https://github.com/ThoroughSmile/NEW_1/actions/runs/51907947224) compared current main with the isolated scheduler candidate on the same Windows runner, same verified GGUF, same prompt token IDs, same four-thread AVX2/FMA configuration, and the same pinned llama.cpp reference.

| Engine | Short prefill | vs llama.cpp | Short decode | vs llama.cpp |
|---|---:|---:|---:|---:|
| Main control | 107.58 t/s | 63.13% | 37.784 t/s | 84.67% |
| Four-row-tile scheduler | 106.55 t/s | 62.53% | 36.704 t/s | 82.25% |

**Paired short-decode change: -2.86%.** The finer task partition regressed both prefill and decode. Decision: reject `experiment/gdn-4row-tile-decode-20261226`; do not merge the scheduler change.

## Next direction

The last two paired experiments both regressed or were effectively neutral: Q6_K R4 named accumulators (+0.42%, rejected as immaterial) and GDN four-row task partitioning (-2.86%). Do not continue changing task granularity without profile evidence. Reassess the quantized projection kernels, which account for nearly all measured decode projection time, and select a structurally different Q4_K/Q6_K path with a plausible double-digit improvement before running another full acceptance cycle.

## GDN 512-task scheduler experiment: rejected

The independent full-model run [51907947193](https://github.com/ThoroughSmile/NEW_1/actions/runs/51907947193) passed the Windows Release build, all five Qwen3.5 recurrent/attention/quantized correctness suites, model verification, and matched benchmark. It measured 69.11% geometric-mean performance against pinned llama.cpp: 83.27% short decode (36.422 vs. 43.747 t/s), 70.41% long decode (28.272 vs. 40.153 t/s), with prefill at 61.42% short (105.09 vs. 171.11 t/s) and 63.35% long (110.82 vs. 174.92 t/s).

The same-run paired workflow [51907947224](https://github.com/ThoroughSmile/NEW_1/actions/runs/51907947224) compared the 512-task GDN tile scheduler with main: main delivered 37.784 t/s short decode, while the candidate delivered 36.704 t/s, a **2.86% regression**. Candidate/main relative-to-llama.cpp ratios were 82.25% vs. 84.67%. Decision: reject the 512-task scheduler; do not merge it.

## GDN grouped-tile scheduler experiment: in progress

Commit 9ad4c8c on `experiment/gdn-4row-tile-decode-20261226` keeps the four-row kernel math but groups eight adjacent tiles into one scheduled task. For the Qwen3.5 target shape, this exposes 64 tasks instead of 16 head-sized tasks or 512 single-tile tasks. The new candidate has passed source checkout; the full acceptance build and paired main/candidate benchmark are running as [51908550013](https://github.com/ThoroughSmile/NEW_1/actions/runs/51908550013) and [51908550054](https://github.com/ThoroughSmile/NEW_1/actions/runs/51908550054). No speedup is claimed until both finish.

## GDN grouped eight-tile task A/B: no improvement

The grouped 64-task candidate in commit 9ad4c8c passed the paired Windows build, verified-model check, matched prompt-ID check, and llama.cpp reference. Paired workflow [51908550054](https://github.com/ThoroughSmile/NEW_1/actions/runs/51908550054) measured main at 36.900 t/s short decode and the candidate at 36.757 t/s: **−0.39%**. Prefill was 107.10 vs. 107.47 t/s. This is effectively neutral, not a useful promotion. The independent full-model workflow [51908550013](https://github.com/ThoroughSmile/NEW_1/actions/runs/51908550013) has passed the build, all five correctness suites, and model verification; its matched full-model comparison is still running.

Decision so far: do not merge the GDN scheduler candidate. Keep the main head-level schedule unless the independent full-model run demonstrates a clear material benefit in another phase.

## GDN grouped eight-tile scheduler: final rejection

The independent full-model run [51908550013](https://github.com/ThoroughSmile/NEW_1/actions/runs/51908550013) passed the Windows Release build, all five targeted correctness suites, model hash verification, and the four-phase matched benchmark. It measured **67.38%** geometric-mean performance against llama.cpp: short prefill 63.45%, short decode 83.14% (28.291 vs. 34.028 t/s), long prefill 61.36%, and long decode 63.70% (20.497 vs. 32.177 t/s).

Paired workflow [51908550054](https://github.com/ThoroughSmile/NEW_1/actions/runs/51908550054) measured the grouped candidate at 36.757 t/s short decode vs. 36.900 t/s on main: **−0.39%**. Prefill was 107.47 vs. 107.10 t/s. Decision: reject the grouped scheduler; leave the original head-level schedule in main.

Both four-row scheduler variants are now closed: 512 single-tile tasks regressed short decode by 2.86%; eight tiles per task was neutral/slightly negative at −0.39%.

## Next target: Q6_K output-head compute

Return to the decode projection hotspot: Q6_K `token_embd.weight` uses the cached R4 layout and accounts for the largest measured single projection. The four-row kernel's dynamic and named multi-accumulator variants did not provide a material win. The next experiment will target the output-head R4 kernel's row-block reuse and Q8 activation reuse, with main as a paired control. Keep all changes isolated until the paired short-decode result is materially positive.

## Q6_K Q8 activation alignment: rejected

The final aligned-Q8 candidate at commit 042cd8b passed Windows Release, all five Qwen3.5 recurrent/attention/quantized correctness suites, model verification, and the four-phase matched benchmark in [run 51909545004](https://github.com/ThoroughSmile/NEW_1/actions/runs/51909545004). It scored **66.63%** overall: short prefill 60.77%, short decode 77.42% (33.412 vs. 43.158 t/s), long prefill 62.00%, and long decode 67.55% (27.086 vs. 40.099 t/s).

Paired same-run A/B [51909578932](https://github.com/ThoroughSmile/NEW_1/actions/runs/51909578932) measured main at 38.968 t/s short decode and the aligned-Q8 candidate at 36.779 t/s: **−5.62%**. Short prefill also fell from 107.98 to 100.06 t/s. Decision: reject the aligned activation layout and aligned AVX2 loads; do not merge.

## Next experiment: paired R8 output-head kernel

Stop changing the Q8 activation layout. The next candidate keeps the existing compact Q8 block and current R4 weight repack, but processes two adjacent R4 row groups together as one eight-output-row tile. It will load each Q8 activation vector once and reuse that register value in both R4 computations. The expected benefit is fewer activation-load instructions and fewer per-group loop iterations without expanding the weight cache. This remains experimental and must beat a same-run main control by a material margin.

## Q6_K R8 paired-output experiment: paired result rejected

The same-run Windows comparison [51910555670](https://github.com/ThoroughSmile/NEW_1/actions/runs/51910555670) built current main and the R8 candidate with identical flags and verified the same Qwen3.5 model and prompt tokens. Main measured 36.824 t/s short decode; R8 measured 33.426 t/s: **−9.23%**. Prefill was 107.85 t/s on main vs. 104.81 t/s on R8. The candidate is rejected and will not be merged.

The first full correctness run [51910573071](https://github.com/ThoroughSmile/NEW_1/actions/runs/51910573071) exposed a test-fixture sizing mistake after expanding the Q6_K R4 fixture from 8 to 16 output rows: the fixture was 16 rows while the test still allocated an 8-element output span. The fixture consumer was corrected in commit b0295e9; the corrected full acceptance run is [51910890037](https://github.com/ThoroughSmile/NEW_1/actions/runs/51910890037). The corrected run passed the build, recurrent, attention, CPU operator, and expanded Q6_K weight tests, then entered the four-phase matched benchmark.

Decision: the R8 paired-output design is rejected on paired performance. Keep the R4 implementation on main. Do not merge any R8 code.

## Q6_K R8 paired-output kernel: final rejection

The corrected 16-row Q6_K R4/R8 correctness run [51910890037](https://github.com/ThoroughSmile/NEW_1/actions/runs/51910890037) passed the Windows Release build, recurrent/attention/CPU-operator tests, and the expanded Q6_K weight test covering two paired eight-row groups. Its four-phase matched run scored **65.83%** overall: short prefill 61.24%, short decode 75.62% (34.080 vs. 45.073 t/s), long prefill 62.69%, and long decode 64.67% (27.077 vs. 41.873 t/s).

Paired same-run workflow [51910555670](https://github.com/ThoroughSmile/NEW_1/actions/runs/51910555670) measured main at 36.824 t/s short decode and the R8 candidate at 33.426 t/s: **−9.23%**. Decision: reject the paired R8 kernel and leave the R4 kernel on main. Do not merge branch `experiment/q6k-r8-paired-output-20261226`.

## Next investigation

The R8 attempt increased simultaneous weight streams and accumulator state without paying back its saved Q8 load. Stop widening the output-row tile. The next investigation should focus on the R4 output-head weight stream itself (address alignment and cache-line behavior), while retaining one four-row accumulator group. Any repacked-layout change must account for the actual base-pointer alignment of the weight cache; merely moving offsets inside an unaligned byte vector does not guarantee aligned AVX2 loads.

## Q6_K aligned R4 weight cache layout: rejected

The candidate at commit ed24529 passed Windows Release, all five targeted Qwen3.5 correctness suites, SHA-256 model verification, and the full four-phase matched benchmark in [run 51911920089](https://github.com/ThoroughSmile/NEW_1/actions/runs/51911920089). It scored **69.02%** overall: short prefill 60.31%, short decode 85.84% (45.386 vs. 52.874 t/s), long prefill 62.20%, and long decode 70.49% (34.584 vs. 49.063 t/s).

Same-run paired workflow [51911908643](https://github.com/ThoroughSmile/NEW_1/actions/runs/51911908643) measured main at 37.026 t/s short decode and the aligned R4 candidate at 36.705 t/s: **−0.87%**. Short prefill changed from 106.75 to 107.92 t/s (+1.1%) but this is not a decode improvement. Decision: reject the padded 864-byte R4 block layout and keep the original 840-byte R4 block in main.

## Next direction

The Q6_K output-head microkernel path has now had multiple paired experiments: two accumulators (+0.42%, too small), R8 pairing (−9.23%), Q8 activation alignment (−5.62%), and padded R4 weight alignment (−0.87%). Stop spending cycles on this R4 layout. Re-evaluate broader CPU execution and Q4_K matvec/matmul paths against the actual profiler hotspot distribution; require a material paired improvement before promoting anything.
