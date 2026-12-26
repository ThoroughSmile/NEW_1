# Inference engine status report — 26 December 2026

**Repository:** ThoroughSmile/NEW_1  
**Current main HEAD before this profile refinement:** 745ec2d69c584cbd13bdad589416fb39610ff806  
**Protected baseline:** 4d8e78e0a7e1f47d674b55018f027146ec1fd1f3  
**Latest accepted runtime addition:** persistent KV-panel decode cache, promoted with commit 6d7fbc8a649f8183c087050f272c6f6e643cfbfc  
**Status:** KV caching is accepted and frozen after a +22.60% paired long-decode gain. Further KV variants are paused. The next focus is prefill, beginning with a current-main profile refresh; no new runtime hypothesis will be implemented until that profile identifies a distinct bottleneck.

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


---

# Management correction and execution rules — 26 December 2026

## Current assessment

The recent kernel-tuning cycle did not deliver a validated runtime improvement to `main`. The Q6_K accumulator, activation-layout, paired-output, aligned-weight, and Gated DeltaNet scheduling candidates were either neutral or slower in same-run comparisons. They were correctly kept out of `main`, but repeatedly exploring closely related variants consumed substantial effort without moving the engine toward parity.

The repository comparison confirms that `main` advanced 14 commits beyond runtime baseline `4d8e78e`, but those commits changed only the two files under `docs/status/`. **No runtime-engine code was promoted during that interval.** Documentation and experiment activity must not be represented as engine progress.

The current best documented reference remains **72.79% geometric-mean performance against llama.cpp and 88.1% in short decode**. These are historical measured results, not a claim about a new improvement. The required result—at least one end-to-end category at or above 100% of llama.cpp—has not been achieved.

Hosted Windows CI comparisons are useful for controlled A/B decisions, but they do not establish final performance on the target laptop. Final acceptance must also be measured on the actual target hardware with equivalent model, prompt, thread, and runtime settings. CPU and Radeon GPU results must be reported separately; GPU acceleration is not considered implemented until it is exercised and measured on the target machine.

## Root cause of wasted effort

The recent work over-focused on local changes to the Q6_K R4 output-head path and GDN scheduling. The measured hotspots were treated as invitations to keep modifying their implementation, rather than as evidence to compare fundamentally different execution strategies. Variants were repeatedly proposed without a sufficiently strong estimate of their end-to-end upside. Several changes improved an isolated idea on paper but failed to improve the complete workload.

The failure was not a shortage of commits or tests. It was poor experiment selection: too many narrow variations, insufficient predicted impact, and no hard stop soon enough when paired results were neutral or negative.

## Mandatory countermeasures

These rules govern future inference-engine work. They are intended to prevent another multi-day cycle of low-value kernel variations.

1. **Start from the end-to-end profile, not from a kernel that is convenient to edit.** Profile the current `main` build on representative short decode, long decode, short prefill, and long prefill workloads. Rank costs by contribution to total phase time. A kernel is not eligible for optimization merely because it is visible in a profile; it must materially constrain a target category or be part of a clearly demonstrated critical path.

2. **Require a written, quantified hypothesis before implementation.** Every proposed change must state: the measured bottleneck; the fraction of end-to-end time it consumes; the structural change being made; the expected end-to-end gain; the affected workloads; and an explicit kill threshold. If the expected impact cannot be quantified from evidence, do not start coding it.

3. **Prefer architectural changes over parameter permutations.** Do not spend another cycle changing accumulator counts, row widths, padding, alignment, or task grouping within the same kernel family unless new profiling evidence identifies that exact mechanism as the limiting factor. The next candidate must test a meaningfully different execution strategy—such as operator fusion, weight/activation reuse across a larger tile, reduced memory traffic, improved layer-level scheduling, or a genuinely useful CPU/GPU division of work—and must be selected because the profile supports it.

4. **Control experiment churn and GitHub/context overhead.** GitHub activity is support work, not the deliverable. Do not spend hours creating branches, triggering repetitive workflows, inspecting the same files or logs, rewriting status reports, or performing repository housekeeping that does not change the engine or resolve a concrete blocker. Keep repository administration and progress-report maintenance to at most 10% of a work session (or 10 minutes, whichever comes first); exclude necessary code changes and a genuinely required benchmark run from that cap. Batch repository inspection into one pass, reuse already retrieved evidence, keep working notes short, and do not re-fetch or restate large histories unless new evidence requires it. Do not create a branch, workflow, or status-only commit merely to look busy. When the next step is clear, return to implementation; when it is not, identify the specific missing evidence or blocker in one concise note and stop administrative looping. A work session must prioritize a substantive runtime change or a decisive measurement, not GitHub activity or context consumption.

5. **Enforce a matched end-to-end A/B gate with a proportional regression budget.** Compare candidate and current `main` on the same runner, same build flags, same verified model hash, same prompt-token IDs, same thread settings, and same pinned llama.cpp build. Use repeated measurements and compare medians. A candidate must deliver at least a **3% paired improvement in its declared end-to-end target category**. The largest positive category gain is the target gain; each of the other three required categories is evaluated independently against the same-run main control. The maximum permitted regression in each other category is **1% for every 5% of target gain**, calculated linearly as `max_regression_pct = target_gain_pct / 5` using unrounded values. Examples: +5% target gain permits at most -1% in each other category; +10% permits -2%; +22.26% permits -4.452%. Improvements in one non-target category do not offset a regression in another, and gains are not summed across categories. A result under 1% is rejected as noise-level/no useful gain. A 1–3% target result gets at most one controlled repeat; it is rejected unless the gain becomes repeatable and the proportional gate passes. Do not redefine success after seeing the result.

6. **Limit each hypothesis to one implementation and one materially different fallback.** Do not create a sequence of branches that test tiny permutations of the same failed idea. If the primary implementation fails its kill threshold, record the result, close the line of investigation, and move to a different bottleneck or architecture. Reopening a rejected idea requires new profile evidence, not a renamed branch or a different parameter value.

7. **No unbudgeted regressions disguised as progress.** A trade-off is allowed only within the independently calculated proportional regression budget in rule 5; no category may borrow another category's improvement to exceed its own limit. Keep the baseline on `main` intact. Only code that passes correctness, matched end-to-end performance, and target-hardware acceptance is promoted to `main`. All status reports must distinguish code merged to `main`, isolated experiments, completed tests, and measured performance. A report-only commit is repository maintenance, not engine progress.

8. **Make the target machine the final authority.** CI is for repeatable screening and controlled comparisons. The final result must be confirmed on the user's actual hardware. Record CPU-only and GPU-assisted results separately, including device utilization and transfer overhead where applicable. A backend that compiles or detects a GPU but does not produce a measured end-to-end improvement is not a completed acceleration path.

9. **Keep the goal visible in every report.** Every update must include the current best ratio to llama.cpp for all four categories, the best category, the latest paired change, the cumulative runtime-code commits on `main`, and the remaining gap to 100%. The report must end with the next single highest-value experiment and its pass/fail criterion. Do not list speculative work as progress.

## Immediate direction

Stop further Q6_K R4 microkernel variations and stop further GDN task-granularity permutations. Those investigation lines have exhausted the evidence available from the current experiments.

The next work item is a new end-to-end architecture investigation, selected from the actual current-main profile. It must compare materially different approaches to the dominant cost rather than retune the same code path. Priority is to identify a structural reduction in total projection/layer execution cost and determine whether CPU execution, memory movement, fusion, or a measured hybrid CPU/GPU path offers the largest end-to-end opportunity on the target hardware.

The first deliverable for that work is not another status-only commit or another speculative kernel. It is a tested candidate with:
- a measured bottleneck and quantified opportunity;
- a substantive runtime-code change;
- passing focused correctness tests;
- a same-run paired benchmark against current `main`;
- a clear end-to-end gain in at least one category; and
- a promotion to `main` only after the acceptance gates pass.

## Accountability state

- **100% of llama.cpp in at least one category:** not achieved.
- **Validated runtime improvement from the latest kernel-tuning cycle:** none.
- **Latest mainline runtime-code baseline:** `4d8e78e`.
- **Latest main HEAD before this addendum:** `2f58cc0`; the 14 commits since the runtime baseline were status documentation only.
- **Rejected experiments:** remain unpromoted; their negative results are retained as evidence to prevent repetition.
- **Next success condition:** a materially different, correctness-tested runtime implementation that beats the same-run llama.cpp baseline in at least one end-to-end category and is then promoted to `main`.

This addendum supersedes earlier forward-looking "next experiment" notes in this report where those notes propose additional variations of the rejected Q6_K R4 or GDN scheduling approaches.

## Historical measured-candidate checkpoint: same-run result rejected

The historical checkpoint `ead469817b91db61c84616d50bd251ecf8b5056c` had an earlier separate-run report of 100.47% short decode and 94.88% long decode. A controlled same-run Windows A/B against current main in [run 51912745841](https://github.com/ThoroughSmile/NEW_1/actions/runs/51912745841) did not reproduce that result: main measured 36.210 t/s short decode and the historical candidate 35.080 t/s, **−3.12%**. Against the same pinned llama.cpp run, main was 83.07% and the historical candidate 80.48%. Do not restore the old branch wholesale.

## Isolated GDN pre-scaled-key decode test: in progress

Commit d68d055 on `experiment/gdn-serial-prescaled-key-step-20261226` replaces only the current four-row Gated DeltaNet decode-step function with the historical pre-scaled-key serial state-column implementation; current state structures, GDN prefill, attention, Q6_K, Q4_K, and runtime remain unchanged. The independent Windows full-model run is [51913288890](https://github.com/ThoroughSmile/NEW_1/actions/runs/51913288890), which passed the Release build and all five targeted correctness suites and reported 69.12% overall. A same-run main/candidate A/B is [51913315670](https://github.com/ThoroughSmile/NEW_1/actions/runs/51913315670); its two Release builds passed and it is still verifying/downloading the matched model before the short-decode comparison. No speedup is claimed yet.


## Status correction and experiment ledger — December 26, 2026

The previously pending GDN pre-scaled-key A/B is complete. In [run 51913315670](https://github.com/ThoroughSmile/NEW_1/actions/runs/51913315670), current main measured 29.925 decode tok/s and the candidate measured 29.144 tok/s (**−2.61%**); prefill was effectively unchanged and slightly slower. The GDN pre-scaled-key candidate is rejected and must not be retested as-is.

The Q4_K streaming-SwiGLU candidate is also closed. Its long paired test improved prefill only 0.50% and regressed decode 1.19%; its short-prompt results were not repeatable. It remains off main. The long llama.cpp reference step had a workflow command-line formatting failure, but that does not change the candidate-vs-main rejection.

The append-only test and experiment record is now maintained at [docs/EXPERIMENT_LEDGER.md](../EXPERIMENT_LEDGER.md). It contains source/runtime fingerprints, model and prompt hashes, build/thread settings, run IDs, test results, and explicit no-repeat decisions. New tests must be checked against that ledger before launch.


## Mixed Q4_K/Q6_K decode scheduler — December 26, 2026 checkpoint

A new experimental candidate has been implemented on `experiment/mixed-q4k-q6k-decode-scheduler-20261226`. It shares the Q8_K activation pack between the recurrent Q6_K QKV projection and Q4_K gate projection, then assigns their row groups to one four-worker queue. The dispatch is guarded to the recurrent six-Q6-groups-per-Q4-group shape; other cases retain the existing fallback. The Q4_K and Q6_K prefill paths and Vulkan dispatch were not changed.

**Validated:** Windows Release/AVX2 build succeeded, all five targeted Qwen3.5 test suites passed, and the new mixed-pair differential test is included. The verified model fingerprint is `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`. Full validation run: [51917614832](https://github.com/ThoroughSmile/NEW_1/actions/runs/51917614832).

**Not yet validated:** performance. A separate paired main-vs-candidate workflow is building both runtimes with the same settings and will compare short decode with identical prompt token IDs: [51917821247](https://github.com/ThoroughSmile/NEW_1/actions/runs/51917821247). Do not promote this candidate unless short decode improves by at least 3% and prefill does not regress by more than 1%. It remains experimental and the main runtime is unchanged.

The push trigger on the existing acceptance workflow caused duplicate runs for intermediate per-file commits. The experiment ledger records every run and identifies the final-source run as authoritative. Future multi-file updates will be committed in one Git tree/commit to avoid repeating acceptance on intermediate states. See [docs/EXPERIMENT_LEDGER.md](../EXPERIMENT_LEDGER.md) for the experiment, fingerprints, results, and no-repeat rules.


## Mixed Q4_K/Q6_K decode scheduler — final result and rejection

The candidate compiled successfully and all five targeted correctness suites passed, but the paired performance test rejected it. In [run 51917821247](https://github.com/ThoroughSmile/NEW_1/actions/runs/51917821247), same-run 4-worker Windows results were:

| Engine | Short prefill | Short decode |
|---|---:|---:|
| current main | 103.08 tok/s | 39.375 tok/s |
| mixed Q4_K/Q6_K candidate | 100.31 tok/s | 37.435 tok/s |
| pinned llama.cpp | 170.64 tok/s | 44.835 tok/s |

The candidate regressed **2.69% in prefill and 4.93% in decode** relative to main. It is rejected, stays off main, and will not be retested as-is. This is a measured negative result, not a pending test. The independent run [51917614832](https://github.com/ThoroughSmile/NEW_1/actions/runs/51917614832) confirms its build and all five targeted suites passed; its model/prompt results are kept separately from the paired comparison. The append-only experiment ledger contains the full run fingerprints and measurements.


## D3D11 Windows bridge validation — December 26, 2026

The new D3D11 bridge startup/fallback tests passed. The hosted benchmark completed, but the runner exposed only Microsoft Hyper-V video and software WARP. It did not expose a physical GPU. WARP prefill/decode were 6.00/0.46 tok/s versus 158.44/44.43 tok/s on CPU; these figures do not predict R7 M460 performance. Physical-GPU operator correctness was skipped by the workflow as designed. No target Radeon performance claim is made. See [docs/HARDWARE_GPU_EXECUTION.md](../HARDWARE_GPU_EXECUTION.md) and [the experiment ledger](../EXPERIMENT_LEDGER.md).


## Q6_K output-head substitution — final result and rejection

The isolated ggml batch-one output-head route passed the Release build and all five targeted correctness suites. Its marker confirmed the new path actually executed. The same-run paired benchmark [51922679625](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922679625) rejected it:

| Engine | Prefill | Decode |
|---|---:|---:|
| current main | 119.64 tok/s | 43.313 tok/s |
| Q6_K output-head candidate | 122.74 tok/s | 39.436 tok/s |
| pinned llama.cpp | 216.72 tok/s | 51.106 tok/s |

The candidate gained 2.60% prefill but lost 8.95% decode relative to main. It is rejected, remains off main, and will not be retested as-is. This closes the upstream Q6_K batch-one substitution hypothesis. Full details and model/prompt fingerprints are in [docs/EXPERIMENT_LEDGER.md](../EXPERIMENT_LEDGER.md).


## Q6_K output-head graph backend — final diagnostic and next architecture

The backend-enabled full run [51922679546](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922679546) completed. With upstream Q8_0/Q6_K/Q5_K prefill routes enabled, it achieved 90.05 tok/s short prefill and 96.12 tok/s long prefill versus 157.17/158.00 tok/s for llama.cpp; decode was 25.62/19.58 versus 34.01/31.42 tok/s. This broad configuration remains below llama.cpp and is not suitable for promotion.

The isolated batch-one Q6_K output-head graph route was rejected by paired run [51922679625](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922679625): -8.95% decode. It will not be retested.

The next investigation bypasses the per-token ggml graph completely and calls the pinned Q6_K×Q8_K AVX2 dot function directly for each output row, with one shared activation quantization and NEW_1's persistent row scheduler. The native R4 kernel remains the fallback. Its single paired acceptance test requires +3% decode and no worse than -1% prefill. Exact hypothesis, fingerprints, and no-repeat rules are in the experiment ledger.


## Direct Q6_K output-head vecdot — validation in progress

Candidate commit `9b5ae01` adds a separate opt-in direct AVX2 Q6_K × Q8_K row-dot path for `token_embd.weight` at batch size one. It quantizes the activation once, then calls the pinned ggml row-dot directly across output rows using NEW_1's worker pool. It does not enable ggml graph projection or alter prefill. The native R4 implementation remains the fallback.

Full validation: [51924080096](https://github.com/ThoroughSmile/NEW_1/actions/runs/51924080096). Paired main-vs-candidate: [51924080194](https://github.com/ThoroughSmile/NEW_1/actions/runs/51924080194). Both are currently building. The acceptance gate remains +3% decode and no worse than -1% prefill; no promotion before the paired test passes.


## Direct Q6_K output-head vecdot — rejected

The direct row-dot candidate compiled but failed its new dequantized-reference correctness test. The paired diagnostic [51924080194](https://github.com/ThoroughSmile/NEW_1/actions/runs/51924080194) also showed it slower than main in both phases:

| Engine | Prefill | Decode |
|---|---:|---:|
| current main | 107.74 tok/s | 28.267 tok/s |
| direct-dot candidate | 103.47 tok/s | 27.828 tok/s |
| pinned llama.cpp | 168.45 tok/s | 34.774 tok/s |

The direct path was confirmed active. It regressed 3.96% prefill and 1.55% decode; it is rejected and will not be retested. A test-only diagnostic [51924567943](https://github.com/ThoroughSmile/NEW_1/actions/runs/51924567943) is comparing its output to the native R4 fallback and dequantized reference to identify the exact numerical mismatch; that run is not a performance test. The ledger contains the source and run fingerprints.


### Direct vecdot numeric diagnostic — final

Diagnostic run [51924567943](https://github.com/ThoroughSmile/NEW_1/actions/runs/51924567943) confirms the direct Q6_K integration is numerically wrong: on the first failing row, direct output was 0.0, native R4 output -925.274, and dequantized reference -928.426 (allowed error 461.877; native R4 error 3.151). The fixture/reference are valid; the direct call returns zero. The experiment remains rejected and is closed, with no further benchmark run.


## Next measured prefill candidate — Q4_K AVX2 panel unpack

The mainline Qwen3.5 projection profile shows 48 FFN gate/up Q4_K tensors consume 94.512 MiB of encoded weights (about 176.18 million Q4_K values) and 251.398 ms in the 140-token prompt pass. The current tiled kernel expands those packed nibbles with scalar loops despite an existing AVX2 helper that expands low/high nibbles from a 32-byte block at once.

The next experiment replaces only that scalar Q4_K panel-unpack loop with the existing AVX2 nibble-unpack primitive. Its paired acceptance gate is +3% short-prefill throughput with no worse than -1% decode regression. Existing dequantized-reference tests cover the tiled Q4_K path. Details and no-repeat rules are in the experiment ledger.


## Q4_K AVX2 tiled panel unpack — validation in progress

The new candidate replaces the scalar low/high nibble expansion inside the Q4_K tiled panel loader with four calls to the existing AVX2 nibble-unpack primitive per 256-value Q4_K block. It does not change Q4_K arithmetic or scheduling. The profile shows the 48 FFN gate/up Q4_K weights process 94.512 MiB per 140-token prompt and consume 251.398 ms across their individual projections.

Full validation: [51925335853](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335853). Paired main-vs-candidate, short and long prefill: [51925335991](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335991). Both are active; no speedup is claimed until the paired gate passes.


## Q4_K AVX2 tiled panel unpack — accepted and promoted

The scalar Q4_K nibble-expansion loop has been replaced with the existing AVX2 nibble-unpack helper. Windows Release build and all five targeted Qwen3.5 test suites passed in [full validation run 51925335853](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335853).

The paired same-run comparison [51925335991](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335991) passed the acceptance gate:

| Phase | Prefill vs main | Decode vs main |
|---|---:|---:|
| 140-token prompt | **+10.90%** | +0.32% |
| 1,036-token prompt | +0.44% | -0.59% |

Both prefill phases stayed within the -1% regression limit and both decode phases stayed within the -1% limit. The short-prefill gain exceeded the +3% requirement. The runtime change is now promoted to `main`; the paired workflow remains experiment-only. The standard mainline Windows acceptance run will verify the promoted commit.


## Q4_K AVX2 panel unpack — passed and promoted

The candidate replaced scalar Q4_K low/high nibble expansion with four existing AVX2 unpack calls per 256-value Q4_K block. Full Windows correctness passed: all five targeted suites green, model SHA verified, full candidate-vs-llama benchmark completed ([run 51925335853](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335853)).

The paired comparison passed its recorded gate ([run 51925335991](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335991)):

| Prompt | Main prefill | Promoted change | Gain |
|---|---:|---:|---:|
| 140 tokens | 144.71 tok/s | 160.40 tok/s | **+10.90%** |
| 1,036 tokens | 157.32 tok/s | 158.01 tok/s | **+0.44%** |

Decode changed +0.32% on the short prompt and -0.59% on the long prompt. Both stayed within the 1% guardrail. The exact tested source change was promoted to main; no rejected graph or direct-dot Q6_K experiments were merged. Raw paired artifact: `17903786160`.


## Next candidate — parallel AVX2 SwiGLU

The Qwen3.5 FFN profile attributes approximately 92 ms per 140-token prefill to SwiGLU across 24 layers (about 6.8% of total prefill). The current AVX2 implementation is a single-thread loop over approximately 12.0 million values per prompt, even though the surrounding matrix projections use the persistent four-worker CPU pool.

The proposed candidate parallelizes independent 8-float AVX2 blocks through that existing pool above an 8,192-element threshold; smaller calls remain serial, and the vector math is unchanged. The paired acceptance gate requires +3% prefill in one prompt phase, no worse than -1% in the other phase, and no worse than -1% decode. Exact implementation and kill criteria are in the experiment ledger.


## Parallel AVX2 SwiGLU — validation in progress

Candidate `83acb0d` parallelizes large SwiGLU AVX2 batches across NEW_1's persistent four-worker pool, preserving the AVX2 sigmoid math and serial behavior for small calls. A 65,539-value scalar-reference test covers the parallel path, in-place reuse, extreme inputs and a 3-value tail.

Full Windows correctness: [51926586628](https://github.com/ThoroughSmile/NEW_1/actions/runs/51926586628). Paired short/long main-vs-candidate test: [51926586737](https://github.com/ThoroughSmile/NEW_1/actions/runs/51926586737). Both are active. The runtime marker must appear before a candidate benchmark is considered valid; no promotion before the recorded performance gate passes.


## Parallel AVX2 SwiGLU — rejected

The candidate compiled and passed all five correctness suites, including its 65,539-value scalar-reference and in-place test. The runtime marker confirmed parallel SwiGLU actually ran. However, the paired same-run benchmark [51926586737](https://github.com/ThoroughSmile/NEW_1/actions/runs/51926586737) showed only +0.23% short-prefill and +0.48% long-prefill throughput; decode changed +0.01% and -0.10%. Both prefill gains are below the 1% kill threshold. Candidate is rejected and remains off main; no grain-size variants will be tried. Full correctness run: [51926586628](https://github.com/ThoroughSmile/NEW_1/actions/runs/51926586628).


## Experiment selection and current-main profile refresh

The Q4_K AVX2 panel-unpack change is the latest validated runtime promotion. Parallel SwiGLU was fully tested and rejected (+0.23% short and +0.48% long prefill). Historical Q6_K output-head variants are closed, and prior Q4_K direct-panel variants regressed long prefill. The old Q6_K “parallel activation pack” branch had explicitly reverted its panel-pack regression, so it is not a new candidate.

I am refreshing the projection profile on current main after the Q4_K promotion. This is a profile-only run to identify the next dominant Q4_K/Q6_K kernel stage; no code change or benchmark result is claimed by this step.


## Current-main projection profile — completed

Profile run [51929120357](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929120357) completed on the promoted runtime, Windows Release/AVX2, four workers and five measured repetitions. Artifact: `17904428407`.

| Metric | Result |
|---|---:|
| 140-token prefill | 1,048.988 ms |
| Total profiled projections | 643.965 ms (61.39%) |
| Q4_K projection time | 356.580 ms |
| Q6_K projection time | 191.804 ms |
| Q5_K projection time | 43.969 ms |
| Q8_0 projection time | 43.448 ms |
| Nine-step decode projection sum | 179.541 ms |
| Q6_K decode projection time | 96.985 ms |
| Tied output-head Q6_K | 54.227 ms / nine calls |

The Q6_K output-head decode path remains the single largest decode projection, but all recent R4/R8/activation-layout variants failed the paired gate; that investigation stays closed. The next, separate prefill target is the Q6_K tiled panel loader’s scalar +128 bias-correction reduction. Across the model’s 1,644,544 Q6_K blocks, its 16×16 scalar sum loop performs approximately 421 million integer additions per prompt. An exact AVX2 pairwise reduction can replace those sums without changing quantization or floating-point math.

## Next experiment — Q6_K AVX2 panel bias-sum reduction

Candidate `EXP-2026-12-26-Q6K-PANEL-BIAS-SUM-AVX2` will vectorize only the Q6_K panel bias-correction sums in `unpack_q6k_panel`. It will sum two adjacent 16-value subblocks per 32-byte AVX2 load and retain exact integer results. The Q6_K tiled prefill path represents 18.3% of measured prefill time (191.8 ms of 1,049 ms). The target is at least +3% end-to-end prefill, with less than 1% decode regression; the existing Q6_K R4 decode path remains unchanged. The detailed arithmetic and kill threshold are in the experiment ledger.


## Q6_K AVX2 panel bias-sum candidate — implementation checkpoint

Candidate `ce5fcb4` changes only Q6_K tiled prefill panel unpack: it replaces each 16-value scalar centered-sum loop with an exact AVX2 byte-sum reduction across two adjacent Q6_K subblocks. The output correction still uses the same signed scales and integer arithmetic. The Q6_K R4 decode/output-head path is untouched.

The current-main profile [51929120357](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929120357) measured 191.804 ms of Q6_K projections during a 1,048.988 ms 140-token prefill, with 1,644,544 Q6_K blocks processed. Existing tiled Q6_K tests validate 257-token and 13-token cases against dequantized references, including irregular output-row tails.

Full Windows correctness: [51929734904](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929734904). Paired main-vs-candidate short/long benchmark: [51929734934](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929734934). The paired workflow requires the new runtime marker and exact prompt-ID matches. No promotion until both the correctness suite and prefill/decode acceptance gate pass.


## Q6_K AVX2 panel bias-sum — first A/B and controlled repeat

Full Release correctness passed in [51929734904](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929734904), including all five Qwen3.5 suites. The paired test [51929734934](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929734934) confirmed the SIMD path was active and prompt IDs matched.

| Prompt | Main prefill | Candidate prefill | Gain | Decode change |
|---|---:|---:|---:|---:|
| 140 tokens | 139.38 tok/s | 141.71 tok/s | +1.67% | +0.31% |
| 1,036 tokens | 137.55 tok/s | 138.42 tok/s | +0.63% | -0.50% |

This does not meet the +3% acceptance threshold, but falls in the predefined 1–3% band. Exactly one controlled repeat is authorized: three fresh engine processes per side and prompt length, alternating control/candidate run order and using median throughput. Kernel source remains frozen at ce5fcb4; no parameter or source variants will be attempted. The candidate stays off main pending this final decision.


The single permitted median-based repeat is running in [51932551191](https://github.com/ThoroughSmile/NEW_1/actions/runs/51932551191). It changes only the experiment workflow, not runtime code. Three alternating control/candidate process runs will be measured for each prompt length; the median is the final decision input.


## Controlled repeat workflow correction

The first median-repeat attempt [51932551191](https://github.com/ThoroughSmile/NEW_1/actions/runs/51932551191) successfully built both binaries and verified the model, but the shell loop failed before launching inference because an escaped array variable was treated literally. No model measurements were collected. The workflow-only correction is `cd852326ebc7afb4220ec9a9da38b5f35e2221b0`; the kernel source is unchanged. The one authorized measurement repeat remains pending.


---

# Status correction and execution checkpoint — 26 December 2026

## Q6_K AVX2 panel bias-sum — final rejection

The one permitted controlled repeat completed its model runs, token-ID checks, candidate-path marker checks, and median comparisons in [run 51932935128](https://github.com/ThoroughSmile/NEW_1/actions/runs/51932935128). The workflow conclusion is **failure because the acceptance gate rejected the candidate**, not because the build or measurement failed.

| Metric | Main median | Candidate median | Change |
|---|---:|---:|---:|
| Short prefill | 206.80 tok/s | 211.22 tok/s | **+2.14%** |
| Long prefill | 206.67 tok/s | 207.46 tok/s | **+0.38%** |
| Short decode | — | — | +0.22% |
| Long decode | — | — | +0.44% |

The prefill target was +3% in at least one prompt phase, with no worse than -1% in any required phase. Neither prefill phase reached +3%. The single allowed repeat is consumed. Candidate source `ce5fcb4b52e86c49849cbeeecf845a93d630aee5` remains off main and is closed: no more variants, repeats, or workflow repairs for this candidate.

The run's measured median samples were:
- Short main: 206.03, 207.28, 206.80 tok/s; candidate: 211.22, 212.27, 210.70 tok/s.
- Long main: 207.60, 206.51, 206.67 tok/s; candidate: 207.71, 207.46, 206.91 tok/s.

## Current verified runtime checkpoint — promoted Q4_K panel unpack

The +10.90% short-prefill improvement from the Q4_K AVX2 panel-unpack change remains in the mainline source. It is a paired gain against the immediately preceding NEW_1 build, not a claim that NEW_1 exceeds llama.cpp. The same accepted change delivered +0.44% long prefill, +0.32% short decode, and -0.59% long decode against its paired main control, all within the declared guardrail. The exact tested change was promoted; see [paired run 51925335991](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335991).

The latest available four-phase full-model comparison on that promoted source is [run 51925335853](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335853), using the verified Qwen3.5 0.8B Q4_K_M model, four CPU workers, AVX2/FMA, and matched llama.cpp prompts:

| End-to-end category | NEW_1 / llama.cpp | Gap to parity |
|---|---:|---:|
| Short prefill | 63.98% | 36.02 percentage points |
| Short decode | **86.40%** | **13.60 percentage points** |
| Long prefill | 62.98% | 37.02 percentage points |
| Long decode | 69.88% | 30.12 percentage points |

**Four-phase geometric mean: 70.23%. Best category: short decode at 86.40%.** No category has reached 100%.

Since protected runtime baseline `4d8e78e0a7e1f47d674b55018f027146ec1fd1f3`, one validated runtime optimization has been promoted: Q4_K AVX2 tiled-panel nibble unpack. The 46 commits in the broader mainline history are not 46 runtime improvements; most are experiment records, status, workflow, or test changes. The latest Q6_K bias-sum experiment added no runtime change to main.

## Process correction — unqualified Q4_K CPU_REPACK proposal withdrawn

A proposed opt-in Q4_K gate/up CPU_REPACK route was started before a written estimate of its end-to-end upside and before the required four-category critical-path evidence was assembled. It was not a fresh direction: commit `7207141cc903da9e1dae3855818dfff9605100c1` already added the analogous Q4_K 8x8 interleaved gate/up route, and `97cf1d675196a512eb45aae9c581e29d798cbb48` removed it and restored the measured 2x8 tiled dispatch. The earlier 8x8 single-projection route was also superseded by `65f4128bf37028adfd83870752e3dd781c644698`. This confirms that the CPU_REPACK proposal would have repeated an already-reversed strategy under a different backend wrapper.

The unqualified candidate failed the mandatory experiment-selection rules and was withdrawn before workflow creation or performance testing. No workflow was committed or launched, no benchmark was run, and no runtime code was promoted. Its branch was reset to current main at `78fd36a1d9874df4749513c4f2881620794edcf6`. The proposal must not be counted as progress or resumed without new profile evidence identifying a materially different critical path and a quantified hypothesis.

## Mandatory next step

Do not begin another kernel-level or projection-backend variant yet. First complete one current-main end-to-end operator/layer profile covering short prefill, long prefill, short decode, and long decode. Rank the dominant costs by contribution to each complete phase, distinguish compute from activation/weight movement and scheduling overhead where instrumentation allows, and select one structural execution change only if the profile supports a plausible +3% end-to-end gain in a named category while protecting each other required phase within the proportional regression budget (1% per 5% target gain).

The next candidate must have one written quantified hypothesis before implementation, one implementation attempt, focused correctness, and one same-run paired median A/B against main. Rejected kernel families in this report and the experiment ledger remain closed unless new measurements identify a materially different critical path.


---

# Four-phase profile complete — select persistent KV-panel reuse for long decode

## Profile runs and validation

- First four-phase current-main operator profile: [run 51998647996](https://github.com/ThoroughSmile/NEW_1/actions/runs/51998647996), artifact `17931701447`. Windows Release, AVX2/FMA/F16C, four workers, Vulkan disabled, Qwen3.5 0.8B Q4_K_M SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, 140/1,036-token prompts, 32 decode forward steps.
- Decode-layer timing follow-up: [run 51999470104](https://github.com/ThoroughSmile/NEW_1/actions/runs/51999470104), artifact `17932281508`. It added compile-time-only per-layer decode timers, compiled successfully, and validated exactly 192 decode rounds per prompt (one warmup plus five 32-step measured runs, 24 block layers per step). The profile-only timers are disabled in normal builds.
- The second run's printed decode throughput is not used as a performance benchmark: it emits approximately 9,200 diagnostic layer records during the timed decode. Use it for internal phase breakdown only. The first profile run's throughput is also a diagnostic profile, not a new comparison against llama.cpp.

## Projection costs by phase

Run 51998647996 measured these aggregate projection totals:

| Phase | Projection sum | Phase time | Projection share |
|---|---:|---:|---:|
| Short prefill (140 tokens) | 480.364 ms | 762.095 ms | 63.0% |
| Long prefill (1,036 tokens) | 3,329.817 ms | 5,464.297 ms | 60.9% |
| Short decode (32 steps) | 528.191 ms | about 667.7 ms | 79.1% |
| Long decode (32 steps) | 526.229 ms | about 827.7 ms | 63.6% |

Q4_K and Q6_K are the main projection costs. Their combined projection shares are 53.7% short prefill, 51.6% long prefill, 71.3% short decode, and 57.6% long decode. This does not authorize another Q4_K or Q6_K microkernel variant: the previous 8x8 Q4_K gate/up route, Q6_K bias-sum reduction, and Q6_K R4 output-head variants remain closed.

## Decode layer breakdown and new bottleneck

Run 51999470104 measured average per-forward layer times over five measured 32-step runs:

| Layer category | Short context | Long context |
|---|---:|---:|
| All recurrent layers | 14.451 ms | 14.166 ms |
| All full-attention layers | 4.562 ms | 10.886 ms |
| Full-attention calculation within those layers | 0.799 ms | **7.396 ms** |

The recurrent layer cost is nearly unchanged with context length. Full-attention cost rises sharply with context, and the attention call itself accounts for most of that increase. This is separate from the Q6_K R4 output-head work and from the previously rejected GDN scheduling experiments.

Source inspection establishes why this is a plausible structural target: every single-token full-attention step calls the grouped AVX2 attention entry point with `batch_size=1`. The tiled implementation allocates fresh `packed_keys` and `packed_values` vectors and re-transposes/copies the entire KV prefix into 64-token panels before running its existing four-head online-softmax kernel. That work repeats on every generated token even though only one new K/V entry has been appended.

At 1,036 cached tokens, six full-attention layers rearrange approximately:

`6 layers × 1,036 tokens × 2 KV heads × 256 values × 4 bytes × 2 (K and V) ≈ 25.5 MB per forward step`.

Across a 32-token decode this is roughly 0.8 GB of repeated KV re-layout. The current implementation already has the desired grouped online-softmax mathematics; the candidate must not replace or retune that algorithm.

## One authorized candidate hypothesis — persistent key panels and direct V reads

Implement one structurally different decode path:
1. Keep each full-attention layer's transposed 64-token K panels in its persistent layer state.
2. Build those panels once on the first decode step after prefill; on subsequent steps, write only the newly appended K token into its panel.
3. Read V directly from the existing token-major KV cache using its natural `KVH × D` stride instead of copying the entire V prefix into a temporary packed vector for each step.
4. Preserve the existing QK dot, four-query-head sharing, online softmax, output normalization, and portable scalar fallback. Invalidate the persistent packed-key cache when the attention state is reset or a new prefill begins.

**Quantified pass threshold:** latest paired long-decode baseline is 33.484 tok/s (run 51925335853). A +3% throughput gain requires approximately 0.9 ms saved per forward step. That is about 12% of the measured 7.396 ms full-attention calculation. The hypothesis is that eliminating repeated prefix K transpose and V copy can clear that threshold at long context. Under the amended policy, each other required category may regress by at most 1% per 5% of measured long-decode gain versus same-run main (linear, evaluated independently with unrounded medians).

**Validation plan:** one focused differential test compares the persistent cache output against the current full-prefix repack path across block boundaries (63/64/65, 127/128/129 and a long-context tail) and after cache invalidation. Then one same-run Windows Release/AVX2 paired A/B against current `main` uses the same model SHA, exact prompt-token IDs, four workers, pinned llama.cpp reference and five measured samples/medians. If no target category improves at least 3%, or any other required phase regresses beyond target_gain_pct / 5, reject the candidate and do not create another variant.

No implementation or performance improvement is claimed at this checkpoint. This is the single next experiment selected from the completed four-phase profile.


---

# Persistent KV-panel decode candidate — implementation checkpoint (not yet validated)

## Selected architecture and scope

The four-phase operator/layer profile identified repeated full-prefix KV rearrangement inside batch-one full-attention decode as the next structural opportunity. The current grouped AVX2 path already uses four-query-head sharing and online softmax; this candidate leaves those calculations unchanged.

Candidate branch: \`experiment/attention-persistent-kv-panels-20261226\`.

Runtime changes are isolated to full-attention decode:
- Add a per-layer persistent transposed K-panel cache, stored in 64-token blocks and grouped by KV head.
- Build the K panels once when decode follows prefill; append only the newly produced K row to the existing panel on subsequent tokens.
- Read V directly from the existing token-major KV cache with its natural KV-head stride instead of copying the complete V prefix into a temporary panel on every token.
- Invalidate the packed K cache on state reset and at the start of a new prefill.
- Preserve the existing dot4, grouped online-softmax, output normalization, and fallback path. No quantized projection kernels, GDN kernels, task grain, softmax math, or Q4_K/Q6_K arithmetic changed.

Candidate implementation commits:
- \`4277fe60da4c31c8430e23d3cef44d018bb68ff1\`: persistent K-panel state and public decode entry point.
- \`e944d850d80038367c04bd6b607d42821343e473\`: cached K-panel builder/incremental append and direct V-cache reads.
- \`eb0f56009f53cf0a283eb0136266f61a7c065f0c\`: integrate cache into single-token full-attention decode; invalidate on reset/new prefill.
- \`16af90a1dd87dd984696a3966d086eb8c669376b\` and \`9e2b75e1ac106f2b3f0cb763287de4fa822d6f36\`: attention-vs-repack tests at 64-token panel boundaries and long context; reset invalidation assertion.
- \`a9c69266e1dcfd278c4f966410979bdb60c800bd\`: one paired Windows acceptance workflow.

## Current validation state

The single authoritative candidate run is [52000806513](https://github.com/ThoroughSmile/NEW_1/actions/runs/52000806513). It checks out current \`main\` and the exact candidate, builds both under the same Release/AVX2/four-worker settings, runs attention/layer correctness suites, then runs five fresh short and long prompt pairs per engine. It verifies exact prompt-token IDs and requires \`NEW1_ATTENTION_PERSISTENT_KV_KEY_CACHE=active\` in candidate logs. The same prompt IDs are benchmarked against pinned llama.cpp.

Pass gate is unchanged: long decode must improve at least 3% over same-run main; short decode, short prefill and long prefill must each remain at or above 99% of main. Medians are used. No promotion is allowed before all correctness and paired checks pass.

**At this checkpoint the run is building.** Correctness, activation, timing and performance results are not yet available. The implementation remains off \`main\`; no runtime gain is claimed.

## CI overhead correction

The repository's existing generic push workflow triggered on intermediate per-file source commits before the dedicated paired workflow was added. Five generic runs were started on successive candidate commits: \`52000334956\`, \`52000363219\`, \`52000412992\`, \`52000460810\`, and \`52000623836\`. They completed successfully, but were redundant build/benchmark activity and are not the candidate acceptance result. No cancellation action was available through the connected GitHub interface. No further candidate source commits will be made until the single paired workflow completes; fixes, if any, will be batched rather than pushed file by file.

## Mainline score remains unchanged

No runtime change has been promoted from this candidate. Latest accepted full-model ratios remain: short prefill 63.98%, short decode 86.40%, long prefill 62.98%, long decode 69.88%; four-phase geometric mean 70.23%. Short decode remains the closest category to llama.cpp, 13.60 percentage points below parity. The promoted Q4_K AVX2 panel-unpack result of +10.90% short prefill versus its immediately preceding NEW_1 control remains intact.


### Candidate validation update — build/correctness passed, performance pending

Dedicated paired run [52000806513](https://github.com/ThoroughSmile/NEW_1/actions/runs/52000806513):
- Both current-main control and candidate configured and built successfully with identical Windows Release/AVX2/four-worker settings.
- Candidate \`inference_qwen35_attention_tests\` and \`inference_qwen35_layer_tests\` passed.
- Exact Qwen3.5 0.8B Q4_K_M model SHA verified: \`fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526\`.
- The five fresh short/long main/candidate process pairs are still running. Prompt-ID/path-marker validation, pinned llama.cpp references, and the median acceptance gate have not run yet.

No measured speedup is claimed. Candidate remains off \`main\`; no further source variant or rerun is authorized unless this run reports a specific measurement-blocking failure.


## Persistent KV-panel A/B — first paired measurements and benchmark-helper failure

**Run:** [52000806513](https://github.com/ThoroughSmile/NEW_1/actions/runs/52000806513), candidate workflow commit `a9c69266e1dcfd278c4f966410979bdb60c800bd`. The checked-out main control was `2f5864b2595d270209234f056eadfa0463da67f9`; candidate branch head was `a9c69266e1dcfd278c4f966410979bdb60c800bd`.

Build and focused attention/layer correctness suites passed. All five fresh matched main/candidate samples per prompt length completed, and the prompt-ID, four-worker, 32-decode-step and candidate activation-marker checks passed. The logs contain all 20 custom-engine samples.

Five-sample medians reconstructed from those retained job logs:

| Phase | Main median | Candidate median | Candidate vs main |
|---|---:|---:|---:|
| Short prefill | 163.72 tok/s | 158.43 tok/s | **-3.23%** |
| Long prefill | 154.79 tok/s | 150.45 tok/s | **-2.81%** |
| Short decode | 45.540 tok/s | 45.971 tok/s | **+0.95%** |
| Long decode | 35.770 tok/s | 43.734 tok/s | **+22.26%** |

The long-decode result is a substantial positive signal and clears the +3% target against main. Short decode also clears the 99% floor. Both prefill phases miss the required 99% floor, so the candidate does **not** pass the full four-phase acceptance gate and remains off `main`.

The workflow then failed before running pinned llama.cpp because `tools/benchmark_llama_cpp.py` attempted `git remote add origin` in a cached `llama-cpp-baseline/llama.cpp` checkout where `origin` already existed (`error: remote origin already exists`). This is a benchmark setup defect, not a candidate build or correctness failure. As a result, this run produced no same-run llama.cpp ratios and the artifact-upload step was skipped. Do not describe the +22.26% as a gain versus llama.cpp.

**Next action:** treat this as a promising but unaccepted KV architecture. Preserve the current samples, investigate the consistent prefill slowdown before changing runtime code, and make the benchmark helper idempotent before any further full comparison. Do not create tile-width, panel-width, softmax or scheduling variants. Candidate remains isolated; no runtime change was promoted.


## KV prefill-regression follow-up — state layout correction in paired test

The first KV-panel A/B showed long decode +22.26% versus main while short/long prefill were -3.23%/-2.81%. Code-path inspection showed the persistent cache is only read on single-token decode; prefill only invalidated the cache. The cache metadata had also been inserted between the existing KV buffers and the pre-existing prefill scratch members in `Qwen35FullAttentionLayerState`.

One narrow follow-up was made: move the decode-only cache member to the end of the state object, preserving the offsets of all existing scratch members. No prefill arithmetic, attention kernel, cache format, panel width, task scheduling or quantized projection code changed. This is a layout-preservation hypothesis, not a proven cause of the prefill regression.

The paired workflow was also corrected to remove an existing cached Git `origin` before the benchmark helper reinitializes the pinned llama.cpp checkout. This addresses the setup failure in run [52000806513](https://github.com/ThoroughSmile/NEW_1/actions/runs/52000806513).

- Candidate commit: [39f3a4d](https://github.com/ThoroughSmile/NEW_1/commit/39f3a4dc4413aa80fad1b5e64fab5a253d83d385).
- Paired validation: [52007224378](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224378), currently in progress.
- One generic push workflow [52007224543](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224543) also started due repository-wide source triggers. No further candidate commits are planned before this paired result.
- Current decision remains **not promoted**. Await the corrected paired medians; do not infer that moving the member fixed prefill performance until the results show it.


## Acceptance-policy amendment — proportional trade-off budget

Effective for the active persistent-KV investigation and future candidates, the hard 1% regression ceiling is replaced by a proportional allowance: **1% maximum regression in each other required category per 5% paired gain in the declared target category**. Formula: `max_regression_pct = target_gain_pct / 5`. The largest positive category delta is the declared target gain (minimum +3%); each of the other three categories must independently remain above the negative of that allowance. Do not sum gains across categories or use one category's improvement to hide a larger separate regression. Use unrounded five-sample medians.

At the first KV-panel result (+22.26% long decode), this policy would allow up to 4.452% regression in each other category; the observed -3.23% short-prefill and -2.81% long-prefill results would be inside that budget. That first run still lacked the pinned llama.cpp reference because of the cached-remote setup failure, so it is not a complete acceptance result. The active corrected-layout paired run [52007224378](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224378) will be judged under this amended policy once its four-phase medians and reference step complete.

The currently running workflow was launched before this rule amendment and contains the old fixed 1% automated assertion. Its raw measurements remain usable; its final old-gate failure, if any, will not override the amended manual calculation. The workflow definition will be updated for the next candidate run without repeating this run's inference samples.

## Proportional gate implemented in candidate workflow — 26 December 2026

- Candidate workflow commit: [c9f8a0f](https://github.com/ThoroughSmile/NEW_1/commit/c9f8a0f11748574540b13067fb902f6cb016675c).
- The paired workflow now chooses the largest positive category gain as the target and independently permits each other category to regress by at most `target_gain_pct / 5`. It prints target phase, target gain, regression budget and each phase delta. It still requires at least +3% target gain.
- The push path filter now tracks only the attention header/implementation and focused attention/layer tests; workflow-only edits do not start another run. The policy-only commit did not cancel or restart the active paired run.
- Current paired run [52007224378](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224378) remains in its five matched short/long inference pairs. It was launched from candidate source commit [39f3a4d](https://github.com/ThoroughSmile/NEW_1/commit/39f3a4dc4413aa80fad1b5e64fab5a253d83d385), before the workflow-gate edit, so its old fixed-1% assertion is not authoritative; calculate the proportional gate from its raw medians when available.
- Separate full candidate-vs-llama validation [52007224543](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224543) completed successfully on the same candidate source and verified model SHA. Ratios: short prefill 67.34%, short decode 87.31%, long prefill 65.43%, long decode 89.57%; geometric mean 76.62%. These are same-run candidate/llama ratios, **not** a paired delta versus main.
- No runtime code has been promoted. Current `main` runtime remains unchanged; the KV candidate stays isolated pending paired results and the proportional gate.

## Accepted optimization — persistent KV-panel cache (26 December 2026)

**Paired validation:** [run 52007224378](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224378), candidate source commit [39f3a4d](https://github.com/ThoroughSmile/NEW_1/commit/39f3a4dc4413aa80fad1b5e64fab5a253d83d385). The runner built the contemporaneous `main` control and candidate with identical Windows Release/AVX2 settings, Vulkan disabled, four CPU workers, exact Qwen3.5 0.8B Q4_K_M model SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, five fresh paired samples per context, alternating engine order, 32 decode steps, and verified matching prompt IDs (140 and 1,036 tokens). Focused attention and layer correctness suites passed. Pinned llama.cpp reference measurements completed for both exact prompts (commit `d0a75b311e636c2aee571ba7ef0b555a60370523`). The candidate activation marker was present in all candidate samples.

Five-sample median throughput versus the contemporaneous `main` control:

| Category | Main | Candidate | Candidate change |
|---|---:|---:|---:|
| Short prefill | 115.031 tok/s | 115.299 tok/s | **+0.23%** |
| Long prefill | 114.948 tok/s | 115.455 tok/s | **+0.44%** |
| Short decode | 37.609 tok/s | 38.328 tok/s | **+1.91%** |
| Long decode | 29.753 tok/s | 36.477 tok/s | **+22.60%** |

**Combined regression rule (clarification):** choose the largest positive category change as the target; require at least +3%. The shared regression ceiling is `target_gain_pct / 5`. Add the magnitudes of all negative changes among the other three categories; this combined total must be no greater than the shared ceiling. Positive changes in other categories do not cancel or hide a regression. Here long decode is the target at +22.60%, the shared allowance is 4.52%, and the combined regression is 0.00% because all four categories improved. **Gate: PASS.**

Candidate versus pinned llama.cpp in the same run: short prefill 67.87%, short decode 85.48%, long prefill 65.75%, and long decode 87.82% (approximately 76.08% four-phase geometric mean from the reported ratios). The 22.60% result is a gain versus the paired `main` control, not a 22.60% gain versus llama.cpp. No category has yet reached 100% parity; long decode is now the closest at 87.82% in this same-run comparison.

**Promotion:** the validated attention header, attention implementation, AVX2 attention implementation, and focused attention tests were promoted together with this status/ledger update in one atomic `main` commit. The experimental workflow file remains on the experiment branch. No new runtime variant or duplicate benchmark was launched for the promotion.

**Next focus:** preserve the accepted persistent-KV path. The largest remaining gaps are prefill (65.75–67.87% of llama.cpp) and decode (85.48–87.82%). Any next candidate must be structurally distinct, profile-backed, and pass the same four-phase paired test under the shared aggregate regression rule.

## Decision after KV promotion — freeze KV and move to prefill

The persistent K-panel cache is retained as a successful optimization. Do not produce another KV/cache-width/kernel variant now. The paired result [52007224378](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224378) delivered +22.60% long decode and +1.91% short decode, with both prefill phases slightly positive. This removed the repeated full-prefix K repack and V copy that motivated the change. The earlier long-context attention profile measured 7.396 ms of attention calculation per model forward ([51999470104](https://github.com/ThoroughSmile/NEW_1/actions/runs/51999470104)); the paired improvement corresponds to approximately 6.20 ms saved per long-context decode step when converting the same-run main and candidate median throughputs to latency. These measurements are from different profiling/paired runs, so that comparison is a scale estimate, not a component-level timing claim. It indicates that most of the previously identified avoidable attention cost has already been addressed. Reopen KV only if a current profile shows at least 3% end-to-end remaining attention headroom and a materially different source of cost.

### Post-promotion full-model CPU validation

Run [52010943800](https://github.com/ThoroughSmile/NEW_1/actions/runs/52010943800) completed successfully on commit `6d7fbc8a649f8183c087050f272c6f6e643cfbfc`: Windows Release build, all five targeted Qwen3.5 correctness suites, exact model SHA verification, and matched full-model CPU comparison against pinned llama.cpp. Same model SHA: `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`.

| Phase | NEW_1 | llama.cpp | Relative |
|---|---:|---:|---:|
| Short prefill | 108.10 tok/s | 162.43 tok/s | 66.5% |
| Long prefill | 100.87 tok/s | 164.21 tok/s | 61.4% |
| Short decode | 28.21 tok/s | 33.91 tok/s | 83.2% |
| Long decode | 27.45 tok/s | 32.02 tok/s | 85.7% |

Four-phase geometric mean: **73.48%**. This is the new post-promotion full-run checkpoint; it is a separate hosted-runner snapshot from the candidate/llama ratios in paired run 52007224378. Do not compare raw tok/s across separate hosted-runner allocations.

### Next target — prefill critical path, profile before implementation

The current ratios show the largest remaining gaps in prefill (33.5 and 38.6 percentage points). The previous four-phase operator profile [51998647996](https://github.com/ThoroughSmile/NEW_1/actions/runs/51998647996) measured projection work at 63.0% of short prefill and 60.9% of long prefill; Q4_K and Q6_K projections together accounted for 53.7% and 51.6% of the full prefill phases. Those are the best measured opportunity areas, but several nearby ideas have already been closed: Q4_K AVX2 panel unpack was accepted; Q6_K bias-sum SIMD, parallel SwiGLU, Q4_K 8×8/CPU_REPACK pairing, and prior Q6_K output-head variants were rejected. Do not rename or parameter-tune those approaches.

A single profile-only refresh is being triggered on this exact main runtime. It will collect the four-phase top-tensor and layer breakdown with the existing profile configuration. No runtime source, compiler flags, or benchmark repetitions are being changed. After the profile, select one structurally distinct prefill bottleneck only if its measured share supports at least +3% end-to-end potential under the combined regression gate.

## Post-KV current-main prefill profile — raw results recovered; substage refinement

Profile run [52011717181](https://github.com/ThoroughSmile/NEW_1/actions/runs/52011717181) built the unchanged runtime and completed both short and long model/profile executions on the exact Qwen3.5 0.8B Q4_K_M SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`. Its final validation step failed because it required all 24 layer timers in the single warmup decode round; that first warmup round contained 23. The five measured prefill rounds and 160 measured decode rounds per prompt were complete. The workflow uploaded no artifact, so the measurements below were reconstructed from the retained job log, excluding the incomplete warmup records. No runtime test or performance claim depends on the failed warmup assertion.

### Whole-phase and projection breakdown

| Measurement | Short (140 tokens) | Long (1,036 tokens) |
|---|---:|---:|
| Prefill phase time | 1,050.219 ms | 7,442.697 ms |
| Projection total | 635.335 ms (60.5%) | 4,433.562 ms (59.6%) |
| Q4_K | 351.660 ms (33.5%) | 2,455.590 ms (33.0%) |
| Q6_K | 186.300 ms (17.7%) | 1,231.670 ms (16.5%) |
| Q5_K | 45.000 ms (4.3%) | 376.150 ms (5.1%) |
| Q8_0 | 44.171 ms (4.2%) | 339.180 ms (4.6%) |
| F32 | 8.210 ms (0.8%) | 30.970 ms (0.4%) |

Long-prefill FFN subphases across 24 blocks and five measured rounds: gate/up projections 1,270.393 ms, SwiGLU 406.022 ms, down projections 827.864 ms, normalization 79.803 ms, residual 6.906 ms. These are contained in the operator/layer totals and are not additive to them.

### Recurrent and full-attention layer breakdown

Five-measurement means summed across all layers:

| Long-prefill recurrent stage | Time | Share of full prefill |
|---|---:|---:|
| Recurrent projection | 1,430.489 ms | 19.2% |
| Causal convolution plus Q/K normalization and beta/decay preparation | 686.402 ms | 9.2% |
| Gated DeltaNet recurrence | 620.313 ms | 8.3% |
| Post-GDN normalization/gating | 194.542 ms | 2.6% |
| Recurrent output projection | 496.120 ms | 6.7% |
| Recurrent FFN | 1,985.684 ms | 26.7% |

Full-attention layers account for another 1,924.049 ms (25.8%) in total, including 230.171 ms of attention calculation, 405.308 ms of input projection, 414.853 ms of output projection, and 644.194 ms of FFN.

### Experiment decision

Do not select Q5_K as the next isolated target yet. It is only 5.1% of long prefill; to gain the required 3% end-to-end from that phase alone, its elapsed time would need to fall by at least about 59%. The previous broad upstream ggml CPU integration did support Q5_K but produced only a 63.16% four-phase geometric-mean snapshot on an older runtime ([run 51699671912](https://github.com/ThoroughSmile/NEW_1/actions/runs/51699671912)); that does not establish a targeted Q5_K benefit and is not a reason to repeat the broad integration.

The next profile refinement splits the recurrent `conv_ms` aggregate into the actual causal-convolution kernel and the subsequent per-token Q/K normalization plus beta/decay preparation. Together those stages currently account for 686.402 ms (9.2%) of long prefill. A materially different optimization may exist inside either stage, but no implementation is authorized until the split identifies enough measured headroom to justify the ≥3% full-phase target.

The profile workflow's warmup validation was corrected to enforce 24 layer records only on measured decode rounds. This refinement changes compile-time profile instrumentation only; default runtime behavior and arithmetic are unchanged.

## Current-main GDN profile and full CPU validation — 26 December 2026

The corrected profile workflow [52013105838](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105838) completed successfully on source commit `f7462aebdb20ed3b9ec738f74a9e071b8f905f18`; artifact [17936739706](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105838/artifacts/17936739706). It validated both 140-token and 1,036-token prompt profiles, all five measured prefill rounds, and 160 measured decode layer rounds per context. The profile-only recurrent instrumentation separates causal-convolution kernel time from Q/K normalization and beta/decay preparation.

### Latest full-model CPU baseline

The default configuration build/test/benchmark run [52013105846](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105846) completed successfully on the same source commit. All five targeted Qwen3.5 correctness suites passed; model SHA verified as `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`.

| Phase | NEW_1 | llama.cpp | Relative |
|---|---:|---:|---:|
| Short prefill | 114.65 tok/s | 170.05 tok/s | 67.4% |
| Long prefill | 113.71 tok/s | 175.46 tok/s | 64.8% |
| Short decode | 37.75 tok/s | 43.75 tok/s | 86.3% |
| Long decode | 34.80 tok/s | 40.23 tok/s | 86.5% |

Four-phase geometric mean: **75.56%**. This is a new same-run reference snapshot; raw hosted-runner tok/s must not be compared directly with earlier allocations.

### Updated recurrent prefill breakdown

| Stage | Short prefill | Long prefill |
|---|---:|---:|
| Recurrent projection | 241.397 ms | 1,505.095 ms |
| Causal convolution kernel | 67.960 ms | 429.822 ms |
| Q/K normalization + beta/decay preparation | 33.586 ms | 227.886 ms |
| Gated DeltaNet recurrence | 100.105 ms | 664.973 ms |
| Post-GDN norm/gating | 25.402 ms | 202.936 ms |
| Recurrent output projection | 68.787 ms | 523.801 ms |
| Recurrent FFN | 313.329 ms | 2,116.214 ms |

Long-prefill full phase time was 7,852.488 ms (131.933 tok/s); short-prefill phase time was 1,160.318 ms (120.657 tok/s). The recurrent GDN stage alone is 8.47% of long prefill. To clear +3% whole-phase throughput from that stage, the GDN implementation must save approximately 229 ms net, or reduce its current 664.973 ms by about 34.4%. The Q/K preparation stage alone is only 2.90% of long prefill and cannot meet the gate by itself. This rules out a Q/K-prep-only optimization as the next experiment.

### Selected single experiment — optional upstream ggml GDN prefill backend

Existing code has a separately gated path under `INFERENCE_USE_GGML_CPU_GDN`. It calls upstream `ggml_gated_delta_net_ext` for prompt prefill (batch ≥8), packs NEW_1's feature-major Q/K/V into ggml token-major buffers, runs the upstream CPU operation with four workers, then restores outputs to NEW_1's layout. Single-token decode remains the existing NEW_1 path. The build option is currently OFF by default and previous paired comparisons explicitly kept broad ggml matmul/GDN disabled; the ledger contains no prior measurement of this GDN option enabled.

**Hypothesis:** upstream ggml's optimized Gated DeltaNet CPU implementation may reduce the 664.973 ms long-prefill recurrence stage by at least 34.4% net of its layout conversions, producing the minimum +3% long-prefill improvement. It may also improve short prefill, where the GDN stage is 100.105 ms. This is an unproven candidate; no speedup is claimed.

**Experiment scope:** no runtime source, GDN math, Q4_K/Q6_K kernels, AVX2 tile widths, task grain, attention/KV logic, or default build options change. The only candidate/control difference is `INFERENCE_USE_GGML_CPU_GDN=ON` versus `OFF`. Both are built from this exact main source commit, Windows Release/AVX2/FMA/F16C, four workers, same pinned llama.cpp dependency and model.

**Correctness/activation:** candidate runs all five existing targeted Qwen3.5 recurrent, attention, weights, layer and CPU-operator suites with the option enabled. Every candidate benchmark process must emit `NEW1_GGML_GDN_PREFILL=active`; fallback-only runs are invalid. Both prompt token ID sequences must match the control and pinned llama.cpp inputs.

**Kill/promotion gate:** one same-run five-sample paired A/B for 140- and 1,036-token prompts. Select the largest positive of the four phase changes as target; require at least +3%. Sum negative changes across all three other categories; that combined loss must not exceed target_gain_pct / 5. A target below +1% rejects immediately; +1–3% permits at most one controlled repeat. If this one backend-selection experiment misses, keep the flag OFF and close it; no backend, thread-count, scheduling, or kernel parameter sweep is authorized.

The candidate branch and paired workflow are isolated. Main retains the default OFF setting and the accepted persistent KV implementation.


### Upstream GDN backend paired validation — launched

- Candidate branch: `experiment/upstream-ggml-gdn-prefill-20261226`, workflow commit [5e0551f](https://github.com/ThoroughSmile/NEW_1/commit/5e0551f37f6c541b859a6e1ca8532c946d4024b6).
- Paired validation run: [52014209951](https://github.com/ThoroughSmile/NEW_1/actions/runs/52014209951).
- Current state at this report update: both source checkouts, cache restore and dual CMake configuration completed; the Release control/candidate build plus candidate test compilation is active. No performance samples or pass/fail decision exist yet.
- Control: main source, `INFERENCE_USE_GGML_CPU_GDN=OFF`. Candidate: same source, `INFERENCE_USE_GGML_CPU_GDN=ON`. Candidate correctness suites and activation marker are mandatory before timing. The experiment workflow applies the shared aggregate regression budget.
- Do not repeat or create another GDN/backend variant while run 52014209951 is active. Main retains GDN OFF; candidate remains isolated.
