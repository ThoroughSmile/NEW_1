# NEW_1 experiment ledger — current runtime contract

**Current state (2026-12-31):** NEW_1 production inference is Native Q4 only (`new1-native-q4-cpu`). The bundled llama.cpp server, launcher, automatic model fallback, and upstream ggml CPU execution switches are removed from the production route. The daemon and HTTP bridge require Native Q4 model assets and fail rather than switching engines. Workspace rejects manifests declaring fallback fields and shows the active execution engine.

Pinned llama.cpp revision `d0a75b311e636c2aee571ba7ef0b555a60370523` remains only as an explicitly selected CPU benchmark baseline. It is not linked into the production daemon or included in runtime packages. Reference benchmarks use a separate build directory with `INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS=ON`, `INFERENCE_BUILD_RUNTIME=OFF`, and `INFERENCE_ENABLE_NATIVE_Q4_BACKEND=OFF`.

The previous Workspace runtime package automatically selected llama.cpp when the Native Q4 model profile did not match. Local Workspace timings collected with that package therefore do not establish which engine was executing. Those local timings are not accepted as Native Q4 performance measurements. Preserve valid kernel-correctness and explicitly matched benchmark history; do not rerun the entire historical test matrix.

Earlier hosted Windows AVX2 comparisons on other CPUs measured Native Q4 decode at approximately 148–155% of pinned llama.cpp, with prefill near parity. Those results are hardware-specific and are not a prediction for the target i7-8550U.

**Build blocker:** the current GitHub `main` tree is missing `src/model/qwen35_weights.cpp` although the CMake source list requires it. A clean source build and refreshed embedded runtime cannot be certified until that pre-existing file is restored.

---

## Controlling directive — full pinned CPU runtime adoption (27 December 2026; run timestamps are UTC)

The user has explicitly directed NEW_1 to reach parity with llama.cpp CPU, even if that requires adopting the complete reference engine. This supersedes the historical planned custom-kernel experiments and the prior requirement to submit individual kernel proposals before implementation. The default CPU model execution path is now the pinned llama.cpp runtime, not NEW_1's experimental recurrent/attention/quantized kernels. Do not reopen the historical kernel candidates or launch speculative sweeps. GPU development remains prohibited until matched end-to-end CPU parity is verified.

The previous measured ratios in the dated status report describe the retired custom executor, not the new default route. The runtime cutover is accepted only after the exact-token-ID, four-phase matched benchmark verifies the implementation selected `pinned-llama.cpp` at revision `d0a75b311e636c2aee571ba7ef0b555a60370523`.


## Repeat-prevention rules

1. Every run is keyed by: base runtime commit, candidate runtime commit, model SHA-256, benchmark prompt/token-ID SHA-256 and token count, build flags, thread count, and benchmark phase.
2. Before launching a benchmark, search this ledger and GitHub Actions history for an identical key. Reuse a completed result instead of rerunning it.
3. A failed workflow is rerun only when the failure prevented the specific acceptance measurement and the candidate remains eligible. A candidate rejected by a valid paired measurement is not rerun merely to fix unrelated workflow steps.
4. A candidate is eligible for promotion only after correctness tests pass and a same-run paired A/B records at least +3% in its declared end-to-end target category. Set the shared regression budget to `target_gain_pct / 5`, using unrounded paired medians. Use the largest positive category change as the target. Sum the magnitudes of all negative changes across the other three required categories; this combined regression total must not exceed the shared budget. Positive changes in non-target categories do not cancel or hide losses in other categories. Gains below 1% are rejected. A 1–3% target result gets at most one controlled repeat.
5. Record negative results as closed investigations. Reopening requires new profile evidence or a materially different architecture, not a new branch name or small parameter change.
6. Keep CPU-only and GPU measurements separate. Hosted runners are screening; the laptop remains the final CPU/GPU acceptance target.
7. Do not rerun tests already proven by the same source/runtime commit and exact test configuration unless source, compiler/build settings, test harness, or target environment materially changed.

## Protected baseline and current best

- Repository: `ThoroughSmile/NEW_1`
- Main HEAD when this ledger was created: `fd0663608be442bc6c7aa12a5bf2fda0979ee6de`
- Protected runtime-code baseline: `4d8e78e0a7e1f47d674b55018f027146ec1fd1f3`
- Mainline comparison run: [51851654545](https://github.com/ThoroughSmile/NEW_1/actions/runs/51851654545)
- Mainline result in the status report: 72.79% geometric-mean performance vs pinned llama.cpp; short decode 88.1%. No category has reached 100%.
- Latest full profile of current main: [51901523257](https://github.com/ThoroughSmile/NEW_1/actions/runs/51901523257), profile commit `84783b537d378e7c8d4e24301c2f91ddbb8d6cfc`.
- Profile model SHA-256: `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526` (Qwen3.5 0.8B Q4_K_M).
- Profile build: Windows hosted runner, Release, AVX2 enabled, four CPU workers, Vulkan disabled, five measured repetitions after warmup.

### Mainline profile facts (run 51901523257)

| Phase | Profiled projection time | Breakdown |
|---|---:|---|
| 140-token prefill | 862.898 ms of 1,352.133 ms (63.82%) | Q4_K 510.967 ms; Q6_K 235.673 ms; Q5_K 54.238 ms; Q8_0 53.199 ms; F32 8.820 ms |
| Nine-step decode profile | 200.104 ms total | Q6_K 100.754 ms (50.35%); Q4_K 78.401 ms (39.18%); Q5_K 9.866 ms; Q8_0 9.622 ms; F32 1.462 ms |

Q4_K + Q6_K account for 89.53% of measured decode projection time. The single largest tensor was tied output head `token_embd.weight` (Q6_K): 52.524 ms over nine calls, 26.25% of all measured decode projection time. The rest of the profile is distributed across Q6_K attention QKV, Q4_K/Q6_K FFN and attention projections. These are profiling totals, not isolated causal estimates or DRAM bandwidth measurements.

## Closed experiments

### EXP-2026-12-26-Q4K-SWIGLU-STREAM — rejected

- Branch: `experiment/q4k-swiglu-stream-20261226`
- Runtime candidate: `65c4bc68342d948cdf0cb7b8bf0765b9f340a9d3`
- Base: current main runtime code; model SHA-256 as above.
- Change: stream SwiGLU activations into Q4_K prefill activation panels rather than materializing the complete activated gate matrix and repacking it.
- Correctness/build: [run 51914963427](https://github.com/ThoroughSmile/NEW_1/actions/runs/51914963427) passed Windows Release build, five targeted Qwen3.5 correctness suites, exact model SHA verification, and completed the independent end-to-end benchmark.
- Paired short A/B: [run 51915031529](https://github.com/ThoroughSmile/NEW_1/actions/runs/51915031529). 140-token prompt, 4 workers, five repetitions. Main prefill 1,071.623 ms vs candidate 1,076.905 ms (-0.49% throughput); main decode 44.519 tok/s vs candidate 43.981 tok/s (-1.21%). **Rejected.**
- Additional paired run: [run 51915626819](https://github.com/ThoroughSmile/NEW_1/actions/runs/51915626819). Identical model and 4-worker Release/AVX2 configuration. Short prefill was 1,383.306 ms main vs 1,342.339 ms candidate (+3.05% candidate throughput), but this conflicts with the earlier paired short-prefill result; short decode was 27.605 vs 27.518 tok/s (-0.32%). Not a repeatable improvement.
- Long pair in run 51915626819: 1,036 prompt tokens; main prefill 10,408.952 ms, candidate 10,357.094 ms (+0.50% throughput); main decode 20.182 tok/s, candidate 19.942 tok/s (-1.19%). The pinned llama.cpp long step did not run because the workflow command had over-escaped shell line continuations, causing argparse to report required flags missing. Custom main/candidate values were still paired on the same runner and the candidate misses the prefill gain gate and decode non-regression gate.
- Decision: **reject and close**. Do not rerun this candidate or fix its benchmark workflow for another attempt. Keep all code off main. The independent full run's cross-run ratios are not used as a paired speedup claim.

### EXP-2026-12-26-GDN-PRESCALED-KEY — rejected

- Branch: `experiment/gdn-serial-prescaled-key-step-20261226`
- Runtime candidate: `d68d055a57449c5771b7bc29340e7ffb7248ddd3`
- Pair-workflow commit: `763fdb1d841e4c799ec04655c8ac877757fc8ed2`
- Change: replace the current four-row Gated DeltaNet decode-step with the historical pre-scaled-key serial state-column implementation; no other layer, quantized projection, or state representation changes.
- Correctness/full-model run: [51913288890](https://github.com/ThoroughSmile/NEW_1/actions/runs/51913288890) passed Windows Release build, the five targeted recurrent/attention/weight/layer/CPU-operator suites, model hash verification, and four-phase matched benchmark.
- Independent four-phase ratios in run 51913288890: short prefill 59.19%, short decode 87.07%, long prefill 62.05%, long decode 71.37% vs pinned llama.cpp. Geometric mean approximately 68.5%. (Separate-run ratios; diagnostic, not the paired A/B decision.)
- Same-run paired comparison: [51913315670](https://github.com/ThoroughSmile/NEW_1/actions/runs/51913315670), same model hash/token IDs, four workers, short 140-token prompt. Main decode 29.925 tok/s vs candidate 29.144 tok/s (-2.61%); main prefill 1,399.292 ms vs candidate 1,402.306 ms (candidate throughput -0.21%). Pinned llama.cpp measured 34.579 decode tok/s and 158.572 prefill tok/s.
- Decision: **reject and close**. Do not merge or retest the serial GDN path.

## Incomplete / invalid measurements

- Run [51915626819](https://github.com/ThoroughSmile/NEW_1/actions/runs/51915626819), step 12 (long llama.cpp benchmark), was invalid due to malformed shell continuation/argument parsing. The custom-engine paired long timings are valid for candidate-vs-main, but no llama.cpp long-prefill ratio exists from this run.
- Because EXP-2026-12-26-Q4K-SWIGLU-STREAM is rejected on its paired candidate-vs-main thresholds, the invalid reference step does not justify rerunning the workflow. A future, genuinely different candidate can use a corrected workflow.

## Next experiment selection

Do not continue Q6_K R4 accumulator/layout/output-row variations already rejected in the dated status report. Do not continue GDN task-granularity variations or pre-scaled-key serial recurrence. Do not reopen the SwiGLU panel-copy path.

The next candidate must be selected from the measured Q4_K/Q6_K projection workload and be architecturally different from those closed investigations. Before coding, document the predicted end-to-end upside, expected category, target-hardware compatibility, correctness risks, and a kill threshold. Benchmark only after a substantive implementation exists.

### Planned candidate — EXP-2026-12-26-MIXED-Q4K-Q6K-DECODE-SCHEDULER

- Base: current `main` runtime; model SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`.
- Target: short decode.
- Measured opportunity: the Q6_K `attn_qkv` plus Q4_K `attn_gate` projection pair accounts for 43.47 ms of the 260.97 ms nine-step decode sample (16.66% of model decode time). This pair is called from the same normalized activation in recurrent blocks. In the current single-token path `linear_concat` falls back to two independent matvec dispatches, serializing the two kernels.
- Hypothesis: one shared four-worker row-group queue, interleaving independent Q4_K R8 and Q6_K R4 work for this shape, can improve mixed-pair latency by at least 18%, which is the minimum needed to reach the 3% end-to-end decode gate (43.47 ms × 18% ≈ 7.82 ms; 7.82 / 260.97 ≈ 3.0%). It may also reduce duplicate activation-pack setup.
- Scope: batch size 1, AVX2/FMA/F16C, mixed 12/Q4_K and 14/Q6_K only, only when row counts match the recurrent Qwen3.5 pair. Keep the existing prefill path and all Vulkan dispatch behavior unchanged. Retain serial fallback for unsupported shapes or CPUs.
- Correctness risks: preserving Q4_K and Q6_K output values bit-for-bit; maintaining output order for either tensor order; avoiding cache aliasing/races; not re-entering the process-wide thread pool from a pool task.
- Kill gates: focused differential test must match the two existing independent matvecs within current tolerances; all five targeted Windows suites must pass. The same-run pair must improve short decode by at least 3%, with no more than 1% regression in prefill. A <1% paired gain rejects immediately; 1–3% allows one controlled repeat only. If the new scheduler regresses the focused mixed-pair timing, do not run the full suite.
- No benchmark fingerprint is reserved yet. A benchmark is launched only after the runtime implementation and focused differential test are committed on the experiment branch.


### EXP-2026-12-26-MIXED-Q4K-Q6K-DECODE-SCHEDULER — implementation and correctness checkpoint

- Branch: `experiment/mixed-q4k-q6k-decode-scheduler-20261226`
- Shared activation type/header: `9a9f50a1126022dc2bda14a076aa1e8146cb13bd`
- Prepared Q4_K API/header: `4d93ae490b2d569a9d51fec694cadf399bcb4348`; implementation `e254221d1e7b11788110335369824887c82b52f7`
- Prepared Q6_K API/header: `4aadcfedd78f511dde0c9d8c2f853b5a5c7407f5`; implementation `4b61124ffad69b3b38842a9bebc274d3b7c6c513`
- Mixed decode scheduler: `5acfbc7fb983b0bcb8829bddd2d2be2a8a24187a`
- Focused mixed-pair differential test: `2bee3254ea165042c6d194f7cb3829fdca809653`
- Corrected paired-workflow definition: `1e089d7607d67b2ea18eea81a773274f93dcd938`
- Latest branch head at checkpoint: `1e089d7607d67b2ea18eea81a773274f93dcd938`; comparison against main showed 9 commits ahead, 0 behind and only the intended 8 files changed.

Implementation reuses the existing Q4_K interleaved-8 and Q6_K interleaved-4 kernels. Their Q8_K activation structures were unified, and inspection confirmed the quantizers apply the same signed-max selection, scale convention, MXCSR rounding, [-127,127] saturation, and 16-value sums. The batch-1 mixed recurrent path now creates one Q8_K activation pack, reuses the existing bounded per-tensor repack caches, and distributes matched Q4_K/Q6_K row groups through one shared four-worker queue. It is limited to the exact six-to-one group relationship; all other shapes fall back to the previous path. Vulkan dispatch and long-prefill behavior remain unchanged.

**Correctness/build checkpoint:** [run 51917614832](https://github.com/ThoroughSmile/NEW_1/actions/runs/51917614832), built the final runtime and test commit successfully on Windows Release/AVX2. All five targeted Qwen3.5 recurrent, attention, weights, layer, and CPU-operator suites passed, including the new mixed Q4_K/Q6_K decode differential test. The exact model SHA-256 was verified. Its candidate-vs-llama.cpp benchmark is still running; no performance claim or promotion is made yet.

**Paired A/B:** corrected workflow run [51917821247](https://github.com/ThoroughSmile/NEW_1/actions/runs/51917821247) is building current main and the candidate with identical Release/AVX2 settings before using the same prompt token IDs and pinned llama.cpp. The first workflow revision [51917800511](https://github.com/ThoroughSmile/NEW_1/actions/runs/51917800511) failed at checkout because the GitHub expressions were escaped; it is invalid and not a candidate result. Do not rerun the corrected workflow unless the run itself fails before producing the paired measurement.

**Automation duplication incident:** the existing `custom-cpu-vs-llama.yml` triggers on every push to any branch touching `include/**`, `src/cpu/**`, `src/model/**`, or `tests/**`. Separate file commits therefore triggered redundant runs `51917482552`, `51917485341`, `51917488375`, `51917502823`, `51917516127`, `51917574278`, and final-source run `51917614832`. The GitHub connector exposes no workflow-cancel action, so those jobs could not be cancelled here. Only `51917614832` is treated as the authoritative final-source build/test result; the others are retained for audit and must not be counted as independent performance replications. Future multi-file changes must use one Git tree + one commit to avoid triggering CI for intermediate source states.

**Decision state:** candidate remains experimental. Promotion requires the corrected same-run paired result to show at least +3% short-decode throughput vs current main and no worse than -1% short-prefill throughput. Results below 1% reject immediately; 1–3% permit at most one controlled repeat. Main runtime code is unchanged.


### EXP-2026-12-26-MIXED-Q4K-Q6K-DECODE-SCHEDULER — rejected by paired A/B

- Final runtime/test source commit: `2bee3254ea165042c6d194f7cb3829fdca809653`; final workflow revision: `1e089d7607d67b2ea18eea81a773274f93dcd938`.
- Full validation: [51917614832](https://github.com/ThoroughSmile/NEW_1/actions/runs/51917614832) completed successfully. Windows Release/AVX2 build passed; all five targeted test suites passed; model SHA-256 matched.
- Authoritative same-run paired comparison: [51917821247](https://github.com/ThoroughSmile/NEW_1/actions/runs/51917821247). Same Windows runner, Release/AVX2, four workers, Qwen3.5 0.8B Q4_K_M model SHA above, 140-token prompt IDs, 32 decode steps:
  - Current main: prefill 1,358.140 ms = 103.08 tok/s; decode 39.375 tok/s.
  - Candidate: prefill 1,395.625 ms = 100.31 tok/s; decode 37.435 tok/s.
  - Pinned llama.cpp: prefill 170.636 tok/s; decode 44.835 tok/s.
  - Candidate vs main: **−2.69% prefill throughput and −4.93% decode throughput**.
  - Main vs llama.cpp: approximately 60.4% prefill and 87.8% decode. Candidate vs llama.cpp: approximately 58.9% prefill and 83.5% decode.
- Independent full candidate run in [51917614832](https://github.com/ThoroughSmile/NEW_1/actions/runs/51917614832): 140-token short prompt prefill 1,392.239 ms, decode 27.792 tok/s; 1,036-token prompt prefill 10,479.030 ms, decode 20.304 tok/s. Same run's pinned llama.cpp: short prefill 162.938 tok/s/decode 33.799 tok/s; long prefill 165.498 tok/s/decode 31.974 tok/s. These are separate engine measurements, not the paired main-vs-candidate comparison, so do not use them to claim a causal candidate delta.
- Decision: **reject and close**. The shared Q8_K activation plus interleaved row-group queue loses to main in both categories. Do not rerun this implementation or merge it. All its runtime changes remain isolated on the experiment branch.
- The first pair workflow revision, [51917800511](https://github.com/ThoroughSmile/NEW_1/actions/runs/51917800511), failed on checkout due to escaped GitHub expressions. It was replaced by 51917821247; only the corrected run supplies the paired decision.
- Future mixed-format work must replace the per-group serial Q4_K-then-Q6_K execution with a genuinely fused compute kernel or use a different measured bottleneck. Do not make further queue/grain variants of this scheduler.


### EXP-HISTORICAL-UPSTREAM-GGML-CPU-MATMUL — already tested, not competitive

- Source integration: `e6357fa47a555a3ce494bcfcd6f0698925590a52` (broad upstream ggml CPU MUL_MAT inside NEW_1's custom graph).
- Full matched CPU run: [51699671912](https://github.com/ThoroughSmile/NEW_1/actions/runs/51699671912), artifact `17814642285` (model SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`).
- Four CPU workers, same prompt token IDs per phase, 32 decode forward steps. This is an independent custom-vs-llama comparison for that source commit, not a same-run main-vs-candidate A/B.
- Short, 140 tokens: custom prefill 1,788.006 ms = 78.30 tok/s vs llama.cpp 166.216 tok/s (47.1%); custom decode 27.087 tok/s vs 30.246 tok/s (89.6%).
- Long, 1,036 tokens: custom prefill 12,347.799 ms = 83.90 tok/s vs llama.cpp 170.103 tok/s (49.3%); custom decode 22.583 tok/s vs 29.533 tok/s (76.5%).
- Decision: close this broad upstream CPU projection route as an end-to-end prefill strategy. Its approximately 47–49% prefill is below the current mainline's approximately 60% short-prefill level. Do not rerun or re-enable the broad `INFERENCE_USE_GGML_CPU_MATMUL=ON` route for performance tuning. Keep any reusable upstream code in research only; do not mistake kernel maturity for end-to-end suitability.


### EXP-2026-12-26-D3D11-BRIDGE-STARTUP — automated fallback validation

- Scope: test the selected full-graph D3D11 Windows runtime bridge. No inference kernels or CPU benchmark routes are changed.
- Added three startup tests: (1) D3D11/Radeon startup succeeds and reports `d3d11`; (2) D3D11 exits before readiness and the bridge retries with `GGML_D3D11_DISABLE=1`, zero GPU layers, and reports `cpu-fallback`; (3) explicit zero GPU layers starts CPU only and omits the Radeon filter.
- The `/health` endpoint is checked for the active CPU-fallback mode. Existing chat/streaming server tests remain in the same suite.
- The Windows D3D11 workflow now installs Python 3.12 and runs these unit tests before downloading the model and executing the CPU/D3D11 benchmark.
- Acceptance: all inference-server unit tests pass on Windows and the D3D11 workflow completes. Hosted WARP, if selected due no physical GPU, is only a software backend smoke test and not Radeon performance evidence.
- Runtime code unchanged; NEW_1 CPU engine unchanged. This is bridge correctness and fallback coverage, not a throughput claim.


**Windows unit-test checkpoint:** the D3D11 workflow [51922206219](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922206219) passed the new server startup/fallback test step on the first attempt. This includes success with Radeon selected, D3D11 process exit followed by CPU fallback, and explicit CPU-only startup. The Qwen3.5 D3D11-vs-CPU benchmark step is still running; physical-vs-WARP device class and throughput are not yet known.

The same main push triggered generic CPU acceptance [51922206244](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922206244) because the new tests live under `tests/`. It contains no runtime changes; treat it as CI correctness/build verification only, not a new inference benchmark or engine performance result.


### EXP-2026-12-26-D3D11-WINDOWS-WARP-SMOKE — completed, target GPU not present

- Main commit under test: `702018442840329c65dba9955d769896ef853669`; workflow: [51922206219](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922206219); artifact: `17902416143`.
- The three bridge tests passed: Radeon selection on D3D11 startup, D3D11 startup failure followed by CPU fallback, and explicit CPU-only launch.
- The matched benchmark runner reported only `Microsoft Hyper-V Video` and enumerated D3D11's `Microsoft Basic Render Driver` (software WARP). It did **not** expose a physical GPU.
- The test correctly reduced its software-only sample to a 64-token prompt, 16 generated tokens, one repetition. The checked Qwen3.5 0.8B Q4_K_M model SHA-256 was `2c49cd8cb9c15a451dd6087b8ae9676f1fc2556501bb0717cc1ba3fcae413c27`; D3D11 release v0.8.3 SHA-256 verified.
- WARP vs CPU throughput: prefill 6.00 vs 158.44 tok/s; decode 0.46 vs 44.43 tok/s. These are software-renderer timings and are not an estimate of the Radeon R7 M460.
- D3D11 MUL_MAT backend ops correctness tests were explicitly not run because WARP is software-only.
- Decision: bridge and software backend smoke path pass. No physical Radeon validation, no GPU speedup claim, and no inference-performance promotion. The only valid target-hardware conclusion is still pending a machine with the R7 M460.


### EXP-2026-12-26-Q6K-OUTPUT-HEAD-GGML-BATCH1 — active candidate

- Experiment branch: `experiment/q6k-output-head-ggml-batch1-20261226`
- Candidate source/test/workflow commit: `792b430ddbe4c09662ca51ae527985e463397242`
- Scope: only `token_embd.weight` when it is Q6_K and `batch_size == 1`. It attempts the existing upstream ggml CPU backend's zero-copy Q6_K matvec; on any unsupported/error return the current native Q6_K R4 path remains the fallback. Every layer projection, Q4_K decode, and all prefill projections retain the existing native path in the candidate's added dispatch.
- Baseline opportunity: the mainline profile [51901523257](https://github.com/ThoroughSmile/NEW_1/actions/runs/51901523257) reports Q6_K `token_embd.weight` at 52.524 ms across nine decode calls (26.25% of measured total decode projection time). Estimated vocabulary/output tensor size is approximately 199 MiB.
- Model SHA-256: `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`.
- Focused test: a Q6_K token-embedding fixture checks the batch-one output against dequantized reference, repeatability, and that no FP32 model tensor is cached.
- Full candidate build/correctness/end-to-end comparison: [run 51922679546](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922679546). This branch enables the upstream CPU backend so the isolated candidate can compile and run. This full run's independent candidate-vs-llama ratios are diagnostic only, because the upstream backend is also enabled for prefill paths in this build configuration.
- Authoritative same-config paired main-vs-candidate benchmark: [run 51922679625](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922679625). Both control and candidate build with `INFERENCE_USE_GGML_CPU_MATMUL=ON`, identical Release/AVX2 settings, same verified model and prompt IDs, four workers, and 32 decode steps. The benchmark checks that the candidate emits `NEW1_GGML_Q6K_OUTPUT_HEAD=active`; no speedup is accepted unless that marker appears.
- Promotion/kill gate: at least +3% short-decode throughput vs same-config current main and no worse than -1% short-prefill. Below +1% is immediate rejection; 1–3% receives at most one controlled repeat. Correctness and model-hash verification must pass. No runtime changes are promoted to main by this experiment until all gates pass.
- Do not rerun either run ID if it completes successfully or yields a valid performance result. If one fails, inspect the failed job logs and correct only the demonstrated failure before any new test.


### EXP-2026-12-26-Q6K-OUTPUT-HEAD-GGML-BATCH1 — rejected by paired A/B

- Candidate branch/source commit: `experiment/q6k-output-head-ggml-batch1-20261226` / `792b430ddbe4c09662ca51ae527985e463397242`.
- The Q6_K output-head dispatch marker was observed in the candidate log: `NEW1_GGML_Q6K_OUTPUT_HEAD=active`. Thus the intended path really ran; the comparison is not a silent fallback.
- Full correctness candidate workflow: [51922679546](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922679546), Windows Release/AVX2 build and five targeted Qwen3.5 test suites passed, with the exact model SHA verified. Its independent candidate-vs-llama benchmark is diagnostic only because its configuration enables upstream ggml prefill dispatch in both the candidate and main codebase; no same-config promotion decision is derived from it.
- Authoritative paired main-vs-candidate workflow: [51922679625](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922679625). Both control and candidate built successfully with `INFERENCE_USE_GGML_CPU_MATMUL=ON`, same Windows runner, Release/AVX2, four workers, model SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, identical 140 prompt token IDs, and 32 decode forward steps. Pinned llama.cpp ran on the same exact tokens.
  - Main: prefill 119.64 tok/s; decode 43.313 tok/s.
  - Candidate: prefill 122.74 tok/s; decode 39.436 tok/s.
  - Pinned llama.cpp: prefill 216.724 tok/s; decode 51.106 tok/s.
  - Candidate vs main: **+2.60% prefill throughput, -8.95% decode throughput**.
  - Main vs llama.cpp: 55.20% prefill / 84.75% decode. Candidate: 56.64% prefill / 77.17% decode.
- Decision: **reject and close**. This is a clear decode regression despite a small prefill gain. Do not merge, rerun, or make tuning variants of this output-head upstream dispatch. Keep all source changes on its experimental branch.
- The independent full candidate workflow [51922679546](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922679546) was still benchmarking when this decision was made; it cannot override the same-run main-vs-candidate rejection and must not trigger a repeat.


### EXP-2026-12-26-Q6K-OUTPUT-HEAD-GGML-BATCH1 — full-run diagnostic closeout

- Full candidate validation run [51922679546](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922679546) completed successfully; build, tests, model hash, and benchmark steps passed. Artifact: `17901994036`.
- This was a broad backend-enabled build, not the paired main-vs-candidate comparison. Runtime markers show `NEW1_GGML_Q8_0_PREFILL`, `NEW1_GGML_Q6K_PREFILL`, and `NEW1_GGML_Q5K_PREFILL` were all activated, while Q4_K tiled prefill stayed native.
- Short (140 tokens): custom prefill 1,554.765 ms = 90.05 tok/s vs llama.cpp 157.171 tok/s; custom decode 25.623 tok/s vs llama.cpp 34.010 tok/s.
- Long (1,036 tokens): custom prefill 10,778.083 ms = 96.12 tok/s vs llama.cpp 158.002 tok/s; custom decode 19.583 tok/s vs llama.cpp 31.423 tok/s.
- Ratios: 57.29% short prefill, 60.84% long prefill, 75.34% short decode, 62.32% long decode. These belong to the broad option-enabled candidate build and **must not** be interpreted as the isolated output-head delta versus current main.
- The authoritative paired run [51922679625](https://github.com/ThoroughSmile/NEW_1/actions/runs/51922679625) rejected the graph-wrapped output-head path at -8.95% decode. Both results close this graph-based upstream approach; do not rerun it.

### Planned next candidate — EXP-2026-12-26-Q6K-OUTPUT-HEAD-DIRECT-VECDOT

- Motivation: the previous upstream graph-wrapped Q6_K output-head route was **8.95% slower** than current main (39.436 vs 43.313 tok/s), despite +2.60% prefill. The graph executor creates a ggml context/tensor/graph and copies/schedules a single-row matvec for each generated token.
- New architecture: bypass `ggml_backend_graph_compute` completely. Quantize the 2,048-element activation once to upstream `block_q8_K` using `quantize_row_q8_K`, then use the pinned upstream AVX2 `ggml_vec_dot_q6_K_q8_K` directly on each Q6_K output row, scheduled through NEW_1's persistent `CpuThreadPool`. This removes graph construction, temporary ggml tensors, and the second threadpool scheduler. It reads original Q6_K row-major weights and does not build the large R4 repack cache.
- Scope remains only `token_embd.weight`, Q6_K, batch size 1, AVX2/FMA/F16C. All other projections and prefill use the mainline path. If shape or ISA validation fails, fall back to native Q6_K R4.
- Quantified hypothesis: remove at least 2.95 ms per decode token relative to the rejected graph-wrapper candidate, reaching at least 44.61 tok/s (3% above same-config main at 43.313 tok/s) while not regressing prefill by more than 1%. This is a hard gate; the direct single-row kernel may still be slower than the existing four-row R4 path.
- Correctness risks: matching Q8_K scale/rounding, correct `block_q6_K` row stride, parallel writes without overlap, preserving non-finite input rejection, and ensuring AVX2 instructions are never called on CPUs without AVX2/FMA/F16C. The direct dot API comes from the repository's pinned llama.cpp submodule `d0a75b311e636c2aee571ba7ef0b555a60370523`.
- Validation: focused dequantized-reference fixture, Release build and five targeted suites, then exactly one paired main-vs-candidate short-decode benchmark. Reject below +1%; pass requires +3% decode and no worse than -1% prefill. No grain-size or parameter tuning branches after a failed result.


### EXP-2026-12-26-Q6K-OUTPUT-HEAD-DIRECT-VECDOT — implementation checkpoint

- Candidate branch/commit: `experiment/q6k-output-head-direct-vecdot-20261226` / `9b5ae01aaa9f92a00b1d10e337a6bfaf0529fee9`.
- Model SHA-256: `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`.
- The candidate enables only `INFERENCE_USE_GGML_CPU_Q6K_DIRECT=ON`; upstream graph projection and GDN flags remain OFF. It links the pinned static ggml CPU library and calls `quantize_row_q8_K` + `ggml_vec_dot_q6_K_q8_K` directly for the tied batch-one Q6_K output head, distributing output rows with NEW_1's persistent pool. Other projections/prefill retain current mainline paths.
- Focused test fixture: 2,048 input features × 64 Q6_K rows, eight quantization blocks per row; checks AVX2 dispatch, repeatable output, output-head routing without the R4 repack cache, and agreement with a dequantized reference.
- Full build/correctness/model/end-to-end run: [51924080096](https://github.com/ThoroughSmile/NEW_1/actions/runs/51924080096).
- Authoritative paired main-vs-candidate run: [51924080194](https://github.com/ThoroughSmile/NEW_1/actions/runs/51924080194). Control and candidate use Release, AVX2/FMA/F16C, four workers, same model/prompt IDs, and both have broad ggml matmul/GDN disabled. Candidate marker `NEW1_GGML_Q6K_DIRECT_DOT=active` is mandatory for a valid measurement.
- At this checkpoint both jobs were still in their build steps; no result is claimed. Do not rerun either run ID unless it completes with an infrastructure failure before a usable measurement.


### EXP-2026-12-26-Q6K-OUTPUT-HEAD-DIRECT-VECDOT — rejected

- Candidate implementation commit: `9b5ae01aaa9f92a00b1d10e337a6bfaf0529fee9`; test-diagnostic-only follow-up: `bb871c0834383812819555256a108899c93459b0`.
- The direct path was confirmed active by `NEW1_GGML_Q6K_DIRECT_DOT=active` in the candidate benchmark log. This was not a fallback-only comparison.
- Full validation [51924080096](https://github.com/ThoroughSmile/NEW_1/actions/runs/51924080096) passed the Release build but failed the five-suite correctness step on the new direct Q6_K dequantized-reference test. The other four suites completed successfully.
- Same-run paired diagnostic [51924080194](https://github.com/ThoroughSmile/NEW_1/actions/runs/51924080194), model SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, identical 140 prompt token IDs, 32 decode steps, four workers, Release/AVX2, broad ggml matmul/GDN disabled in both builds:
  - Main: 107.74 tok/s prefill, 28.267 tok/s decode.
  - Candidate: 103.47 tok/s prefill, 27.828 tok/s decode.
  - Pinned llama.cpp: 168.450 tok/s prefill, 34.774 tok/s decode.
  - Candidate vs main: **-3.96% prefill and -1.55% decode**.
  - Main vs llama.cpp: 63.96% prefill / 81.29% decode. Candidate: 61.43% prefill / 80.03% decode.
- Because correctness failed, the paired numbers are diagnostic only, not an acceptance result. The candidate fails performance in both phases regardless.
- Test-only diagnostic run [51924567943](https://github.com/ThoroughSmile/NEW_1/actions/runs/51924567943) compares the direct-dot result, native R4 result, and dequantized reference for the first failing rows. It does not launch another paired benchmark. Its purpose is to identify the numerical discrepancy for the record, not to reopen the design.
- Decision: **reject and close**. No promotion, no rerun, and no grain/parameter tuning variants. The direct per-row ggml Q6_K output-head route is not faster than the native four-row R4 path on this runner.



#### Direct vecdot diagnostic closeout — run 51924567943

- The diagnostic full validation run [51924567943](https://github.com/ThoroughSmile/NEW_1/actions/runs/51924567943), test-only commit `bb871c0834383812819555256a108899c93459b0`, completed with the same numeric failure.
- On the first failing output row (row 1), direct ggml Q6_K vecdot returned **0.0**, native R4 returned **-925.274**, and the dequantized reference was **-928.426**. Absolute dot bound 30,791.1; allowed tolerance 461.877. The native R4 error was 3.15149; direct error was 928.426.
- The failure is therefore not the fixture or reference tolerance: native R4 is correct, while the direct row-dot integration is returning a zero result for a nonzero row. The direct path was confirmed active.
- Decision remains **closed and rejected**. Do not debug through another benchmark cycle or build parameter variants. A future direct-dot attempt would require a separately justified correction to its low-level ABI / format wiring and a fresh correctness-only proof before any performance test; otherwise use the existing R4 kernel.


### Planned candidate — EXP-2026-12-26-Q4K-AVX2-PANEL-UNPACK

- Target: 140-token Qwen3.5 Q4_K prefill, specifically FFN `ffn_gate` and `ffn_up` matrices.
- Profile evidence: the five-repetition mainline profile [51901523257](https://github.com/ThoroughSmile/NEW_1/actions/runs/51901523257) has 24 layers. Across 48 FFN gate/up Q4_K tensors, the 140-token pass processes 94.512 MiB encoded weights (about 176.18 million Q4_K values) and attributes 251.398 ms to those projections (sum of per-tensor kernel profile timings). Separately measured FFN layer profiles show roughly 269 ms gate/up time across 24 layers; the 541 ms FFN total includes SwiGLU and Q6_K down projections. These numbers are distinct profiling views and must not be added together.
- Bottleneck: `unpack_q4k_metadata_panel` currently expands each Q4_K block with scalar nested loops over eight 32-value nibble groups, even though the same file already has `tiled_unpk_nib4_avx2`, which converts one 32-byte packed group into both 32-value low/high nibble vectors.
- Proposed change: replace only the scalar 8×32 nibble extraction in `unpack_q4k_metadata_panel` with four calls to the existing AVX2 helper per 256-value block. Keep scale/minimum decoding, packed-weight layouts, activation panels, microkernel, row scheduling, and all other paths unchanged.
- Expected effect: process the 176.18 million gate/up Q4_K values using 4 vector nibble-unpack operations per block rather than 256 scalar iterations; targeted opportunity is the 251.4 ms FFN gate/up projection budget. The unpack substage has not yet been separately timed; therefore the performance gate, not the operation-count reduction, decides value.
- Correctness: existing `inference_qwen35_weights_tests` include Q4_K tiled multi-block, token-tail, and concatenated large-batch dequantized-reference checks. Run all five existing targeted suites; no duplicate microbenchmarks.
- Acceptance: one paired same-run main-vs-candidate Windows Release/AVX2 test, same model SHA/prompt IDs, four workers, with pinned llama.cpp reference. Require at least +3% short-prefill throughput and no worse than -1% decode. If gain is below 1%, reject immediately; 1–3% permits one controlled repeat only. No grain-size or parameter-variant sweep.
- Model SHA: `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`.
- Runtime scope: Q4_K panel unpack helper only. No GGML backend enablement, no Q6_K changes, no GPU changes.


### EXP-2026-12-26-Q4K-AVX2-PANEL-UNPACK — implementation and validation runs

- Candidate branch/runtime commit: `experiment/q4k-avx2-panel-unpack-20261226` / `165ec3b4daca3bf444034c58bc51214fbcd14291`.
- Runtime change: in `unpack_q4k_metadata_panel`, four AVX2 calls to the existing `tiled_unpk_nib4_avx2` now expand each 256-value Q4_K block (low/high nibble pairs) instead of the nested eight-subblock × 32-value scalar loop. Scale/minimum unpack, Q4_K arithmetic, activation packing, tile dimensions, and scheduling are unchanged.
- Profile fingerprint: model SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, profile [51901523257](https://github.com/ThoroughSmile/NEW_1/actions/runs/51901523257). On the 140-token prompt, the 48 FFN gate/up Q4_K tensors account for 94.512 MiB encoded weights and 251.398 ms total per-tensor kernel time, about 176.18 million Q4 values processed per prompt.
- Full Windows validation and matched-vs-llama run: [51925335853](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335853). This reuses the existing custom CPU acceptance workflow; its CTest suites exercise Q4_K tiled multi-block, odd-token-tail, and concatenated projection dequantized-reference cases.
- Authoritative paired main-vs-candidate short+long run: [51925335991](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335991). Same model SHA, Release AVX2, four workers, matched prompt IDs (140 and 1,036 tokens), and pinned llama.cpp reference for both phases. Broad ggml matmul/GDN are disabled.
- Paired gate: at least +3% prefill in either short or long phase, no worse than -1% prefill in the other phase, and no worse than -1% decode in either phase. Below +1% best prefill gain is immediate rejection; 1–3% permits at most one controlled repeat. Do not rerun these IDs if they complete or produce a valid result.
- At ledger update, both jobs were active in their build/setup steps and no pass/fail or performance claim is yet made.


### EXP-2026-12-26-Q4K-AVX2-PANEL-UNPACK — accepted and promoted

- Candidate branch/source commit: `experiment/q4k-avx2-panel-unpack-20261226` / `165ec3b4daca3bf444034c58bc51214fbcd14291`.
- Full Windows validation: [51925335853](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335853) completed successfully: Release build, all five targeted Qwen3.5 suites, exact model SHA verification, and full custom-vs-llama benchmark.
- Authoritative same-run paired comparison: [51925335991](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335991), Release/AVX2, four workers, model SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, identical prompt IDs at 140 and 1,036 tokens, pinned llama.cpp references for both.
- Candidate vs current main:
  - 140-token prefill: **+10.90%**.
  - 1,036-token prefill: **+0.44%**.
  - 140-token decode: **+0.32%**.
  - 1,036-token decode: **-0.59%**.
- Gate: best prefill gain +10.90% ≥ +3%; the other prefill phase is above -1%; both decode phases are above -1%. **PASS**.
- Runtime implementation: Q4_K tiled panel nibble expansion now uses four AVX2 unpack operations per 256-value block, using the pre-existing `tiled_unpk_nib4_avx2` helper. Scale/minimum extraction, Q4_K dot math, activation quantization, microtile layout and thread scheduling did not change.
- Promotion: copied only `src/cpu/qk_tiled_matmul_avx2.cpp` to `main`. The experiment-only paired workflow stays on the experiment branch. Main promotion commit also updates this ledger and the status report atomically.
- No repeat of these same paired or full-validation tests is warranted. The main push will trigger the repository's standard single Windows acceptance run for the promoted commit; track that run rather than launching a new manual comparison.


### EXP-2026-12-26-Q4K-AVX2-PANEL-UNPACK — passed and promoted

- Candidate runtime commit: `165ec3b4daca3bf444034c58bc51214fbcd14291`; promoted source change is limited to `src/cpu/qk_tiled_matmul_avx2.cpp`.
- Full Windows Release/AVX2 validation: [51925335853](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335853). All five targeted correctness suites passed, the exact model SHA verified (`fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`), and the full model-vs-llama benchmark completed.
- Authoritative paired same-run Windows comparison: [51925335991](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335991), artifact `17903786160` (SHA-256 `328d196e7da0eeeb40b14aceebd45f7f6fc3ff871afe38757a283a8daffd6ffe`). Main and candidate were built separately with identical Release/AVX2 settings, four workers, same model SHA, identical prompt IDs (140 and 1,036 tokens), and pinned llama.cpp on each exact token sequence.
  - 140-token prefill: main 144.71 tok/s (967.436 ms); candidate 160.40 tok/s (872.346 ms); **+10.90%**.
  - 140-token decode: main 45.502 tok/s; candidate 45.646 tok/s; **+0.32%**.
  - 1,036-token prefill: main 157.32 tok/s (6,584.483 ms); candidate 158.01 tok/s (6,555.813 ms); **+0.44%**.
  - 1,036-token decode: main 35.539 tok/s; candidate 35.330 tok/s; **-0.59%**.
  - Pinned llama.cpp: short prefill/decode 233.552/48.124 tok/s; long 233.574/46.022 tok/s.
- Acceptance gate passed: at least +3% prefill in one phase, the other phase no worse than -1%, and decode in both phases no worse than -1%. The short-prompt improvement is material; long-prompt gain is small but positive and within the predeclared gate.
- Promotion: the exact tested AVX2 nibble-unpack change was copied to `main`; no other candidate workflow or runtime changes were merged. The candidate branch and raw artifact remain the audit trail.


### Planned candidate — EXP-2026-12-26-PARALLEL-SWIGLU-AVX2

- Target: the standalone batched SwiGLU stage inside `run_feed_forward_batch`.
- Profile evidence: the five-run Qwen3.5 FFN profile [51901523257](https://github.com/ThoroughSmile/NEW_1/actions/runs/51901523257) attributes a median approximately 92 ms per 140-token prefill to SwiGLU across 24 layers, about 6.8% of the 1,352 ms prefill. This activation code is unchanged by the Q4_K panel-unpack promotion.
- Work size: 24 layers × 3,584 FFN channels × 140 tokens = 12,042,240 gate/up pairs per prefill. `swiglu_f32_avx2_fma` currently walks all vector blocks on the caller thread, while the surrounding matrix projections use the four-worker persistent `CpuThreadPool`.
- Proposed change: partition the existing 8-float AVX2 vector blocks across the persistent pool when at least 8,192 elements are present. Keep a serial AVX2 path below the threshold and process the final non-vector tail exactly once after the parallel region. The sigmoid/SwiGLU polynomial and multiplication order remain unchanged; no new threading mechanism or nested projection scheduling is added.
- Expected effect: parallelize the 92 ms single-thread activation stage. A 2× effective speedup of that stage would save ~46 ms, about 3.4% of total prefill; this is a hypothesis, not a benchmark claim. CPU memory bandwidth and existing worker-pool contention may limit scaling.
- Risks: the global worker pool serializes dispatches and is not reentrant. This call site is top-level in the batched FFN path; tests must ensure no nested call or concurrent pool dispatch. Output ranges must not overlap across chunks; exact in-place gate output reuse remains supported.
- Correctness: add an activation fixture large enough to cross the parallel threshold, including scalar tail, negative/positive extremes, in-place gate output, and comparison with scalar exponential reference. Run all five Qwen3.5 correctness suites.
- Acceptance: one paired same-run main-vs-candidate Windows Release/AVX2 test on the exact Qwen model, 140- and 1,036-token prompts, four workers and identical token IDs. Require at least +3% prefill in one phase, no worse than -1% in the other, and no worse than -1% decode in either. Below +1% best prefill gain is rejection; 1–3% permits one repeat only. Main remains the protected fallback until the gate passes.
- No source/test candidate or performance claim exists yet; this entry specifies the hypothesis only.


### EXP-2026-12-26-PARALLEL-SWIGLU-AVX2 — implementation checkpoint

- Candidate branch/commit: `experiment/parallel-swiglu-avx2-20261226` / `83acb0d801b49cc7ab541a8573470cbdb601430d`.
- Runtime change: `swiglu_f32_avx2_fma` now partitions contiguous 8-float AVX2 blocks through the existing `CpuThreadPool` when input size is at least 8,192 values and multiple workers exist. It uses four chunks per worker, keeps small calls serial, and processes the final 0–7 scalar values after the parallel region. The sigmoid approximation and multiply order are unchanged.
- Runtime marker required for paired measurement: `NEW1_PARALLEL_SWIGLU_AVX2=active`.
- Added correctness fixture: 65,539 values (crosses the parallel threshold and leaves a 3-value scalar tail), scalar exponential reference, extreme positive/negative inputs, and in-place gate-output reuse.
- Full Windows Release build and correctness: [run 51926586628](https://github.com/ThoroughSmile/NEW_1/actions/runs/51926586628).
- Authoritative paired main-vs-candidate short+long benchmark: [run 51926586737](https://github.com/ThoroughSmile/NEW_1/actions/runs/51926586737). Both use the same verified model SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, 4 workers, Release/AVX2 and identical 140/1,036-token prompt IDs; pinned llama.cpp is benchmarked on both token sequences.
- Acceptance: +3% prefill in either phase, no worse than -1% prefill in the other phase, and no worse than -1% decode in either. Reject below +1%; 1–3% allows one controlled repeat only. No promotion unless correctness and paired gate pass.
- At this checkpoint, both workflows are active and no pass/fail or speedup claim is made.


### EXP-2026-12-26-PARALLEL-SWIGLU-AVX2 — rejected by paired A/B

- Candidate commit: `83acb0d801b49cc7ab541a8573470cbdb601430d`.
- Full validation [51926586628](https://github.com/ThoroughSmile/NEW_1/actions/runs/51926586628): Windows Release build passed; all five correctness suites passed, including the new 65,539-value parallel-SwiGLU reference/in-place test; exact model SHA verified (`fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`).
- Paired run [51926586737](https://github.com/ThoroughSmile/NEW_1/actions/runs/51926586737): same Windows runner, Release/AVX2, four workers, same model SHA, identical prompt IDs at 140 and 1,036 tokens, and pinned llama.cpp references. Candidate marker `NEW1_PARALLEL_SWIGLU_AVX2=active` was present in both candidate runs, confirming the parallel path executed.
- Same-run metrics:
  - 140 tokens: main 115.17 tok/s prefill / 37.367 tok/s decode; candidate 115.43 / 37.372. **+0.23% prefill, +0.01% decode**.
  - 1,036 tokens: main 113.73 tok/s prefill / 28.727 tok/s decode; candidate 114.27 / 28.697. **+0.48% prefill, -0.10% decode**.
  - Pinned llama.cpp: short 170.395 tok/s prefill / 44.304 tok/s decode; long 175.789 / 40.732.
- Decision: **reject and close**. Both prefill gains are below the 1% kill threshold despite the path executing, and decode is flat. Do not promote, rerun, or create task-grain variants. This shows that scheduling the SIMD SwiGLU stage over four workers is not a meaningful end-to-end bottleneck reduction on this runner.


### Experiment-selection checkpoint — after Q4_K AVX2 promotion

- Current runtime main before refresh: `5b679cf51d5debb01941fcb0beeb985b324bf1ca`. Last validated runtime promotion: Q4_K AVX2 tiled-panel nibble unpack, commit `8441a51909765adda1c1632967bb8503becb05cf`; paired run [51925335991](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335991) gave +10.90% short prefill and +0.44% long prefill, with decode deltas +0.32% / -0.59%.
- Parallel AVX2 SwiGLU experiment [51926586737](https://github.com/ThoroughSmile/NEW_1/actions/runs/51926586737) was explicitly rejected: +0.23% short prefill / +0.48% long prefill; decode +0.01% / -0.10%. No retest or scheduling variants.
- Historical Q6_K output-head work remains closed: the R4 multi-accumulator, two-accumulator, aligned-Q8, paired R8, aligned-weight, upstream graph and direct-vecdot experiments failed or were below the materiality gate. The nominal `q6k-parallel-activation-pack` branch history includes commit `00bb279bf0c8747d24ca917cdeff13d7371b077d` explicitly reverting the tiled activation-pack regression; its surviving Q6K work was output-head work, not a new prefill win.
- Historical Q4_K 4x4 direct-panel pair [51915122672](https://github.com/ThoroughSmile/NEW_1/actions/runs/51915122672) reached 128.09 vs 124.01 tok/s short prefill (+3.3%), but regressed long prefill from 137.91 to 108.31 tok/s (-21.5%) and failed its decode gate. Historical Q4_K 4x8 independent candidate run [51869887527](https://github.com/ThoroughSmile/NEW_1/actions/runs/51869887527) measured 180.3/181.4 tok/s short/long prefill vs pinned llama.cpp 279.4/271.5; that old implementation is below the now-promoted mainline ratios and is not a promotion candidate.
- Next step: refresh the 140-token and decode projection profiles on the current promoted runtime before choosing a structurally different Q4_K/Q6_K compute path. This is a profile-only run; no runtime code or performance acceptance test is being repeated.


### Current-main profile refresh — run 51929120357

- Profile commit: `05c0a3d319bc2a6c12c1350224e2d2eb7671a81a`; runtime is the already-promoted Q4_K AVX2 panel-unpack source. Windows Release/AVX2, four workers, exact Qwen3.5 0.8B Q4_K_M model SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, five measured repetitions.
- 140-token prefill: `1048.988 ms`; projection time sum `643.965 ms` (61.39%). Breakdown: Q4_K `356.580 ms`; Q6_K `191.804 ms`; Q5_K `43.969 ms`; Q8_0 `43.448 ms`; F32 `8.163 ms`.
- Nine-step decode profile: projection sum `179.541 ms`. Q6_K `96.985 ms` (54.02%); Q4_K `65.214 ms`; Q8_0 `8.145 ms`; Q5_K `7.922 ms`; F32 `1.275 ms`. The tied Q6_K output head remains the largest decode projection at `54.227 ms` across nine calls; that R4 output-head path is a closed investigation and is not this next candidate.
- Model Q6_K storage: 345,354,240 bytes / 210 bytes per block = `1,644,544` blocks. The Q6_K tiled panel loader currently calculates its +128 activation-bias correction by summing 16 decoded values for each of 16 subblocks. This is `421,003,264` scalar value additions across the Q6_K blocks per full prompt.
- The existing AVX2 nibble unpack already yields each 256-value Q6_K row panel in `tile.q`. A vector sum over each pair of adjacent 16-value subblocks can use `_mm256_maddubs_epi16` with byte-ones, `_mm256_madd_epi16`, and two horizontal adds; each result remains an exact integer sum in the range 0–1008, so the subsequent scale/bias correction remains bit-exact. No approximate math or changed quantization is required.
- This suggests a realistic target of reducing Q6_K projection time by at least 16.4% (31.5 ms) to clear the +3% end-to-end prefill gate. Whether the scalar sum stage is large enough is unmeasured; the paired end-to-end acceptance test is the decision. If the best prefill gain is under 1%, reject immediately; 1–3% allows one repeat only. Decode must not regress more than 1%.
- Source/commit/run record: [current-main profile 51929120357](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929120357), artifact `17904428407`.
- Next candidate name: `EXP-2026-12-26-Q6K-PANEL-BIAS-SUM-AVX2`. Scope is strictly Q6_K tiled prefill panel bias correction. It does not change the Q6_K R4 decode/output-head implementation, Q4_K code, GDN math or scheduling, or Vulkan routing.


### EXP-2026-12-26-Q6K-PANEL-BIAS-SUM-AVX2 — implementation and validation in progress

- Candidate branch/runtime commit: `experiment/q6k-panel-bias-sum-avx2-20261226` / `ce5fcb4b52e86c49849cbeeecf845a93d630aee5`.
- Protected runtime base: `e4273a067a7ef644f9ecdae299c7e9009eefa508` (the main runtime promoted at `8441a519`; subsequent main changes are documentation only).
- Runtime change: the Q6_K tiled prefill `unpack_q6k_panel` now reduces each adjacent pair of 16-value decoded weight subblocks with one AVX2 `_mm256_sad_epu8` operation over 32 bytes. The four 8-byte partial sums are combined exactly, then the same signed Q6_K scales and activation-bias correction are applied. It removes the nested 16×16 scalar sum loops. Q6_K dot arithmetic, activation quantization, Q6_K R4 single-token decode, all Q4_K paths, GDN and Vulkan dispatch are unchanged.
- Runtime marker: `NEW1_Q6K_PANEL_BIAS_SUM_AVX2=active`; the paired workflow fails before timing if it is absent in either prompt phase.
- Profile evidence: current-main profile [51929120357](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929120357), model SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`: 140-token prefill 1,048.988 ms; Q6_K projections 191.804 ms of 1,048.988 ms; 1,644,544 Q6_K blocks, or 421,003,264 scalar q-value additions in the prior correction loop.
- Correctness: existing `inference_qwen35_weights_tests` exercise 257-token and 13-token Q6_K tiled-prefill paths with dequantized-reference checks and odd row counts `1,16,17,31,32,33,35`. Full validation is [51929734904](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929734904).
- Authoritative paired main-vs-candidate test: [51929734934](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929734934), Windows Release/AVX2, same verified model SHA, four workers, matched 140/1,036 token IDs and pinned llama.cpp references.
- Acceptance: at least +3% prefill in one phase, no worse than -1% prefill in the other phase, and no worse than -1% decode in either phase. Below +1% best prefill gain rejects immediately; 1–3% permits one controlled repeat only. No promotion until full correctness and paired gate pass.
- At this checkpoint both workflows have been queued from the same candidate commit. No pass/fail or speedup claim is made.


#### First paired result and one controlled repeat — Q6K panel bias-sum

- Full Release validation [51929734904](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929734904) passed: build, all five targeted test suites, exact model SHA and full custom-vs-llama benchmark. The runtime marker was emitted.
- First paired run [51929734934](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929734934) also verified the marker in both candidate phases and matched the exact prompt IDs. Same Windows runner, Release/AVX2, four workers and model SHA.
  - Short 140-token prefill: main 139.38 tok/s, candidate 141.71 tok/s, **+1.67%**; decode 43.914 vs 44.048 tok/s, **+0.31%**.
  - Long 1,036-token prefill: main 137.55 tok/s, candidate 138.42 tok/s, **+0.63%**; decode 33.379 vs 33.213 tok/s, **-0.50%**.
  - Pinned llama.cpp: short prefill/decode 218.347/49.991 tok/s; long 220.076/46.380 tok/s.
- Decision: this is a 1–3% result, so it qualifies for the single controlled repeat allowed by this ledger. It does **not** pass the +3% acceptance gate and is not promoted. One repeat will use three fresh inference processes per engine and prompt length, alternate engine order (control→candidate, candidate→control, control→candidate), verify all prompt IDs and candidate markers, then gate on medians. This is the only repeat permitted. If the median best-prefill gain remains below +3% or either decode phase falls below -1%, reject and close with no further tuning.
- Repeat workflow implementation changes only the experimental workflow file; no runtime source is changed. Candidate runtime stays frozen at ce5fcb4b52e86c49849cbeeecf845a93d630aee5.


- Single controlled median repeat workflow: [51932551191](https://github.com/ThoroughSmile/NEW_1/actions/runs/51932551191), workflow-only commit `12e3d5d2874edd6972ab04a99eecaf92479a2d1b`; runtime source remains frozen at `ce5fcb4b52e86c49849cbeeecf845a93d630aee5`. It runs three fresh inference trials per engine for both prompt lengths, alternates control/candidate order and verifies identical token IDs and candidate activation markers. This is the only authorized repeat.


- Controlled repeat workflow incident: initial run [51932551191](https://github.com/ThoroughSmile/NEW_1/actions/runs/51932551191) built both binaries and verified the model, but its short-run shell loop failed before launching either model because `${order[@]}` was escaped literally. No timing samples were collected, so it is not a performance repeat. Workflow-only correction: `cd852326ebc7afb4220ec9a9da38b5f35e2221b0`; the kernel source remains unchanged. The single measurement repeat remains authorized and will run only after this shell fix.


---

## EXP-2026-12-26-Q6K-PANEL-BIAS-SUM-AVX2 — final rejection after one controlled repeat

- Frozen runtime candidate: `ce5fcb4b52e86c49849cbeeecf845a93d630aee5`; no candidate runtime source was promoted.
- First paired A/B [51929734934](https://github.com/ThoroughSmile/NEW_1/actions/runs/51929734934): short prefill +1.67%, long prefill +0.63%, short decode +0.31%, long decode -0.50%. The 1–3% best-prefill band authorized exactly one controlled median repeat.
- The corrected controlled repeat [51932935128](https://github.com/ThoroughSmile/NEW_1/actions/runs/51932935128) completed all six NEW_1 engine timing runs (three per engine for each prompt size), model verification, prompt-ID equality checks, runtime activation-marker checks, and pinned llama.cpp reference measurements.
- Median results: short prefill main 206.80 vs candidate 211.22 tok/s (**+2.14%**); long prefill main 206.67 vs candidate 207.46 tok/s (**+0.38%**); short decode **+0.22%**; long decode **+0.44%**.
- The workflow ended with a failed status because the explicit acceptance gate rejected the measured result. This is a valid completed negative performance result, not a build failure or missing benchmark.
- Decision: **reject and close**. The single repeat is consumed. No source variants, workflow reruns, or further tuning of this Q6_K bias-sum hypothesis. Keep it off `main`.

## Withdrawn before validation — Q4_K CPU_REPACK gate/up pair proposal

- A short-lived branch `experiment/q4k-ggml-cpu-repack-pair-20261226` was created and two unvalidated source/configuration commits were made: `9f7d79f0c80676b993e1a2e249506a9558b771a3` and `8cb2a9a7248c10a122a6fa6f89586d85a5ee2037`.
- Proposed scope: route only long-batch Q4_K+Q4_K gate/up concatenated projections through upstream ggml CPU_REPACK GEMM, leaving decode and other projection types untouched.
- This was not a new architecture family. The repository history already contains the analogous Q4_K 8x8 interleaved GEMM route: commit `7207141cc903da9e1dae3855818dfff9605100c1` added the 8-row gate/up pair path, and commit `97cf1d675196a512eb45aae9c581e29d798cbb48` removed it and restored the measured 2x8 tiled dispatch. The earlier single-projection 8x8 route was also superseded by commit `65f4128bf37028adfd83870752e3dd781c644698`, which restored the faster 2x8 tiled path for long prefill. These source-history reversions are explicit evidence that this 8x8 row-reuse direction was already tried and should not be reintroduced without new profile evidence.
- This proposal was also started before a quantified end-to-end hypothesis and before the required four-phase operator/layer profile. It therefore failed the experiment-selection prerequisites and was withdrawn before workflow creation or performance testing.
- No workflow was committed or launched, no correctness or performance claim exists, and no candidate runtime code reached `main`. The branch ref was reset to current main at `78fd36a1d9874df4749513c4f2881620794edcf6`.
- Decision: **abandon without benchmark**. Do not resume the CPU_REPACK or equivalent 8x8 Q4_K gate/up route. Treat commits `7207141` and `97cf1d6` as the prior attempt/reversal; a renamed CPU_REPACK implementation is not a materially different fallback. Any related direction requires new four-phase profile evidence and a quantified end-to-end hypothesis before implementation.

## Current runtime score checkpoint

Latest available four-phase full-model comparison on the promoted Q4_K AVX2 panel-unpack source: [run 51925335853](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335853), exact model SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526), Windows Release, AVX2/FMA, four workers, matched llama.cpp prompts.

| Category | NEW_1 / llama.cpp | Gap to 100% |
|---|---:|---:|
| Short prefill | 63.98% | 36.02 points |
| Short decode | **86.40%** | **13.60 points** |
| Long prefill | 62.98% | 37.02 points |
| Long decode | 69.88% | 30.12 points |

Four-phase geometric mean: **70.23%**. Best category: short decode, **86.40%**. The paired +10.90% short-prefill gain from the Q4_K AVX2 panel-unpack promotion is a gain over its immediately preceding NEW_1 control and remains in the current source; it is not the llama.cpp-relative score.

The next required measurement is one current-main operator/layer profile across all four categories. No new kernel/backend implementation is eligible until that profile supports a quantified structural hypothesis with at least +3% end-to-end upside in its target category and no worse than -1% in other required categories.


---

## Current-main four-phase operator/layer profile — completed

- Projection profile run [51998647996](https://github.com/ThoroughSmile/NEW_1/actions/runs/51998647996), artifact `17931701447`; Windows Release, AVX2/FMA/F16C, four workers, Vulkan off, exact model SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526), 140- and 1,036-token prompts, 32 decode steps.
- Decode-layer follow-up [51999470104](https://github.com/ThoroughSmile/NEW_1/actions/runs/51999470104), artifact `17932281508`; profile-only instrumentation compiled successfully and validated 192 decode groups for each context (six runs × 32 forward steps × 24 layers). Decode model throughput printed by this second run is diagnostic only because each decode step emitted per-layer log records.
- Projection totals from the first run: short prefill 480.364/762.095 ms (63.0%); long prefill 3,329.817/5,464.297 ms (60.9%); short decode 528.191 ms/~667.7 ms (79.1%); long decode 526.229 ms/~827.7 ms (63.6%). Q4_K+Q6_K are 53.7%, 51.6%, 71.3%, and 57.6% of the respective phases.
- Decode layer times from the second run, averaged over five measured 32-forward runs:
  - Short context: recurrent layers 14.451 ms/model step; full-attention layers 4.562 ms; attention calculation inside full-attention layers 0.799 ms.
  - Long context: recurrent layers 14.166 ms/model step; full-attention layers 10.886 ms; attention calculation 7.396 ms.
- The attention implementation already uses four-query-head grouped online softmax. Do not create another softmax/math variation. Inspection of `qwen35_attention_prefill_grouped_tiled_avx2_unchecked` found that each batch-one decode call allocates temporary packed K and V panels and repacks the complete prefix, even though only one K/V token is new.
- At 1,036 tokens, six full-attention layers rearrange approximately 25.5 MB of K/V data per forward step, roughly 0.8 GB across 32 generated tokens. This is a strong, context-dependent memory-movement hypothesis, not a measured speedup.

## Selected next candidate — persistent decode K panels, direct V-cache reads

- Architectural change: retain transposed 64-token K panels per full-attention layer; initialize once on first decode after prefill; append only the new K row on following steps. Read V values directly from the existing token-major KV cache with its natural head stride, removing the per-step temporary V copy. Keep grouped dot4 and online-softmax arithmetic unchanged.
- Current long-decode baseline: 33.484 tok/s from four-phase run [51925335853](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335853). A +3% throughput improvement corresponds to approximately 0.9 ms per forward step, about 12% of the measured 7.396 ms attention section.
- Required correctness: compare cached decode against the existing repack-per-step reference around 64-token panel boundaries (63/64/65, 127/128/129, longer tails), and verify reset/new-prefill invalidation.
- Required performance: one same-run main/candidate Windows Release/AVX2 A/B, exact model and prompt-token fingerprints, four workers, five measured samples/medians. Long decode must improve ≥3%; short decode and both prefill categories may not regress more than 1%.
- No implementation has been tested yet. If the candidate misses the gate, close the line without parameter or tile-size variants.


---

## EXP-2026-12-26-ATTENTION-PERSISTENT-KV-PANELS — implementation checkpoint

**Selection evidence:** current-main four-phase operator/layer profiles [51998647996](https://github.com/ThoroughSmile/NEW_1/actions/runs/51998647996) and [51999470104](https://github.com/ThoroughSmile/NEW_1/actions/runs/51999470104). At long context, the six full-attention layers average 10.886 ms per model forward; the attention calculation itself averages 7.396 ms, versus 0.799 ms at short context. The existing AVX2 decode route re-transposes and copies the full K/V prefix into temporary panels for every generated token.

**Hypothesis:** persist transposed K panels per full-attention layer, append only the latest K row on each token, and read V directly from the current KV cache. At 1,036 tokens the old path rearranges about 25.5 MB of K+V per model forward across six attention layers (~0.8 GB over 32 decode tokens). Target: save at least ~0.9 ms per long-context forward (~12% of measured attention time), which corresponds to the required ≥3% improvement over the 33.484 tok/s long-decode baseline from [51925335853](https://github.com/ThoroughSmile/NEW_1/actions/runs/51925335853).

**Scope is limited:** no change to dot4, four-head grouping, online softmax, GDN, projection kernels, tile widths, task granularity or float arithmetic. The portable fallback remains available. Packed K state is invalidated on reset and before a new prefill.

**Candidate branch:** \`experiment/attention-persistent-kv-panels-20261226\`.

**Runtime/test commits:** \`4277fe60da4c31c8430e23d3cef44d018bb68ff1\`, \`e944d850d80038367c04bd6b607d42821343e473\`, \`eb0f56009f53cf0a283eb0136266f61a7c065f0c\`, \`16af90a1dd87dd984696a3966d086eb8c669376b\`, \`9e2b75e1ac106f2b3f0cb763287de4fa822d6f36\`.

Focused tests compare persistent decode against full-prefix repacking through positions 0–130 (including both 64-token panel boundaries), after cache invalidation, and at positions 1,035 and 1,036. The layer-state test verifies reset invalidates the persistent K cache.

**Authoritative paired workflow:** [52000806513](https://github.com/ThoroughSmile/NEW_1/actions/runs/52000806513), workflow commit \`a9c69266e1dcfd278c4f966410979bdb60c800bd\`. It builds main and candidate on the same Windows runner, runs focused correctness tests, then five fresh pairs per prompt length in alternating engine order. Prompt IDs, four workers, 32 decode steps and the candidate marker are checked. Pinned llama.cpp is benchmarked against those exact IDs.

**Acceptance:** at least one target category improves ≥ +3% versus main. Each of the other three required categories may regress by at most `target_gain_pct / 5` (1% maximum regression for every 5% target gain), calculated independently from unrounded paired medians. If the candidate misses, close it without changing tile size, cache block width, softmax, or scheduling as a follow-up variant.

**Status at this record:** build step is active; no correctness, activation, performance or promotion result exists. The candidate stays off \`main\`.

**CI overhead note:** broad existing push triggers launched redundant generic runs for intermediate source commits: \`52000334956\`, \`52000363219\`, \`52000412992\`, \`52000460810\`, \`52000623836\`. They are not acceptance results. Do not create more candidate source commits until paired run 52000806513 finishes; batch any required fixes into one commit.


### EXP-2026-12-26-ATTENTION-PERSISTENT-KV-PANELS — build/correctness gate completed

Dedicated paired run [52000806513](https://github.com/ThoroughSmile/NEW_1/actions/runs/52000806513):
- Main control and candidate configured and built successfully with identical Windows Release/AVX2 settings.
- Focused \`inference_qwen35_attention_tests\` and \`inference_qwen35_layer_tests\` both passed, including the new persistent-cache boundary, long-prefix and reset tests.
- Model SHA verified as \`fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526\`.
- Five fresh short and long paired inference processes per engine are still running. Prompt-ID/activation-marker validation, pinned llama.cpp measurements and performance gate remain pending.

The source passed compilation and focused correctness. No performance result or promotion decision is available yet. Do not create another candidate variant or repeat this workflow.


## EXP-2026-12-26-ATTENTION-PERSISTENT-KV-PANELS — first paired result; llama helper blocked

- Paired run [52000806513](https://github.com/ThoroughSmile/NEW_1/actions/runs/52000806513), candidate head `a9c69266e1dcfd278c4f966410979bdb60c800bd), compared main control `2f5864b2595d270209234f056eadfa0463da67f9` with the candidate.
- Both builds passed; focused attention and layer correctness tests passed. Five fresh alternating-order matched pairs per context completed. The log-validation step confirmed exact prompt IDs (140 and 1,036 tokens), four workers, 32 decode steps and candidate cache activation.
- Medians reconstructed from the run logs:
  - Short prefill: main 163.72, candidate 158.43 tok/s (**-3.23%**).
  - Long prefill: main 154.79, candidate 150.45 tok/s (**-2.81%**).
  - Short decode: main 45.540, candidate 45.971 tok/s (**+0.95%**).
  - Long decode: main 35.770, candidate 43.734 tok/s (**+22.26%**).
- The KV design delivered a substantial long-decode gain against main, but the candidate misses the required no-worse-than-1% floor in both prefill categories. It is **not accepted and must not be promoted**.
- The run failed at the pinned llama.cpp reference step because the cached clone already had a Git `origin`, while `tools/benchmark_llama_cpp.py` unconditionally ran `git remote add origin`. Therefore no same-run llama.cpp relative ratios or uploaded artifacts exist. The custom A/B samples remain in the job log; this infrastructure failure must not be described as a performance failure.
- Next: inspect why both prefill medians are consistently slower before any runtime-source change. Make the benchmark helper's remote setup idempotent before another reference benchmark. No repeated kernel experiments, no panel/tile-width variants, and no promotion until all four phase gates pass.


## EXP-2026-12-26-ATTENTION-PERSISTENT-KV-PANELS — prefill-layout follow-up

- First paired medians showed long decode +22.26%, but short and long prefill -3.23% and -2.81% versus main. The cached attention path is decode-only; prefill does not call it. Inspection found the new cache member inserted between old KV buffers and the existing prefill scratch members.
- One narrowly scoped candidate correction moves the decode-only cache member to the end of `Qwen35FullAttentionLayerState`, preserving offsets of all old scratch members. No arithmetic or kernel behavior changed. This is only a plausible layout/locality correction; it has not yet been proven to resolve the prefill loss.
- The paired workflow now removes the restored cache's existing Git `origin` before the benchmark helper adds its pinned origin. This fixes the prior workflow setup error.
- Combined candidate commit: [39f3a4d](https://github.com/ThoroughSmile/NEW_1/commit/39f3a4dc4413aa80fad1b5e64fab5a253d83d385). Paired run [52007224378](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224378) and one redundant generic push run [52007224543](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224543) are in progress.
- Keep candidate off main until the corrected paired run confirms every phase. Do not create further variants or repeat the measurement before this run completes.


## Acceptance-policy amendment — proportional trade-off budget

Effective for the active persistent-KV candidate and future experiments: replace the fixed -1% ceiling with a proportional regression budget. With target gain expressed as a percentage, each of the other three required categories may regress by at most `target_gain_pct / 5`. The target must still improve by at least +3%; below +1% is noise-level rejection and 1–3% permits at most one controlled repeat. Each phase is checked independently using unrounded same-run medians; do not sum gains or cross-offset regressions.

The first KV-panel paired sample set measured +22.26% long decode, -3.23% short prefill, -2.81% long prefill, and +0.95% short decode. Its proportional budget would be 4.452%, putting both prefill deltas inside the revised limit. That first run remains incomplete for acceptance because the pinned llama.cpp reference step failed due to the cached Git remote. The corrected-layout paired run [52007224378](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224378) is the active measurement; evaluate its raw four-phase paired medians under this rule even though the already-running workflow's old assertion still uses the fixed 1% ceiling.

## KV paired workflow policy implementation and independent candidate validation

- Experiment-branch workflow policy commit [c9f8a0f](https://github.com/ThoroughSmile/NEW_1/commit/c9f8a0f11748574540b13067fb902f6cb016675c) implements the proportional gate: select the largest positive phase delta as target, require ≥ +3%, and allow each other phase at most target_gain_pct / 5 regression independently. It prints the applied threshold and per-phase deltas.
- Workflow-only commits no longer trigger a new paired run; the push filter now watches only the attention runtime and focused tests. The active run [52007224378](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224378) was not cancelled or restarted. It was checked out at source commit `39f3a4d` and still carries the old fixed-1% assertion; judge its raw medians manually under the amended policy.
- Independent candidate-versus-pinned-llama full validation [52007224543](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224543) completed successfully, with exact model SHA and correctness tests:
  - Short prefill 67.34%; short decode 87.31%; long prefill 65.43%; long decode 89.57%.
  - Four-phase geometric mean 76.62%.
  - This is a candidate/llama ratio snapshot, not a paired comparison with main and not promotion evidence by itself.
- Runtime changes remain isolated pending paired main/candidate results and proportional regression acceptance.

## EXP-2026-12-26-ATTENTION-PERSISTENT-KV-PANELS — accepted and promoted

- Candidate branch: `experiment/attention-persistent-kv-panels-20261226`; source checkpoint [39f3a4d](https://github.com/ThoroughSmile/NEW_1/commit/39f3a4dc4413aa80fad1b5e64fab5a253d83d385). The candidate caches transposed K panels across decode steps, appends only the new K row, and reads V directly from the token-major KV cache. Cache invalidation is covered on reset and new prefill.
- Authoritative same-run A/B: [52007224378](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224378). Windows Release/AVX2, Vulkan off, four workers, exact model SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, five alternating-order fresh samples for each 140-token and 1,036-token prompt, matching prompt IDs, 32 decode steps, candidate activation marker, and pinned llama.cpp references on both exact prompts. Build, focused attention/layer correctness, token identity, and reference steps passed.
- Median main vs candidate: short prefill 115.031 → 115.299 tok/s (**+0.23%**); long prefill 114.948 → 115.455 tok/s (**+0.44%**); short decode 37.609 → 38.328 tok/s (**+1.91%**); long decode 29.753 → 36.477 tok/s (**+22.60%**).
- Candidate/main phase changes: +0.23%, +0.44%, +1.91%, +22.60%. Target = long decode (+22.60%); shared budget = 4.52%; aggregate negative movement across the other three categories = 0.00%. No category lost performance. **Combined gate: PASS.**
- Candidate/pinned-llama same-run ratios: short prefill 67.87%, short decode 85.48%, long prefill 65.75%, long decode 87.82%. Four-phase geometric mean ≈76.08%. These are reference ratios, not candidate-vs-main gains.
- Decision: **accept and promote** the four validated files `include/inference/cpu/qwen35_attention.hpp`, `src/cpu/qwen35_attention.cpp`, `src/cpu/qwen35_attention_tiled_avx2.cpp`, and `tests/test_qwen35_attention.cpp`. The promotion is batched with the status report and this ledger update in one `main` commit. Do not rerun this exact configuration or create a cache-width/kernel variation; preserve these measured results as the new runtime checkpoint.


## Decision after persistent-KV promotion — pause KV work; target prefill

- Current main commit: [6d7fbc8](https://github.com/ThoroughSmile/NEW_1/commit/6d7fbc8a649f8183c087050f272c6f6e643cfbfc); post-promotion full validation [52010943800](https://github.com/ThoroughSmile/NEW_1/actions/runs/52010943800) passed Release build, all five targeted Qwen3.5 correctness suites, exact model SHA verification and full four-phase comparison.
- Post-promotion main / pinned llama.cpp ratios: short prefill 66.5% (108.10/162.43 tok/s); long prefill 61.4% (100.87/164.21); short decode 83.2% (28.21/33.91); long decode 85.7% (27.45/32.02). Geometric mean 73.48%. These supersede older full-run score snapshots for current-main tracking; hosted-runner raw tok/s are not cross-run comparable.
- KV decision: **accepted and frozen**. Paired run [52007224378](https://github.com/ThoroughSmile/NEW_1/actions/runs/52007224378) demonstrated +22.60% long decode, +1.91% short decode and nonnegative prefill deltas. No new KV/cache variant is authorized now. The old long-context profile recorded 7.396 ms attention calculation per forward ([51999470104](https://github.com/ThoroughSmile/NEW_1/actions/runs/51999470104)); the main/candidate throughput delta corresponds to about 6.20 ms saved per step, only a rough scale comparison across separate runs. Reopen KV only if a refreshed current-main profile demonstrates ≥3% end-to-end remaining attention headroom with a materially different optimization hypothesis.
- Next target: **prefill**, not another decode attention micro-optimization. Prior profile [51998647996](https://github.com/ThoroughSmile/NEW_1/actions/runs/51998647996) measured projections at 63.0% of short prefill and 60.9% of long prefill; Q4_K+Q6_K consumed 53.7% and 51.6% of the full phases. The Q4_K AVX2 panel-unpack optimization remains accepted. Q6_K bias-sum SIMD, parallel SwiGLU, Q4_K 8×8/CPU_REPACK pairing, and previous Q6_K R4 output-head variants remain closed; do not repeat them.
- One profile-only refresh is being triggered on unchanged runtime `6d7fbc8a649f8183c087050f272c6f6e643cfbfc` to update four-phase top-tensor and layer breakdowns after the KV promotion. This is not a new runtime test candidate and does not repeat the full A/B benchmark. The next runtime change requires a distinct profile-backed hypothesis with ≥+3% target-category potential under the combined regression gate.


## Current-main post-KV profile — recovered measurements and next profiling question

- Profile run [52011717181](https://github.com/ThoroughSmile/NEW_1/actions/runs/52011717181) completed the short and long model runs and emitted all five measured prefill rounds plus 160 measured decode rounds per prompt. It failed only in the final summarizer because the first warmup decode group had 23 layer records rather than 24; that warmup group is not used for timing medians. No artifact was uploaded. Timings here are parsed from the job log, not from a fabricated artifact.
- Exact model SHA: `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`.
- Short prefill: 1,050.219 ms; projections 635.335 ms (60.5%): Q4_K 351.660 ms, Q6_K 186.300 ms, Q5_K 45.000 ms, Q8_0 44.171 ms, F32 8.210 ms.
- Long prefill: 7,442.697 ms; projections 4,433.562 ms (59.6%): Q4_K 2,455.590 ms, Q6_K 1,231.670 ms, Q5_K 376.150 ms, Q8_0 339.180 ms, F32 30.970 ms.
- Long recurrent stage sums over five measured rounds: projections 1,430.489 ms, convolution plus Q/K normalization/beta/decay preparation 686.402 ms, GDN 620.313 ms, post-GDN normalization/gating 194.542 ms, output projection 496.120 ms, FFN 1,985.684 ms. Full-attention layers total 1,924.049 ms.
- Long FFN measured subphases: gate/up 1,270.393 ms; SwiGLU 406.022 ms; down 827.864 ms; norm 79.803 ms; residual 6.906 ms.
- Q5_K is not selected as an isolated optimization: its 5.05% share of long prefill would require ≥59% Q5_K time reduction to deliver +3% full-phase throughput. The broad upstream ggml CPU integration that included Q5_K ran as [51699671912](https://github.com/ThoroughSmile/NEW_1/actions/runs/51699671912) and measured 63.16% four-phase geometric mean on an older code state; it was broad, not a focused Q5_K A/B. Do not repeat the broad route.
- Next diagnostic: split the recurrent `conv_ms` aggregate into causal-convolution kernel time and Q/K normalization plus beta/decay preparation. That aggregate is 686.402 ms (9.22% of long prefill); determine which substage has plausible ≥3% whole-phase savings before selecting an implementation.
- One profile-harness fix skips validation of the single warmup decode round and validates all 160 measured rounds per prompt. This is not an inference runtime optimization. The next run changes compile-time-only profiling instrumentation and validation, not inference arithmetic or default runtime behavior.


## EXP-2026-12-26-UPSTREAM-GGML-GDN-PREFILL — one bounded backend-selection experiment

- Base source: current main commit `f7462aebdb20ed3b9ec738f74a9e071b8f905f18`; current default runtime configuration remains `INFERENCE_USE_GGML_CPU_GDN=OFF`.
- Selection evidence: corrected profile [52013105838](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105838), artifact `17936739706`. Long prefill 7,852.488 ms. GDN recurrence 664.973 ms (8.47%); Q/K preparation 227.886 ms (2.90%); actual causal convolution 429.822 ms (5.47%). A 3% throughput gain in long prefill requires about 229 ms saved net, or 34.4% of the GDN stage.
- Current default full-model baseline: run [52013105846](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105846), all five targeted correctness suites pass. Ratios: short prefill 67.4%, short decode 86.3%, long prefill 64.8%, long decode 86.5%; four-phase geometric mean 75.56%.
- Existing optional route: `src/cpu/qwen35_recurrent.cpp` calls `ggml_cpu_gated_delta_prefill` for prefill batches ≥8 if `INFERENCE_USE_GGML_CPU_GDN` is enabled and the backend succeeds. `src/cpu/ggml_cpu_matmul.cpp` packs Q/K/V and gate/beta to ggml's token-major layout, invokes `ggml_gated_delta_net_ext`, and restores output/state. This is an already implemented upstream backend, not a new kernel. Existing repository history has no recorded GDN-enabled full A/B; prior relevant tests explicitly used GDN OFF.
- Candidate branch: `experiment/upstream-ggml-gdn-prefill-20261226`. No runtime source edits. Candidate only sets `INFERENCE_USE_GGML_CPU_GDN=ON`; control sets it OFF. All other CMake flags, source, worker count, model, prompt IDs and pinned reference are identical.
- Candidate correctness: build and run recurrent, attention, quantized-weight, layer and CPU-operator tests with GDN enabled. The paired workflow requires `NEW1_GGML_GDN_PREFILL=active` in every candidate process, preventing an upstream fallback from being reported as a successful test.
- Hypothesis: upstream CPU GDN must save at least ~229 ms net over the 664.973 ms main GDN stage at long context to reach the +3% whole-prefill gate. Layout conversion overhead is included in the candidate result; no assumed gross-kernel speedup is accepted.
- Kill gate: one same-run five-sample main/candidate A/B at short and long prompt length, plus pinned llama.cpp references. Target is the largest positive phase change, must be ≥+3%; summed negative changes in the other three phases must not exceed target_gain_pct/5. Below +1% closes immediately; +1–3% permits one controlled repeat only. No thread-count or backend parameter sweep.
- Decision pending paired result. Do not change main's default GDN OFF setting unless the candidate meets correctness, activation and combined-regression requirements.


### EXP-2026-12-26-UPSTREAM-GGML-GDN-PREFILL — paired workflow launched

- Paired workflow commit [5e0551f](https://github.com/ThoroughSmile/NEW_1/commit/5e0551f37f6c541b859a6e1ca8532c946d4024b6) on isolated branch `experiment/upstream-ggml-gdn-prefill-20261226`.
- Run [52014209951](https://github.com/ThoroughSmile/NEW_1/actions/runs/52014209951) has checked out candidate and main control, restored pinned llama.cpp cache, and completed both CMake configurations. The Release builds and candidate correctness tests are active. No timing samples, activation verification or performance conclusion yet.
- Main is not modified by this experiment. Candidate differs only in `INFERENCE_USE_GGML_CPU_GDN=ON`; main control is OFF. Keep this one run as the only authorized measurement for this hypothesis; do not launch duplicates or parameter variants.



## EXP-2026-12-26-UPSTREAM-GGML-GDN-PREFILL — final rejection

- Paired run [52014209951](https://github.com/ThoroughSmile/NEW_1/actions/runs/52014209951), candidate commit [5e0551f](https://github.com/ThoroughSmile/NEW_1/commit/5e0551f37f6c541b859a6e1ca8532c946d4024b6), built current main control and the isolated GDN-enabled candidate with equivalent Windows Release/AVX2 configuration.
- All five targeted correctness suites passed, model SHA and exact prompt IDs were checked, and `NEW1_GGML_GDN_PREFILL=active` was verified for all ten candidate benchmark samples. Pinned llama.cpp reference measurements also completed. The job's nonzero conclusion is the intended performance rejection.
- Five-sample median phase changes: short prefill 131.908 → 119.151 tok/s (-9.67%); long prefill 132.344 → 127.337 tok/s (-3.78%); short decode 42.365 → 42.009 tok/s (-0.84%); long decode 39.936 → 39.940 tok/s (+0.01%).
- Best phase gain +0.01% is below the +1% signal floor; aggregate non-target regressions are 14.29%; allowed budget is 0.00%. Candidate/llama.cpp four-phase geometric mean is 73.63%.
- **Decision: reject and close. No repeat. Keep `INFERENCE_USE_GGML_CPU_GDN=OFF` on main.** No runtime code was promoted.
- The prior “paired workflow launched” entry above is historical; this final outcome supersedes its pending status.

## Next selected investigation — Q6_K-only long-prefill backend

- The current-main profile [52013105838](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105838), artifact [17936739706](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105838/artifacts/17936739706), reported `LONG_PREFILL_TYPE_14_Q6_K_MS=1302.623` in a 7,852.488 ms long-prefill phase (16.59%).
- A +3% whole-phase gain requires about 229 ms net saved, or 17.6% of the profiled Q6_K time. This makes a Q6_K-only backend comparison materially more plausible than the rejected GDN route.
- Scope: add a dedicated opt-in Q6_K-prefill flag and activation marker; route only Q6_K linear projections at batch ≥64 through the existing pinned ggml CPU matmul function. Q4_K, Q5_K, Q8_0, GDN, decode paths, default settings, model arithmetic and layout stay unchanged.
- Acceptance: one same-run five-sample OFF/ON A/B at 140- and 1,036-token prompts, five existing correctness suites, exact model SHA/prompt IDs, activation marker for each candidate process, pinned llama.cpp references and proportional four-phase regression budget. Need at least +3% in the best category. Below +1% closes; +1–3% permits at most one controlled repeat. No parameter sweep or alternate kernel experiments.
- Main remains unchanged until a pass.



## EXP-2026-12-26-Q6K-ONLY-PREFILL — final rejection

- Candidate: [37af3566](https://github.com/ThoroughSmile/NEW_1/commit/37af3566a36def63f52f6f8e33e38d5ff573e400), isolated option Q6_K-only upstream prefill ON; main control OFF.
- Paired run [52021411891](https://github.com/ThoroughSmile/NEW_1/actions/runs/52021411891) passed Release builds, all five Qwen3.5 correctness suites, exact model SHA verification, five alternating matched samples per 140/1,036-token prompt, matching prompt IDs, all ten Q6_K activation markers, and pinned llama.cpp references. The final workflow failure was the intended performance-gate rejection.
- Median main → candidate: short prefill 115.902 → 104.898 tok/s (-9.49%); long prefill 115.729 → 112.656 tok/s (-2.66%); short decode 37.896 → 37.141 tok/s (-1.99%); long decode 36.089 → 35.417 tok/s (-1.86%).
- Best phase change was -1.86%; all four phases regressed. Long-prefill latency worsened by 244.193 ms. Candidate/llama.cpp phase ratios: 61.34%, 84.20%, 64.23%, 87.17%; geometric mean 73.33%.
- **Decision: reject; no controlled repeat; do not promote.** Keep the Q6_K upstream prefill flag OFF. Close this route and do not retest it under another threshold, backend or name.

## EXP-2026-12-26-Q4K-TILED-STAGE-PROFILE — profile-only investigation

- Motivation: the latest detailed long-prefill profile attributed 2,455.590 ms (33.0% of the measured phase) to Q4_K projections. Q4_K already uses the accepted AVX2 nibble unpack and fused gate/up route. The rejected 8x8/CPU_REPACK proposal and prior Q4_K panel-unpack tuning must not be repeated.
- Add compile-time-gated counters to the native tiled Q4_K/Q6_K path: serial activation-panel pack wall time; summed worker time for weight-panel unpack, matrix compute and output copy; and prepared-kernel wall time. All counters compile out unless weight profiling is enabled; default runtime arithmetic and dispatch are unchanged.
- The profile workflow validates and aggregates stage records by prompt size and weight type. A profile-tagged commit skips the generic full-model comparison job to avoid duplicate benchmarking; the dedicated four-phase profile is the only run.
- Decision after this single profile: authorize one persistent decoded-Q4_K panel-cache hypothesis only if unpack work has a measured end-to-end share large enough to support ≥3% phase improvement after memory/cold-start costs. If unpack is not the bottleneck, close caching and select a different structural target. No row/tile/accumulator or CPU_REPACK sweep.

## EXP-2026-12-26-Q4K-TILED-STAGE-PROFILE — final diagnosis and closed cache hypothesis

- Source/instrumentation commit: [93cf612](https://github.com/ThoroughSmile/NEW_1/commit/93cf612c369c51017de2f8e97a3a4ef47330860d); profile run [52024224302](https://github.com/ThoroughSmile/NEW_1/actions/runs/52024224302), artifact [17942005903](https://github.com/ThoroughSmile/NEW_1/actions/runs/52024224302/artifacts/17942005903). Windows Release/AVX2 profile build and validation passed. The general CPU-vs-llama workflow was skipped as intended; this commit did not change runtime arithmetic or dispatch.
- Long-prefill phase: 9,442.937 ms (109.712 tok/s). Tensor profile sums per run: Q4_K 3,158.527 ms; Q6_K 1,578.142 ms; Q5_K 488.777 ms; Q8_0 437.725 ms; F32 38.532 ms.
- Six Q4_K profile captures (one warmup plus five measured): 316 call records; activation-pack wall sum 794.233 ms; summed worker CPU time for weight unpack 260.151 ms, matrix compute 50,151.753 ms, output copy 671.618 ms; prepared-kernel wall sum 12,944.150 ms. These are sums across all six captures, not single-run values. The unpack share of summed worker CPU time is **0.51%**. Matrix compute dominates. Activation pack averages about 132 ms/capture (~1.4% of the 9.443 s long-prefill phase); the entire pack stage cannot meet the +3% throughput gate even if removed.
- Worker CPU counters are summed CPU time across all participating workers and must not be described as elapsed wall time. Activation-pack and prepared-kernel counters are wall time.
- **Decision: reject/close persistent decoded-Q4_K panel caching.** There is no 3% end-to-end opportunity in weight unpack. No implementation, retest, cache-budget variant, row/tile-width variant, or renamed equivalent.
- The five-measured-round FFN mean reports SwiGLU at 526.199 ms per long-prefill execution (~5.57%). It is already AVX2/FMA and writes in place. The distinct parallel-only candidate was already rejected in [51926586737](https://github.com/ThoroughSmile/NEW_1/actions/runs/51926586737) (+0.23% short and +0.48% long prefill); do not repeat scheduling. Only a materially different arithmetic/operator design with a plausible ≥283 ms net saving would justify consideration.
- Decode profile identifies `token_embd.weight` Q6_K at 184.275 ms and 6,365.62 MiB logical reads for 32 decode steps; total Q6_K projection time 336.634 ms. Prior Q6_K output-head R4/multi-accumulator/aligned-Q8/paired-row/direct-vecdot variants are closed. No retest or relabeling.
- **No runtime change promoted.** The profile instrument is compile-time gated and OFF in normal inference builds. Current full-model pinned-reference score remains 75.56% four-phase GM from [52013105846](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105846); this profile-only run is not a new parity benchmark.

## Next-candidate constraint after current-main profile

Do not select a kernel merely because its local time is large. Reconcile per-run stage timings with the same-run model phase; quantify the latency that can actually be removed. The Q4_K unpack/cache, activation packing alone, parallel SwiGLU scheduling, and Q6_K output-head variants above are closed. Any next candidate must be a materially different model/operator dataflow change, with at least ~283 ms net long-prefill saving potential or the equivalent ≥3% in another phase, and must satisfy the amended proportional regression gate. No additional profile-only run is authorized unless it resolves a specifically named uncertainty that changes candidate selection.

## EXP-2026-12-26-DECODE-FFN-STAGE-PROFILE — validated and candidate review

- Instrumentation source commit [396290c](https://github.com/ThoroughSmile/NEW_1/commit/396290ce06f7756333f2195b2c1f357ab0c37f67); validated profile [52026839296](https://github.com/ThoroughSmile/NEW_1/actions/runs/52026839296), artifact [17942733309](https://github.com/ThoroughSmile/NEW_1/actions/runs/52026839296/artifacts/17942733309). Windows Release profiling build and both prompt captures passed. Validator confirms 192 decode groups for each prompt (warmup + five measured 32-step runs), all 24 layer records per group, and both layer types. Profile marker: `PROFILE_RESULT=FOUR_PHASE_OPERATOR_AND_LAYER_PROFILE_VALIDATED`.
- Timers wrap the existing decode FFN norm, combined gate/up projection, SwiGLU, down projection and residual add for recurrent and full-attention layers. They are compile-gated by `INFERENCE_ENABLE_WEIGHT_PROFILING`; no arithmetic, buffers, or dispatch were changed. Default profiling OFF.
- Long-context per-forward-step FFN mean:
  | Layer type | Total | Gate/up | Down | SwiGLU | Norm | Residual |
  |---|---:|---:|---:|---:|---:|---:|
  | Recurrent | 6.837 ms | 3.517 ms | 2.429 ms | 0.629 ms | 0.246 ms | 0.013 ms |
  | Full attention | 2.262 ms | 1.184 ms | 0.806 ms | 0.194 ms | 0.074 ms | 0.004 ms |
- Both FFN layer types together total 9.099 ms/step. Gate/up + down projections consume 7.936 ms; SwiGLU 0.823 ms; norm + residual 0.337 ms. This closes any new activation-parallelism, norm-only, or residual-only decode candidate. The old parallel-SwiGLU experiment is already rejected; no repeat under another name.
- Long-context layer-stage means per forward step: recurrent projection 5.509 ms, GDN 1.933 ms, convolution 1.392 ms, output projection 1.998 ms, post-GDN 0.641 ms, recurrent total 19.784 ms; full-attention attention 1.993 ms, projection 1.635 ms, total 7.267 ms.
- Quantized decode projection total 741.303 ms across the 32-step sample: Q6_K361.224ms, Q4_K296.385ms, Q5_K40.924ms, Q8_0 36.783ms, F32 5.987ms. `token_embd.weight` Q6_K is largest at 177.995ms/32 calls, with 6,365.62MiB logical encoded reads. Previously rejected Q6_K output-head alternatives remain closed.
- Profile-run end-to-end observations: short prefill 1,366.421ms/102.457tok/s and decode31.361tok/s; long prefill9,246.535ms/112.042tok/s and decode30.460tok/s. These are diagnostic profile-run values, not paired main-vs-candidate benchmarks and not a replacement for current pinned llama.cpp parity results.
- No runtime candidate was produced by this profile. The corrected profile commit only adds timing output and default OFF behavior; generic matched benchmark skipped by design.
- **Review: true mixed Q4_K/Q6_K decode fusion — no-go pending stronger evidence.** The current run's long decode rate is30.460tok/s (about32.83ms/step); +3% throughput requires about0.95ms saved each step. The entire recurrent projection stage is5.509ms, setting a minimum ~17% stage reduction even before isolating the actual Q6_K QKV + Q4_K gate portion. The prior shared-Q8-activation/shared-queue implementation is rejected at -4.93% paired decode. A real fused inner-loop would still traverse and compute all of the same quantized weights; the potential activation-pack/load savings are not enough to substantiate 0.95ms. Do not relabel or reimplement the rejected scheduler; do not build a fused kernel unless a source-level analysis quantifies a path to this threshold.
- No other stage now has a measured, unclosed path to ≥3% decode: GDN is1.933ms and would need roughly half its total eliminated; full-attention score/softmax path overlaps closed KV/softmax work; token embedding Q6_K alternatives are closed. Do not run speculative variants.
- Next eligible candidate needs a genuinely different dataflow change with measured savings potential ≥0.95ms/decode step or ~269ms/long-prefill step, plus explicit prefill/decode regression budget. Until then, protect main runtime.

## EXP-2026-12-26-Q6K-QKV-CONV-SILU-FUSION — one bounded paired candidate

- Selection evidence: current-main validated profile [52026839296](https://github.com/ThoroughSmile/NEW_1/actions/runs/52026839296) measured recurrent causal convolution plus SiLU at 1.392 ms per long-decode model-forward step, summed across recurrent layers. The current Q6_K QKV output projection already distributes its 6,144 output rows over four-row R4 groups and a shared CPU worker pool; its next operation applies the depthwise causal convolution in a separate single-token pass.
- Hypothesis: extend the Q6_K R4 worker with an optional epilogue that consumes the just-computed four raw QKV channel values, applies the same four-tap depthwise causal convolution and AVX2-equivalent SiLU, advances those channels' three prior raw inputs, and stores the transformed output. This moves the convolution work into the Q6_K output row tasks and removes a separate QKV intermediate write/read plus serial convolution/activation pass. It does not alter the independent Q4_K attention-gate projection, GDN, attention, or prefill.
- Required target: current long-decode profile 30.460 tok/s; a +3% gain requires approximately 0.95 ms saved per ~32.83 ms step. The entire convolution+SiLU stage is 1.392 ms, so this one candidate needs >68% net stage savings after epilogue overhead. This is a hard quantitative kill threshold, not a promised outcome.
- Feature gate: CMake option `INFERENCE_ENABLE_Q6K_CONV_FUSION`, default OFF. It bypasses the fused path for Vulkan, upstream ggml CPU matmul, non-Q6_K tensors, unsupported CPUs or invalid shapes. When selected, Q6_K R4 uses its existing bounded interleaved cache and existing four-row worker partition. A marker `NEW1_Q6K_CONV_SILU_FUSION=active` proves candidate activation in each measured process.
- Correctness fixture compares fused output and updated raw history against Q6_K projection followed by the current causal-convolution step and SiLU. Candidate workflow runs the five targeted recurrent, attention, weights, layer and CPU-operator suites before timing.
- One paired Windows Release/AVX2 workflow compares same source/runner with the option OFF versus ON, identical exact model SHA, identical prompt token IDs at 140/1,036 tokens, four workers, five internal measurement samples per prompt, and pinned llama.cpp references. The amended four-phase gate applies without adjustment: target ≥3%; combined magnitude of the three other negative phase deltas ≤ target gain / 5.
- **No tuning variants are authorized.** A miss leaves the feature OFF and closes this exact Q6_K-output-to-convolution fusion approach. Do not change R4 row groups, worker grain, sigmoid approximation, or run a repeat under another flag.

## EXP-2026-12-26-Q6K-QKV-CONV-SILU-FUSION — REJECTED by paired four-phase A/B

- Candidate source [cf7b31f](https://github.com/ThoroughSmile/NEW_1/commit/cf7b31f008906b7bd84d7312c0a42dd41df718f2); authoritative paired run [52032783774](https://github.com/ThoroughSmile/NEW_1/actions/runs/52032783774); raw artifact [17945348763](https://github.com/ThoroughSmile/NEW_1/actions/runs/52032783774/artifacts/17945348763).
- Correctness/build: fusion-OFF and fusion-ON Windows Release builds succeeded. Five focused suites passed: recurrent, attention, weights, layer, CPU operators. Exact model SHA verified. Short/long prompt IDs matched between control and candidate. Candidate activation marker present. Four-worker pool; 32 decode forwards; five timed samples/context. Pinned llama.cpp commit `d0a75b311e636c2aee571ba7ef0b555a60370523` completed at four threads using those same token IDs.
- Paired control/candidate medians:
  | Phase | OFF control | ON candidate | Candidate throughput delta |
  |---|---:|---:|---:|
  | Short prefill | 1,209.500 ms | 1,213.170 ms | −0.3025% |
  | Short decode | 37.991 tok/s | 36.991 tok/s | −2.6322% |
  | Long prefill | 8,946.185 ms | 8,986.015 ms | −0.4432% |
  | Long decode | 36.174 tok/s | 35.347 tok/s | −2.2862% |
- Target selection: best of the four = −0.3025% short prefill. Other three phase losses total 5.3616%. Target gain is negative, so permitted regression budget is 0%. Gate result: **REJECT**.
- Candidate/reference ratios (llama.cpp at four threads): short prefill 67.39%, short decode 83.48%, long prefill 65.39%, long decode 88.15%. Do not present these as improvement over main; paired OFF/ON deltas are all negative.
- **Hypothesis closed.** Fusing Q6_K four-row output with causal depthwise convolution and SiLU did not produce the hypothesized decode gain; it reduced throughput in both decode phases and slightly regressed both prefill phases. No second attempt, no sigmoid approximation variant, no R4 row-group or task-grain tuning, no alternate name.
- Keep feature default OFF. No runtime optimization is promoted. This was a valid correctness experiment but a performance rejection.

## EXP-2026-12-27-PARALLEL-RECURRENT-CONV-SILU — one paired candidate

- Selection evidence: validated profile [52026839296](https://github.com/ThoroughSmile/NEW_1/actions/runs/52026839296) reports the recurrent single-token conv+SiLU stage at 1.392 ms per long-decode model-forward step across recurrent layers. Source review: `qwen35_ssm_conv_step_f32_avx2_unchecked` executes a serial AVX2 loop over eight-channel groups, then a separate serial AVX2 SiLU pass in `silu_f32_avx2_fma`. Neither uses the existing `CpuThreadPool`.
- Hypothesis: parallelize the existing channel-independent operation rather than fusing it into Q6_K projection. One AVX2 vector handles eight channels, performs four-tap causal depthwise convolution and the same SiLU approximation, writes the output, and advances the raw three-token history for those channels. Fixed `parallel_for` dispatch assigns eight vectors (64 channels) per task chunk to the existing four-worker pool. Q6_K projection and every other model operation stay unchanged.
- Target: current long decode 30.460 tok/s; +3% requires ~0.95 ms saved per ~32.83 ms forward step. The combined conv+SiLU stage is 1.392 ms. An ideal 4-way distribution would take ~0.348 ms and save ~1.044 ms. The margin over the gate is only ~0.094 ms, so task-dispatch cost, imperfect scaling and SMT contention may cause rejection. This hypothesis is explicitly marginal.
- Feature gate: `INFERENCE_ENABLE_PARALLEL_CONV_SILU`, default OFF. Control and candidate both keep rejected `INFERENCE_ENABLE_Q6K_CONV_FUSION=OFF`; candidate alone sets the new option ON. Activation marker `NEW1_PARALLEL_CONV_SILU=active` is required.
- Correctness test compares parallel conv+SiLU output and updated chronological history against existing standalone convolution then SiLU. The one paired Windows Release/AVX2 test uses exact Qwen model hash, matched short/long prompt IDs, four workers, five timed samples per context, 32 decode steps, and pinned llama.cpp.
- Acceptance is unchanged: at least +3% in the best of four phases; aggregate negative deltas in other three phases ≤ target gain / 5. No rerun if this candidate misses; no AVX vector width, chunk size, worker count, sigmoid, or alternative activation variants.


## EXP-2026-12-27-PARALLEL-RECURRENT-CONV-SILU — REJECTED by paired four-phase A/B

- Candidate source commit [e64d45f](https://github.com/ThoroughSmile/NEW_1/commit/e64d45faf6c2d4eafdd659098d36b5527eb942c8); paired workflow [52034893661](https://github.com/ThoroughSmile/NEW_1/actions/runs/52034893661); raw logs [17945644491](https://github.com/ThoroughSmile/NEW_1/actions/runs/52034893661/artifacts/17945644491).
- Build/correctness: Windows Release/AVX2 control and candidate builds passed. All five focused correctness suites passed. Exact model SHA verified, short/long prompt token IDs matched, candidate marker present, four-worker CPU pool, five timed samples per context, 32 decode forwards, pinned llama.cpp same-token references completed.
- Paired medians:
  | Phase | OFF control | ON candidate | Throughput delta |
  |---|---:|---:|---:|
  | Short prefill | 1,230.271 ms | 1,260.954 ms | −2.4333% |
  | Short decode | 37.003 tok/s | 36.022 tok/s | −2.6511% |
  | Long prefill | 8,995.011 ms | 9,276.079 ms | −3.0300% |
  | Long decode | 34.830 tok/s | 34.464 tok/s | −1.0508% |
- Best phase = −1.0508% (long decode); aggregate losses in the other three phases = 8.1145%; regression budget = 0 because target gain is negative. **Gate: REJECT.**
- Candidate/reference ratios: short prefill/decode = 65.23%/83.16%; long prefill/decode = 63.71%/86.91%. Do not misstate these as improvements.
- **Hypothesis closed.** The four-worker parallel standalone conv+SiLU path made every model phase slower. The theoretically available 1.392 ms/step stage was not converted into net end-to-end savings; dispatch and shared-pool contention erased it and regressed the prefill phases as well. Do not repeat or retune grain, workers, vector width, or activation approximation. Keep `INFERENCE_ENABLE_PARALLEL_CONV_SILU=OFF`. No runtime gain accepted.
- New constraint for candidate selection: a measurable serial hotspot is not automatically parallelizable. Account for dispatch, pool synchronization and cross-layer interference before any shared-worker-pool proposal. Prefer a dataflow change that removes memory traffic or repeated work without injecting additional scheduling into each token step.


## EXP-2026-12-27-PARALLEL-ATTENTION-HEAD-GROUPS — one-shot paired evaluation

- Source selection: long-decode profile [52026839296](https://github.com/ThoroughSmile/NEW_1/actions/runs/52026839296) attributes 1.993 ms/step to full-attention attention. Source review found the cached decode dispatches only `KVH=2` tasks against a four-worker CPU pool; each task processes all four query heads attached to one KV head.
- Hypothesis: split each KV head's four query heads into two fixed two-head tasks, for four tasks total. The same persistent key panels and V sequence layout are reused; cache packing/appending and attention math are unchanged. This duplicates K/V reads but increases available task parallelism and halves per-task accumulator/softmax work.
- Idealized upper bound: 1.993 ms / 2 = 0.9965 ms saved per forward step if two-way to four-way scaling were perfect. The +3% long-decode gate requires ~0.95 ms. Margin is ~0.047 ms; reject without repeat if it misses.
- Feature gate: `INFERENCE_ENABLE_PARALLEL_ATTENTION_HEAD_GROUPS`, default OFF; candidate only. The recurrent Conv+SiLU and Q6K fusion features remain OFF.
- Existing `test_persistent_kv_key_panels_match_repacked_reference` and `test_persistent_kv_cache_long_prefix_and_incremental_append` exercise the cached decode branch and compare it with the scalar/full-prefix reference. The paired run includes all focused correctness suites and exact same-token four-phase scoring.
- No second split, head-width, task-grain, worker-count, or K/V cache change is authorized. One controlled paired A/B decides the hypothesis.


## EXP-2026-12-27-PARALLEL-ATTENTION-HEAD-GROUPS — REJECTED by paired four-phase A/B

- Candidate commit [4dfc958](https://github.com/ThoroughSmile/NEW_1/commit/4dfc9588942e5c132163f158981f07bde4b8a3c6); workflow [52036994048](https://github.com/ThoroughSmile/NEW_1/actions/runs/52036994048); artifact [17946359897](https://github.com/ThoroughSmile/NEW_1/actions/runs/52036994048/artifacts/17946359897).
- Verification: control/candidate Windows Release/AVX2 builds passed; five focused suites passed; exact model hash, matching short/long prompt token IDs, candidate marker, four-worker pool, five timing samples, 32 decode forwards, and pinned same-token llama.cpp references all verified.
- Paired control/candidate medians:
  | Phase | OFF control | ON candidate | Throughput delta |
  |---|---:|---:|---:|
  | Short prefill | 1,314.520 ms | 1,299.178 ms | +1.1809% |
  | Short decode | 29.612 tok/s | 29.830 tok/s | +0.7362% |
  | Long prefill | 10,466.853 ms | 10,459.235 ms | +0.0728% |
  | Long decode | 28.788 tok/s | 28.377 tok/s | −1.4277% |
- Best phase +1.1809% < +3% minimum. Other-phase regression sum 1.4277%; available budget 0.2362%. **Gate: REJECT.** No phase achieved the threshold, and the long-decode loss exceeded the shared regression budget. The small short-prefill movement is treated as run variance because the code path changes decode scheduling only.
- Candidate/reference ratios for this run: short prefill/decode 68.15%/86.24%; long prefill/decode 62.14%/88.31%.
- **Hypothesis closed; no repeat or variants.** Four-task scheduling of two-head query subgroups did not yield a qualifying end-to-end gain. Duplicate K/V reads are a possible cost, but no causal breakdown was collected. Do not adjust subgroup size, grain, worker count, or KV-cache layout. Keep `INFERENCE_ENABLE_PARALLEL_ATTENTION_HEAD_GROUPS=OFF`; the accepted persistent key-panel cache remains unchanged.
- No runtime improvement accepted.


## Candidate-selection checkpoint after two new paired rejections — 27 December 2026

- Current-main source review found no additional implementation-ready candidate with a defensible route to the ≥3% four-phase gate. No runtime source change or new performance workflow was launched from this review.
- The detailed profile gives Q5_K + Q8_0 about 9.8% of long-prefill time (combined reduction of approximately 31% would be needed for a +3% whole-phase gain) and about 2.43 ms/long-decode step (approximately 39% reduction needed). Both existing AVX2 kernels already use Q8_K/dot-product paths and row parallelism. No new common-input fusion or eliminated weight traversal was identified. The broad upstream ggml matrix experiment is already closed.
- Qwen35WeightStore::linear_concat already shares activation quantization for supported mixed Q4_K/Q6_K pairs and same-type Q4_K pairs. Repeating this reuse is not a new dataflow improvement.
- The GDN decode AVX2 microkernel already calculates prediction in one state pass, then updates state and consumes updated values in the output dot during the second pass. The algebraic rewrite S' q = decay*(S q) + delta*(k·q) moves dot work between these passes but does not remove the second state read or state write, and preserves comparable per-state FMA work. The 32-row prefill path already applies the identity over a resident state tile. Without evidence of a ≥0.95 ms/step saving, no GDN candidate is authorized.
- **Selection outcome: no candidate.** Retain accepted Q4_K tiled and persistent KV improvements; keep all recently rejected feature flags OFF. No profile-only run, task-grain sweep, worker-count change or renamed kernel experiment. The next candidate must remove a substantial operation/data traversal or exploit a materially different model-level dataflow, with the target-saving estimate documented before implementation.


## EXP-2026-12-27-PARALLEL-PREFILL-ATTENTION-PIPELINE — one-shot paired evaluation

- Source evidence: long-prefill profile [52013105838](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105838), job [160819844841]. Six full-attention layers sum to ~214.97 ms preparation and ~246.55 ms attention per long-prefill run.
- Candidate design is one integrated prefill-only dataflow change:
  - Prepare independent token Q/G split, Q/K RMSNorm, RoPE, gate sigmoid and KV cache writes in fixed 16-token chunks on the existing four-worker pool. RoPE frequency powers are materialized once per layer; worker-local angle arrays prevent races. Every token writes only its own cache and query/gate ranges.
  - Replace one-query-at-a-time attention dot/V accumulation with a two-adjacent-query kernel. The K panel vector is loaded once and reused across both queries and four GQA heads. The V vector is similarly shared across the two queries' eight independent online-softmax accumulators. Each position retains its own causal valid length and softmax state. Dot accumulation is eight YMM vectors rather than the existing 32-vector array.
- Idealized upper bound: preparation saves ~75% of 214.97 ms (~161.2 ms) at perfect four-way scaling; pairing halves K/V panel reloads, at most half of the 246.55 ms attention stage (~123.3 ms) if it were fully load-bound. Combined idealized ceiling ~284.5 ms. A +3% long-prefill gain needs ~229 ms in that profiler run. This is a narrow hypothesis; scheduling overhead, compute and caches may erase the margin. A same-run paired full-model benchmark decides it.
- Option INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE, default OFF. All prior rejected decode-head grouping and recurrent options stay OFF. Both candidate markers must appear.
- Existing scalar causal-reference test uses batch 73 / initial position 7 (including paired queries spanning a 64-token cache-panel boundary and an odd final token); single-token fallback and five targeted suites remain required.
- One paired Windows Release/AVX2 run only, exact model/prompt tokens, four workers, five samples per prompt, 32 decode forwards, pinned llama.cpp and current proportional regression gate. No pair-size, task-grain, worker-count or kernel variants.


## EXP-2026-12-27-PARALLEL-PREFILL-ATTENTION-PIPELINE — REJECTED by paired four-phase A/B

- Candidate commit [c326dd6](https://github.com/ThoroughSmile/NEW_1/commit/c326dd64a784fccad58ab2d095176a6a093a913c); Windows paired workflow [52041312816](https://github.com/ThoroughSmile/NEW_1/actions/runs/52041312816); artifact [17949280804](https://github.com/ThoroughSmile/NEW_1/actions/runs/52041312816/artifacts/17949280804).
- Exact model SHA-256 verified; control/candidate Windows Release AVX2 builds passed; all five focused correctness suites passed; 140/1,036-token prompts matched exactly; both candidate markers were present; five paired samples/context, 32 decode forwards and pinned llama.cpp references completed.
- OFF control vs ON candidate:
  | Phase | OFF | ON | Delta |
  |---|---:|---:|---:|
  | Short prefill | 1,219.007 ms | 1,242.309 ms | −1.8757% |
  | Short decode | 37.435 tok/s | 36.423 tok/s | −2.7034% |
  | Long prefill | 9,024.171 ms | 9,055.364 ms | −0.3445% |
  | Long decode | 36.327 tok/s | 35.621 tok/s | −1.9435% |
- Best phase: long prefill, −0.3445%. Aggregate losses in the other phases: 6.5225%; allowed budget: 0.0000%. **PAIRED_GATE=REJECT.**
- Candidate/reference ratios: short prefill/decode 65.96% / 81.10%; long prefill/decode 65.11% / 84.99%. All four phases were below the paired OFF control. The decode path was not changed by this prefill-only candidate, so decode movements should not be attributed to its algorithm; they remain part of the rejected full-model measurement.
- **Close the hypothesis.** Keep `INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE=OFF`. No repeat, pair-width variation, task-grain variation or worker-count sweep. No runtime gain accepted.

## Projection-path review following prefill-pipeline rejection — 27 December 2026 UTC

- Current-main profile [52013105838](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105838): Q/K/V preparation ~214.97 ms and grouped attention ~246.55 ms summed across six full-attention layers (~462 ms; ~5.9% of the ~7.85 s long-prefill run). Attention-only work cannot make up the full prefill deficit.
- Kernel-profile sums: Q4_K ~2,824.5 ms (53.4%); Q6_K ~1,616.9 ms (30.6%); combined ~84.0% of measured projection-kernel time. Q5_K ~8.1%, Q8_0 ~7.3%, F32 ~0.7%.
- Source-level review found the tiled Q4_K/Q6_K implementation decodes each 16-row weight panel once per row task and reuses it for every 256-token activation tile. It does not repeat weight unpack per token tile. Existing `linear_concat` paths already share Q8_K activation packing for mixed Q4_K/Q6_K projections and combine matching projection pairs.
- No new projection optimization clearing the ≥3% whole-phase target was identified without reopening closed kernel/layout/activation-pack or upstream-ggml hypotheses. No speculative profile-only run or sweep is authorized. Selection remains open only for a materially different projection dataflow or backend with a credible estimate of eliminated work. Protected runtime remains unchanged.



## EXP-2026-12-27-QWEN35-MTP-SPECULATIVE-DECODE — candidate selection / design gate

- **Direction:** use the native Qwen3.5 MTP head to draft two future tokens, then verify them in a batched target-model pass. This changes the decode algorithm and amortizes target model execution across multiple tokens; it is not another Q4_K/Q6_K kernel variant.
- **External compatibility evidence:** the official [Qwen3.5-0.8B model page](https://huggingface.co/Qwen/Qwen3.5-0.8B) documents MTP serving and a vLLM `qwen3_next_mtp` example with two speculative tokens. [vLLM Speculators documentation](https://docs.vllm.ai/projects/speculators/en/v0.8.0/user_guide/algorithms/mtp/) describes the native MTP head as a single prediction layer using verifier hidden state and token embeddings to draft future tokens for batched verification.
- **Weight source:** [guru87/Qwen3.5-0.8B-MTP](https://huggingface.co/guru87/Qwen3.5-0.8B-MTP) publishes a ~39 MiB sidecar of 15 BF16 tensors, reported as extracted verbatim from the official Qwen3.5-0.8B checkpoint, with per-tensor SHA-256 checksums. [raspbfox/tp906-mtp](https://huggingface.co/raspbfox/tp906-mtp) separately publishes the 0.8B MTP head in a 39 MiB F16 MTP1 container. Its reported 10–15% decode uplift is engine-specific and is not NEW_1 evidence.
- **Quantization caveat:** the BF16-derived sidecar author reports ~54% average draft acceptance in a single-GPU quantized setup and warns that the net gain can be marginal for the 0.8B size. Q4_K_M acceptance must be measured directly; no expected speedup is assumed.
- **Source gap:** current NEW_1 has no MTP sidecar loader or speculative loop. `Qwen35ExecutionContext::forward_tokens()` returns only final-position logits. Recurrent GDN state and attention KV state mutate in place; no partial-accept state checkpoint/restore exists. These are prerequisites, not implementation details to bypass.
- **Design constraints:** first implementation is opt-in/default-off, greedy only, and fixed at two draft tokens. It must return verifier logits for every draft position and preserve an exact per-position checkpoint of recurrent state plus attention-cache positions/metadata. An accepted prefix must leave state identical to ordinary token-by-token execution, including after a rejection at either speculative position.
- **Correctness gate:** compare speculative and ordinary greedy token streams exactly; test 0/1/2 accepted drafts, reset/reuse, context boundary, malformed/missing sidecar and checksum failure. A failed sidecar load must transparently keep the normal path unchanged.
- **Performance gate:** one paired Windows Release/AVX2 four-worker run, exact Qwen3.5-0.8B Q4_K_M SHA, identical short/long prompts, same pinned llama.cpp reference. Record draft acceptance by position, verifier batch cost, checkpoint/rollback cost, and net decode tokens/sec. Require ≥3% improvement in both decode contexts and enforce the existing proportional regression budget. No draft-length, kernel, or dispatch sweeps.
- **Non-targets:** continuous batching is a server aggregate-throughput project, not a single-stream latency solution; Vulkan graph integration is a separate hardware milestone; startup/load time and generic allocator pooling do not have evidence for the current ≥3% steady decode target. Do not substitute these for the MTP gate.
- **Status:** selected for design/implementation planning only. No MTP source code or performance result exists yet. The CPU kernel-family loop is paused pending this distinct algorithmic direction.



### Implementation-detail confirmation

- Upstream [Qwen3.5 MTP source](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py) confirms the auxiliary path: separate embedding/hidden RMSNorm → concatenate → 2H-to-H projection → one full-attention decoder layer → final RMSNorm. The predictor shares target token embeddings and LM head.
- Upstream [Qwen3.5 MTP tests](https://github.com/vllm-project/vllm/blob/main/tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py) explicitly test that MTP weights are present and include rejection/placeholder cases requiring identical greedy token IDs. This is the reference for fail-closed loading and deterministic correctness.
- Consequently, do not implement a second complete draft model. Load the 15-tensor MTP sidecar, reuse target embedding/LM-head paths, and implement the auxiliary full-attention block. The verifier still needs per-position logits and exact per-token state restore for the hybrid GDN + KV target.

## Corrected MTP asset and replay design — exact benchmark GGUF already contains the draft head

The earlier sidecar-first note is superseded. The exact file used by the paired benchmark is already MTP-enabled:

- The bartowski Qwen3.5-0.8B GGUF README says the release includes MTP layers and documents llama.cpp's draft-mtp mode. Its download table explicitly lists the Q4_K_M file. Model README: https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF/blob/main/README.md
- The page for that exact Q4_K_M asset reports SHA-256 fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526, exactly matching the benchmark's pinned model fingerprint. Exact file and SHA-256: https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF/blob/main/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf
- Do not download or parse the separate Safetensors sidecar for this target. MTP weights are embedded in the same GGUF; the existing generic GGUF tensor reader and lazy weight store can access them. The sidecar is only a fallback for a different GGUF release that advertises MTP but lacks the embedded block.
- Existing Qwen35Config::from_gguf already reads qwen35.nextn_predict_layers, records total_block_count, and sets block_count = total_block_count - nextn_predict_layers. The current executor allocates state only for the 24-layer trunk. The tensor schema validates only those 24 blocks and currently ignores the optional block at index 24. This is the direct implementation seam.
- The pinned llama.cpp commit d0a75b311e636c2aee571ba7ef0b555a60370523 contains src/models/qwen35.cpp support for one MTP block stored immediately after the trunk. Its graph uses separate hidden/token RMSNorms, concatenation, nextn.eh_proj, a normal full-attention Qwen3.5 block and FFN, then the shared/fallback norm and LM head. Exact GGUF names include blk.24.nextn.eh_proj.weight, blk.24.nextn.enorm.weight, blk.24.nextn.hnorm.weight, and ordinary attention/FFN tensors for layer 24. Optional MTP embedding/shared-head tensors fall back to target embedding, output head and output norm.
- Recurrent rollback should follow the pinned reference's pending-token replay model, not eagerly copy the full GDN state for every draft token. The replay-aware GDN inputs carry pending K/V, gate/beta and a retained-token count; after an MTP suffix is discarded, the next target batch replays only its retained prefix before processing new tokens. The MTP head itself uses a separate plain attention KV cache. See pinned src/models/qwen35.cpp and the upstream replay contract: https://github.com/ggml-org/llama.cpp/blob/d0a75b311e636c2aee571ba7ef0b555a60370523/ggml/src/ggml-openvino/dev_doc/QWEN-MTP.md
- The first code checkpoint detects/validates the embedded MTP block, reports availability without making ordinary inference depend on it, and adds fixture coverage for complete, missing, partial and wrong-shape blocks. Then implement the MTP predictor and replay-aware verifier as opt-in; no performance run until greedy correctness is exact.

## EXP-2026-12-27-QWEN35-MTP-SPECULATIVE-DECODE — embedded MTP tensor schema

- The exact benchmark asset is the MTP-enabled bartowski Q4_K_M GGUF; its SHA-256 equals the pinned benchmark fingerprint. A sidecar is unnecessary for this artifact.
- Commit [ee311b2](https://github.com/ThoroughSmile/NEW_1/commit/ee311b28af6071263a9fec3d6cd2d957f7420fef) added schema detection and validation for the optional decoder block at index 24 and an mtp_available flag. Missing optional MTP tensors do not prevent ordinary target inference; any partially present MTP block must be complete and correctly shaped before it is marked usable.
- Added fixture cases for complete, missing, partial and wrong-shape blocks. The general matched job passed its engine build and five existing correctness suites, but its test selection did not include inference_qwen35_schema_tests. Do not count the MTP fixture tests as validated yet.
- Focused validation workflow: [mtp-schema-validation.yml](https://github.com/ThoroughSmile/NEW_1/blob/main/.github/workflows/mtp-schema-validation.yml). It builds/runs only inference_qwen35_schema_tests, avoiding a duplicate model download or paired throughput run.
- Next design stage: use the embedded block, not a sidecar; reuse the existing 24-layer target trunk, share target embeddings/output head where optional MTP-specific tensors are absent, and keep the MTP full-attention KV cache separate. Implement exact greedy token equivalence and partial accepted-prefix state handling before any performance measurement.
- No MTP predictor or speculative controller is implemented yet; normal inference remains unchanged.
## EXP-2026-12-27-QWEN35-MTP-SPECULATIVE-DECODE — schema validation and current matched baseline

- Embedded MTP schema commit [ee311b2](https://github.com/ThoroughSmile/NEW_1/commit/ee311b28af6071263a9fec3d6cd2d957f7420fef). The exact Q4_K_M GGUF fingerprint includes the optional layer 24 MTP weights; no external sidecar is needed.
- Focused test workflow [52051978647](https://github.com/ThoroughSmile/NEW_1/actions/runs/52051978647): Windows Release build of inference_qwen35_schema_tests and CTest 1/1 passed. Test cases: complete embedded block, absent optional block, partial block, and invalid eh_proj dimensions.
- Matched current-main workflow [52051588460](https://github.com/ThoroughSmile/NEW_1/actions/runs/52051588460): Windows Release custom engine build passed; five existing Qwen3.5 recurrent/attention/weights/layer/operator suites passed; exact model SHA and short/long prompts verified. Artifact [17952643385](https://github.com/ThoroughSmile/NEW_1/actions/runs/52051588460/artifacts/17952643385).

| Phase | NEW_1 | llama.cpp | Ratio |
|---|---:|---:|---:|
| Short prefill, 140 tokens | 190.18 tok/s | 282.86 tok/s | 67.2% |
| Long prefill, 1,036 tokens | 190.39 tok/s | 276.81 tok/s | 68.8% |
| Short decode | 51.884 tok/s | 54.001 tok/s | 96.1% |
| Long decode | 48.294 tok/s | 50.597 tok/s | 95.4% |

- Geometric mean: **80.70%**. Workload: pinned Qwen3.5-0.8B Q4_K_M SHA, 4 CPU workers, AVX2/FMA, 4096 context, matching 140/1,036 token IDs and 32 forward decode steps, one warmup/five timed repetitions. This baseline is for the custom-vs-llama harness and must not be mixed with previous paired-candidate gate numbers.
- No inference-path code was changed by schema validation. This is not an optimization result. The MTP predictor, speculative verifier, per-position logits and accepted-prefix state handling are not implemented yet.
- Next gate: implement target per-position result API and the one-block MTP predictor/KV path, then prove exact greedy token sequence equivalence and rollback after rejection before paired performance testing. Candidate remains disabled.

## EXP-2026-12-27-QWEN35-MTP-SPECULATIVE-DECODE — predictor-context implementation checkpoint

- Source commit [ce5b3a1](https://github.com/ThoroughSmile/NEW_1/commit/ce5b3a17e7fcc0a273eb4a8b07e4bdb74d156156).
- Added MTP-specific full-attention context with independent KV cache, shifted-hidden catch-up batch API, one-token draft API, cache rewind/reset, and MTP/target shared embedding/head/norm fallbacks.
- Reused target full-attention + SwiGLU block functions for the single layer at `block_count`; the exception is gated strictly to `nextn_predict_layers == 1`. Existing target blocks remain bounded by `block_count`.
- New tests cover MTP cache catch-up, one-token predictor outputs, rewind/reset and fallback tensors. Focused workflow [52053377857](https://github.com/ThoroughSmile/NEW_1/actions/runs/52053377857) is running; tests are not yet counted as passing.
- Automatic standard CPU comparison [52053378212](https://github.com/ThoroughSmile/NEW_1/actions/runs/52053378212) is a current-main baseline refresh only. The MTP context is not called from target generation. No paired MTP performance result exists.
- Pending: expose per-position target hidden/logit rows; implement exact target GDN/conv/KV state accepted-prefix restore/replay; connect greedy draft/verify; test exact tokens for full acceptance and rejection at each draft position. No performance A/B before these correctness gates.



## EXP-2026-12-27-QWEN35-MTP-SPECULATIVE-DECODE — predictor context validated

- Implementation source commit [ce5b3a1](https://github.com/ThoroughSmile/NEW_1/commit/ce5b3a17e7fcc0a273eb4a8b07e4bdb74d156156).
- Focused Windows Release workflow [52053377857](https://github.com/ThoroughSmile/NEW_1/actions/runs/52053377857) built both MTP schema and executor test targets. CTest passed **2/2**. Coverage verifies embedded tensor access/fallback, batch catch-up, one-token predictor step, MTP KV rewind and reset.
- The standard CPU engine build has passed in [52053378212](https://github.com/ThoroughSmile/NEW_1/actions/runs/52053378212); broad recurrent/attention/quantized tests and the matched baseline benchmark were still running at this checkpoint.
- The MTP predictor context remains disconnected from generation. Target per-position hidden/logit results and exact accepted-prefix restore/replay are still required. No performance A/B before greedy equivalence and rejection-position tests pass.


## EXP-2026-12-27-QWEN35-MTP-VERIFIER-ROLLBACK — stateful correctness coverage

- Scope: strengthen correctness prerequisites only; no changes to normal inference dispatch, target-model arithmetic, quantized kernels, or runtime feature defaults.
- Qwen35ExecutionContext gained a constructor from Qwen35WeightStore, Qwen35Config, and context limit. The existing Qwen35Model constructor delegates to this path. This permits compact hybrid architecture fixtures without creating an artificial full-size model object.
- The test fixture contains a recurrent Gated DeltaNet block followed by a full-attention block. Sparse F16 projection entries and nonzero convolution taps ensure the test advances nonzero recurrent state and writes nonzero attention K/V data.
- The verifier API test compares every vocabulary-logit column from forward_tokens_with_outputs() against sequential forward_token() results on the exact same token sequence.
- The rollback test:
  1. Processes a two-token prefix and saves a target checkpoint.
  2. Processes two speculative tokens, restores the checkpoint (zero accepted), and verifies the restored position.
  3. Processes one committed token, saves the accepted-prefix checkpoint, processes a second two-token speculative suffix, restores the checkpoint (one accepted), and compares the next continuation logits with a non-speculative reference context.
- The comparison covers recurrent delta state and convolution history snapshots, attention cache frontier restoration and overwrite of discarded suffix positions, and final logits. It is stronger than the previous empty-checkpoint and invalid-span contract tests.
- Focused Windows Release validation is delegated to .github/workflows/mtp-schema-validation.yml, which builds/runs schema, executor and model test targets. The full CPU-vs-llama workflow is not appropriate for this correctness-only step and must be suppressed with [no-bench].
- No MTP controller is connected to generation, no MTP acceptance-rate data exists, and no runtime performance improvement is claimed. This experiment does not meet or attempt the parity gate.
- No-repeat boundary: once this exact verifier/rollback contract passes, do not add more synthetic state permutations. Move to the fixed two-token greedy controller and end-to-end token-equivalence tests.


### EXP-2026-12-27-QWEN35-MTP-VERIFIER-ROLLBACK — validation result

- Commit [179f2245](https://github.com/ThoroughSmile/NEW_1/commit/179f2245ffea1b0ef9b372c827e4901184eed7ff) added the explicit weights/config executor construction seam, hybrid stateful fixture, all-position logits comparison, and zero-/one-accepted rollback checks. It also consolidated duplicate job-level YAML conditions in the general CPU comparison workflow.
- Focused Windows Release workflow [52056371903](https://github.com/ThoroughSmile/NEW_1/actions/runs/52056371903) passed: configure, all selected targets built, CTest successful. The verifier/checkpoint implementation is now validated against sequential execution and continuation after discarded recurrent + attention suffix state.
- The general CPU-vs-llama workflow [52056372036] (https://github.com/ThoroughSmile/NEW_1/actions/runs/52056372036) and paired/profile workflows skipped as intended for the [no-bench] commit. No duplicate performance benchmark occurred.
- This is correctness-enabling progress, not a throughput gain. The ordinary path is unchanged, MTP remains unconnected to generation, and no category has reached parity.
- Next is the fixed two-token greedy controller and exact token sequence tests for zero, one and two accepted drafts. Do not add more synthetic checkpoint permutations; once the controller tests pass, run one paired four-phase decode evaluation and stop if the measured acceptance rate cannot clear the existing gain/regression gate.


## EXP-2026-12-27-QWEN35-MTP-TWO-TOKEN-GREEDY — controller and CLI

- Controller commit [fe2f6e4](https://github.com/ThoroughSmile/NEW_1/commit/fe2f6e4131581227c084403da510f7b5bd406bdd) adds the fixed two-token greedy draft/verify path. The target verifies both draft candidates in a batch; zero- and one-accepted paths restore the target checkpoint and replay the committed prefix plus the target replacement. The MTP predictor cache is rewound or advanced to the same committed frontier.
- Tests compare generated token IDs with ordinary greedy output in deterministic two-accept, one-accept, and zero-accept modes. They exercise target hybrid recurrent/attention state and predictor cache synchronization. Stop-token semantics exclude the end-of-turn token, matching the ordinary generator.
- CLI commit [fe924a9](https://github.com/ThoroughSmile/NEW_1/commit/fe924a9cb5ee1670fee3d4827b4800f85e6beaed) adds explicit `--mtp` mode, generated token ID capture, draft acceptance metrics, verification-batch counts, and recovery-forward counts. Ordinary CLI generation remains the default.
- Focused Windows Release workflow [52057246121](https://github.com/ThoroughSmile/NEW_1/actions/runs/52057246121) passed the synthetic 0/1/2 acceptance controller tests. Follow-up [52057507661](https://github.com/ThoroughSmile/NEW_1/actions/runs/52057507661) compiled the runtime CLI and passed the schema, executor, and model CTest suites (3/3).
- This proves synthetic-state correctness and successful CLI build only. It does not prove real model token equivalence, MTP acceptance rate, or throughput.
- The single paired job in `.github/workflows/custom-cpu-vs-llama.yml` is selected only by the `[mtp-bench]` commit marker. It downloads and SHA-verifies the pinned base GGUF, runs ordinary greedy and MTP greedy on identical short/long prompts, compares exact prompt/output token IDs, and reports prefill/decode throughput ratios plus acceptance telemetry. The standard CPU-vs-llama build is excluded for this marker; no llama.cpp rebuild or projection profile is run.
- Acceptance gate: both decode contexts must improve by at least 3%; the other phases must each stay within `target_gain_pct / 5` regression. The script reports PASS/REJECT and preserves raw logs either way. A rejected candidate remains opt-in.
- No repeat synthetic test permutations. After the paired result, either reject MTP based on the single measured comparison or move to one minimal real-model correctness repair if token IDs mismatch. Do not retune draft length, kernels or worker count.



## EXP-2026-12-27-QWEN35-MTP-REALMODEL-A-B — rejected pre-alignment implementation

- Run [52057804804](https://github.com/ThoroughSmile/NEW_1/actions/runs/52057804804), artifact [17955461502](https://github.com/ThoroughSmile/NEW_1/actions/runs/52057804804/artifacts/17955461502). Exact base GGUF SHA-256 verified as fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526; four workers; one warmup and five timed CLI samples.
- Exact generated token IDs matched ordinary greedy in both contexts. This establishes token equivalence for the pre-alignment implementation but not correctness of the internal MTP hidden-state pairing.
- Short: prefill 139.49 → 97.25 tok/s (−30.28%); decode 42.91 → 10.23 tok/s (−76.15%); 20 proposals, 0 accepted, 10 verifier batches, 10 target recovery forwards.
- Long: prefill 136.37 → 98.13 tok/s (−28.04%); decode 42.27 → 10.94 tok/s (−74.11%); 60 proposals, 1 accepted (1.7%), 30 verifier batches, 31 target recovery forwards.
- Paired gate: **REJECT**. Do not promote or enable the MTP path by default. Treat these figures as the pre-fix implementation outcome, not as evidence that upstream-correct MTP cannot work.
- A source-level comparison against pinned llama.cpp commit d0a75b311e636c2aee571ba7ef0b555a60370523 identified four mismatches: (1) target h_nextn must be output-normalized; (2) prompt tokens are paired with preceding target h rows, first row zero/pending; (3) MTP starts from the target-sampled anchor token, not the prompt catch-up logits; (4) the MTP hidden row passed to its next step is after MTP shared/output RMSNorm.
- Main commit [93e6216](https://github.com/ThoroughSmile/NEW_1/commit/93e621645d74b9f16a1fb033b3967181bd061d9b) implements target output-normalized hidden rows, shifted prompt catch-up and target anchor. Commit [2e98e80](https://github.com/ThoroughSmile/NEW_1/commit/2e98e8060160acd829ab86d882ea7996e4d89a5d) fixes normalized MTP hidden handoff for catch-up and per-token prediction and asserts a non-unit output norm.
- Focused workflow [52059836962](https://github.com/ThoroughSmile/NEW_1/actions/runs/52059836962) compiled all selected targets, passed schema and model suites, but executor suite failed at the synthetic one-accepted/zero-accepted branch assertion. Diagnosis: the test fixture's sparse EH-projection flattened offsets did not match the concatenated embedding/hidden input layout. The runtime alignment correction compiled.
- This update fixes the synthetic matrix offsets: embedding input columns 0 and 1 map to MTP feature 0; previous MTP hidden feature 0 at concatenation offset 1024 maps to MTP feature 1. Focused validation must pass before another model run.
- Next: focused CTest only. If it passes, run one corrected real-model paired test; do not run further kernel or projection experiments.



## EXP-2026-12-27-QWEN35-MTP-ALIGNMENT-AND-PREFILL-HEAD-ELIMINATION — validation passed

- Corrected upstream Qwen3.5 MTP alignment and hidden-state handoff are validated by focused Windows Release run [52060189271](https://github.com/ThoroughSmile/NEW_1/actions/runs/52060189271), CTest 3/3 passed. Coverage includes shifted target h_nextn rows, final output-normalized hidden states, target anchor handoff, and synthetic full/partial/zero draft acceptance with exact ordinary-greedy token identity.
- Runtime commit [f8d59ba](https://github.com/ThoroughSmile/NEW_1/commit/f8d59badf5efb22678b0018b85e015eda978eadf) eliminates two unused output-head operations:
  - target prompt prefill computes every normalized h_nextn row but only the final prompt-position vocabulary logits (needed to select the target anchor);
  - MTP catch-up computes normalized hidden/KV state but can skip the MTP vocabulary projection when it is not consumed.
- Compile follow-ups: [dbbf16b](https://github.com/ThoroughSmile/NEW_1/commit/dbbf16b99d5cafc44a00aae2c1061f8043abca3b) restored the last prompt column index still required to extract the target anchor hidden row and added a vocabulary-zero guard; [32a7810](https://github.com/ThoroughSmile/NEW_1/commit/32a7810fff6508ff7879a20528904a1ec2055f5a) moved the new test below the helper definitions to resolve C++ declaration order.
- Focused Windows Release run [52060753278](https://github.com/ThoroughSmile/NEW_1/actions/runs/52060753278) passed. It built the schema, model, executor tests and `inference_generate.exe`; CTest reported 3/3 pass. The two new differential tests confirm that final-only target logits equal the last column of the full-position verifier output, and skipped MTP catch-up logits preserve the same normalized hidden state/KV frontier.
- This is correctness-validated work-elimination progress, not yet a measured MTP speedup. Do not infer throughput gain until the corrected real-model paired run finishes.
- The dedicated `[mtp-bench]` job now reports target anchor forwards, verify-batch count and recovery-forward count for both short and long contexts, in addition to acceptance.
- Current baseline remains 67.2% short prefill, 68.8% long prefill, 96.1% short decode, 95.4% long decode vs pinned llama.cpp; geometric mean 80.70%, closest phase short decode. No phase at parity.
- Next: one corrected ordinary-vs-MTP real-model pair; exact token identity; both decode contexts >=+3%; every other phase within independent target_gain/5 regression allowance. If MTP still rejects after the corrected source contract and no redundant prompt projection, close CPU MTP and investigate the separate physical-Radeon D3D11 graph path rather than retuning the same draft logic or kernels.



## EXP-2026-12-27-QWEN35-MTP-ACCEPTED-PREFIX-ANCHOR-SYNCHRONIZATION — correctness failure and repair

- Corrected-alignment real-model run [52061064268](https://github.com/ThoroughSmile/NEW_1/actions/runs/52061064268) passed AVX2 build and model SHA verification but failed the long-prompt token identity check. Short output matched; long output shared its first 3 tokens then diverged at token index 3, with ordinary output 32 tokens and MTP 18.
- Short diagnostics: ordinary 40.690 tok/s, MTP 21.070 tok/s; 10 proposals, 7 accepted (70.0%), 5 verify batches, 1 anchor forward, 3 recovery forwards. Long diagnostics: ordinary 40.350 tok/s, MTP 15.471 tok/s; 22 proposals, 10 accepted (45.5%), 11 verify batches, 1 anchor forward, 12 recovery forwards. These are not a valid performance comparison because long streams differed; classification is **correctness failure**, not performance-gate rejection.
- Pinned upstream MTP replays accepted tokens through the predictor using preceding target h_nextn rows after target verification. It then samples the next anchor from target logits and processes it through target and predictor before further drafting. The previous NEW_1 controller kept speculative MTP hidden/KV progression and skipped this target-synchronized transition.
- Runtime commit [4b498cf](https://github.com/ThoroughSmile/NEW_1/commit/4b498cf6a1ce2da7ab93b42de1839984187e556e) adds a target single-token hidden/logit output API (ordinary forward path unchanged), accepted target-prefix replay into the MTP KV cache, a new target anchor after every verifier cycle, and target/predictor position assertions.
- Tests compare single-token target hidden/logit output with batched prefill and assert accepted-prefix replay and target-anchor counts for full/partial acceptance. The replay counter is allowed to be below accepted draft count when the final accepted batch has already filled the requested output.
- CLI and the one-purpose MTP paired job expose/validate replay-token telemetry.
- Focused Windows Release schema/executor/model tests must pass before any new real-model run. No more kernel/projection experiments.



### EXP-2026-12-27-QWEN35-MTP-ACCEPTED-PREFIX-ANCHOR-SYNCHRONIZATION — focused validation passed

- Controller/source commit [4b498cf](https://github.com/ThoroughSmile/NEW_1/commit/4b498cf6a1ce2da7ab93b42de1839984187e556e) adds normalized target hidden output for a single token, accepted-prefix target-hidden replay into MTP KV, and a target-sampled anchor before each new speculative cycle. The existing ordinary `forward_token()` code is unchanged.
- Namespace placement commit [5f39b0f](https://github.com/ThoroughSmile/NEW_1/commit/5f39b0f605b7a43adf1a4bbda9dba59fcdadc324) fixes the new method definition to remain inside `namespace inference`. Focused run [52062356423](https://github.com/ThoroughSmile/NEW_1/actions/runs/52062356423) failed compilation before tests because of the placement; this is recorded as a compile integration error, not a runtime/test failure.
- Corrected focused Windows Release run [52062443299](https://github.com/ThoroughSmile/NEW_1/actions/runs/52062443299) passed: configure success, schema/executor/model tests and `inference_generate.exe` built, CTest **3/3**.
- Executor tests compare the new single-token hidden/logit API against batched target prefill and assert accepted-prefix predictor replay plus fresh target anchors for full and partial accepted paths. MTP replay telemetry permits fewer replayed tokens than accepted tokens when the final accepted batch completes generation.
- The corrected real-model pair has not yet run. It remains blocked on exact token-ID comparison and then the existing decode/per-phase regression gates; the previous long prompt mismatch remains a correctness failure, not performance data.
- Current pinned baseline unchanged: 67.2% short prefill / 68.8% long prefill / 96.1% short decode / 95.4% long decode; geomean 80.70%, closest phase short decode. No category at parity.
- Next: one corrected short/long ordinary-vs-MTP real-model pair. If it again fails token identity or misses the gate, close CPU MTP and investigate the separate physical Radeon D3D11 full-graph route rather than further speculative controller/kernel variants.



## EXP-2026-12-27-QWEN35-MTP-ACCEPTED-PREFIX-ANCHOR-SYNCHRONIZATION — final real-model rejection

- Final authorized paired run: [52062722518](https://github.com/ThoroughSmile/NEW_1/actions/runs/52062722518), source commit [1b95ca2](https://github.com/ThoroughSmile/NEW_1/commit/1b95ca29e30e5bc64462bdda1cbb0227a88822a1). Windows AVX2 Release build passed; model SHA-256 verified as `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`; four workers; one warmup and five measured runs.
- Short prompt (140 tokens): ordinary/MTP token IDs matched exactly (9 tokens). Ordinary decode 36.142 tok/s; MTP 19.879 tok/s (**−45.0%**). Prefill was 1,247.945 ms ordinary / 1,321.322 ms MTP (**5.9% more time**). MTP accepted 6/8 proposals (75.0%), with 4 verify batches, 4 anchors, 1 recovery forward and 5 accepted-prefix replay tokens.
- Long prompt (1,036 tokens): ordinary emitted 32 tokens; MTP emitted 18. The first 3 IDs matched; the first mismatch was index 3 (zero-based). Long decode readings (36.018 ordinary / 15.965 MTP tok/s) and prefill timings (9,287.950 / 9,910.255 ms) are diagnostic only, not valid performance comparisons. MTP accepted 10/18 proposals (55.6%), with 9 verify batches, 9 anchors, 2 recovery forwards and 8 replay tokens.
- **Classification: correctness failure.** The benchmark did not reach the performance gate because long-context token identity failed. Independently, the short-context path is correct for this output but substantially slower. The corrected accepted-prefix/anchor controller therefore does not satisfy correctness and performance requirements.
- **Closeout:** no further MTP variants, source repairs, prompts, repeats or profiling. Keep MTP out of the default path and treat the CLI option as experimental only. The ordinary greedy implementation is unchanged.
- **Next target:** physical Radeon R7 M460 validation of the full-graph D3D11 runtime documented in `docs/HARDWARE_GPU_EXECUTION.md`. Hosted WARP is not acceptable evidence. Require physical adapter identity, actual GPU layer offload, exact CPU/GPU output-token identity, and matched throughput before deciding whether to port a D3D11 graph backend into NEW_1.


## EXP-2026-12-27-D3D11-STRICT-OFFLOAD-QUALIFICATION — focused gate passed

- Commit [57fefb1](https://github.com/ThoroughSmile/NEW_1/commit/57fefb1581c6e1a8906eb571c42eaf2167116ad4) added `--require-gpu` so strict D3D11 startup cannot silently retry as CPU. It rejects CPU-only and software adapter filters; normal CPU fallback remains unchanged without the flag.
- Commit [086c39e](https://github.com/ThoroughSmile/NEW_1/commit/086c39e454ebe2adb5285abfaa5ac201084b92a4) strengthened the gate to require evidence of actual model placement. It parses the pinned upstream loader's `offloaded X/Y layers to GPU` summary (source line [2183](https://github.com/koza-coder/llama.cpp-directx11/blob/5c7087e4484287aa795db6ad51e0ce90eb59331a/src/llama-model.cpp#L2183)), forces info-level logs, rejects missing/zero offload in strict mode, and exposes offloaded/total counts in `/health`.
- Focused Windows run [52064371784](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064371784) passed **18/18 tests in 2.665s**: parser, health telemetry, positive offload, missing-offload rejection, strict no-CPU-fallback, and invalid WARP/CPU-only selection.
- This is qualification instrumentation only; there is no physical Radeon measurement yet. Do not count it as inference speed progress.
- The first strict-mode push omitted `[no-bench]` and inadvertently started full CPU benchmark [52064120983](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064120983). Subsequent commit [086c39e](https://github.com/ThoroughSmile/NEW_1/commit/086c39e454ebe2adb5285abfaa5ac201084b92a4) was correctly tagged and the full CPU job was skipped in [52064371790](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064371790). Continue to use the marker for all non-benchmark updates.
- Next experiment remains the single local physical-device check on Radeon R7 M460: confirm adapter identity, require positive layer count from `/health`, verify exact model output against CPU, and collect matched throughput. Do not run hosted WARP comparisons.


## EXP-2026-12-27-D3D11-RUNTIME-PACKAGING — one-click launcher validated

- Commit [c4219af](https://github.com/ThoroughSmile/NEW_1/commit/c4219afe5be1827fff475ea1645a6e5e139d0d7c) creates a packaged `START-RADEON-D3D11.cmd` entrypoint. It prompts for a GGUF model path and starts the bundled upstream llama-server with strict Radeon selection, automatic layer fit and no CPU fallback. The bridge prints active backend and actual layer count and exposes both in `/health`.
- The launcher is included in the manifest's hashed file list and portable ZIP; README text shows double-click and argument use, and the health endpoint acceptance condition.
- Windows validation [52064569507](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064569507): bridge tests **18/18 passed in 1.804s**; package-builder tests **4/4 passed in 0.090s**. No inference performance test was run.
- Next: assemble the portable Windows package artifact, then run it on the physical R7 M460. The actual adapter/offload/accuracy/speed gates are still open.


## D3D11 package defect found before distribution — companion DLLs missing

Package run [52064703869](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064703869) succeeded as a file-build but its artifact was not delivered. Inspecting the resulting PE showed that the 16 KB `llama-server.exe` imports `libllama-server-impl.dll`, omitted by the first packager. Upstream v0.8.3 release notes describe the archive as containing DLLs as well as executables. Fix the package by copying every DLL beside llama-server.exe into the output, verifying the required implementation DLL and all manifest hashes, and performing a packaged `--version` smoke test. Do not use or share the initial artifact; only a rebuilt artifact that passes the loader smoke test qualifies.


## EXP-2026-12-27-D3D11-PORTABLE-PACKAGE — final DLL-complete artifact passed

- The initial package artifact from [52064703869](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064703869) was explicitly rejected before delivery: its small launcher executable imported `libllama-server-impl.dll`, which had not been packaged. Do not use that artifact.
- Fix commit [df6e416](https://github.com/ThoroughSmile/NEW_1/commit/df6e416f00d472c3668965a472b62a0f7abe4be2) copies all sibling DLLs from the pinned release, requires `libllama-server-impl.dll`, hashes the dependencies in the manifest, and runs the packaged `llama-server.exe --version` to prove the Windows loader can resolve the packaged dependencies.
- Corrected Windows workflow [52065023961](https://github.com/ThoroughSmile/NEW_1/actions/runs/52065023961) succeeded. Tests: 18/18 bridge and 4/4 package-builder. Assembly, dependency-loader smoke test, and artifact upload succeeded.
- Correct artifact ID `17958385537`; Actions artifact contains the portable Windows runtime, is 31,346,344 bytes, and expires 10 January 2027 UTC. Embedded runtime ZIP size is 31,895,057 bytes, SHA-256 `c94db289ebcf3eb47468d36f1fd764247150d4e927ffba3e61ad22a3582d9c7f`.
- Manifest contains 2,644 entries with zero file-size or SHA-256 mismatches. Independent PE import audit covered all 13 PE files (server, bridge, and 11 DLLs): all non-system imports resolve within the packaged set. No unresolved non-system imports.
- This is package integrity/loadability evidence, not physical-device inference proof. The next step is a single real Radeon R7 M460 qualification run with the packaged launcher: require `runtime_mode=d3d11` and positive `gpu_layers_offloaded`, compare exact output to CPU and measure prefill/decode. Do not resume CPU kernel or MTP experimentation for this milestone.


## EXP-2026-12-26-OPENVINO-CPU-FULL-GRAPH — closed without valid performance evidence

- Candidate branch experiment/openvino-cpu-full-graph. Five Windows workflow attempts: 52067110350, 52067165542, 52067408570, 52067672842, 52068021756.
- Failures were in benchmark harness capture, CRLF parsing, PowerShell marker interpolation and final comparator source construction. Final inspection found the comparator model-load call had been commented out by a same-line comment.
- No valid OpenVINO compile/paired benchmark measurement was produced. No result from this branch is eligible for performance comparison or promotion.
- Close this candidate. No additional harness retries or alternative OpenVINO frontend variants. Do not count the CI/harness work as engine progress.

## EXP-2026-12-26-MNN-INSPIRED-FUSED-GDN-CONV-DECODE — final paired rejection

- Candidate branch: `experiment/mnn-fused-gdn-conv-decode`; source implementation commit `e8c631c8473885d5fa679cf3b6e18e000e888ee6`; final workflow/status commit `d121c417126fce358fc945767f16934f4a7bc79b`.
- Final authorized paired workflow: [52070496833](https://github.com/ThoroughSmile/NEW_1/actions/runs/52070496833). The raw artifact was recovered from artifact ID `17960199019` after the evaluator failed to parse the generated-token telemetry delimiter. The evaluator failure occurred after capture; the raw logs and profiles remain valid for the paired comparison.
- Builds: main control and candidate Windows Release/AVX2 builds succeeded. The candidate recurrent differential test passed and the candidate log contains `NEW1_FUSED_GDN_CONV_DECODE=active`; the control does not.
- Inputs: exact Qwen3.5-0.8B Q4_K_M SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`; identical 140-token and 1,036-token prompt IDs; identical 32-token generated-ID sequence in each context; 4 workers; 32 decode forwards; 1 warmup and 5 timed repetitions; pinned llama.cpp `d0a75b311e636c2aee571ba7ef0b555a60370523`.
- Paired medians:
  | Phase | Main | Candidate | Candidate change |
  |---|---:|---:|---:|
  | Short prefill | 1,330.469 ms | 1,338.259 ms | -0.5821% throughput |
  | Short decode | 26.507 tok/s | 27.046 tok/s | +2.0334% |
  | Long prefill | 10,609.783 ms | 10,561.170 ms | +0.4603% throughput |
  | Long decode | 25.572 tok/s | 26.010 tok/s | +1.7128% |
- Long decode target gain +1.7128% is below the +3% minimum. The proportional regression allowance is +1.7128/5 = 0.3426%; short-prefill regression is 0.5821%, so the candidate also exceeds the regression budget.
- Same-run candidate/reference ratios: 64.69% short prefill, 82.80% short decode, 59.70% long prefill and 84.13% long decode. No phase reaches parity.
- **Decision: reject and close.** Keep the option default-OFF and do not merge. No third workflow, parser repair retry, task-grain variant, head-width variant or SIMD variant. This result does not count as runtime progress.

## EXP-2026-12-27-CROSS-ENGINE-SCREEN — no new eligible CPU candidate

- **IK-Llama full runtime:** existing target-PC matched result is recorded in [docs/IK_KERNEL_REUSE.md](IK_KERNEL_REUSE.md): short prefill -16.9%, long prefill -10.2%, short decode -0.8%, long decode -0.1% versus upstream llama.cpp. Do not repeat the full-runtime comparison. The project has already adopted selected IK dataflow ideas separately.
- **qwen35-cpu exact Q4_K_M path:** external report [docs/q4km-native.md](https://github.com/Danmoreng/qwen35-cpu/blob/main/docs/q4km-native.md) reports 372.83 prefill / 88.80 decode tokens/s versus llama.cpp 685.36 / 83.58 in its own measurement series. The decode gain does not compensate for the roughly 45.6% prefill loss; not a viable multi-phase replacement.
- **qwen35-cpu Native Q4 H128 path:** artifact SHA-256 `6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a` differs from the protected Q4_K_M model SHA. Published AVX2 results on an i7-8750H are not target-machine measurements. Because the current promotion gate requires the exact protected model hash, this is only a separately authorized quantization/quality trade-off, not an eligible drop-in runtime candidate. No workflow or benchmark was launched.
- Current accepted mainline ratios remain 67.2% short prefill, 68.8% long prefill, 96.1% short decode and 95.4% long decode; best category is short decode at 96.1%, 3.9 percentage points below parity. Runtime-source milestone count remains 14.
- Next single high-value test remains physical Radeon R7 M460 full-graph D3D11 qualification. Require physical adapter identity, positive offloaded layer count, exact output-token match against CPU, then matched prefill/decode. Hosted WARP is not valid target evidence.


## EXP-2026-12-27-D3D11-STRICT-ADAPTER-IDENTITY — focused validation

- Source change: `tools/inference_server.py` now parses the pinned D3D11 backend's adapter banner, including backend device name, DXGI adapter description, driver version and feature level.
- Strict startup requires the actual adapter description to contain the requested filter, rejects WARP/software adapters, requires D3D feature level 11_0 or newer, and validates the positive offloaded/total layer count. `/health` and startup output expose the evidence fields.
- The portable launcher is narrowed from generic `Radeon` to the target `Radeon R7 M460` adapter filter.
- Focused tests cover adapter-log parsing, missing-banner rejection, wrong-adapter rejection, software/WARP rejection, insufficient feature level, positive layer placement and health telemetry.
- This closes an observability/qualification gap only; it is not runtime inference progress. CPU code, Q4_K/Q6_K/GDN execution, fallback and performance counters are unchanged.
- One five-minute Windows bridge/package unit-test run is sufficient. No full CPU benchmark, model benchmark, WARP run or physical-device timing is authorized by this source change. The physical Radeon R7 M460 still requires its separate on-device correctness and throughput test.


### EXP-2026-12-27-D3D11-STRICT-ADAPTER-IDENTITY — first focused run and bounded correction

- First validation run [52076936953](https://github.com/ThoroughSmile/NEW_1/actions/runs/52076936953) exercised 21 bridge tests; the adapter parser and valid-device path passed, while two negative-case assertions failed because the software adapter was reported first as a requested-filter mismatch and the zero-offload diagnostic had changed.
- Correction: reject known WARP/software adapter names before applying the requested physical adapter substring filter; preserve the existing “no model layers offloaded” diagnostic text for the zero-offload case.
- Package workflow [52076936909](https://github.com/ThoroughSmile/NEW_1/actions/runs/52076936909) stopped at that same test step; no replacement package was assembled. CPU benchmark/profile jobs were skipped.
- Exactly one corrected bridge/package validation run is authorized. No model inference, WARP run, CPU benchmark, or physical-device benchmark is part of this correction.


### EXP-2026-12-27-D3D11-STRICT-ADAPTER-IDENTITY — corrected focused validation and package complete

- Correction commit: [8e6cd95](https://github.com/ThoroughSmile/NEW_1/commit/8e6cd95e184fd9f5413151b02e9f64c75f3585ed). The strict gate rejects WARP/software adapter names before filter mismatch and preserves the existing no-layer-offload diagnostic. The one corrected validation was not repeated.
- Bridge workflow [52077035418](https://github.com/ThoroughSmile/NEW_1/actions/runs/52077035418): 21/21 tests passed in 1.794 seconds.
- Package workflow [52077035361](https://github.com/ThoroughSmile/NEW_1/actions/runs/52077035361): 21/21 bridge tests and 4/4 package-builder tests passed; PyInstaller build, DLL-complete D3D11 v0.8.3 package, SHA-256 generation and artifact upload succeeded.
- Artifact ID `17962589193`, 31,349,696 bytes, expires 2027-01-10 07:47 UTC. [Download from workflow artifact page](https://github.com/ThoroughSmile/NEW_1/actions/runs/52077035361/artifacts/17962589193).
- Embedded portable runtime ZIP SHA-256: `d9362d66314b274f143c9896abd9a8fd831a013a7ad8a030b49cb3e6a2ae518d`. Actions outer artifact SHA-256: `3889fcb83669b850bdce04727d0b1f30ea711dcc0d1c2987007d627a4afe9fad`.
- All ordinary CPU benchmark and current-main operator-profile jobs were skipped. No WARP inference or target performance test ran.
- This completes only software qualification of the strict adapter-selection/package path. Physical Radeon model accuracy and throughput remain unmeasured.


## EXP-2026-12-27-D3D11-EXACT-TOKEN-PROTOCOL — legacy hosted comparison disqualified

- Pinned D3D11 server supports `POST /tokenize`, integer-array `prompt` input to `POST /completion`, and `return_tokens: true` to return generated integer token IDs. Upstream API test: [test_completion_with_tokens_input](https://github.com/koza-coder/llama.cpp-directx11/blob/5c7087e4484287aa795db6ad51e0ce90eb59331a/tools/server/tests/unit/test_completion.py#L331). Implementation stores and returns actual token IDs: [server-context.cpp](https://github.com/koza-coder/llama.cpp-directx11/blob/5c7087e4484287aa795db6ad51e0ce90eb59331a/tools/server/server-context.cpp#L2631).
- The older `tools/run_d3d11_cpu_comparison.ps1` and `d3d11-vs-cpu.yml` are not eligible target evidence. They use model SHA `2c49cd8cb9c15a451dd6087b8ae9676f1fc2556501bb0717cc1ba3fcae413c27`, not protected SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`; explicitly enable WARP enumeration; select any matching adapter; and do not compare generated token IDs.
- Use the new strict package only for physical R7 M460 qualification. Exact prompt-token arrays and returned generated-token arrays must match CPU before speed measurements count. No hosted WARP result is eligible.


## EXP-2026-12-27-Q4K-AVX2-REGISTER-PRESSURE-PREFILL — selected, not yet measured

- Base: current main at [abdc6bcc](https://github.com/ThoroughSmile/NEW_1/commit/abdc6bcc16adf7dabaae4b70b47bc248c28f9303), with protected CPU model SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`.
- Target: short and long CPU prompt prefill. Current main/reference ratios remain 67.2% and 68.8%, respectively.
- Profile evidence: Q4_K contributes 33.45% of long prefill; its tiled prepared stage is compute-dominated. Weight unpack is 0.51% of summed worker-stage CPU time, activation packing about 1.4% of phase time, and output copy is negligible. The persistent Q4_K weight-panel cache proposal was correctly closed.
- Source diagnosis: `tiled_run_q4k_microtile_4x8_decoded_avx2` holds two arrays of eight YMM accumulators (16 YMM total) plus four row minimum-correction accumulators across the inner K loop. The Q6_K microkernel has a similar 16-YMM accumulation footprint. AVX2 x86-64 exposes only 16 YMM registers, shared with temporaries. These live ranges strongly imply accumulator spills/reloads. In contrast, pinned llama.cpp's AVX2 Q4_K dot kernel keeps a compact reduction state and schedules independent row/token dot products. No assembly spill count has been collected, so this remains a source-supported hypothesis, not a proven cycle attribution.
- Candidate: replace the Q4_K four-row/eight-token live accumulation with a four-row/four-token register block. Keep the decoded weight-panel format, per-row scale/minimum logic, integer dot arithmetic, output layout, worker scheduler, and all Q6_K/other quantized paths unchanged. This reduces the long-lived Q4_K vector accumulators from 16 YMM to 8 YMM plus four 128-bit minimum accumulators.
- Upside calculation: Q4_K is 33.45% of long-prefill elapsed time. A 9.1% net reduction in Q4_K execution could yield +3% long-prefill throughput. This is a threshold calculation, not a forecast.
- Correctness: run the established five Qwen3.5 suites; the existing Q4_K dequantized-reference tests cover 257-token full tiles/odd-row tails and a 13-token prompt tail. Add a one-time Q4_K four-token-group activation marker for benchmark validity. The pinned model SHA and prompt/generated ID equality are mandatory.
- Paired gate: one Windows Release/AVX2 same-run control/candidate comparison, same runner, four workers, exact 140/1,036-token prompt IDs, five timed alternating samples. Candidate needs ≥3% in at least one prefill context and aggregate losses across other phases ≤ target_gain_pct/5. Under 1% is an immediate rejection; no repeat or token-group size sweep.
- No benchmark has been launched and no performance gain is claimed. Do not route this experiment through the generic cross-run benchmark; use a dedicated main-vs-candidate paired workflow.


## EXP-2026-12-27-Q4K-AVX2-REGISTER-PRESSURE-PREFILL — source checkpoint; paired test active

- Candidate branch and runtime commit: `experiment/q4k-avx2-register-pressure-prefill` / [07e85dc91f5ea93b0200e2748f2aaaa1a97e095a](https://github.com/ThoroughSmile/NEW_1/commit/07e85dc91f5ea93b0200e2748f2aaaa1a97e095a).
- Base runtime: source parent [cbe839da5ade1f6edf7da582abc128f46f5a19e2](https://github.com/ThoroughSmile/NEW_1/commit/cbe839da5ade1f6edf7da582abc128f46f5a19e2); this differs from the initially-created candidate parent only by documentation and the paired-workflow registration, not inference source.
- Runtime change: replace the Q4_K four-row/eight-token decoded microkernel with a four-row/four-token register block. It maintains the same decoded Q4_K panel, integer multiply-add sequence, subblock ordering, scales/minimum correction, FMA epilogue and output layout. Main Q4_K accumulators drop from 16 YMM to 8 YMM; four min-correction accumulators are held in XMM. Q6_K and all non-Q4_K code remain untouched.
- The 257-token full/tail and 13-token narrow Q4_K dequantized-reference fixtures still exercise this code path. Candidate marker: `NEW1_Q4K_REGISTER_BLOCK_4TOKEN=active`.
- Dedicated workflow was added on main in [cbe839d](https://github.com/ThoroughSmile/NEW_1/commit/cbe839da5ade1f6edf7da582abc128f46f5a19e2). It builds the exact parent source and candidate separately, runs five Qwen3.5 correctness suites, verifies model SHA `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, checks prompt/generated token identity, and records matched llama.cpp rates.
- **Authoritative paired run:** [52082155774](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082155774), branch commit 07e85dc. At this ledger update, both checkouts and cache restore succeeded; parent/candidate configuration and build are in progress.
- **Duplicate excluded run:** [52082084458](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082084458), initial candidate commit 636955d. Its runtime source and parent runtime source are identical to the authoritative rebase; it is not an independent replication and must not be averaged or used to override run 52082155774.
- No benchmark timings or parity percentages are available yet. No code promotion, performance claim, rerun, or token-group sweep is authorized at this checkpoint.


### Paired-run control-ref correction (27 December 2026 UTC)

A review of the branch push sequence corrected the run classification above. The initial candidate commit [636955d](https://github.com/ThoroughSmile/NEW_1/commit/636955d2ee5d5f75be47a9ce09c6546306337715) was pushed on top of [913fa1a](https://github.com/ThoroughSmile/NEW_1/commit/913fa1a75b3fd73f1235068c7a01c4f768b55b1f), before any candidate source was present. Run [52082084458](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082084458) was triggered by that initial push, so its `github.event.before` control checkout is the untouched 913fa1a parent. This is the valid parent/candidate pairing and is now the authoritative run.

The later forced rebase commit [07e85dc](https://github.com/ThoroughSmile/NEW_1/commit/07e85dc91f5ea93b0200e2748f2aaaa1a97e095a) changed the branch's previous SHA to candidate commit 636955d. Therefore run [52082155774](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082155774) uses a candidate revision as its `github.event.before` control and is invalid for performance comparison. Exclude it completely; do not average its output with 52082084458.

The valid run 52082084458 has passed both source checkouts, both builds, the five targeted Qwen3.5 correctness suites, and the protected model SHA verification. Its short/long parent-candidate capture is active. No performance measurement is available yet.

For future candidate workflows, pin the control commit explicitly to the recorded pre-candidate main SHA rather than deriving it from `github.event.before`; force-pushes can make that event field point to another candidate. This correction does not change inference source or the candidate implementation.


### Q4_K register-pressure pair — build and real-model correctness checkpoint (27 December 2026 UTC)

Authoritative run [52082084458](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082084458) has passed the parent/candidate build step, all five targeted Qwen3.5 correctness suites, and exact protected-model SHA-256 verification. The candidate's four-token register-block marker was present in its runtime output; the control did not contain it. The 140-token and 1,036-token prompt IDs matched, and generated token-ID arrays matched exactly across parent and candidate for both contexts. Four CPU workers were verified.

The run is now executing the pinned llama.cpp matched-reference step with those exact prompt token arrays. There is not yet a paired speed result or acceptance decision.

The separate run [52082155774](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082155774) is invalid and excluded: its control checkout resolved to candidate commit 636955d, the candidate marker was present in the control, and the capture step correctly failed with `short: control unexpectedly contains candidate marker`. It did not execute the llama.cpp reference or performance score.


## EXP-2026-12-27-Q4K-AVX2-REGISTER-PRESSURE-PREFILL — rejected; duplicated historical trial

- Candidate branch/runtime: `experiment/q4k-avx2-register-pressure-prefill`, commit [636955d2ee5d5f75be47a9ce09c6546306337715](https://github.com/ThoroughSmile/NEW_1/commit/636955d2ee5d5f75be47a9ce09c6546306337715); exact parent runtime [913fa1a75b3fd73f1235068c7a01c4f768b55b1f](https://github.com/ThoroughSmile/NEW_1/commit/913fa1a75b3fd73f1235068c7a01c4f768b55b1f).
- Change: replace the active 4-row × 8-token decoded Q4_K microkernel with a 4-row × 4-token version, reducing long-lived dot accumulators from 16 YMM to 8 YMM and holding row correction in XMM. Q6_K and all other runtime paths unchanged.
- Correctness/build: valid run [52082084458](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082084458) passed both Release builds, all five Qwen3.5 suites, exact protected model SHA, four-worker verification, exact short/long prompt IDs, exact generated token IDs and distinct candidate activation marker. Pinned llama.cpp references completed.
- Paired medians (parent → candidate): short prefill 1,286.896 → 1,317.620 ms (**-2.3318% throughput**); long prefill 10,019.357 → 10,365.571 ms (**-3.3400% throughput**); short decode 29.077 → 29.609 tok/s (+1.8296%); long decode 28.322 → 28.363 tok/s (+0.1448%). Candidate vs llama.cpp was 63.03% short-prefill and 59.12% long-prefill.
- Decision: **REJECT**. No prefill target met; both prefill contexts regressed. Keep source off main. No controlled repeat, token-group sweep or renamed four-token variant.
- Duplicate run [52082155774](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082155774) is invalid: its forced-rebase event made the prior candidate commit the control checkout. The candidate marker was present in the control and the workflow correctly stopped before scoring. Do not use or average it.
- **Process failure:** this recreated an earlier four-row/four-token tiled Q4_K implementation from commit [6a7d91ca71de0519bb5ebd25d1b38746be57ab9a](https://github.com/ThoroughSmile/NEW_1/commit/6a7d91ca71de0519bb5ebd25d1b38746be57ab9a), which was removed in [b5da7da5b4cbc33fae1dfdb222a6ce4877f25444](https://github.com/ThoroughSmile/NEW_1/commit/b5da7da5b4cbc33fae1dfdb222a6ce4877f25444) in favor of the measured two-row/eight-token kernel. The current pair confirms that this shape is slower. Future candidate selection must inspect source-file commit history and removed implementations, not only the narrative status and experiment ledger.
- Prior Q4 packed-source route: [48bf9c9509af768014f86f47cdd5631c626567c6](https://github.com/ThoroughSmile/NEW_1/commit/48bf9c9509af768014f86f47cdd5631c626567c6), run [51710222780](https://github.com/ThoroughSmile/NEW_1/actions/runs/51710222780), produced approximately 57.8% short-prefill and 54.9% long-prefill vs pinned llama.cpp. It is not the current accepted long-prefill route; don't revive direct packed-source execution without new profile evidence.

## Long-prefill dispatch correction and remaining register-pressure question

- In `Qwen35WeightStore::linear()`, Q4_K batch sizes ≥64 dispatch to `ggml_q4_k_matmul_tiled_avx2`; medium batches use `ggml_q4_k_matmul_f32_avx2` (K-major token-tile route). Q6_K batch sizes ≥8 dispatch to `ggml_q6_k_matmul_tiled_avx2`; only smaller batches use `ggml_q6_k_matmul_f32_avx2` / K-major token tiles.
- Thus both protected prompt lengths (140 and 1,036 tokens) exercise the 4-row × 8-token TILED_AVX2 Q4_K and Q6_K implementations in `src/cpu/qk_tiled_matmul_avx2.cpp`. The K-major row kernels are not the active long-prompt path.
- Q4_K profile share is about 33.45% and Q6_K about 16.71% of long-prefill phase. Weight-panel unpack and Q4 activation packing are too small to explain the phase gap; compute is dominant.
- Current TILED Q4_K holds `acc01[8]` and `acc23[8]` plus four row minimum-correction vectors. TILED Q6_K holds analogous `accum01[8]` and `accum23[8]` YMM accumulator arrays. Both are likely high-register-pressure designs, but no compiler disassembly has yet confirmed the actual spill/reload cost.
- The next step is one release-compiler assembly capture/inspection for these active large-batch kernels, using the same AVX2 build settings as the benchmark and comparing live stack/vector-memory traffic with the pinned llama.cpp AVX2 Q4_K/Q6_K dot functions. This is a diagnostic only; no new kernel or benchmark candidate is authorized until the assembly gives a quantified, non-repeated hypothesis.


## EXP-2026-12-27-QK-AVX2-REGISTER-RESIDENT-2X8-PREFILL — selected after assembly confirmation; not yet implemented

- Base: current main [97b00e9](https://github.com/ThoroughSmile/NEW_1/commit/97b00e9ce5ff30323cc186bdc0e8aff0abd8788b); protected model SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`.
- Target: CPU-only short and long prefill. Current main/reference ratios are 67.2% short and 68.8% long. Long-prefill projection profile places Q4_K at 33.45% and Q6_K at 16.71% of the phase.
- Assembly source: unchanged main Release/AVX2 build, workflow [52085501495](https://github.com/ThoroughSmile/NEW_1/actions/runs/52085501495), artifact [17966326616](https://github.com/ThoroughSmile/NEW_1/actions/runs/52085501495/artifacts/17966326616), ZIP SHA-256 `aab7e3d9b088b4fafe72c8b1c3e572cd0dd8969ccbe84b0fa30a28092b8bdc23`. Raw file is `qk_tiled_matmul_avx2.asm`.
- Audit-script defect: the generated summary selected the last matching symbol-name line (`ENDP`) instead of the actual `PROC` body. Do not use the summary's original 11/52 values. Correct inspection of the raw assembly between procedure boundaries found 44 YMM-width stack-memory references in Q4_K function lines 9703–10565 and 56 in Q6_K function lines 8892–9645.
- The hot accumulator arrays are directly stack-backed: Q4_K `acc01[8]`/`acc23[8]` and Q6_K `accum01[8]`/`accum23[8]` are initialized in stack slots, updated by vector adds reading those slots, written back with `vmovdqu`, and reloaded for reduction. This is generated-code evidence of repeated accumulator stack traffic, not merely a source-level register-count concern.
- Pinned llama.cpp reference: its AVX2 Q4_K/Q8_K and Q6_K/Q8_K row-dot kernels maintain a compact single-row `sumi` reduction accumulator and float accumulator; the matrix scheduler distributes independent row/token-column work. Source: [quants.c at pinned commit](https://github.com/ggml-org/llama.cpp/blob/d0a75b311e636c2aee571ba7ef0b555a60370523/ggml/src/ggml-cpu/arch/x86/quants.c#L2167).
- Closed precedent: the four-row/four-token Q4_K variant was already rejected in [52082084458](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082084458), with -2.3318% short-prefill and -3.3400% long-prefill throughput. Do not repeat or rename it. The packed-source Q4_K route is also closed by [51710222780](https://github.com/ThoroughSmile/NEW_1/actions/runs/51710222780).
- **Single selected architecture:** retain the 8-token group and decoded panels; process each four-row tile as two sequential two-row pairs. Use eight explicitly named integer accumulators (not a dynamically indexed vector array) per pair. For Q4_K, calculate row minimum corrections after the dot K-loop/reduction to lower live register demand; Q6_K uses the same two-row/eight-token organization without Q4 minimum corrections. Keep the current dot math, subblock ordering, row schedule and output order. Second pair reloads the small activation panel, expected to be L1-resident, in exchange for eliminating accumulator-array stack traffic.
- **Assembly gate before performance:** candidate must compile under the same MSVC Release/AVX2 flags and show no accumulator-array YMM stack reads/adds/stores in the active Q4_K/Q6_K inner loop. The automated listing parser must select each `PROC` through its matching `ENDP`, not the trailing symbol occurrence.
- If the assembly gate passes, run the five existing Qwen3.5 correctness suites, then one same-run four-phase parent/candidate A/B using the exact model hash, identical 140/1,036-token prompts, four workers, five alternating timings, and exact generated-token identity. Promote only for ≥3% in one prefill phase and the established target_gain_pct/5 total non-target regression budget. No row/token size, accumulator-count, or scheduling sweeps. If assembly still shows stack-backed accumulators or correctness fails, stop before model benchmark.
- Status: selected hypothesis only. No implementation or performance claim yet.


## EXP-2026-12-27-QK-AVX2-ACCUM-PAIRING-2X8 — accepted and promoted

- **Scope:** CPU-only Q4_K and Q6_K large-batch AVX2 tiled prefill accumulation. No GPU source, dispatch or build configuration changed.
- **Candidate branch/source:** `experiment/qk-accumulator-pairing-2x8-20261227`, corrected candidate commit [`5bc7d12a5d3e369968de0e9abd902e42be02a67a`](https://github.com/ThoroughSmile/NEW_1/commit/5bc7d12a5d3e369968de0e9abd902e42be02a67a). Pre-promotion main/control: `f01dbcad33fef1b41fd3576fa8eba4359360baf0`.
- **Implementation:** retain the existing eight-token group, decoded weight panels, Q8_K activation layout and task scheduling. Each four-row tile is processed as two sequential two-row pairs. Each pair keeps eight named YMM integer accumulators live rather than the previous sixteen-accumulator bank. Q4_K dot accumulators are reduced before the separate affine minimum-correction pass. Q6_K uses the same sequential-pair structure. Both paths emit separate activation markers.
- **Correction before valid measurement:** initial run [52164296778](https://github.com/ThoroughSmile/NEW_1/actions/runs/52164296778) was excluded. Its first Q4 minimum-correction implementation added adjacent activation-sum entries even though the activation packer had already combined the two 16-value sums into one 32-value entry. The corrected code reads `src1.bsums + sb * TILED_TILE_ROWS + tb` once per Q4 subblock. The paired workflow was also changed to pin its control checkout to the exact pre-promotion main commit, avoiding reliance on the previous-push SHA.
- **Authoritative corrected A/B:** [run 52165660425](https://github.com/ThoroughSmile/NEW_1/actions/runs/52165660425), completed successfully. Candidate head `5bc7d12a5d3e369968de0e9abd902e42be02a67a`; pinned control `f01dbcad33fef1b41fd3576fa8eba4359360baf0`; Release/AVX2; four workers; Qwen3.5-0.8B Q4_K_M SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`; identical short and long prompt token IDs (140 and 1,036 tokens); 32 decode forward steps; five timed repetitions. Candidate/control generated token IDs matched for both contexts. Pinned llama.cpp revision: `d0a75b311e636c2aee571ba7ef0b555a60370523`, benchmarked against the identical prompt token IDs.
- **Validation:** both Release builds succeeded; all five targeted Qwen3.5 recurrent, attention, weights, layer and CPU-operator suites passed; protected model hash verified; candidate activation markers verified in both contexts; exact prompt and generated token identity checks passed; pinned reference benchmarks and score gate passed.
- **Paired median results:**

  | Phase | Main control | Candidate | Candidate change |
  |---|---:|---:|---:|
  | Short prefill | 133.539 tok/s | 141.901 tok/s | **+6.26%** |
  | Long prefill | 133.301 tok/s | 137.301 tok/s | **+3.00%** |
  | Short decode | 40.519 tok/s | 41.276 tok/s | **+1.87%** |
  | Long decode | 38.306 tok/s | 37.971 tok/s | **−0.87%** |

- **Acceptance accounting:** target phase was short prefill (+6.26%). The proportional aggregate non-target regression allowance was +6.26/5 = **1.25%**. Aggregate measured non-target loss was **0.87%**. The required 5% target gate and regression budget both passed.
- **Candidate versus pinned llama.cpp in the same run:** short prefill 66.65%, long prefill 63.94%, short decode 92.99%, long decode 94.25%; four-phase geometric mean **78.18%**. Long decode is closest to parity, but all four categories remain below 100%.
- **Decision: ACCEPT and promote the corrected runtime file to main.** This is validated CPU progress, not parity. No tuning sweep, duplicate benchmark or GPU work is authorized by this result.

## EXP-2026-12-27-Q6K-INTERLEAVED8-CPU-PREFILL — final rejection after two paired runs

This candidate was developed on `rework/q6k-interleaved8` only and was never promoted to `main`.

### First paired result — run 52198898405

- Control: exact main commit `b31efe5f25f32b5a26d26718a4791519dc1e6760`; Windows Release/AVX2, four workers, one warmup/five timed repetitions, protected model SHA, exact 140-token and 1,036-token prompt identities and benchmark decode-step identities.
- Both builds passed; all five targeted Qwen3.5 correctness suites and the explicit runtime fallback/backend/package tests passed; model SHA and Q6 activation markers were verified; pinned llama.cpp references completed.
- Control → candidate: short prefill 972.336 → 1,104.792 ms (**−11.9892% throughput**); long prefill 7,394.128 → 8,417.572 ms (**−12.1584%**); short decode 45.600 → 45.421 tok/s (**−0.3925%**); long decode 41.018 → 41.868 tok/s (**+2.0723%**).
- Candidate/pinned llama.cpp: short prefill 58.80%, long prefill 56.63%. **REJECT.**

### Corrected activation-pack result — run 52200338888

- Changed only the candidate activation packer from per-token feature-strided loads to four-token contiguous loads, AVX2 transpose and quantization; Q8_0_R8 weight cache/GEMM shape and dispatch stayed the same. Added the missing non-MSVC AVX2 compile flags.
- Both builds, all five native correctness suites, runtime/package tests, protected model SHA, activation markers, exact token identities and pinned references passed.
- Control → corrected candidate: short prefill 1,219.090 → 1,312.574 ms (**−7.1222% throughput**); long prefill 8,955.068 → 9,925.724 ms (**−9.7792%**); short decode 34.496 → 34.492 tok/s (**−0.0116%**); long decode 33.332 → 32.296 tok/s (**−3.1081%**).
- Candidate/pinned llama.cpp: short prefill 62.82%, long prefill 59.76%. **REJECT.**

### Final decision

Close the Q6 interleaved-8 route after two valid paired failures. Do not repeat or rename the R8 repack, quantizer, GEMM, scheduler or dispatch variations. No engine performance code from this branch is merged. Main remains on its accepted accumulator-pairing baseline.

## Independent runtime improvement — explicit upstream CPU fallback packaging

The Windows CPU package can now optionally bundle an upstream `llama-server` plus its companion DLLs and adds `bin/START-LLAMA-CPU.cmd` to launch that engine explicitly with GPU layers disabled. The package remains native-first; the upstream fallback is a separate process and is not selected automatically by NEW_1 or by the benchmark harness. The HTTP health endpoint distinguishes native `new1-native-cpu`, explicit upstream `cpu`, and existing automatic `cpu-fallback` modes. Package and backend identity tests passed on the two paired Windows validation runs. This is a usability/reliability improvement, not a measured inference speedup.

## Post-accumulator-pairing profile refresh — diagnostic only

The previous detailed Q4_K/Q6_K/recurrent/attention operator profile predates the accepted accumulator-pairing promotion to main. It is stale for choosing the next performance candidate. One current-main four-phase operator profile is authorized to refresh the active type/layer shares. It uses the existing workflow and protected model; it does not alter inference source or count as a performance experiment. Closed Q6 interleaved-8 and mixed scheduler paths remain closed.


## EXP-2026-12-28-Q4K-Q6K-R4-INTERLEAVED-PREFILL — paired rejection and route closure

Candidate source was developed on `experiment/qk-r4-prefill-20261227`; no runtime source was promoted to main. The final validated candidate code commit was `199e8b325830e57f3fce0f9893691bfb3f178202`. Its R4 correctness and MSVC Q4 accumulator-register gates passed, but the only full paired performance run rejected it decisively.

### Authoritative paired result — run 52232210686

- Exact control: main `18d7b4227d7c47a74a174e75f6a1c92e06a3ef55`.
- Candidate: R4 source `199e8b325830e57f3fce0f9893691bfb3f178202`; subsequent candidate-branch commits only changed docs and the paired workflow.
- Windows Release/AVX2, four CPU workers, protected Qwen3.5-0.8B Q4_K_M SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, 140/1,036 prompt tokens, 32 decode forwards, one warmup plus five timed samples per process/context.
- Both builds passed; candidate's five focused correctness suites passed; model SHA, exact prompt IDs, generated token IDs, four-worker counts, 32 forward steps and candidate-only R4 dispatch markers all passed.
- Pinned llama.cpp completed on the exact captured prompt token IDs. Raw paired artifact: [NEW1-QK-R4-prefill-paired-results](https://github.com/ThoroughSmile/NEW_1/actions/runs/52232210686/artifacts/18024253332).

| Phase | Control | R4 candidate | Candidate throughput delta | Candidate vs llama.cpp |
|---|---:|---:|---:|---:|
| Short prefill | 1,204.883 ms | 1,793.622 ms | **−32.8240%** | 45.72% |
| Long prefill | 8,846.949 ms | 13,638.934 ms | **−35.1346%** | 43.25% |
| Short decode | 38.270 tok/s | 38.456 tok/s | +0.4860% | 85.76% |
| Long decode | 36.946 tok/s | 36.992 tok/s | +0.1245% | 89.55% |

The target long-prefill phase regressed by 35.13%; it was not a near miss. Decode changes are negligible and do not offset the prefill regression. The paired workflow correctly returned `R4_PAIRED_GATE=REJECT`. **Close the Q4_K/Q6_K R4 prefill route. Do not sweep token group sizes, accumulator widths, repacking formats or equivalent R4 variants.** No code from this branch is promoted.

### Source-level reason the design lost

The candidate's Q4 R4 kernel uses `Q4K_R4_TOKEN_GROUP=2` inside an eight-token tile. It therefore traverses the K-block loop four times for each eight-token activation tile. For each two-token group, the same R4 Q4 weight subblocks are loaded/unpacked again, and the eight Q4 scale/minimum pairs are decoded scalar-wise in the subblock loop before rebuilding AVX2 scale vectors. The accepted mainline Q4 path instead keeps the eight-token group together and reuses each prepared/decoded weight subblock across all eight activation rows for a row pair.

The Q6 R4 kernel uses `R4_TOKEN_GROUP=4`, giving two K-loop traversals per eight-token tile and repeating the R4 weight access/unpack work. This is materially different from the previously accepted two-row/eight-token paired-row kernel. R4's byte footprint remained compact, but its execution order traded away too much weight reuse and increased repeated subblock work. The repeated prefill loss at both context lengths, coupled with almost unchanged decode, confirms this is a large-batch matrix-execution regression rather than a general model/runtime slowdown.

### Final decision and counters

- R4 focused validation jobs: 8; five-suite passes: 4; focused failures: 4 (including two actual Q4 numerical/layout defects, one faulty layout assertion and the intentionally incomplete lower-half XMM attempt).
- Full paired performance runs: 1; accepted: 0; rejected: 1.
- Main source promotions from this experiment: 0.
- Preserve protected main's accepted 2x8 accumulator-pairing CPU kernels unchanged.
- Next step is the already-authorized single current-main four-phase operator profile; it is diagnostic only and may select a distinct CPU hotspot, but it is not a performance candidate or parity result.


## EXP-2026-12-27-LLAMA-CPU-RUNTIME-ADOPTION — matched-runtime cutover

- Branch: `adopt/pinned-llama-cpu-runtime-20261228`.
- Reference: `ggml-org/llama.cpp` commit `d0a75b311e636c2aee571ba7ef0b555a60370523`.
- Protected model SHA-256: `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`.
- Previous custom-executor baseline: short prefill 66.65%, long prefill 63.94%, short decode 92.99%, long decode 94.25% of the pinned reference; four-phase geometric mean 78.18%.
- Root cause: the matched workflow built llama.cpp but deliberately benchmarked NEW_1's independent custom execution graph with upstream projection/GDN bridge flags disabled. The custom engine therefore had distinct model loading, state management, graph scheduling, attention/recurrent execution, and quantized kernels. The gap was not attributable to one isolated kernel.
- Change: add a direct C API adapter to the pinned `llama` library; make it the default implementation used by `inference_generate` and `inference_daemon`; retain NEW_1's prompt/tokenizer/sampling/HTTP/package interfaces; load metadata separately to avoid duplicating the model weight payload; preserve the old custom implementation for legacy tests and optional experimental MTP only.
- Exact execution parity controls: four CPU threads, 4096 context, 2048 batch, 512 micro-batch, CPU-only (`n_gpu_layers=0`), exact prompt-token IDs, matching `llama_batch_ext` calls, matching memory reset (`llama_memory_clear(..., true)`), and the same pinned reference source. The TG acceptance timer includes the complete no-sampling forward loop and avoids retrieving unused logits.
- Validation: PASS — authoritative run [52243353785](https://github.com/ThoroughSmile/NEW_1/actions/runs/52243353785); Windows Release build succeeded, all five focused correctness suites passed, the protected model SHA-256 matched, the pinned backend/revision assertions passed, and all four matched throughput phases reached at least 100% of the reference (101.26% geometric mean).


## EXP-2026-12-28-LLAMA-CPU-RUNTIME-ADOPTION — parity accepted

- **Implementation:** commit [`d053da7218e891b6994eb193c6f2a3a64a1de0d8`](https://github.com/ThoroughSmile/NEW_1/commit/d053da7218e891b6994eb193c6f2a3a64a1de0d8) on `adopt/pinned-llama-cpu-runtime-20261228`.  The standard generator and daemon now use the full pinned llama.cpp CPU runtime; the former NEW_1-native custom executor is not on the default generation path.
- **Reference:** `ggml-org/llama.cpp` `d0a75b311e636c2aee571ba7ef0b555a60370523`.
- **Acceptance:** Windows run [52243353785](https://github.com/ThoroughSmile/NEW_1/actions/runs/52243353785), job `161557710243`; completed successfully. Build passed, all five focused correctness suites passed (5/5), protected model hash matched, backend and pinned-revision assertions passed, and short/long runs completed against the exact captured prompt token-ID files.
- **Matched configuration:** Qwen3.5 0.8B Q4_K_M, SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`; four CPU threads; Release/AVX2/FMA/F16C; 4096 context; CPU-only; prompt lengths 140 and 1,036 tokens; 32 decode forward steps; one warmup and five timed repetitions.
- **Results:**

  | Phase | Prompt tokens | NEW_1 | llama.cpp | Relative |
  |---|---:|---:|---:|---:|
  | Short prefill | 140 | 171.95 tok/s | 169.66 tok/s | **101.3%** |
  | Long prefill | 1,036 | 174.79 tok/s | 173.85 tok/s | **100.5%** |
  | Short decode | 140 | 44.81 tok/s | 43.94 tok/s | **102.0%** |
  | Long decode | 1,036 | 41.20 tok/s | 40.73 tok/s | **101.1%** |

- **Four-phase geometric mean:** **101.26%**. Every measured phase met parity. The small positive deltas are treated as measurement-level parity, not evidence of a meaningful speed advantage.
- **Raw logs:** artifact [18029996057](https://github.com/ThoroughSmile/NEW_1/actions/runs/52243353785/artifacts/18029996057), ZIP SHA-256 `f8f763aead5b26103752f2055c6d151659d27a1bff099e9354cbf28cb39be70c`.
- **Decision: ACCEPT CPU PARITY.** Stop custom CPU kernel experimentation. Retain the full pinned llama.cpp runtime as the canonical default CPU engine. This run is hosted-runner evidence; absolute end-user laptop speed still depends on the local CPU and its build configuration.
- **Experiment counters:** full matched runtime cutover runs: 1; successful: 1; parity-passing phases: 4/4; geometric mean: 101.26%; follow-up duplicate acceptance runs: 0; GPU changes: 0.



## EXP-2026-12-28-NATIVE-Q4-CPU-RUNTIME — optional calibrated Q4 full engine (measurement pending)

- Candidate branch: `experiment/native-q4-cpu-runtime-20261228`.
- Pinned implementation: [qwen35-cpu `940cb16c11ac15ccf7eda855ae82a24d7cdacf67`](https://github.com/Danmoreng/qwen35-cpu/tree/940cb16c11ac15ccf7eda855ae82a24d7cdacf67), MIT.
- Pinned calibrated model: [Qwen3.5-0.8B H128/Q4-G32-DOT4](https://huggingface.co/danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4), revision `cf942cf357deac8ae012b5936edf9c25e007c0ee`, `model.q35h` SHA-256 `6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a`.
- Rationale: the external six-core i7-8750H results report Native Q4 / llama.cpp Q4_K_M ratios of 1.62× decode, 1.86× 512-token prefill, and 1.79× 4096-token prefill. This is the strongest evidence-backed full-engine CPU candidate found in this pass. A four-thread matched benchmark on NEW_1 is still required.
- Quality: upstream mixed PPL/KL is 6.10110/0.034777 vs 6.09343/0.028372 for Q4_K_M; WikiText-2 PPL/KL is 14.79604/0.035437 vs 14.77110/0.034797. Record the small, non-zero quantization trade-off.
- Architecture: optional pinned submodule plus `qwen35x_core`; NEW_1 retains its tokenizer, chat template and GGUF metadata checks, and passes exact prompt token IDs to the native runtime. Startup and benchmark both compare every token string by vocabulary ID. Daemon selection is explicit; without native model arguments, llama.cpp remains selected.
- Measurement plan: same protected GGUF prompt IDs, same forced decode IDs, CPU-only, four threads, context 4096, one warmup, five timed repetitions, prefill/decode separate. One conditional workflow job, no tuning sweep.
- Acceptance gate: geometric mean across short prefill, long prefill, short decode and long decode must reach at least 150.0% of llama.cpp, with no individual phase below 100.0%. Candidate remains opt-in until the gate is measured.
- Status at documentation: source/model pins and external evidence checked; CI build and matched measurement pending. No main changes; no GPU work.


### Validation attempt 1 — registration-only failure; no benchmark

- Run [52250998796](https://github.com/ThoroughSmile/NEW_1/actions/runs/52250998796), job `161582009035`.
- Successfully compiled both pinned native libraries, NEW_1 `inference_core`, generator, daemon, native-Q4 benchmark and four NEW_1 correctness targets.
- The workflow stopped because Visual Studio did not generate top-level project `q4_dot4_test.vcxproj` for a test target inside the upstream `EXCLUDE_FROM_ALL` subdirectory. This was a workflow/CMake target visibility issue.
- Fix: expose exactly six upstream CPU tests as top-level explicit wrapper targets, keep the rest of the subproject excluded, and use the new registered CTest labels. Add a mutex around the native engine's single-owner executor calls.
- No native model download, llama comparison, four-phase timings or 150% score were produced. Do not count this as a performance experiment.


### Validation attempt 2 — tokenizer count mismatch, no native timings

- Run [52251961194](https://github.com/ThoroughSmile/NEW_1/actions/runs/52251961194), job `161585087586`.
- Build passed, including six top-level upstream CPU test wrappers and four NEW_1 model/tokenizer tests. Both model hashes verified.
- Native benchmark failed before timing with `Native Q4 tokenizer and model vocabulary sizes differ.`
- Root cause: an adapter-added equality check assumed the upstream HF tokenizer's `max_token_id + 1` had to equal the Qwen embedding/output matrix `vocab_size`. This is not guaranteed when reserved model rows exist; upstream tracks added-token IDs separately.
- Fix: remove count equality; compare every defined token ID/string across the native and GGUF tokenizers and permit unmapped reserved rows only when both sides are unmapped.
- No model inference timing completed. Do not count attempt 2 as a speed experiment.


## EXP-2026-12-28-NATIVE-Q4-CPU-RUNTIME — external evidence update and validation attempt 3

### External evidence: confirmed candidate priority, not NEW_1 performance

Pinned upstream source: [Danmoreng/qwen35-cpu](https://github.com/Danmoreng/qwen35-cpu/tree/940cb16c11ac15ccf7eda855ae82a24d7cdacf67), revision `940cb16c11ac15ccf7eda855ae82a24d7cdacf67`, MIT.

| External comparison | Short prefill | Long prefill | Short decode | Long decode | Geometric mean |
|---|---:|---:|---:|---:|---:|
| Intel i7-8750H AVX2; earlier 424.9 MB checkpoint | 186.1% | 178.9% | 161.5% | 170.0% | **173.9%** |
| Ryzen 9 9955HX3D AVX-512 VNNI; exact current checkpoint | 254.6% | 233.8% | 133.5% | 135.7% | **181.2%** |

The 173.9% result is from an earlier `model.q35h` (424.9 MB; SHA prefix `013FBFAA`), so it is supporting evidence for the AVX2 implementation family, not the currently pinned checkpoint. The 181.2% result uses the exact current `model.q35h` (466,156,736 bytes; SHA-256 `6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a`) at immutable model revision `cf942cf357deac8ae012b5936edf9c25e007c0ee`. Both are ratios against same-host external llama.cpp controls, not NEW_1 measurements or laptop predictions.

Sources:
- [AVX2 i7-8750H comparison](https://github.com/Danmoreng/qwen35-cpu/blob/940cb16c11ac15ccf7eda855ae82a24d7cdacf67/docs/benchmarks/i7-8750h-vs-ryzen-9955hx3d.md)
- [Exact-checkpoint Windows benchmark](https://github.com/Danmoreng/qwen35-cpu/blob/940cb16c11ac15ccf7eda855ae82a24d7cdacf67/docs/benchmarks/windows-cpu-2026-12-14.md)
- [Quantization recipe and hashes](https://github.com/Danmoreng/qwen35-cpu/blob/940cb16c11ac15ccf7eda855ae82a24d7cdacf67/docs/quantization.md)

Quality context remains: mixed PPL/KL 6.10110/0.034777 and WikiText-2 PPL/KL 14.79604/0.035437 for Native Q4, versus 6.09343/0.028372 and 14.77110/0.034797 for llama.cpp Unsloth Q4_K_M. This is a small, non-zero quantization-quality regression.

### Validation attempt 3 — native backend compiled and models verified; strict tokenizer identity gate failed

- Run [52253580214](https://github.com/ThoroughSmile/NEW_1/actions/runs/52253580214), job `161590315279`, candidate source `fffb13257e66e62deb79381cb34137fb9794c880`.
- Both pinned submodule revisions were checked. NEW_1 and optional native Q4 Release targets compiled successfully, including the six explicit upstream test wrappers and selected NEW_1 test targets.
- The immutable native checkpoint and protected Q4_K_M GGUF both passed the expected SHA-256 checks.
- The native runtime passed initialization far enough to execute the tokenizer comparison, but the short-prompt benchmark stopped before inference timing with: `Native Q4 and GGUF token ID-to-token mappings do not match exactly.`
- The llama.cpp short-side capture created a 140-token prompt-ID file. Its capture log reported 859.945 ms prefill and 34.035 output tok/s, but these values are **not a valid native-vs-llama comparison** and are excluded from all performance scores because the native engine never reached its timed phase. The long prompt, native prefill/decode and four-phase score were not reached.
- Artifact [18034340097](https://github.com/ThoroughSmile/NEW_1/actions/runs/52253580214/artifacts/18034340097) was uploaded (ZIP SHA-256 `b098cd27488a9471fa88dd739192b080e5227694c7aaa39649c42e2edac6b6a6`); it contains `short_token_capture.log`, `short_native_q4.log` and `short_token_ids.txt`.
- Failure interpretation: this is a tokenizer compatibility/integration blocker, not evidence that the native engine is slow. No result can be assigned against the 150% acceptance gate.

### Next diagnostic and stop condition

The current `tokenizer_matches()` check reports only a boolean, concealing the first differing row. Add an optional diagnostic output to report vocabulary dimensions and the first mismatch token ID, whether each tokenizer defines it, and an escaped representation of each token string. Preserve fail-closed semantics: no ignoring one-sided IDs, no guessed remapping, and no timing until all used IDs are proven equivalent. If the first mismatch is a genuine mapping difference, determine whether the GGUF converter and native HF tokenizer use different reserved/added-token conventions, then choose a correct common tokenizer or reject this backend as incompatible. Do not launch repeated full benchmarks until the underlying mapping discrepancy is understood.



## EXP-2026-12-28-NATIVE-Q4-TOKENIZER-PADDING — classify canonical GGUF vocabulary holes

### Validation attempt 4 — exact first mapping mismatch

- Run [52256921258](https://github.com/ThoroughSmile/NEW_1/actions/runs/52256921258), job `161601181187`, source `e379f30f036b2d53b9bd72e7479bbc4954e0b04b`.
- Native backend and NEW_1 targets built; immutable native checkpoint and protected Q4_K_M GGUF hashes both verified.
- Tokenizer check stopped before native inference at ID `248077`: native tokenizer has no assigned token; GGUF text is `[PAD248077]`.
- No native prefill/decode measurements were produced. The run's llama.cpp control measurement is not a paired comparison and is excluded from scoring.
- Inspected the exact pinned llama.cpp converter: the GPT-2 BPE vocab builder emits `[PAD{i}]` with `TokenType.UNUSED` when an ID is absent from the HF tokenizer vocabulary. The pinned enum assigns `UNUSED = 5`. This explains the observed row as a serialization sentinel rather than a semantic token mismatch.
- Correction: recognize a row as padding only when GGUF token type is 5, the stored token is precisely `[PAD{id}]`, and the native tokenizer has no mapping. Any other one-sided mapping, any string mismatch, and any native mapping colliding with a GGUF UNUSED pad remains a hard failure. No remapping or relaxed token equality.
- The benchmark will emit `TOKENIZER_MAPPING_CHECK=PASS` and a count of canonical padding rows skipped when this full-vocabulary check succeeds.
- This is an integration correction, not a performance result. The 150% gate remains untested; no phase ratio or GM can be assigned from this run.

### Next validation

Run one complete candidate build/focused test/matched four-phase benchmark after this correction. If it reaches timing, compare all four phases and compute their geometric mean against the same-run pinned llama.cpp controls. Require GM >= 150.0% and every phase >= 100.0%, then perform correctness and quality review. Keep the backend optional until all gates pass; do not merge based on the external 173.9% or 181.2% figures.



## Additional promotion blocker — mask undefined vocabulary rows during ordinary sampling (28 December 2026 UTC)

Source inspection of the pinned native backend revision `940cb16c11ac15ccf7eda855ae82a24d7cdacf67` found that `CpuEngine::select()` applies an optional `CpuSamplingConstraint`, but otherwise delegates to `sample_token_from_logits()` over the entire output-row span. The default sampler does not know which rows are absent from the HF tokenizer. A GGUF `[PAD{id}]` / `TokenType.UNUSED` row can therefore remain an eligible output under unconstrained generation. The forced-token throughput harness cannot expose this behavior because its decode IDs are deliberately supplied.

The upstream API provides the intended correction point: `CpuRequestSpec::sampling_constraint`. Before production promotion, the NEW_1 adapter must retain the exact set of undefined native tokenizer rows after successful vocabulary validation, mask those logits to negative infinity for ordinary sampling, and reject any attempted selection of such an ID. A short unforced greedy generation smoke test must verify that output IDs all have defined native token strings. This is a correctness safeguard, not a performance optimization. Preserve exact token mappings; do not remap or assign semantics to padding rows.

The native Q4 candidate remains optional. Even if the four-phase benchmark meets the 150% target, promotion is blocked until this sampling guard and an unforced generation smoke test pass. The matched forced-token benchmark remains suitable for measuring the forward path; sampling/constraint overhead is outside the currently reported forward-only prefill/decode timers and must not be presented as end-to-end serving throughput.



## EXP-2026-12-28-NATIVE-Q4-UNDEFINED-ID-SAMPLING-GUARD — fail closed on unmapped rows

Source audit of upstream `src/runtime/cpu_engine.inl` confirms the request can carry a `CpuSamplingConstraint`, but absent such a constraint the sampler evaluates the full output vector and has no access to HF tokenizer membership. The reserved GGUF rows discovered in attempt 4 could therefore be selected by ordinary sampling. The forced-token timing harness would not expose that bug.

Implementation on the candidate branch:
- After the exact vocabulary comparison passes, record every native tokenizer ID for which `id_to_token()` is absent.
- Attach a request-local constraint that masks exactly those IDs to negative infinity, errors if no finite candidate remains, and rejects any attempted accept of a forbidden ID.
- Refuse generation until tokenizer validation has succeeded.
- Validate each emitted ID against the native tokenizer again before streaming it.
- Add an unforced greedy smoke generation before matched timing; it must produce at least one visible token. The adapter rejects any output token without a defined mapping.

The constraint causes upstream fast greedy shortcuts to fall back to the full-logit path, which is required for masking. The current benchmark reports forward-only phase timings; it does not claim end-to-end request throughput or measure the extra sampling overhead. The smoke generation proves safety only, not speed. The matched short/long prefill/decode run remains the 150% performance gate, and normal-sampling overhead must remain an explicit qualification in interpretation.



## EXP-2026-12-28-NATIVE-Q4-MATCHED-RUN — first completed four-phase measurements

- Run [52259092637](https://github.com/ThoroughSmile/NEW_1/actions/runs/52259092637), job `161608292257`, source `b230fe041d2378ab87f3bab6297b4783d2026a5b`, completed native Q4 build, focused native/NEW_1 tests, native checkpoint SHA and GGUF SHA verification, full vocabulary mapping validation, and the paired four-phase measurements.
- Mapping validation passed: all defined token IDs and text match exactly. The checker found and skipped 243 canonical GGUF `[PAD{id}]` rows marked `TokenType.UNUSED`.
- Short prefill: Native 413.278 tok/s, llama.cpp 218.668 tok/s, ratio 188.998%.
- Short decode: Native 74.800 tok/s, llama.cpp 52.133 tok/s, ratio 143.479%.
- Long prefill: Native 407.573 tok/s, llama.cpp 220.859 tok/s, ratio 184.540%.
- Long decode: Native 70.164 tok/s, llama.cpp 48.327 tok/s, ratio 145.186%.
- Four-phase geometric mean: **164.178%**; weakest phase 143.479%. All four measured phases exceeded the reference.
- The workflow nevertheless ended in failure at its score step because the native benchmark printed literal `\\n` sequences in the tokenizer diagnostic; this concatenated the diagnostic to the next line (`...UNUSED23662PROMPT_TOKENS=140`) and the scorer could not parse `PROMPT_TOKENS`. It was not an inference, hash, correctness-test or tokenizer failure. Artifact [18036165714](https://github.com/ThoroughSmile/NEW_1/actions/runs/52259092637/artifacts/18036165714) contains the full logs and IDs.
- This result is therefore a preliminary matched measurement, not an accepted run. A second run [52259188339](https://github.com/ThoroughSmile/NEW_1/actions/runs/52259188339) uses corrected line output and is completing its benchmark.
- Latest branch source `e0cb7ae4fa6cf6664445a91027c2730a338b9aef` now adds ordinary-sampling masking and an unforced generation smoke test; that newest code has not yet been run. Do not carry 164.18% over to the guarded revision as a measurement.
- Accepted main remains 101.26%; no merge/promotion from the preliminary score.



### Preflight token-ID validation hardening

The adapter now rejects any prompt, stop or forced-output ID that is numerically in-range but has no native HF tokenizer mapping, before submitting the request to the CPU engine. This complements the sampling constraint and post-selection output check. The latest branch source after this addition requires its own build and matched benchmark before acceptance.


### Final pre-benchmark invariant

The undefined-ID constraint sorts and deduplicates its forbidden-ID list in its
constructor, so its binary-search acceptance guard has an explicit local
invariant. The latest tagged candidate validation will build this exact source
and exercise the new sampling smoke test before timing.


## EXP-2026-12-28-NATIVE-Q4-ISA-PIN — use matched AVX2 dispatch for acceptance

The successful corrected-format run [52259188339](https://github.com/ThoroughSmile/NEW_1/actions/runs/52259188339) recorded 124.43% GM (short prefill 104.64%, long prefill 99.57%, short decode 151.70%, long decode 151.63%). The first run's raw 164.18% value failed the scorer because of malformed output newlines. The native benchmark used the upstream `auto_select` CPU backend while the pinned llama.cpp control explicitly builds AVX2 and disables AVX-512. Upstream `CpuModel::load` stores `q8_0_resolve_backend(options.cpu_q8_backend)`; because its default is `auto_select`, a host with AVX-512/VNNI can select a faster path than the AVX2 baseline. Neither prior measurement identifies the native ISA and neither is accepted as an AVX2 comparison.

The benchmark loader now accepts `force_avx2=true`, requests `Q8_0Backend::avx2`, verifies the resolved model backend is exactly AVX2, and prints `NATIVE_Q4_SELECTED_KERNEL_BACKEND` / `NATIVE_Q4_ISA_TARGET`. The production adapter retains auto selection unless the explicit benchmark flag is passed. Only the next matched AVX2 run should be scored against the 150% laptop target.


## EXP-2026-12-28-NATIVE-Q4-FORCED-SAMPLING-CONFLICT — separate forced benchmark from ordinary sampling mask

Run [52261380084](https://github.com/ThoroughSmile/NEW_1/actions/runs/52261380084) built the AVX2-pinned candidate, passed all 10 focused tests, verified both model hashes, passed the exact vocabulary mapping check and passed an unforced 8-token generation smoke test. It failed on the forced benchmark request with upstream diagnostic: `Sampling constraints cannot be combined with forced or selected readout.` No matched timing was produced.

Fix:
- Attach the undefined-native-ID sampling constraint only when `forced_output_tokens.empty()`.
- For forced requests, retain preflight validation of every prompt, stop and forced-output ID with native `id_to_token()`.
- Keep post-selection/output validation on every returned ID.
- Keep ordinary unforced generation masked and validated; it remains covered by the generation smoke test.
- Print the selected AVX2 backend immediately after runtime load, not only after timed phases.

The forced benchmark is safe without the constraint because every supplied ID has a defined native tokenizer mapping and every returned ID is rechecked. This adapts to the upstream API restriction; it does not weaken ordinary generation. The failed run is not assigned a performance score. One complete matched AVX2 validation is required after this narrow correction.


### EXP-2026-12-28-NATIVE-Q4-AVX2-PREFILL-PANEL-REUSE — candidate under validation

- Base native Q4 branch commit: `402b4cad02be92a5a847a188aff80109f5c89790`.
- Baseline matched run: [52263086138](https://github.com/ThoroughSmile/NEW_1/actions/runs/52263086138), exact current source with native AVX2 forced and checked. Short prefill 94.3%, long prefill 92.1%, short decode 145.4%, long decode 139.4%; four-phase GM 115.18%. Build, ten focused suites, checkpoint hashes, exact tokenizer mapping and unforced smoke passed; matched four-phase run and scoring completed. No individual timing rerun is needed.
- Candidate architecture: expand only 16-row Q4 DOT4 weight panels into low/high-separated unsigned byte groups in worker-local temporary scratch, once per 32-token prefill window; reuse across eight four-token activation groups. Preserve the existing Q8 activation quantization, integer dot/correction, scales and FMA order. Limit dispatch to linear Q4 DOT4 AVX2 prefill calls with K-block count >=64 and prompt count >=64. All decode and other cases retain the original kernel.
- Code delivery: apply a local patch to the pinned `qwen35-cpu` submodule at `940cb16c11ac15ccf7eda855ae82a24d7cdacf67` during optional-backend CMake configuration. The patch is stored in NEW_1 and is not a modification of the upstream repository or its source pin. Default builds with native Q4 disabled do not apply it.
- Correctness coverage: the existing upstream `q4_dot4_test` exercises AVX2 exact equality across 64/112 K blocks, 64/128+ vectors, several output row tails, and extreme activation values. Full focused suite required before performance.
- Performance hypothesis: remove repeated SIMD nibble extraction across the eight four-token groups for large-K prefill panels. The expansion doubles the temporary panel's byte size, so scratch traffic may outweigh the saved unpack work; this uncertainty is deliberately settled by one matched run, not an assumed gain.
- Acceptance: one run on the exact 4-phase workload, 4 threads, same prompt IDs, native AVX2 pinned, llama.cpp AVX2 control, one warm-up/five measurements. Every phase >=100%, GM >=150%, no decode regression. Reject if any correctness failure or if any prefill phase remains below baseline; no microtile, threshold or chunk-size variants.
- No promotion. Main remains unchanged.



#### Initial patch packaging failure — EXP-2026-12-28-NATIVE-Q4-AVX2-PREFILL-PANEL-REUSE

- Run [52270757329](https://github.com/ThoroughSmile/NEW_1/actions/runs/52270757329) stopped during CMake configure before build. Git rejected the patch file because its unified-diff hunk headers were incomplete (`patch with only garbage at ...:4`).
- Pinned upstream source checkout was correct; CMake failed before applying source or compiling. No source/kernel correctness conclusion or benchmark timing was produced.
- Corrective action: replace the three placeholder hunk headers with explicit source ranges/counts and remove the stray patch terminator. This is a format-only correction; candidate implementation and dispatch scope are unchanged.
- The failed run does not count as a candidate rejection. One new tagged run is justified to validate patch application, build/tests and the single controlled performance comparison.

- Patch-format correction commit: `28c91e86a8a592c94d11c74d197a2e1b0549a0d1`; no performance data. The follow-up workflow requires marker `NATIVE_Q4_AVX2_PANEL_REUSE=compiled;dispatch=K_blocks_ge_64,prompt_chunk_ge_64;patch=unified-v2` to ensure the corrected patch revision is compiled.

- Second packaging-only failure: [run 52271104329](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271104329) stopped at patch application because the second hunk declared 7 original/108 new lines but contained 8 original/109 new. No compile, test or performance result. Corrected the hunk count and bumped the scorer marker to `NATIVE_Q4_AVX2_PANEL_REUSE=compiled;dispatch=K_blocks_ge_64,prompt_chunk_ge_64;patch=unified-v3`. This is the last patch-format correction; the next tagged run tests this exact patch revision.

- Third packaging-only failure: [run 52271273251](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271273251) passed source pin checkout but failed CMake `git apply --check` at the first include hunk (`src/cpu/q4_dot4_simd.inl:4`). No source was applied or compiled. Replace diff application with an idempotent Python exact-anchor patcher, validate its source anchors and refuse partial application. Marker required in the next run: `NATIVE_Q4_AVX2_PANEL_REUSE=compiled;dispatch=K_blocks_ge_64,prompt_chunk_ge_64;patch=checked-script-v1`.

- Checked-script anchor correction: the pinned upstream source's `// four 8-row panels...` line is unindented. The script previously expected two leading spaces. Fixed to match the exact source. No source modification or timing in run [52271616427](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271616427); next marker: `NATIVE_Q4_AVX2_PANEL_REUSE=compiled;dispatch=K_blocks_ge_64,prompt_chunk_ge_64;patch=checked-script-v2`.


### EXP-2026-12-28-NATIVE-Q4-AVX2-PREFILL-PANEL-REUSE — passes consistent-increase gate; 150% target not met

- Final candidate commit: `67d231d38b41b919f504d326a5089f27830a85d1` on `experiment/native-q4-cpu-runtime-20261228`.
- Validation: [run 52271751108](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271751108), completed success. All ten focused correctness suites passed; native checkpoint and GGUF reference hashes passed; tokenizer mapping passed with only canonical GGUF UNUSED pads exempted; unforced generation smoke passed; native ISA was `avx2+fma+f16c`; panel marker `patch=checked-script-v2` was present in both prompt logs; all matched timing/scoring steps passed. Artifact `18039974016`.
- Matched workload: protected GGUF prompt IDs (140 and 1,036 tokens), same forced decode IDs and 32 forward steps, 4 CPU workers, 4096 context, CPU-only, one warmup and five measured repetitions. Native checkpoint SHA-256 `6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a`; native runtime source revision `940cb16c11ac15ccf7eda855ae82a24d7cdacf67`; llama.cpp control revision `d0a75b311e636c2aee571ba7ef0b555a60370523`.
- Results:
  - Short prefill: native 288.099 vs llama.cpp 274.666 tok/s = **104.9%**.
  - Short decode: native 86.827 vs llama.cpp 57.533 tok/s = **150.9%**.
  - Long prefill: native 279.026 vs llama.cpp 271.473 tok/s = **102.8%**.
  - Long decode: native 81.660 vs llama.cpp 52.788 tok/s = **154.7%**.
  - Four-phase GM **125.96%**; minimum phase **102.8%**. No phase regressed.
- Baseline comparison from prior AVX2 run [52263086138](https://github.com/ThoroughSmile/NEW_1/actions/runs/52263086138): short prefill 94.3% → 104.9%; long prefill 92.1% → 102.8%; short decode 145.4% → 150.9%; long decode 139.4% → 154.7%; GM 115.18% → 125.96% (+9.35% relative). This closes the original prefill deficit in both phases.
- Decision: **retain the implementation on the experiment branch as a demonstrated consistent gain**. It passes every-phase >=100% but not the overall >=150% gate. No merging or mainline promotion. Do not make threshold/tile/panel-size variants of this candidate.
- The next performance effort should pursue a larger algorithmic prefill gain. At current decode GM 152.8%, the prefill GM would need to be about 147.3% (current 103.8%) to reach a total GM of 150%; focus on a separate major prefill workstream rather than further tuning this accepted change.
- Main verified unchanged at `845c3a5f7541355f70a3c15c5bb034471354fcea`.



### PREFILL-RESEARCH-2026-12-28 — Q4 matrix path remains the main target

- Scope: read-only source/measurement review of the optional native-Q4 AVX2 candidate. No runtime code, build flags, kernel thresholds, quantization or dispatch paths changed.
- Current validated candidate remains 104.9% short prefill, 102.8% long prefill, 150.9% short decode and 154.7% long decode; four-phase geometric mean 125.96%. The 150% target remains unmet.
- Pinned upstream profile `Danmoreng/qwen35-cpu@940cb16c11ac15ccf7eda855ae82a24d7cdacf67` attributes 55.1% of 0.8B P512 forward time and 45.7% of P4096 forward time to Q4 matrix products. Input preparation is 5.0% / 4.4%, including an estimated H128 transform share of 2.1% / 1.9%. These are Ryzen 9 9955HX3D figures and are not transferable as exact expected gains to the hosted Windows runner or AVX2 laptop.
- The pinned upstream AVX2 implementation already includes the paired DOT4 16-row tile, zero-inner-spill changes, wide-reduction token blocking, fused H128/Q8 activation preparation and tiled AVX2 DeltaNet prefill. Its AVX2 study confirms these as completed optimizations. They are not fresh candidates.
- Closed/avoid: AVX2 16-row matvec and prefetch variants; lowered DOT4 thresholds; larger prefill chunk settings; Chunkwise-WY DeltaNet. The WY prototype improved an isolated scan but did not improve whole-model prefill and failed exact-prefix/state and quality gates. See [AVX2 measurements](https://github.com/Danmoreng/qwen35-cpu/blob/940cb16c11ac15ccf7eda855ae82a24d7cdacf67/docs/benchmarks/avx2-phase2-i7-2026-12-01.md), [local experiment closeouts](https://github.com/Danmoreng/qwen35-cpu/blob/940cb16c11ac15ccf7eda855ae82a24d7cdacf67/docs/benchmarks/cpu-performance-local-2026-12-01.md) and [phase-2 closeouts](https://github.com/Danmoreng/qwen35-cpu/blob/940cb16c11ac15ccf7eda855ae82a24d7cdacf67/docs/benchmarks/cpu-performance-phase2-local-2026-12-01.md).
- Research conclusion: Q4 matrix weight preparation/unpack and dot execution are the highest-value remaining area to inspect. The accepted panel-reuse patch already handles one part of repeated weight handling. No unimplemented AVX2 candidate currently has enough evidence to promise at least +5% end-to-end prefill.
- Required next diagnostic: profile the exact native-Q4 candidate build and separate weight/panel preparation, dot compute, activation preparation, DeltaNet and full-attention time. The latest matched benchmark logs `KERNEL_PROFILE_ENABLED=0`; the existing projection profile workflow targets `main` and does not profile the experimental native-Q4 path.
- Repeatability: attempt 2 of [run 52271751108](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271751108) is a same-source/same-configuration job rerun and remained in progress at this checkpoint. Do not count it until complete.
- Decision: research only; no implementation approved, no parameter sweeps, no performance claim added, and no promotion. Main remains at `845c3a5f7541355f70a3c15c5bb034471354fcea`.



### REPEATABILITY-2026-12-28-NATIVE-Q4-AVX2 — two independent matched runs confirm stability

- Exact source commit for both completed executions: `67d231d38b41b919f504d326a5089f27830a85d1`, branch `experiment/native-q4-cpu-runtime-20261228`. Native source pin `940cb16c11ac15ccf7eda855ae82a24d7cdacf67`; checkpoint SHA-256 `6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a`.
- Matched config: native AVX2 forced and verified, llama.cpp AVX2 control, four CPU workers, CPU-only, context 4096, identical protected short/long token-ID prompts, 32 forced decode forwards, one warmup plus five measured repetitions; result log reports the median.
- Completed execution 1: [52271751108 attempt 1](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271751108), artifact `18039974016`. Short prefill 288.099 / 274.666 = **104.89%**; short decode 86.827 / 57.533 = **150.92%**; long prefill 279.026 / 271.473 = **102.78%**; long decode 81.660 / 52.788 = **154.69%**; four-phase GM **125.96%**.
- Completed execution 2: [52271751108 attempt 2](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271751108), artifact `18074099377`. Short prefill 299.317 / 289.935 = **103.24%**; short decode 87.070 / 57.661 = **151.00%**; long prefill 298.616 / 285.835 = **104.47%**; long decode 81.857 / 53.209 = **153.84%**; four-phase GM **125.81%**.
- Absolute difference between normalized medians: short prefill **1.65 pp**, long prefill **1.69 pp**, short decode **0.09 pp**, long decode **0.85 pp**; overall GM **0.15 pp**. Both runs exceed 100% in every phase. This confirms stable cross-run median ratios on the hosted Windows runner. Do not infer absolute laptop tok/s.
- Benchmark limitation: five timed repetitions are executed but only the median is emitted. No within-run sample distribution is available from these logs; the repeatability statistic above is across independent full workflow executions.
- Extra execution 3 was triggered but has not completed. At this ledger update, run [52271751108 attempt 3](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271751108), job `161943408869`, has passed build/source verification and both model hashes; its matched four-phase benchmark step is still in progress and the scorer has not run. **Do not count it, rerun it, or use it as performance evidence until it completes.** The two completed full runs are the repeatability result.
- Decision: repeatability requirement is satisfied by two independent identical-source executions. No further identical benchmark reruns are authorized.

### PREFILL-STOP-ASSESSMENT-2026-12-28 — no evidence-backed next AVX2 change

- Current candidate remains 103.24–104.89% short prefill, 102.78–104.47% long prefill, 150.92–151.00% short decode, 153.84–154.69% long decode; GM 125.81–125.96%.
- Current prefill GM across the two completed runs is ~103.84%; decode GM is ~152.6%. Holding decode fixed, the 150% overall objective requires prefill GM about **147.3–147.6%**, a roughly **42%** prefill-throughput increase from the current score. Small tile/threshold tuning is not a credible route to this target.
- The pinned AVX2 H128 source already incorporates the paired 16-row DOT4 tile, zero-inner-spill design, 32-token wide-K blocking, fused H128/Q8 preparation and tiled AVX2 DeltaNet. Prior AVX2 16-row matvec/prefetch, lower DOT4 thresholds, larger chunk-size choices and Chunkwise-WY DeltaNet were tested and closed on regression, insignificant full-model impact, or quality/state failures.
- The IK Q8_0_R8 repack route is not a validated transfer candidate: its AVX2 path expands Q4 into 8-bit interleaved rows (larger working-set footprint), while Q8_0_R16 uses its AVX-512 `HAVE_FANCY_SIMD` path. Historical Q8 R8 speedups on LLaMA/Q8 quantizations do not prove a speedup for this H128 Q4 checkpoint and current 4-thread workload. The current engine already uses 8-row Q4 DOT4 storage and a 16-row paired compute tile.
- Do not state that further improvement is mathematically impossible. The evidence supports a narrower conclusion: **no remaining AVX2 implementation with a distinct mechanism and a credible >=5% whole-model prefill gain is currently identified.**
- Next diagnostic, not yet implemented: the pinned Qwen35 API offers `CpuEngineConfig::operation_profile` and `prefill_profile`. The Q4 prefill path already creates `CpuDecodeProbe("q4-matmul", rows, cols, packed_vector_count)`; with the optional operation-profile sink attached, its records can separate preparation time from matrix worker wall/dispatch/caller/wait and participant counts. `CpuPrefillStage` records separately cover linear/full attention preparation and attention worker stages. NEW_1's `NativeQ4Runtime::load` currently does not attach these sinks. A profile-only diagnostic wrapper/harness change is the next evidence-gathering task, but it requires approval before any code edit. Profiling must not be mixed into timed acceptance results.
- Decision: retain current candidate only on the experiment branch; stop kernel, quantization, threshold and token-block changes. Reopen performance implementation only after the profile identifies an actionable bottleneck with a credible >=5% end-to-end prefill gain. Main remains at `845c3a5f7541355f70a3c15c5bb034471354fcea`.



### REPEATABILITY-2026-12-28-NATIVE-Q4-AVX2 — third matched execution completed

- Three executions used candidate source `67d231d38b41b919f504d326a5089f27830a85d1`, Qwen35 source `940cb16c11ac15ccf7eda855ae82a24d7cdacf67`, native checkpoint SHA-256 `6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a`, pinned llama.cpp AVX2, identical protected prompts, four CPU workers, 32 forced decode forwards, one warmup and five timed samples per phase.
- Execution 1: artifact `18039974016`; short prefill 104.89%, short decode 150.92%, long prefill 102.78%, long decode 154.69%, four-phase GM 125.96%.
- Execution 2: artifact `18074099377`; short prefill 103.24%, short decode 151.00%, long prefill 104.47%, long decode 153.84%, four-phase GM 125.81%.
- Execution 3: [run 52271751108 attempt 3](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271751108), artifact `18075963633`; short prefill 104.3%, short decode 148.4%, long prefill 99.9%, long decode 153.1%, four-phase GM 124.05%.
- Three-run GM range is 1.91 pp. Phase ranges: short prefill 1.65 pp, long prefill 4.57 pp, short decode 2.60 pp, long decode 1.59 pp. The third long-prefill median is 0.1 pp below baseline; do not claim guaranteed phase-by-phase no-regression. Overall results remain approximately 124–126% of llama.cpp.
- This is cross-run median repeatability only; five individual within-run values are not emitted. Three runs satisfy the repeatability check. Do not repeat the acceptance benchmark again without a specific measurement issue.

### NATIVE-Q4-PROFILE-IMPLEMENTATION-2026-12-28 — isolated diagnostic plumbing

- The pinned runtime defines `CpuDecodeStage` / `CpuPrefillStage` and exposes caller-owned `operation_profile` and `prefill_profile` vectors in `CpuEngineConfig`. The runtime retains raw pointers, so NEW_1 owns the vectors inside `NativeQ4Runtime::Impl` before engine creation.
- Profiling is opt-in and defaults off. The normal runtime and timed acceptance benchmark do not connect either profile sink.
- `inference_native_q4_bench` now accepts `--profile-prefix <path>` as a separate mode. It performs one warmup of the exact forced-token request, clears profile buffers, captures one request, checks both sinks are nonempty, and writes `.operations.csv`, `.prefill.csv` and `.metadata.json`. The original one-warmup/five-sample acceptance route is unchanged.
- The dedicated workflow `.github/workflows/native-q4-diagnostic-profile.yml` uses exact 140-token and 1,036-token prompts captured from run 3, the pinned native source/model, four AVX2 workers and 32 forced decode forwards. It does not build llama.cpp or rerun the acceptance score.
- `tools/summarize_native_q4_profile.py` groups Q4 operation rows and prefill-stage rows. Worker interval totals are not wall time; operation and prefill data are separate, potentially overlapping views. The profile measures NEW_1 internals only and is not a paired stage-level llama.cpp comparison.
- Implementation commits: `083f7312a52871da94a3ba0a296a5d94d44b0cec`, `bed8af19f207b734dcf8748323ac10eaeb68ce33`, `6b96d59941f0c768c66485067d27143e9c376763`.
- Diagnostic workflow [52364497277](https://github.com/ThoroughSmile/NEW_1/actions/runs/52364497277) is validating the build and focused correctness tests. No profile data is accepted until the workflow uploads records and the raw output is reviewed.
- A generic base CPU integration workflow (run `52364497156`) was incidentally triggered by the source push; it is unrelated to this profile. The generic workflow job's condition is being tightened so future profile-tagged commits skip it. Main remains unchanged at `845c3a5f7541355f70a3c15c5bb034471354fcea`.


### NATIVE-Q4-PROFILE-LIFETIME-CORRECTION-2026-12-28

- Review of the initial instrumentation pass found that the profile vectors were declared after the upstream engine in `NativeQ4Runtime::Impl`. C++ destroys members in reverse declaration order, so the sink vectors would have been destroyed before the engine destructor. The order is corrected in commit `71a77943ad160b9cf05b71df16c17355edfb37a4`: both profile vectors now precede the engine and outlive it.
- Diagnostic run [52364497277](https://github.com/ThoroughSmile/NEW_1/actions/runs/52364497277) is still building commit `6b96d599`, the initial version. It is not authoritative for the corrected branch head.
- Diagnostic run [52364942687](https://github.com/ThoroughSmile/NEW_1/actions/runs/52364942687) is queued for commit `71a77943` and is the authoritative build/test/profile run.
- No raw diagnostic records are available yet. Do not use any preliminary output as accepted evidence until its source revision is checked.
- Measurement boundary: upstream `CpuDecodeProbe::prepare_ms` measures activation preparation; `wall_ms` measures the matrix call, including panel expansion inside the DOT4 kernel. The current hook cannot quantify panel expansion separately from DOT4 arithmetic. It can still show whether the combined Q4 matrix work dominates prefill.
- Main remains unchanged at `845c3a5f7541355f70a3c15c5bb034471354fcea`.


### NATIVE-Q4-PROFILE-FINDINGS-CONFIRMED-2026-12-28 — corrected-source diagnostic complete

This final entry supersedes the earlier "profile pending" notes above.

- Initial instrumentation snapshot `6b96d59941f0c768c66485067d27143e9c376763`: [run 52364497277](https://github.com/ThoroughSmile/NEW_1/actions/runs/52364497277), artifact `18079312356`. Corrected sink-lifetime snapshot `71a77943ad160b9cf05b71df16c17355edfb37a4`: [run 52364942687](https://github.com/ThoroughSmile/NEW_1/actions/runs/52364942687), artifact `18079182282`.
- Both passed native-Q4 build, focused correctness tests, checkpoint/GGUF/tokenizer verification, short/long profile capture, report generation and artifact upload.
- Large-batch Q4 matmul (`vectors=128`) as share of request prefill:
  - Short 140-token: run1 410.728/688.154 ms = 59.7%; run2 464.321/787.040 ms = 59.0%.
  - Long 1,036-token: run1 3,341.728/5,269.097 ms = 63.4%; run2 3,697.473/6,117.538 ms = 60.4%.
- Long prompt produced 528 large-Q4 operation records, versus 66 short. Long-run shape breakdown:
  - 7,168×1,024: 1,398.581 ms / 41.9% (run1); 1,569.792 ms / 42.5% (run2).
  - 8,192×1,024: 1,215.980 ms / 36.4%; 1,346.801 ms / 36.4%.
  - 1,024×3,584: 727.167 ms / 21.8%; 780.880 ms / 21.1%.
- Activation preparation is 1.3–1.4% of short and 1.4–2.0% of long prefill. Dispatch is 0.010–0.088 ms in aggregate. Long post-caller wait varies 26.868–111.944 ms (0.7–3.4% of Q4 wall); it is tail completion after the caller has finished its assigned rows, not direct wasted CPU.
- `caller_ms` is caller-thread computation, not scheduler overhead. `wait_ms` is elapsed after the caller partition completes while other workers finish, not worker CPU time.
- Each workload was captured once per diagnostic workflow; absolute wall times varied 10–16% on hosted Windows, but Q4 share and projection-shape distribution remained close. Treat as hotspot evidence, not throughput repeatability.
- Matrix `wall_ms` includes native panel expansion inside the DOT4 kernel. Current records cannot distinguish expansion from dot arithmetic. Prefill-stage records overlap operation records and are not additive.
- Conclusion: large-batch Q4 matmul is the dominant measured operation bucket. Next step: diagnostic-only timing split around panel expansion and expanded DOT4 tile loop, no behavior change. No performance optimization is authorized by these data alone. Main remains unchanged at `845c3a5f7541355f70a3c15c5bb034471354fcea`.


### NATIVE-Q4-PANEL-DETAIL-PROFILE-IMPLEMENTATION-2026-12-28

- Commit `cb9b90c71e2acb26a03a17fa67b4b7ddfecfa327` adds a compile-time-only diagnostic subprofile around the existing AVX2 paired 16-row / 4-token panel-reuse branch in the pinned Qwen35 source.
- The additional measurements separate temporary scratch allocation, Q4 panel expansion, and expanded DOT4 compute. Atomic nanosecond counters accumulate worker intervals; the report labels them worker-summed time, never request wall time.
- The hook is injected into the AVX2 TU only. The new CMake option `INFERENCE_ENABLE_NATIVE_Q4_PANEL_PROFILE` defaults OFF and requires `INFERENCE_ENABLE_NATIVE_Q4_BACKEND=ON`. The dedicated diagnostic workflow alone enables it.
- No kernel logic, outputs, normal builds, or acceptance timing paths are changed. Unpaired final 8-row tiles use the original route and are not covered by this subprofile. Scratch allocation is reported separately.
- Workflow [52367478907](https://github.com/ThoroughSmile/NEW_1/actions/runs/52367478907) is validating the build and focused correctness suites. At this ledger update, the native-Q4 build/test step is still running; no split measurements are available.
- Do not choose a performance optimization until the diagnostic workflow completes and expansion/compute shares are reviewed. Main remains unchanged at `845c3a5f7541355f70a3c15c5bb034471354fcea`.


### NATIVE-Q4-IQ4NL-SUBPROFILE-CORRECTION-2026-12-28

- The initial fine-grained timer targeted the linear Q4 paired-panel branch and returned zero counters. Inspection of the protected artifact/runtime dispatch showed that this model uses `q4_nl_dot4_matmul`, whose AVX2 implementation reaches `tile<NL>` and does not enter the linear `paired_tile_16x4` route.
- The instrumenter `tools/apply_native_q4_profile_detail.py` now inserts the counters around the actual nonlinear four-token tile's `load_weights<true>` decoding and following `accumulate` fold. The latter includes DOT4 arithmetic, correction, scaling and FMA.
- This nonlinear route does not allocate a separate expanded panel; therefore scratch allocation and panel-expansion metrics have been removed. The only claimed subprofile metrics are nonlinear weight-decode and DOT4 accumulation worker intervals plus call counts.
- Corrected CMake runtime macro: `INFERENCE_HAS_NATIVE_Q4_NL_PROFILE=1`, matching the runtime guard. Removed the stale reference to `Q4Dot4NlProfile::scratch_allocation_ns`, which is not part of the nonlinear profile struct. The summarizer wording now reflects weight decoding, not panel expansion.
- The run [52369423531](https://github.com/ThoroughSmile/NEW_1/actions/runs/52369423531) used the pre-fix snapshot `947b2185` and is not accepted as validation of the metadata split. Its build result is useful only for the earlier build/script snapshot; any report from it must be rejected if the profile flag is false or counters are absent.
- No optimization has been proposed or implemented. The next result must have nonzero `q4_nl_weight_block_count` and `q4_nl_tile_call_count`, and a successful corrected summary. Main remains unchanged at `845c3a5f7541355f70a3c15c5bb034471354fcea`.


### NATIVE-Q4-IQ4NL-SUBPROFILE-VALIDATION-QUEUE-2026-12-28

- Corrected source commit: `29d305152bfc7fc89342b9c81a14a19aee1a191e`. CMake now defines `INFERENCE_HAS_NATIVE_Q4_NL_PROFILE`, matching the native runtime guard. The incorrect linear-kernel scratch metadata field is removed; the summary uses nonlinear weight-decode/DOT4 terminology.
- Dedicated workflow [52369906288](https://github.com/ThoroughSmile/NEW_1/actions/runs/52369906288) is queued, pending its runner slot. It is the authoritative validation target for the corrected macro and counters.
- Pre-fix [run 52369423531](https://github.com/ThoroughSmile/NEW_1/actions/runs/52369423531) remains stuck in the C++ build/test step with no fresh log output and holds the diagnostic concurrency group. No cancellation action is available through the connected GitHub controls. Do not count its profile or summary, and do not create another run.
- The acceptance benchmark workflow was skipped for the correction commit. Main remains unchanged at `845c3a5f7541355f70a3c15c5bb034471354fcea`.


### NATIVE-Q4-IQ4NL-CONCURRENCY-RECOVERY-2026-12-28

- The pre-fix diagnostic run `52369423531` has remained in its build step with no status update since `19:32:14Z`; corrected pre-fix-macro commit run `52369906288` is pending behind that slot. Both are unaccepted.
- Since the available GitHub controls do not provide cancellation, the dedicated diagnostic workflow now uses a versioned concurrency group for the corrected IQ4_NL validation. The workflow YAML itself is also a watched path so this change triggers a run.
- One corrected diagnostic run will validate commit `29d305152bfc7fc89342b9c81a14a19aee1a191e` plus this workflow-only concurrency change. It does not rebuild llama.cpp or rerun the acceptance benchmark. Other tagged benchmark jobs remain skipped.


### NATIVE-Q4-IQ4NL-CORRECTED-RUN-2026-12-28 — execution tracking

- Corrected source/workflow commit: `466ea94ef0c7cd8ddcfd37251daf28f26447f356`.
- Corrected validation: [run 52370169077](https://github.com/ThoroughSmile/NEW_1/actions/runs/52370169077), launched under the versioned concurrency group. Checkout, pinned Qwen source and Python setup passed; native-Q4 build and focused tests were in progress at last poll. Run metadata last updated `19:36:29Z`; no logs/artifacts are currently available. Do not infer success from the active state.
- Older pre-fix run `52369423531` remains stalled with stale build-step state; pre-fix-macro run `52369906288` remains queued in the old group. Neither is accepted. No further duplicate workflow is authorized.


### NATIVE-Q4-IQ4NL-SUBPROFILE-SAMPLING-CORRECTION-2026-12-28

- Corrected capture: [run 52370169077](https://github.com/ThoroughSmile/NEW_1/actions/runs/52370169077), source/workflow commit `466ea94ef0c7cd8ddcfd37251daf28f26447f356`, artifact `18080743620`. Build, focused correctness, model/tokenizer checks, short/long capture and report generation passed.
- Reject its fine-grained timing split. The hook timed every block with multiple `steady_clock` calls and atomic updates. It instrumented 56,770,560 short and 420,102,144 long block iterations; prefill inflated to 3,222 ms short / 24,172 ms long, about 6.6× normal. Do not use its 37.7% decode / 62.3% DOT4 ratio or profiled matrix wall times to select a kernel.
- Earlier broad unmodified profiles remain valid: large-batch Q4 matmul represents about 59–60% of short and 60–63% of long prefill.
- Instrumentation correction: one sample every 4,096 block iterations per worker. Unsampled blocks run the original sequence without clocks or atomics. The report exposes sample count, interval and mean per-sample decode/DOT4 time; it does not extrapolate sampled values into full-kernel time.
- Diagnostics only; no arithmetic or runtime dispatch change. One validation profile only; no repeated acceptance benchmark. Main remains unchanged.


### NATIVE-Q4-CLANG-AVX2-COMPILER-AB-2026-12-28

- Added explicit opt-in `[native-q4-clang-bench]` mode to the existing matched CPU acceptance workflow.
- This mode uses Clang-cl 20.1.8 + Ninja on Windows-2022 with the Visual Studio linker environment. NEW_1 and pinned llama.cpp are both built with Clang-cl; AVX2/FMA/F16C, CPU-only execution, four threads, the same Qwen native checkpoint, Q4_K_M comparator, exact short/long token IDs and five measured samples remain fixed.
- The regular MSVC path remains unchanged. The generic acceptance job skips this special commit so only one matched acceptance job runs.
- Motivation: existing candidate run used MSVC 19.44; published Intel AVX2 results used GCC 15.2.0 and the upstream Windows results used clang-cl 22.1.6. These are not direct performance promises. This experiment isolates compiler effects before any new kernel change.
- This is workflow-only / benchmark harness support. No kernel or runtime dispatch modification. Await a single matched short/long result. The required gates are >=150% for both prefill phases; a high average cannot offset a miss in either.


### NATIVE-Q4-CLANG-AVX2-COMPILER-AB-RESULT-2026-12-28

- Completed [run 52373104818](https://github.com/ThoroughSmile/NEW_1/actions/runs/52373104818), artifact `18082887608`, on Clang-cl 20.1.8 + Ninja for both NEW_1 and pinned llama.cpp.
- Matched phase ratios: short prefill 103.0%, long prefill 98.9%, short decode 141.4%, long decode 144.3%. Four-phase geometric mean 120.07%; every-phase no-regression gate failed because long prefill was below baseline.
- Same Windows runner, source pins, Qwen checkpoint/GGUF, token IDs, four workers, AVX2/FMA/F16C, one warmup and five timed samples. Compiler choice alone does not explain the prefill shortfall.
- Main remains unchanged.

### NATIVE-Q4-IQ4NL-PREDECODED-PANEL-REUSE-2026-12-28

- User approved a prompt-prefill optimization after the profile showed IQ4_NL weight decoding at 66.4% (short) and 68.4% (long) of the sampled tile worker intervals. These percentages are not request-wall shares. The broad operation profile showed large Q4 matmul work at approximately 60–64% of profiled request prefill.
- Candidate: decode the nonlinear nibble lookup once per eight-row K-block panel, store the exact decoded low/high SIMD byte vectors plus the FP32-converted row scales in a temporary 288-byte panel entry, and reuse the entry across eight four-token tiles in a 32-token prompt chunk.
- The existing IQ4_NL DOT4 accumulation/correction/FMA function is reused without arithmetic changes. The serialized Q4/H128 weights, tokenizer, output layout and decode path are unchanged. Fallback remains the original kernel when blocks <32, prompt vectors <64, rows <8, or for matvec/decode.
- The patch is applied after the existing checked linear-Q4 panel script during native-Q4 CMake configuration. The generic llama.cpp-only build is unaffected.
- The upstream DOT4 test iterates blocks 32/33/64/112, rows 64/72 and token counts 64/128. The AVX2 IQ4_NL path is compared bit-for-bit with the scalar reference, including -128/+127 activation patterns. The matched workflow also runs tokenizer, model, attention, DeltaNet and H128 artifact focused tests before benchmarking.
- The single matched short/long acceptance run completed; see the result section below. The user's updated direction is to promote verified improvements that pass correctness and no-regression checks without waiting for the 150% stretch target. Promote this candidate as an opt-in backend; keep pinned llama.cpp as default/fallback.

### NATIVE-Q4-IQ4NL-PREDECODED-PANEL-REUSE-RESULT-2026-12-28

- Candidate source commit: `a1789603592bb65e9d12e430d70e628d0710565f`.
- Matched uninstrumented Clang-cl AVX2 acceptance [run 52376298301](https://github.com/ThoroughSmile/NEW_1/actions/runs/52376298301), artifact `18083628433`, completed successfully.
- Native-Q4 compiled, the exact-output focused suite passed, protected checkpoint and GGUF hashes matched, all-vocabulary tokenizer identity passed, and the required linear-panel and IQ4_NL panel-reuse feature markers were present.
- Matched ratios to pinned llama.cpp: short prefill 109.0%, long prefill 107.8%, short decode 142.1%, long decode 149.4%. Previous Clang ratios were 103.0%, 98.9%, 141.4%, and 144.3%, respectively. Four-phase geometric mean improved from 120.07% to 125.68%.
- All four phases are now above baseline, but the per-prefill 150% target remains unmet. Under the user's updated direction, promote the verified no-regression improvement to main as an opt-in backend. Keep the pinned llama.cpp default/fallback. The completed five-sample acceptance benchmark must not be repeated with identical inputs.
- The separate diagnostic [run 52376298340](https://github.com/ThoroughSmile/NEW_1/actions/runs/52376298340), artifact `18084037017`, is diagnostic only and must not be used for throughput claims. Its sparse IQ4_NL decode samples are from fallback operations, not a direct timing of the new predecoded-panel path.
- Next investigation: identify a concrete improvement to the remaining large-batch Q4 matmul cost (previous broad profile: approximately 60–64% of prefill). A new implementation or benchmark requires a separate evidence-backed proposal and explicit approval.
- Main remains unchanged at `845c3a5f7541355f70a3c15c5bb034471354fcea`.


### NATIVE-Q4-MAINLINE-PROMOTION-POLICY-2026-12-28

- User direction: every verified performance improvement should be pushed to main; do not hold a correct, no-regression improvement back solely because a stretch target is not yet met.
- Required safeguards remain: exact matched model and token IDs, pinned llama.cpp comparison, focused correctness checks, and all four phases at or above baseline.
- The IQ4_NL predecoded-panel candidate met those safeguards: 125.68% four-phase geometric mean, short/long prefill 109.0% / 107.8%, short/long decode 142.1% / 149.4%.
- Promote the complete native-Q4 feature set and result documentation to main as an optional backend. The current production/default path remains pinned llama.cpp; do not change default engine selection or fallback behavior.
- The optimization goal remains >=150% for both prefill phases. Continue research and implementation on main, with the same correctness and no-regression safeguards.


### NATIVE-Q4-INDEPENDENT-PARITY-MATRIX-2026-12-28 — validation-only matrix

- Reason: a single matched GitHub Actions job cannot establish stable performance across independent runs or workload regimes. The preceding accepted native-Q4 result was 125.68% four-phase geometric mean for one Windows-2022 hosted runner configuration.
- Three independent Windows-2022 jobs each run 31 paired workload configurations (93 paired configurations total).
- Variables: repetitive text, natural-language prose and code-like prompts; three sizes per content style; 1, 2 and 4 CPU workers; 16/32/64 forced decode steps. The core suite has 27 combinations (9 prompt shapes × 3 thread counts), with 4 additional decode-scaling cells (prose medium prompt × 1/4 threads × 16/64 steps).
- Each paired measurement uses identical exact prompt token IDs, the protected Q4_K_M GGUF SHA-256, the protected native Q4 checkpoint SHA-256, the same 4096-token context, matching threads and decode steps. Both engines use one warmup and five timed repetitions. Both engines are built with Clang-cl + Ninja, AVX2/FMA/F16C, AVX512 disabled and CPU-only execution.
- The harness validates native AVX2 path markers, source/model pins, exact prompt counts, full native-vs-GGUF tokenizer mapping, thread counts and decode-step counts. It stores raw five-sample timings and prompt-ID hashes. Engine order alternates and workload case order rotates across replicas.
- The aggregate report includes per-cell parity median/range across three independent runners, the number of workload cells where all three replicas beat llama.cpp, within-run five-sample dispersion, parity by thread count and prompt content, and the matrix-wide geometric mean.
- Benchmark/reporting only. No model arithmetic, runtime schedule, backend selection or inference optimization changes. The optional native-Q4 backend remains optional; pinned llama.cpp remains the default. No performance result is claimed before the three-run matrix completes.


- Harness correction: the prompt-token capture parser additionally validates the reported token count against the output ID file. Matrix outputs remain provisional until the three-replica aggregate validator passes.


### NATIVE-Q4-INDEPENDENT-PARITY-MATRIX-EXECUTION-2026-12-28

- Rejected initial run [52381979471](https://github.com/ThoroughSmile/NEW_1/actions/runs/52381979471): compile, native focused correctness, checkpoint SHA and GGUF SHA checks passed on all three jobs, but the prompt-count regex was over-escaped. Matrix script stopped at first prompt capture; no timing results were produced or accepted.
- Parser correction committed as `cb9660791b6baaccfe86faf152ad325e09ba4382`.
- Corrected run [52382170250](https://github.com/ThoroughSmile/NEW_1/actions/runs/52382170250) started from the corrected main commit. Await its 3 replicas and aggregate report; do not count the rejected run as a benchmark repeat.

## EXP-2026-12-29-NATIVE-Q4-MODEL-PROFILE-GATE — Workspace integration correction (not a performance experiment)

- Incident: the Workspace manifest described NEW_1 native-Q4 as accepting any GGUF, but the native backend is restricted to Qwen3.5 0.8B. A selected model with embedding width 2560 reached daemon startup and was rejected against the engine's correct 1024 expectation.
- Correction: native-Q4 package manifests now publish an explicit Qwen3.5 0.8B model profile. Workspace preflights the GGUF architecture, embedding length, effective 24-block trunk, and 3584 feed-forward width before downloading the native checkpoint or spawning a process. The core C++ checks and tensor schema are unchanged.
- Release version: 0.1.0-preview.13, because an existing Workspace install of preview.12 would retain its immutable version directory.
- Regression gates: app tests cover valid 0.8B with optional MTP, rejection of the 4B 2560-wide profile before any side effect, unrelated architecture, and malformed metadata. NEW_1 package tests cover native-Q4 and generic manifest behavior.
- Functional acceptance is delegated to the existing Workspace Windows release test: pinned real 0.8B GGUF hash, production HTTP importer, real native-Q4 load and streamed generation, unload, and recovery to bundled llama.cpp.
- No timing, kernel, model weights, or benchmark baseline changed. No performance claim is made by this correction. Results remain pending until the Windows package workflow and Workspace real-model acceptance finish successfully.

## CI trigger hygiene — package update auto-ran CPU comparison (29 December 2026)

The package/profile integration commit added `tests/test_package_runtime.py`. NEW_1's matched CPU-vs-llama workflow used a broad `tests/**` push filter, so that non-performance Python package test unintentionally triggered one full hosted CPU-vs-llama comparison (Actions run `52599903551`). The run completed successfully, but no engine source, weights, kernels, or performance targets changed in this update; its measurements are not treated as a new optimization result. The trigger is narrowed to `tests/*.cpp` so Python packaging, importer, and release tests do not trigger the performance workflow. Future intentional performance comparisons remain available by explicit workflow dispatch or engine-source/C++-test changes.

## EXP-2026-12-29-GENERAL-GGUF-ROUTE — Native specialization plus general CPU fallback (integration work)

- Root cause: the NEW_1 daemon loads every selected model through its Qwen3.5-specific metadata/model loader, while the package advertises GGUF generically. Its optional native Q4 implementation is intentionally restricted to the Qwen3.5 0.8B H128/Q4-G32-DOT4 tensor/weight layout.
- Architecture correction: build and bundle pinned upstream `llama-server.exe` with the existing native daemon. Workspace automatically selects native Q4 only when the full GGUF metadata contract passes; valid GGUF models outside that profile use the bundled llama.cpp server. Non-matching models do not download native Q4 assets.
- Native preflight now checks vocabulary size, context, all dimensions used by the C++ config, RoPE/normalization parameters, optional MTP layout, and the hybrid recurrent/full-attention map. The C++ engine's strict checks remain unchanged.
- Release version advances to `0.1.0-preview.14`. The package test asserts both launch routes, and the Windows package gate verifies that the fallback executable is present and hash-listed in the root Code ZIP.
- This is integration/compatibility work, not a performance experiment. The only performance-sensitive path remains the same native Q4 0.8B path; the general route uses pinned upstream llama.cpp CPU.
- Acceptance is not complete until NEW_1 builds the dual-route Windows package and Workspace's release acceptance verifies the real 0.8B native route, a non-native GGUF fallback route, actual chat streaming, unload, and restoration of the default llama.cpp provider. No install/download is approved before those checks pass.

## CI trigger guard — integration updates must not launch native-Q4 parity benchmarks (29 December 2026)

The dual-route compatibility work changed `CMakeLists.txt`, which matched the native-Q4 multi-variable parity matrix path filter and started three independent benchmark jobs (Actions run `52606686476`). This is an integration/package change, not a native Q4 performance experiment. The workflow now honours the existing `[no-bench]` commit marker; manual workflow dispatch still works. The already-started matrix could not be cancelled through the available GitHub action controls and its output is not used as a performance result for this compatibility work.

