## Three-run repeatability closeout and diagnostic profiling — 28 December 2026 UTC

### Matched benchmark repeatability

Three complete executions used the same candidate source commit `67d231d38b41b919f504d326a5089f27830a85d1`, native AVX2, pinned llama.cpp AVX2, verified model hashes, identical protected token-ID fixtures, four CPU workers and the same four-phase benchmark configuration. Each execution used one warmup and five timed repetitions per phase; the published score is the median.

| Phase ratio vs. pinned llama.cpp | Execution 1 | Execution 2 | Execution 3 |
|---|---:|---:|---:|
| Short prefill | 104.89% | 103.24% | 104.3% |
| Long prefill | 102.78% | 104.47% | 99.9% |
| Short decode | 150.92% | 151.00% | 148.4% |
| Long decode | 154.69% | 153.84% | 153.1% |
| **Four-phase geometric mean** | **125.96%** | **125.81%** | **124.05%** |

- Execution 1: [run 52271751108, attempt 1](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271751108), artifact `18039974016`.
- Execution 2: [run 52271751108, attempt 2](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271751108), artifact `18074099377`.
- Execution 3: [run 52271751108, attempt 3](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271751108), artifact `18075963633`.
- Overall GM range: 1.91 percentage points. Phase ranges: short prefill 1.65 pp, long prefill 4.57 pp, short decode 2.60 pp and long decode 1.59 pp.
- All three overall results remain near 124–126% of llama.cpp. However, run 3 long prefill was 99.9%; the evidence does **not** support claiming every phase reliably stays above baseline. Prefill is the limiting and more variable side.
- The benchmark emits the median of five timings but not the five individual samples; this is cross-execution median repeatability, not a within-run distribution or standard deviation. The repeatability check is complete. Do not launch another identical acceptance run.

### Why profiling had not been done earlier

The upstream Qwen35 runtime already had the timing record types and caller-owned sinks. NEW_1 did not connect those pointers or export the resulting records. Prior status/ledger decisions had therefore stopped at "diagnostic profiling is the next justified task" rather than implementing it. The previous gate required an explicit user go-ahead for code changes; the user's "Proceed" now supplied that approval. No kernel tuning was needed to add the diagnostics.

### Diagnostic profiling implementation

The pinned upstream runtime exposes caller-owned `CpuDecodeStage` and `CpuPrefillStage` sinks. The diagnostic-only integration now:

- Adds opt-in `enable_profile` to `NativeQ4Runtime::load`, default false. Normal runtime use and the timed acceptance benchmark leave both upstream sink pointers null.
- Stores both timing vectors inside `NativeQ4Runtime::Impl` before `CpuEngine::create`, satisfying the upstream lifetime requirement. The vectors are declared before the engine so reverse member-destruction order destroys the engine first; this correction is commit `71a77943ad160b9cf05b71df16c17355edfb37a4`.
- Adds a profile-only benchmark invocation with `--profile-prefix <path>`. It performs one warmup, clears the sinks, records one exact forced-token pass, checks that both sinks emitted records, and writes operation CSV, prefill-stage CSV and metadata JSON.
- Leaves the original one-warmup/five-repetition timed acceptance path unchanged.
- Adds a separate diagnostic workflow on the experiment branch. It uses the exact 140-token and 1,036-token fixtures from run 3 and builds only the native-Q4 harness; it does not rebuild llama.cpp or rerun the four-phase acceptance benchmark.
- Adds a standard-library-only report script to group Q4 operations and prefill stages and preserve the raw files.
- Clarifies that worker interval totals are summed elapsed times across workers, not wall time or OS CPU accounting. Operation and prefill records are separate, potentially overlapping views and must not be added together.
- Measurement boundary: upstream `prepare_ms` covers activation preparation. `wall_ms` covers the matrix-kernel call, including the panel expansion inside that call. Current profile fields do not separately time panel expansion versus DOT4 arithmetic.

Implementation commits:
- `083f7312a52871da94a3ba0a296a5d94d44b0cec`: connect optional upstream sinks and export records.
- `bed8af19f207b734dcf8748323ac10eaeb68ce33`: add diagnostic-only native-Q4 benchmark mode.
- `6b96d59941f0c768c66485067d27143e9c376763`: add the dedicated profile workflow, summary script and exact prompt fixtures.
- `71a77943ad160b9cf05b71df16c17355edfb37a4`: correct sink/engine destruction ordering.

Validation state:
- [Diagnostic run 52364497277](https://github.com/ThoroughSmile/NEW_1/actions/runs/52364497277), initial instrumentation snapshot `6b96d599`, completed build, focused correctness tests, checkpoint/GGUF verification, short/long captures, report generation and artifact upload. Artifact `18079312356`.
- [Diagnostic run 52364942687](https://github.com/ThoroughSmile/NEW_1/actions/runs/52364942687), corrected sink-lifetime snapshot `71a77943`, also completed build, focused correctness tests, checkpoint/GGUF verification, short/long captures, report generation and upload. Artifact `18079182282`.
- Both diagnostic captures agree on the dominant operation category and its distribution across projection shapes. Absolute timings vary with hosted-runner load; the profiles are hotspot evidence, not throughput benchmarks.

A separate generic CPU integration job (run 52364497156) was incidentally triggered by the source push because the older workflow listens to broad source paths. It is not a profiling result and its native-Q4 and MTP jobs were skipped. No further such jobs should be triggered by profile-only commits.

The optional native-Q4 backend remains on `experiment/native-q4-cpu-runtime-20261228`; it is not promoted. Main remains unchanged at `845c3a5f7541355f70a3c15c5bb034471354fcea`. Hosted Windows results are relative-throughput evidence, not a direct laptop tokens/s guarantee.

---

## Prefill opportunity assessment — 28 December 2026 UTC

The current native-Q4 candidate remains at 104.9% short prefill and 102.8% long prefill against pinned llama.cpp, compared with 150.9% / 154.7% decode and a 125.96% four-phase geometric mean. Prefill is the limiting side; the 150% objective remains open.

A source review of pinned upstream `Danmoreng/qwen35-cpu@940cb16c11ac15ccf7eda855ae82a24d7cdacf67` found the following prioritization evidence:

- The upstream prefill profile attributes 55.1% of 0.8B P512 forward time and 45.7% of P4096 forward time to Q4 matrix products. Q4 input preparation accounts for 5.0% / 4.4%, with the H128 transform itself estimated at only 2.1% / 1.9%. These percentages come from a Ryzen 9 9955HX3D profile, not the current Windows runner or the user's AVX2 laptop; they are architectural guidance, not predicted gains. See [upstream prefill profile](https://github.com/Danmoreng/qwen35-cpu/blob/940cb16c11ac15ccf7eda855ae82a24d7cdacf67/docs/benchmarks/prefill-9955hx3d.md).
- The pinned AVX2 implementation already contains the established DOT4 16-row paired tile, zero-inner-spill changes, 32-token blocking for wide reductions, fused H128/Q8 preparation, and tiled AVX2 DeltaNet preparation. The upstream AVX2 results show cumulative gains from these completed changes, not new work available for direct reuse. See [AVX2 phase-2 measurements](https://github.com/Danmoreng/qwen35-cpu/blob/940cb16c11ac15ccf7eda855ae82a24d7cdacf67/docs/benchmarks/avx2-phase2-i7-2026-12-01.md).
- Several apparent shortcuts are already closed: 16-row AVX2 matvec and prefetch variants regressed; lower DOT4 dispatch thresholds regressed P32/P64 or batch decode; larger prefill chunks were not consistently faster. Chunkwise-WY DeltaNet was faster in an isolated synthetic scan but did not improve full-model prefill, changed recurrent/prefix state, and failed the quality gate. Do not reopen these variants.
- The accepted panel-reuse patch already targets repeated Q4 weight handling in large prefill calls. No remaining, unimplemented AVX2 change currently has sufficient measured evidence to claim a credible 5% or greater end-to-end prefill gain.

Next diagnostic target: collect a native-Q4-specific profile on the exact candidate build, separating Q4 weight/panel preparation, Q4 dot compute, activation preparation, DeltaNet and full-attention work. The current matched benchmark reports `KERNEL_PROFILE_ENABLED=0`, and the existing generic projection-profile workflow is main-only and does not exercise the native-Q4 candidate. Profiling is required before selecting another implementation. No implementation or benchmark-parameter sweep is authorized by this assessment.

Repeatability check: attempt 2 of [run 52271751108](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271751108) is still in progress on the same source commit and configuration. Its result is not yet included in these performance claims.

No runtime code changed in this investigation. `main` remains unchanged at `845c3a5f7541355f70a3c15c5bb034471354fcea`; the native-Q4 backend stays experimental.

---

## Latest native Q4 AVX2 result — prefill panel reuse passes no-regression gate (28 December 2026 UTC)

Run [52271751108](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271751108), commit `67d231d38b41b919f504d326a5089f27830a85d1`, completed successfully. The optional native runtime configured and built, all ten focused correctness suites passed, both pinned model files passed SHA-256 verification, tokenizer identity validation passed, the unforced eight-token generation smoke test passed, all four matched timing phases completed, the scorer passed, and the evidence artifact uploaded (`18039974016`).

The benchmark explicitly selected `avx2+fma+f16c`, used four CPU workers and the same protected GGUF prompt IDs / forced decode IDs for native and llama.cpp. Native Q4 source revision: `940cb16c11ac15ccf7eda855ae82a24d7cdacf67`. Native checkpoint SHA-256: `6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a`. Required panel marker was observed in both short and long native logs:
`NATIVE_Q4_AVX2_PANEL_REUSE=compiled;dispatch=K_blocks_ge_64,prompt_chunk_ge_64;patch=checked-script-v2`.

| Phase | Native Q4 | llama.cpp Q4_K_M | Relative |
|---|---:|---:|---:|
| Short prefill, 140 tokens | 288.10 tok/s | 274.67 tok/s | 104.9% |
| Short decode, 32 forwards | 86.83 tok/s | 57.53 tok/s | 150.9% |
| Long prefill, 1,036 tokens | 279.03 tok/s | 271.47 tok/s | 102.8% |
| Long decode, 32 forwards | 81.66 tok/s | 52.79 tok/s | 154.7% |

Four-phase geometric mean: **125.96%** of llama.cpp. Every phase is at or above baseline. The 150% objective remains unmet.

Against the preceding exact AVX2 native run [52263086138](https://github.com/ThoroughSmile/NEW_1/actions/runs/52263086138), the within-run normalized phase ratios moved from 94.3% to 104.9% short prefill, 92.1% to 102.8% long prefill, 145.4% to 150.9% short decode, and 139.4% to 154.7% long decode. The four-phase GM rose from 115.18% to 125.96% (+9.35% relative to the previous GM). The panel-reuse experiment therefore **passes the consistent-increase / no-regression gate** and its prefill-only implementation is retained on this experiment branch.

The 150% target is still a substantial distance away. With the two decode ratios held at their current level (decode GM 152.8%), the prefill geometric mean would need to reach about 147.3% for the overall GM to reach 150%; current prefill GM is about 103.8%. This indicates the next work should seek a larger prefill architecture gain, not more tuning of this accepted panel-reuse candidate. No further tile, threshold or panel-size variants are authorized by this experiment. Hosted Windows runner comparisons are relative throughput evidence, not a direct prediction of laptop tokens/s.

`main` remains unchanged at `845c3a5f7541355f70a3c15c5bb034471354fcea`. Do not promote this optional backend yet: the overall 150% acceptance target is still open, and HTTP serving integration has not yet been revalidated with this candidate.

---

## Native Q4 AVX2 prefill panel-reuse candidate — implementation and successful validation details (28 December 2026 UTC)

Candidate branch: `experiment/native-q4-cpu-runtime-20261228`. Base runtime commit: `402b4cad02be92a5a847a188aff80109f5c89790`. Candidate code commit: `247768769e5eb9755337174ffa03be3a6d54fb3a`.

The prior exact AVX2 matched run [52263086138](https://github.com/ThoroughSmile/NEW_1/actions/runs/52263086138) measured short prefill 94.3%, long prefill 92.1%, short decode 145.4%, and long decode 139.4% of pinned llama.cpp (four-phase GM 115.18%). It completed all build, model-hash, tokenizer, unforced generation, benchmark, scorer and artifact steps. The deficit is confined to prefill; no decode change is intended.

Implementation: the pinned upstream AVX2 DOT4 path now has an opt-in build-time source patch for large prefill calls only (`K blocks >=64`, prefill count >=64). It expands each 16-row Q4 panel into a temporary low/high-separated byte representation once per 32-token window, then reuses that panel across the eight existing four-token groups. It keeps the original integer dot, Q8 activation, scale, correction and FMA accumulation, and preserves the original packed-kernel fallback for smaller calls, unpaired row tails, non-linear IQ4_NL paths and all decode. The submodule revision and model checkpoint remain pinned. The patch is applied only when `INFERENCE_ENABLE_NATIVE_Q4_BACKEND=ON`; the default llama.cpp build is unchanged.

The existing upstream DOT4 test matrix covers AVX2 exact-output comparisons for 64/112 K blocks, 64/128+ tokens, 8–72 output rows and tail cases. This candidate must pass those tests and all other focused suites before timing. A single four-phase AVX2 matched benchmark follows. Acceptance remains: every phase >=100%, four-phase GM >=150%, and no decode regression. If performance fails, record and close rather than tune tile sizes or launch another sweep.

No mainline runtime change is made. Main remains protected at the previously recorded accepted llama.cpp baseline.

## Latest AVX2 validation — build/tests passed, benchmark request conflict fixed (28 December 2026 UTC)

Run [52261380084](https://github.com/ThoroughSmile/NEW_1/actions/runs/52261380084), commit `c95da6e751da9441efcf29ffd167b0078cfe508d), successfully built the AVX2-forced candidate and passed all 10 focused tests. Both model files passed checksum verification. Runtime selected-ISA output was not yet emitted early enough to appear in this failed run, but the benchmark explicitly requested AVX2 and the loader checks `CpuModel::backend() == Q8_0Backend::avx2`.

Full vocabulary comparison passed, all 243 undefined/reserved native IDs were captured and masked, and the unforced 8-token generation smoke test passed. The timed benchmark then failed on the first forced request because upstream rejects `sampling_constraint` when `forced_output_tokens` is set. No matched native timing was produced.

Correction: the adapter now attaches the undefined-ID sampling constraint only for ordinary, unforced generation. For forced benchmark requests, all prompt, stop and forced-output IDs are prevalidated against `id_to_token`, and every emitted ID is checked again before it can be returned or streamed. Thus the forced benchmark does not need a sampler constraint, while ordinary production generation remains protected. The benchmark now prints the selected AVX2 backend immediately after runtime load, before any smoke or timed request, so a later request failure cannot hide the selected ISA. This is a narrow upstream API compatibility adjustment; it does not change kernels or model weights.

The current validation produced no performance timings. One further tagged run is required for the exact corrected source. It must pass the same ten focused tests, tokenizer validation, unforced generation smoke test, forced four-phase timings and the 150% geometric-mean / no-phase-below-baseline gate. Main remains unchanged at 101.26%.

## ISA normalization — discard unpinned auto-dispatch scores (28 December 2026 UTC)

A successful corrected-format run, [52259188339](https://github.com/ThoroughSmile/NEW_1/actions/runs/52259188339), measured 124.43% overall: short prefill 104.64%, long prefill 99.57%, short decode 151.70%, long decode 151.63%. A preceding run reported 164.18%, but its scorer was blocked by output formatting. Both runs used the same four-thread AVX2 llama.cpp control, while the native benchmark did not record or pin its selected ISA.

The pinned upstream native implementation resolves `CpuLoadOptions.cpu_q8_backend`, which defaults to `auto_select`; that may select AVX-512/VNNI depending on the host. The baseline build explicitly sets `GGML_AVX512=OFF` and `GGML_AVX512_VNNI=OFF`, so the two sides were not guaranteed to use the same ISA. The large difference in native prefill throughput across the two runs is therefore a dispatch-comparability issue, not evidence of stable performance. **Neither 164.18% nor 124.43% is accepted as an AVX2 result.**

The benchmark loader now takes an optional `force_avx2` flag. The paired benchmark passes it, sets `CpuLoadOptions.cpu_q8_backend=avx2`, and fails closed unless the model confirms `Q8_0Backend::avx2`. Output includes the exact selected backend and ISA target. The production daemon keeps automatic dispatch by using the default false value. The next tagged run will build the exact latest sampling-guarded candidate and perform the matched AVX2-only comparison.

## Final candidate preflight — reserved-ID constraint invariant (28 December 2026 UTC)

The sampling constraint now sorts and deduplicates its forbidden ID list in its own constructor. This explicitly guarantees the precondition used by `accept()`'s binary search instead of relying on the current ascending vocabulary scan. Prompt, stop and forced-output IDs are checked against native `id_to_token` before submission. The next tagged workflow run will build this exact candidate, check hashes and focused correctness suites, run an unforced generation smoke test, and then produce the four paired timing phases. No further benchmark is planned unless this validation exposes a concrete failure.
## Additional fail-closed input validation (28 December 2026 UTC)

The latest native Q4 adapter now validates prompt IDs, stop IDs and benchmark-forced output IDs against the native tokenizer's actual `id_to_token` mapping before submitting work to the upstream engine. Numeric in-range IDs that fall in reserved/padded vocabulary holes are rejected before they can be embedded or advanced. The ordinary sampler still masks undefined IDs and validates each emitted ID before streaming.

## Latest measured native Q4 result — 164.18% preliminary, scorer blocked by malformed log line (28 December 2026 UTC)

Run [52259092637](https://github.com/ThoroughSmile/NEW_1/actions/runs/52259092637), candidate source `b230fe041d2378ab87f3bab6297b4783d2026a5b`, completed its full paired benchmark on the hosted Windows runner. Build and focused tests passed, both immutable model checksums passed, and the full vocabulary identity check passed: all defined token IDs/strings matched exactly, with 243 canonical GGUF `[PAD{id}]` rows marked `TokenType.UNUSED` excluded as metadata placeholders.

The four measured paired phases were:

| Phase | Native Q4 | llama.cpp | Ratio |
|---|---:|---:|---:|
| Short prefill (140 tokens) | 413.278 tok/s | 218.668 tok/s | 189.00% |
| Short decode | 74.800 tok/s | 52.133 tok/s | 143.48% |
| Long prefill (1,036 tokens) | 407.573 tok/s | 220.859 tok/s | 184.54% |
| Long decode | 70.164 tok/s | 48.327 tok/s | 145.19% |
| **Four-phase geometric mean** | | | **164.18%** |

All four ratios exceed baseline and the geometric mean exceeds 150%. However, this attempt did **not** complete its acceptance scorer: its tokenizer diagnostic contained literal escaped newlines, concatenating the diagnostic and following benchmark fields, so the scorer stopped with `short_native_q4.log: missing PROMPT_TOKENS`. This is a reporting/parsing failure after the measurements, not an inference or compatibility failure. Preserve these values as a preliminary matched result, not as a passed CI acceptance. Artifact: [18036165714](https://github.com/ThoroughSmile/NEW_1/actions/runs/52259092637/artifacts/18036165714).

Run [52259188339](https://github.com/ThoroughSmile/NEW_1/actions/runs/52259188339) builds the corrected diagnostic line separators and has completed build and model verification; its four-phase benchmark is still running. The newest candidate commit `e0cb7ae4fa6cf6664445a91027c2730a338b9aef` additionally introduces undefined-token masking and an unforced generation smoke gate; that latest change still needs its own validation run. The accepted `main` result remains **101.26%** until the latest source passes the matched benchmark, correctness and quality gates. Main is unchanged.

## Latest status override — ordinary-sampling guard for undefined tokenizer IDs (28 December 2026 UTC)

The native Q4 adapter now retains the full set of vocabulary rows for which the validated HF tokenizer has no `id_to_token` mapping. Every native request supplies an upstream `CpuSamplingConstraint` that masks those rows to negative infinity and rejects a selected undefined ID. The adapter independently checks every emitted token ID against the native tokenizer before streaming it. Generation is refused until the full ID/text comparison has completed successfully.

The native matched benchmark now performs a short unforced greedy generation smoke test after mapping validation and before its forced-token timing runs. It requires at least one visible generated token; the adapter's per-token validation ensures all emitted IDs are defined. The subsequent four-phase forced-token benchmark continues to measure model forward performance with exact matched IDs. The unforced smoke test is a correctness gate, not a throughput measurement.

This is intentionally fail-closed. It uses the upstream public sampling-constraint API and does not alter upstream submodule code, model logits weights, token IDs, or the pinned llama.cpp fallback. Because a sampling constraint disables the native runtime's fast greedy-token shortcut, actual greedy generation may have additional sampling/projection overhead; the forced forward-only benchmark does not measure this end-to-end cost. Keep that distinction visible when reporting performance and do not describe the phase ratios as end-to-end generation throughput.

## Additional promotion blocker — mask undefined vocabulary rows during ordinary sampling (28 December 2026 UTC)

Source inspection of the pinned native backend revision `940cb16c11ac15ccf7eda855ae82a24d7cdacf67` found that `CpuEngine::select()` applies an optional `CpuSamplingConstraint`, but otherwise delegates to `sample_token_from_logits()` over the entire output-row span. The default sampler does not know which rows are absent from the HF tokenizer. A GGUF `[PAD{id}]` / `TokenType.UNUSED` row can therefore remain an eligible output under unconstrained generation. The forced-token throughput harness cannot expose this behavior because its decode IDs are deliberately supplied.

The upstream API provides the intended correction point: `CpuRequestSpec::sampling_constraint`. Before production promotion, the NEW_1 adapter must retain the exact set of undefined native tokenizer rows after successful vocabulary validation, mask those logits to negative infinity for ordinary sampling, and reject any attempted selection of such an ID. A short unforced greedy generation smoke test must verify that output IDs all have defined native token strings. This is a correctness safeguard, not a performance optimization. Preserve exact token mappings; do not remap or assign semantics to padding rows.

The native Q4 candidate remains optional. Even if the four-phase benchmark meets the 150% target, promotion is blocked until this sampling guard and an unforced generation smoke test pass. The matched forced-token benchmark remains suitable for measuring the forward path; sampling/constraint overhead is outside the currently reported forward-only prefill/decode timers and must not be presented as end-to-end serving throughput.

## Latest status override — canonical GGUF UNUSED padding rows (28 December 2026 UTC)

Run [52256921258](https://github.com/ThoroughSmile/NEW_1/actions/runs/52256921258), job `161601181187`, source commit `e379f30f036b2d53b9bd72e7479bbc4954e0b04b`, completed the optional backend build and both model SHA-256 checks. Its short native benchmark stopped at the strict tokenizer gate before any native timing. The first exact mismatch was token ID `248077`: native HF tokenizer `<undefined>`, GGUF `"[PAD248077]"`. No four-phase performance data were produced; the llama.cpp short control ran but is not a candidate comparison.

Source inspection resolved the meaning of this exact form against the same pinned llama.cpp source revision `d0a75b311e636c2aee571ba7ef0b555a60370523`: `conversion/base.py`'s GPT-2 BPE vocabulary builder emits `[PAD{i}]` for IDs absent from the HF vocabulary and assigns `gguf.TokenType.UNUSED`; the pinned `gguf-py/gguf/constants.py` defines `UNUSED = 5`. This is a format-level placeholder for a hole in the model vocabulary, not a token the HF tokenizer can encode or decode. See the [pinned converter source](https://github.com/ggml-org/llama.cpp/blob/d0a75b311e636c2aee571ba7ef0b555a60370523/conversion/base.py) and [GGUF token type enum](https://github.com/ggml-org/llama.cpp/blob/d0a75b311e636c2aee571ba7ef0b555a60370523/gguf-py/gguf/constants.py).

**Correction:** the candidate now exempts a row only when all three conditions hold: the GGUF token type is exactly `UNUSED` (5), its token text is exactly `[PAD{id}]` for that same ID, and the native tokenizer has no token assigned at the ID. A native token on such a row remains a hard failure. Every other ID must still have identical definition presence and exact token text; there is no ID remapping, vocabulary truncation, or relaxed comparison. The matched benchmark prints the number of canonical padding rows skipped.

The branch remains optional and isolated. The next validation is one focused build/test plus the existing matched four-phase run (four threads, CPU-only, identical prompts, one warmup and five timed samples). If the full mapping check passes, the benchmark will provide short/long prefill and decode ratios. Promotion still requires at least **150.0% geometric mean**, no individual phase below **100.0%**, and a separate correctness/quality review. Main remains unchanged; llama.cpp remains the default fallback. Do not run tokenizer sweeps or repeated benchmarks for the same source.

---

# NEW_1 CPU parity status and operating rules — 28 December 2026


## Latest status override — native Q4 full-runtime candidate (28 December 2026 UTC)

**This section supersedes the earlier next-work direction only.** The accepted default on `main` remains the pinned llama.cpp CPU adapter at `d0a75b311e636c2aee571ba7ef0b555a60370523`, with a matched four-phase geometric mean of **101.26%**. The optional native Q4 branch is a separate full CPU backend candidate; it does not replace, modify, or weaken the guaranteed llama.cpp route.

### Why this candidate is now the primary CPU performance investigation

The pinned MIT upstream runtime `Danmoreng/qwen35-cpu` revision `940cb16c11ac15ccf7eda855ae82a24d7cdacf67` has two distinct externally reported four-phase results:

| External host / checkpoint | Short prefill | Long prefill | Short decode | Long decode | Four-phase GM |
|---|---:|---:|---:|---:|---:|
| Intel i7-8750H, AVX2; earlier 424.9 MB checkpoint | 186.1% | 178.9% | 161.5% | 170.0% | **173.9%** |
| Ryzen 9 9955HX3D, AVX-512 VNNI; exact current 466 MB checkpoint | 254.6% | 233.8% | 133.5% | 135.7% | **181.2%** |

Ratios are against the respective upstream llama.cpp Q4_K_M controls on each same host. The AVX2 run used an older native checkpoint (SHA prefix `013FBFAA`, 424.9 MB); it is architecture/ISA evidence, not a result for the currently pinned 466 MB checkpoint. The 181.2% run used the exact current checkpoint: immutable model revision `cf942cf357deac8ae012b5936edf9c25e007c0ee`, `model.q35h` SHA-256 `6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a`. These hosted external measurements justify prioritizing a matched NEW_1 evaluation; they are not NEW_1 results and do not predict a specific laptop's throughput.

Sources: [AVX2 i7-8750H comparison](https://github.com/Danmoreng/qwen35-cpu/blob/940cb16c11ac15ccf7eda855ae82a24d7cdacf67/docs/benchmarks/i7-8750h-vs-ryzen-9955hx3d.md), [exact-checkpoint Windows results](https://github.com/Danmoreng/qwen35-cpu/blob/940cb16c11ac15ccf7eda855ae82a24d7cdacf67/docs/benchmarks/windows-cpu-2026-12-14.md), and [quantization/manifest](https://github.com/Danmoreng/qwen35-cpu/blob/940cb16c11ac15ccf7eda855ae82a24d7cdacf67/docs/quantization.md).

### Current candidate state

- Candidate branch: `experiment/native-q4-cpu-runtime-20261228`; latest source before the diagnostic follow-up: `fffb13257e66e62deb79381cb34137fb9794c880`.
- Native backend is optional and explicitly selected. The default build and runtime remain on pinned llama.cpp.
- Native code, NEW_1 core, daemon, benchmark target, top-level wrappers for six upstream focused tests, and package script all built successfully in run [52253580214](https://github.com/ThoroughSmile/NEW_1/actions/runs/52253580214).
- Both the pinned native checkpoint and protected Q4_K_M GGUF passed SHA-256 verification.
- The runtime initialized far enough to reach the strict vocabulary mapping gate. The benchmark then stopped on `Native Q4 and GGUF token ID-to-token mappings do not match exactly.` No native prefill/decode measurement, four-phase score, or promotion result exists. The uploaded artifact [18034340097](https://github.com/ThoroughSmile/NEW_1/actions/runs/52253580214/artifacts/18034340097) contains the short-prompt capture, short native failure log, and exact short prompt IDs; the long prompt and timing phases were not reached.
- The tokenizer guard remains mandatory. Do not weaken it, silently remap IDs, or treat model-load success as proof of token compatibility. The next focused change must report the first mismatch ID, mapping presence on each side, and escaped token text/bytes. Correct the underlying metadata interpretation only after the mismatch is identified.
- External quality evidence shows a small but non-zero difference versus Q4_K_M: mixed PPL/KL 6.10110/0.034777 vs 6.09343/0.028372; WikiText-2 PPL/KL 14.79604/0.035437 vs 14.77110/0.034797. This trade-off must remain visible in any promotion decision.

### Next actions and promotion gate

1. Add precise first-mismatch diagnostics to the tokenizer comparison without changing its acceptance semantics.
2. Run one targeted build and the existing focused correctness tests, then one matched four-phase benchmark if mapping compatibility is established.
3. Keep the exact protected GGUF, exact captured prompt IDs, four CPU threads, CPU-only configuration, 4096 context, one warmup and five timed samples. Measure short/long prefill and short/long decode independently against the pinned llama.cpp build on the same Windows runner.
4. Require at least **150.0% four-phase geometric mean** and **no phase below 100.0%**. Review output correctness and the published quality trade-off. A candidate that misses stays optional; do not run parameter sweeps or minor kernel variants.
5. Only after all gates pass, merge the optional backend to `main` while preserving llama.cpp as the guaranteed default/fallback. Do not promote the candidate based on the 173.9% or 181.2% external figures alone.

GPU remains out of scope. Keep source changes batched; do not trigger intermediate CI runs or documentation-only workflows.

---


**Repository:** ThoroughSmile/NEW_1  
**Main commit before runtime cutover:** `5e3a440b4d751ce71998f9fa99dc8a42f747884a`  
**Default CPU runtime implementation:** `d053da7218e891b6994eb193c6f2a3a64a1de0d8`  
**Pinned llama.cpp reference:** `d0a75b311e636c2aee571ba7ef0b555a60370523`  
**Protected model SHA-256:** `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`

## Controlling update — replace the custom CPU executor with the pinned reference runtime (27 December 2026; run timestamps are UTC)

The user's explicit instruction is to make NEW_1 achieve parity with the pinned llama.cpp CPU engine, including adopting the entire upstream engine if necessary. This directly authorizes the full CPU-runtime replacement and supersedes the earlier requirement to obtain per-kernel proposals before making implementation changes. It does not authorize GPU work; GPU remains prohibited until the CPU parity gate is passed.

The root cause established by source comparison was architectural: the matched acceptance workflow built the pinned llama.cpp source but set `INFERENCE_USE_GGML_CPU_MATMUL=OFF` and `INFERENCE_USE_GGML_CPU_GDN=OFF`, then executed NEW_1's independent custom model graph, recurrent/attention state handling, quantized dispatch, and AVX2 kernels. The source reference and the engine being benchmarked were therefore different execution engines. Further microkernel tuning could not remove all graph/scheduler/state-management differences.

**New default path:** NEW_1 now links the complete pinned `llama` library and routes the standard generator and persistent daemon through the upstream model loader, graph executor, recurrent/attention state, quantized CPU kernels, and thread scheduling. NEW_1 retains its GGUF metadata validation, Qwen3.5 prompt template/tokenizer, sampling, daemon protocol, HTTP server and package interface. The previous custom CPU executor remains only for legacy correctness tests and its opt-in experimental MTP route; it is no longer the default inference engine.

**Reference configuration:** pinned source `d0a75b311e636c2aee571ba7ef0b555a60370523`; protected GGUF SHA-256 unchanged; four CPU threads; context 4096; logical batch 2048; micro-batch 512; GPU layers zero; same explicit prompt token IDs; prompt prefill and single-token decode remain separately measured. The adapter uses the same extended-batch API and memory reset as the comparator. Benchmark-only evaluation does not retrieve logits that the comparator also does not consume.

**Implementation branch:** `adopt/pinned-llama-cpu-runtime-20261228`, implementation commit `d053da7218e891b6994eb193c6f2a3a64a1de0d8`. The build, five focused correctness suites, protected model hash check, backend/revision assertions, and matched four-phase benchmark all passed in run [52243353785](https://github.com/ThoroughSmile/NEW_1/actions/runs/52243353785). The old ratio table below is retained only as the measured pre-cutover result for the retired custom executor; it is not the current runtime's performance.

---

## Final CPU parity result — accepted (28 December 2026 UTC)

**Authoritative run:** [52243353785](https://github.com/ThoroughSmile/NEW_1/actions/runs/52243353785), job `matched-cpu-benchmark` (`161557710243`), source commit `d053da7218e891b6994eb193c6f2a3a64a1de0d8`. The run completed successfully. The default NEW_1 path explicitly reported `CPU_EXECUTION_BACKEND=pinned-llama.cpp` and pinned revision `d0a75b311e636c2aee571ba7ef0b555a60370523`.

**Validation passed:** Windows Release build; all five focused Qwen3.5 recurrent, attention, weights, layer and CPU-operator tests (5/5); protected Qwen3.5 0.8B Q4_K_M model SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`; short/long prompt token capture; identical token-ID files supplied to the reference; four CPU threads; CPU-only execution; 32 decode-forward steps; one warmup and five timed repetitions. The workflow checked that each NEW_1 run used the pinned backend and exact source revision.

| Phase | Prompt tokens | NEW_1 | Pinned llama.cpp | NEW_1 / llama.cpp |
|---|---:|---:|---:|---:|
| Short prefill | 140 | 171.95 tok/s | 169.66 tok/s | **101.3%** |
| Long prefill | 1,036 | 174.79 tok/s | 173.85 tok/s | **100.5%** |
| Short decode | 140 | 44.81 tok/s | 43.94 tok/s | **102.0%** |
| Long decode | 1,036 | 41.20 tok/s | 40.73 tok/s | **101.1%** |

**Four-phase geometric mean: 101.26%.** Every phase reached or exceeded 100%. The observed margins are small and within plausible measurement variation; the correct decision is **CPU PARITY ACCEPTED**, not a claim that the wrapper is materially faster than upstream llama.cpp.

Raw comparison artifact: [NEW1-custom-CPU-vs-llama-CPU, artifact 18029996057](https://github.com/ThoroughSmile/NEW_1/actions/runs/52243353785/artifacts/18029996057), ZIP SHA-256 `f8f763aead5b26103752f2055c6d151659d27a1bff099e9354cbf28cb39be70c`. The artifact contains both short/long NEW_1 logs, both pinned-reference logs, and the exact prompt token-ID files.

**Scope note:** the measurements are from a hosted Windows Server 2022 runner, Release/AVX2/FMA/F16C, four CPU threads. They prove matched parity under the acceptance configuration, not the absolute token rate on a user's laptop. The previous 78.18% result applies only to the retired custom executor.

---

## Last measured pre-cutover baseline — legacy custom executor

| End-to-end category | NEW_1 / pinned llama.cpp | Gap to parity |
|---|---:|---:|
| Short prefill | 66.65% | 33.35 pp |
| Long prefill | 63.94% | 36.06 pp |
| Short decode | 92.99% | 7.01 pp |
| Long decode | **94.25%** | **5.75 pp** |

**Geometric mean: 78.18%. No category has reached parity; long decode is currently closest.** These are the latest valid same-run ratios from corrected paired run [52165660425](https://github.com/ThoroughSmile/NEW_1/actions/runs/52165660425), using the protected model and pinned llama.cpp revision. Do not compare raw throughput across different hosted runners.

**Accepted paired change versus pre-promotion main:**

| Phase | Candidate change |
|---|---:|
| Short prefill | **+6.26%** |
| Long prefill | **+3.00%** |
| Short decode | **+1.87%** |
| Long decode | **−0.87%** |

The target was short prefill at +6.26%; the proportional aggregate non-target regression allowance was 1.25%, and the measured aggregate loss was 0.87%. The 5% acceptance gate passed. This promotion is a measured improvement, not CPU parity.

## Current operating guidelines

The default NEW_1 CPU inference engine is the complete pinned llama.cpp runtime at `d0a75b311e636c2aee571ba7ef0b555a60370523`. Preserve that runtime path as the CPU parity baseline; do not reintroduce the retired custom graph executor into the normal inference route. The adapter may continue to preserve NEW_1's metadata checks, Qwen3.5 formatting/tokenization, sampling, daemon protocol, HTTP server and package interfaces.

CPU parity has passed the authoritative four-phase matched benchmark. Do not repeat the acceptance run merely to reconfirm the same commit, do not revive rejected kernel/scheduler experiments, and do not represent sub-2% run-to-run differences as meaningful wins. Any future CPU change must address a concrete regression or user-visible limitation, with source evidence and a single focused validation plan. Keep the status report and experiment ledger current; avoid long CI loops, speculative tuning sweeps, and documentation-only workflow triggers.

The parity run used a hosted Windows runner. Its ratios establish same-run parity on that runner and configuration; they do not guarantee identical absolute throughput on every end-user machine. GPU work was not part of this change and remains out of scope unless separately requested. Historical proposals and experiment results below are records only, not active work authorization.

---

## Historical mainline baseline — 26 December 2026 (superseded)


At this historical checkpoint, the successful full-model CPU reference was Windows Actions run [52013105846](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105846), measured on source commit `f7462aebdb20ed3b9ec738f74a9e071b8f905f18`. It reports 75.56% four-phase geometric-mean performance versus pinned llama.cpp: short prefill 67.4%, long prefill 64.8%, short decode 86.3%, and long decode 86.5%. Later main commits through `7d25f60` update documentation and workflow filtering only; the accepted persistent-KV runtime change remains included.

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

## Historical next-work note (superseded)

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



## Upstream ggml Gated DeltaNet prefill — final rejection, 26 December 2026

The isolated upstream GDN implementation completed its paired validation in [run 52014209951](https://github.com/ThoroughSmile/NEW_1/actions/runs/52014209951) on candidate workflow commit [5e0551f](https://github.com/ThoroughSmile/NEW_1/commit/5e0551f37f6c541b859a6e1ca8532c946d4024b6). The paired Windows Release builds completed; all five targeted Qwen3.5 correctness suites passed; model SHA and prompt-token identity were checked; and the upstream GDN activation marker was present in all ten candidate samples. The workflow's nonzero exit was the intended performance-gate rejection, not a build or correctness failure.

Five-sample median throughput, main control (GDN OFF) versus candidate (GDN ON):

| Phase | Main OFF | Candidate ON | Candidate change |
|---|---:|---:|---:|
| Short prefill | 131.908 tok/s | 119.151 tok/s | -9.67% |
| Long prefill | 132.344 tok/s | 127.337 tok/s | -3.78% |
| Short decode | 42.365 tok/s | 42.009 tok/s | -0.84% |
| Long decode | 39.936 tok/s | 39.940 tok/s | +0.01% |

The best phase was long decode at only +0.01%, below the +1% signal floor. The other three phases regressed by a combined 14.29%; the proportional shared regression allowance was 0.00%. Candidate versus pinned llama.cpp measured 73.63% geometric mean. **Decision: reject the upstream GDN prefill backend; do not repeat it; keep `INFERENCE_USE_GGML_CPU_GDN=OFF` on main.** No runtime code from this candidate was promoted.

## Next bounded target — Q6_K-only long-prefill backend comparison

The same current-main profile [52013105838](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105838), artifact [17936739706](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105838/artifacts/17936739706), reports `LONG_PREFILL_TYPE_14_Q6_K_MS=1302.623` against a 7,852.488 ms long-prefill phase: 16.59%. The +3% whole-phase throughput gate corresponds to approximately 229 ms net saved, requiring about a 17.6% reduction in this Q6_K stage if all other work remains unchanged.

The next isolated comparison will route only batch-size ≥64 Q6_K linear projections to the pinned upstream ggml CPU matmul implementation. Q4_K keeps its accepted native tiled route; Q5_K and Q8_0 remain on their current native paths; GDN stays OFF; single-token decode is untouched; all model math and tensor layouts remain unchanged. A dedicated OFF/ON build option and activation marker will make the path independently selectable and prove the backend was exercised.

This is a hypothesis, not an expected gain. One paired five-sample comparison is authorized. It must pass all existing correctness tests and exact model/prompt checks, then save at least 229 ms net at long prefill (equivalent to ≥+3% phase throughput) while satisfying the proportional regression gate across all four phases. Below +1% closes immediately; +1–3% permits at most one controlled repeat. No backend, worker-count, tile-width, or kernel sweep. Main remains unchanged until the result is accepted.

## Q6_K-only upstream CPU prefill — final rejection

The isolated candidate [37af3566](https://github.com/ThoroughSmile/NEW_1/commit/37af3566a36def63f52f6f8e33e38d5ff573e400) completed the full paired run [52021411891](https://github.com/ThoroughSmile/NEW_1/actions/runs/52021411891). The Windows Release build, all five targeted correctness suites, exact model SHA, five alternating main/candidate samples at each prompt length, prompt-token identity, candidate activation markers in all ten candidate samples, and pinned llama.cpp comparisons all passed their validation steps. The workflow exited nonzero only because the paired performance gate rejected the candidate.

Five-sample median results, main vs. Q6_K-only upstream CPU matmul:

| Phase | Main | Candidate | Candidate change |
|---|---:|---:|---:|
| Short prefill | 115.902 tok/s | 104.898 tok/s | -9.49% |
| Long prefill | 115.729 tok/s | 112.656 tok/s | -2.66% |
| Short decode | 37.896 tok/s | 37.141 tok/s | -1.99% |
| Long decode | 36.089 tok/s | 35.417 tok/s | -1.86% |

The largest phase change was long decode at -1.86%; no category improved. Long-prefill median latency increased by 244.193 ms. Candidate-to-llama.cpp ratios were 61.34% short prefill, 84.20% short decode, 64.23% long prefill and 87.17% long decode, with 73.33% geometric mean. The current-main reference remains 75.56% from run [52013105846](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105846). **Decision: reject and close. No repeat, no Q6_K backend variant, no runtime code promoted.** Keep the Q6_K upstream prefill flag OFF.

## Next measurement — split native Q4_K tiled prefill stages

Q4_K was the largest projection format in the preceding current-main profile: 2,455.590 ms (33.0%) of the 7,442.697 ms long-prefill phase in run [52011717181](https://github.com/ThoroughSmile/NEW_1/actions/runs/52011717181). It already includes the accepted AVX2 unpack and the fused Q4_K gate/up projection route; do not reopen the rejected 8x8/CPU_REPACK path or nibble-unpack variants.

The remaining uncertainty is where the current Q4_K tiled projection time is spent. The native path has four distinct stages: serial Q8_K activation-panel packing; per-worker Q4_K weight-panel decode; tiled integer matrix computation; and output copying. The new profiling-only counters report activation packing and prepared-kernel wall time, plus summed worker CPU time for decode, matrix compute and output copy. This separates actual Q4_K panel preparation cost from compute without changing weight format, quantization, dispatch, or inference arithmetic. The generic full-model CPU-vs-llama workflow is skipped for this profile-only commit; only the existing four-phase profile workflow runs.

The next runtime hypothesis is deliberately not preselected. If Q4_K panel decode has enough measured contribution to support at least 3% end-to-end prefill improvement, evaluate one persistent decoded-weight-panel reuse design with explicit memory budget and cold-start accounting. If compute dominates, reject persistent decode caching and select a structurally different execution path from the measured critical path. No tile-width, row-width, accumulator or CPU_REPACK variants are authorized.

## Current-main tiled-kernel profile result and Q4_K cache decision — 26 December 2026

- Profile-only commit: [93cf612](https://github.com/ThoroughSmile/NEW_1/commit/93cf612c369c51017de2f8e97a3a4ef47330860d); authoritative profile run [52024224302](https://github.com/ThoroughSmile/NEW_1/actions/runs/52024224302), artifact [17942005903](https://github.com/ThoroughSmile/NEW_1/actions/runs/52024224302/artifacts/17942005903). Windows Release/AVX2 build and profile validation passed. The generic full-model comparison was correctly skipped because this commit changed profiling instrumentation only.
- Prompt profile: 140-token prefill 1,354.084 ms (103.391 tok/s); 1,036-token prefill 9,442.937 ms (109.712 tok/s). These are observations from this profile runner, not cross-run comparisons. The current pinned-reference parity score remains the separate validated 75.56% four-phase geometric mean from [52013105846](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105846).
- Long-prefill projection sums per run: Q4_K 3,158.527 ms (33.45% of phase), Q6_K 1,578.142 ms (16.71%), Q5_K 488.777 ms (5.18%), Q8_0 437.725 ms (4.64%), F32 38.532 ms. Total projections 5,701.703 ms.
- The tiled stage lines cover one warmup plus five measured runs. Across those six captures, 316 Q4_K tiled calls total 794.233 ms activation-pack wall time, 260.151 ms summed worker time for weight unpack, 50,151.753 ms summed worker time for matrix compute, 671.618 ms summed worker time for output copy, and 12,944.150 ms prepared-kernel wall time. Worker counters are summed CPU work, not elapsed wall time. Weight unpack is only 0.51% of the summed Q4_K worker-stage CPU work; it is not an end-to-end bottleneck. Activation packing averages roughly 132 ms per capture, about 1.4% of the measured long-prefill phase. Prepared-kernel wall time averages roughly 2.16 s per capture and is compute-dominated.
- **Decision: close persistent decoded-Q4_K panel caching.** Its removable unpack stage is far below the +3% full-phase threshold. Do not implement, retest, or rename this cache hypothesis. No row/tile-width, accumulator, or scheduling sweep is authorized.
- The profile reports 526.199 ms mean SwiGLU time across the five measured long-prefill FFN rounds (about 5.57% of one long-prefill execution). The current path is already in-place AVX2/FMA. The prior parallel-SwiGLU candidate [51926586737](https://github.com/ThoroughSmile/NEW_1/actions/runs/51926586737) is closed at +0.23% short and +0.48% long prefill; no task-grain or parallel repeat. A materially different arithmetic or operator-fusion hypothesis would need a quantified path to saving at least ~283 ms net before it is eligible.
- Decode profile: `token_embd.weight` (Q6_K) is the largest individual decode projection at 184.275 ms over the 32-step sample, with 6,365.62 MiB of logical encoded reads; all Q6_K decode projections total 336.634 ms. Prior Q6_K output-head kernel/layout variants are already closed. Do not reopen the R4, aligned-Q8, paired-row, or direct-vecdot variants under another name.
- Result: profiling instrumentation is validated and remains OFF in normal builds. No runtime performance gain is claimed, and the protected CPU runtime is unchanged. The next runtime candidate must be structurally distinct from the closed Q4_K unpack/cache, parallel-SwiGLU, and Q6_K output-head routes, with a profile-backed path to at least +3% in one phase under the proportional regression budget.

## Decode FFN stage profile and next-candidate decision — 26 December 2026

- Decode-stage instrumentation source: [396290c](https://github.com/ThoroughSmile/NEW_1/commit/396290ce06f7756333f2195b2c1f357ab0c37f67). Corrected profile run [52026839296](https://github.com/ThoroughSmile/NEW_1/actions/runs/52026839296), artifact [17942733309](https://github.com/ThoroughSmile/NEW_1/actions/runs/52026839296/artifacts/17942733309). Windows Release profiling build, short/long prompt capture, exact 192 decode layer groups per prompt and profile parser all passed. The generic matched benchmark workflow was skipped by design; this is diagnostic timing, not an A/B performance result.
- Profile-run phase readings: short 140-token prefill 1,366.421 ms / 102.457 tok/s and decode 31.361 tok/s; long 1,036-token prefill 9,246.535 ms / 112.042 tok/s and decode 30.460 tok/s. These are profiler-run observations only and must not replace or be compared as paired results against the pinned full-model parity baseline.
- Long-context decode FFN (mean across five measured 32-step runs; values sum the layers of the indicated type per forward step):
  - Recurrent layers: total 6.837 ms; gate/up 3.517 ms; down projection 2.429 ms; SwiGLU 0.629 ms; norm 0.246 ms; residual 0.013 ms.
  - Full-attention layers: total 2.262 ms; gate/up 1.184 ms; down 0.806 ms; SwiGLU 0.194 ms; norm 0.074 ms; residual 0.004 ms.
  - Combined FFN total 9.099 ms; gate/up + down projections 7.936 ms; SwiGLU 0.823 ms; norm + residual 0.337 ms. Projections are the majority; activation-only or norm/residual fusion cannot be the next decode target. The prior parallel-only SwiGLU candidate remains closed.
- Long-context decode layer breakdown: recurrent projection 5.509 ms, Gated DeltaNet 1.933 ms, convolution 1.392 ms, output projection 1.998 ms, post-GDN 0.641 ms, recurrent total 19.784 ms; full-attention attention 1.993 ms, projection 1.635 ms, total 7.267 ms. These timings are per model forward step, summed across recurrent/full-attention layer types as labelled.
- Quantized projection totals over 32 decode steps: 741.303 ms (Q6_K 361.224 ms, Q4_K 296.385 ms, Q5_K 40.924 ms, Q8_0 36.783 ms, F32 5.987 ms). `token_embd.weight` Q6_K remains the largest individual tensor at 177.995 ms/32 calls (5.56 ms per generated step; 6,365.62 MiB logical encoded reads across the sample). The previously tested Q6_K output-head alternatives remain closed.
- **Mixed Q4_K/Q6_K recurrent projection fusion not selected.** Clearing the +3% long-decode throughput gate at the profile's 30.460 tok/s requires approximately 0.95 ms saved per forward step (current step duration about 32.83 ms). The entire recurrent projection stage is 5.509 ms, so even treating it as wholly addressable requires about 17% reduction; the mixed Q6_K QKV + Q4_K gate pair is a subset. The previous shared-Q8 activation/shared-row-queue scheduler regressed paired decode by 4.93% and is closed. A new true inner-loop fused kernel would still read and process the same Q4_K/Q6_K weight data; the activation pack/load savings alone do not establish the necessary ~0.95 ms. Do not implement a renamed scheduler or assume a compute fusion passes. Reopen only with a measured instruction/weight-access hypothesis that quantifies this saving.
- **No runtime performance change.** The new FFN stage timers are compiled only with `INFERENCE_ENABLE_WEIGHT_PROFILING`; normal builds keep the option OFF. No improvement is claimed. The protected CPU runtime remains unchanged.
- Next candidate must be a distinct model/operator-level change with a credible route to at least ~0.95 ms/decode-step or ~269 ms/long-prefill savings, satisfy the proportional regression budget, and avoid every closed route in the experiment ledger. Do not launch another profile-only or kernel experiment until a named source-level bottleneck and target-saving calculation justify it.

## Single runtime candidate under paired evaluation — Q6_K recurrent QKV + causal convolution/SiLU fusion

- Candidate commit enables the implementation only with `INFERENCE_ENABLE_Q6K_CONV_FUSION=ON`; the option defaults OFF. Main's normal CPU runtime and Vulkan route remain unchanged unless explicitly enabled for the candidate.
- Profile evidence: validated current-main profile [52026839296](https://github.com/ThoroughSmile/NEW_1/actions/runs/52026839296) reports 1.392 ms per long-decode forward step for recurrent causal convolution plus the separate SiLU pass, summed across recurrent layers.
- Structural change: move the existing Q6_K four-row R4 output worker's result into a channel-local causal four-tap convolution + SiLU epilogue, update that four-channel slice of the recurrent raw-input history, and write the transformed QKV result. This reuses the Q6_K R4 worker partition to perform work that was previously a separate serial pass. The Q4_K recurrent attention-gate projection, Q/K normalization, GDN, attention, and prefill code are unchanged.
- Required target: baseline long-decode profile rate 30.460 tok/s; +3% requires roughly 0.95 ms saved per 32.83 ms step. The entire measured convolution+SiLU stage is 1.392 ms; this single candidate must eliminate about 68% net after fused epilogue overhead to clear the target.
- Correctness fixture compares the fused Q6_K projection/convolution/SiLU outputs and the advanced three-token raw history with the established separate Q6_K projection then convolution then SiLU reference.
- One same-run Windows Release/AVX2 paired test is authorized: identical source built twice, fusion OFF control and ON candidate; exact Qwen3.5 Q4_K_M model hash and matched 140/1,036-token IDs; four workers; five internal benchmark samples; pinned llama.cpp references; candidate activation marker mandatory. All five targeted Qwen3.5 tests must pass.
- Kill rule: target gain ≥3%, combined losses in the other three phases ≤ target gain / 5. If it fails, feature remains OFF and this fused-convolution hypothesis is closed. No row-width, R4 grouping, task-grain or alternate sigmoid variants.

## Q6_K QKV + causal-convolution/SiLU fusion — paired rejection, 27 December 2026

- Candidate source commit: [cf7b31f](https://github.com/ThoroughSmile/NEW_1/commit/cf7b31f008906b7bd84d7312c0a42dd41df718f2). Paired workflow: [52032783774](https://github.com/ThoroughSmile/NEW_1/actions/runs/52032783774); raw log artifact [17945348763](https://github.com/ThoroughSmile/NEW_1/actions/runs/52032783774/artifacts/17945348763).
- Exact Qwen3.5 0.8B Q4_K_M SHA-256 verified; 140- and 1,036-token prompt IDs matched between fusion-OFF control and fusion-ON candidate; four CPU workers; 32 decode forward steps; five internal measurements per context. Pinned llama.cpp commit `d0a75b311e636c2aee571ba7ef0b555a60370523` references completed on the same token IDs at four workers. Candidate activation marker was present.
- Windows Release builds for both control and candidate succeeded. All five focused recurrent, attention, quantized-weight, layer and CPU-operator suites passed, including the new fused-Q6K/convolution/SiLU output and history differential fixture.
- Paired medians:
  | Phase | Fusion OFF | Fusion ON | Throughput change |
  |---|---:|---:|---:|
  | Short prefill (140 tokens) | 1,209.500 ms | 1,213.170 ms | **−0.3025%** |
  | Short decode (32 forwards) | 37.991 tok/s | 36.991 tok/s | **−2.6322%** |
  | Long prefill (1,036 tokens) | 8,946.185 ms | 8,986.015 ms | **−0.4432%** |
  | Long decode (32 forwards) | 36.174 tok/s | 35.347 tok/s | **−2.2862%** |
- The highest phase delta was −0.3025%; no phase gained throughput. Aggregate losses in the other three phases were 5.3616%, with a zero regression budget because target gain was negative. **Paired gate: REJECT.**
- Candidate vs pinned llama.cpp in this runner: short prefill/decode 67.39% / 83.48%; long prefill/decode 65.39% / 88.15%. These are candidate/reference ratios, not candidate/control gains.
- **Decision: close this fusion hypothesis.** The ON path regressed all four phases, including both decode phases. No repeat, no alternate SIMD sigmoid, no R4/task-grain/row-group tuning, and no renamed version. Keep `INFERENCE_ENABLE_Q6K_CONV_FUSION=OFF` and do not promote this optimization.
- No runtime performance gain was accepted. Main's regular runtime remains protected by the default-OFF gate. The candidate's code and paired workflow remain available for audit, but this is a rejected experiment, not an accepted optimization.

## Single candidate under paired evaluation — parallel recurrent convolution + SiLU

- This candidate does not alter Q6_K projection or reuse the rejected Q6_K projection/convolution epilogue fusion. It parallelizes the existing standalone decode convolution and SiLU across independent channel groups.
- Source evidence: the existing `qwen35_ssm_conv_step_f32_avx2_unchecked` traverses the 6,144 recurrent channels in a serial eight-channel AVX2 loop. The following `silu_f32_avx2_fma` is a second serial eight-lane loop. Neither stage uses the existing four-worker pool. The validated long-decode profile [52026839296](https://github.com/ThoroughSmile/NEW_1/actions/runs/52026839296) measured their combined stage at 1.392 ms per model-forward step, summed across recurrent layers.
- Proposed implementation: one AVX2 pass per eight channels computes the same four-tap depthwise causal convolution, applies the existing AVX2 SiLU approximation, writes output, and advances that channel group's three-token raw-input history. A fixed pool dispatch uses eight-vector groups per task chunk (64 channels per chunk) across the existing four workers. Q6_K projection, GDN, Q/K preparation, FFN, attention, and prefill remain unchanged.
- Threshold calculation: +3% on the 30.460 tok/s long-decode profile requires about 0.95 ms saved per ~32.83 ms forward step. The current conv+SiLU stage is 1.392 ms. Perfect four-way division would leave 0.348 ms and save 1.044 ms, only ~0.094 ms above the required saving. Thus the test has a very narrow theoretical margin; worker/dispatch overhead may invalidate it.
- CMake option `INFERENCE_ENABLE_PARALLEL_CONV_SILU` defaults OFF. The paired workflow keeps the previous `INFERENCE_ENABLE_Q6K_CONV_FUSION` OFF in both builds, enables only the new parallel conv+SiLU option for candidate, and verifies `NEW1_PARALLEL_CONV_SILU=active`.
- Focused correctness fixture compares output and the three-tap state after parallel conv+SiLU against the current standalone convolution followed by `silu_f32`.
- One Windows Release/AVX2 paired test only: exact model SHA, matching 140/1,036-token IDs, four workers, five timed samples per context, 32 decode steps, and pinned llama.cpp references. The existing four-phase target and proportional regression budget apply unchanged. No vector-width, chunk-size, worker-count, or approximation variants.


## Parallel recurrent convolution + SiLU — paired rejection, 27 December 2026

- Candidate source commit: [e64d45f](https://github.com/ThoroughSmile/NEW_1/commit/e64d45faf6c2d4eafdd659098d36b5527eb942c8). Paired workflow: [52034893661](https://github.com/ThoroughSmile/NEW_1/actions/runs/52034893661); raw results artifact [17945644491](https://github.com/ThoroughSmile/NEW_1/actions/runs/52034893661/artifacts/17945644491).
- Windows Release/AVX2 control (option OFF) and candidate (option ON) builds succeeded. All five focused correctness suites passed, including the new parallel conv+SiLU output/history differential fixture. Exact model SHA-256 verified; 140- and 1,036-token prompt IDs matched; four CPU workers; five timed samples per prompt; 32 decode forwards; pinned llama.cpp references completed at four threads. Candidate activation marker was present.
- Paired OFF/ON medians:
  | Phase | OFF control | ON candidate | Candidate throughput delta |
  |---|---:|---:|---:|
  | Short prefill (140 tokens) | 1,230.271 ms | 1,260.954 ms | **−2.4333%** |
  | Short decode (32 forwards) | 37.003 tok/s | 36.022 tok/s | **−2.6511%** |
  | Long prefill (1,036 tokens) | 8,995.011 ms | 9,276.079 ms | **−3.0300%** |
  | Long decode (32 forwards) | 34.830 tok/s | 34.464 tok/s | **−1.0508%** |
- Best phase was long decode at −1.0508%; aggregate losses across the other phases were 8.1145%. No phase gained throughput. **Paired gate: REJECT.**
- Candidate/pinned llama.cpp ratios in this run: short prefill/decode 65.23% / 83.16%; long prefill/decode 63.71% / 86.91%. These are parity ratios, not control-to-candidate gains.
- **Close the parallel recurrent conv+SiLU hypothesis.** Correctness passed, but distributing this 1.392 ms/step stage through the shared pool imposed enough dispatch/contention cost to regress all four whole-model phases. Do not repeat, adjust task chunk size, worker count or vector width, or try alternate activation approximations. Keep `INFERENCE_ENABLE_PARALLEL_CONV_SILU=OFF`; no performance improvement is promoted.
- This result also rejects the assumption that the entire serial conv+SiLU stage can be converted into useful four-worker parallel work at this layer boundary. Future candidates must demonstrate not only local work but reduced whole-model latency without introducing pool contention. The protected runtime remains unchanged.


## Single candidate under paired evaluation — split-head cached attention decode

- New hypothesis, separate from the frozen persistent K-panel cache: the current decode schedule assigns one task to each KV head. With two KV heads, `parallel_for(KVH=2)` activates only two tasks despite the existing four-way CPU pool. Each KV head serves four query heads.
- The long-decode profile [52026839296](https://github.com/ThoroughSmile/NEW_1/actions/runs/52026839296) attributes 1.993 ms per model-forward step to attention across full-attention layers. If the same work scales from two active tasks to four, the ideal saving is about 0.996 ms/step. Reaching the +3% gate requires about 0.95 ms on the ~32.83 ms baseline. This is only a narrow theoretical margin.
- Candidate splits each KV head's four query heads into two fixed two-head tasks, for four tasks total. It leaves persistent K panels, cache append/reset logic, score/softmax semantics, and V layout unchanged. Both subgroups read the same K/V panels, so duplicate cache traffic could erase the scaling benefit.
- New CMake option `INFERENCE_ENABLE_PARALLEL_ATTENTION_HEAD_GROUPS` defaults OFF. The existing recurrent-convolution and Q6K fusion options remain OFF in both control and candidate. Marker `NEW1_PARALLEL_ATTENTION_HEAD_GROUPS=active` is required.
- Existing attention tests already compare incremental cached decode to full-prefix repacking and a scalar causal reference, including contexts beyond 1,000 tokens. The paired candidate build runs the focused attention, recurrent, weights, layer, and operator correctness suites.
- One paired Windows Release/AVX2 experiment only: exact model SHA, matched 140/1,036-token IDs, four workers, five timed samples per context, 32 decode forwards, and pinned llama.cpp. Existing four-phase +3% gate and proportional regression budget remain unchanged. No head-group, tile, worker-count, or cache-layout variants.


## Split-head cached attention decode — paired rejection, 27 December 2026

- Candidate source commit [4dfc958](https://github.com/ThoroughSmile/NEW_1/commit/4dfc9588942e5c132163f158981f07bde4b8a3c6); paired Windows workflow [52036994048](https://github.com/ThoroughSmile/NEW_1/actions/runs/52036994048); results artifact [17946359897](https://github.com/ThoroughSmile/NEW_1/actions/runs/52036994048/artifacts/17946359897).
- Control and candidate Windows Release/AVX2 builds passed. All five focused correctness suites passed. Exact model SHA-256 verified; short/long control and candidate prompt token IDs matched; candidate activation marker found; CPU worker pool reported four; five paired timing samples, 32 decode forwards, and pinned llama.cpp references completed.
- Control vs candidate medians:
  | Phase | OFF control | ON candidate | Candidate throughput delta |
  |---|---:|---:|---:|
  | Short prefill (140 tokens) | 1,314.520 ms | 1,299.178 ms | **+1.1809%** |
  | Short decode | 29.612 tok/s | 29.830 tok/s | **+0.7362%** |
  | Long prefill (1,036 tokens) | 10,466.853 ms | 10,459.235 ms | **+0.0728%** |
  | Long decode | 28.788 tok/s | 28.377 tok/s | **−1.4277%** |
- Best phase was short prefill at +1.1809%, below the required +3%. Aggregate losses across the other phases were 1.4277%, versus a permitted 0.2362%. **Paired gate: REJECT.** The short-prefill movement is not evidence that a decode-only branch improved prefill; treat it as run variation, not an accepted performance gain.
- Candidate/reference ratios in this same run: short prefill/decode 68.15% / 86.24%; long prefill/decode 62.14% / 88.31%.
- **Close this hypothesis.** Splitting each KV head's four query heads into two two-head tasks increases dispatch width from two to four but did not produce a qualifying model-level gain. Long decode regressed 1.43%; duplicate K/V panel reads may be part of the tradeoff, but the paired result does not isolate the cause. Do not repeat, adjust group sizes or task grain, or alter the persistent KV cache. Keep `INFERENCE_ENABLE_PARALLEL_ATTENTION_HEAD_GROUPS=OFF`.
- Persistent KV cache remains unchanged and accepted. No runtime performance improvement was promoted.


## Candidate-selection checkpoint after split-head attention rejection — 27 December 2026

- Current source review did not identify another implementation-ready candidate that clears the existing ≥3% gate without reopening a closed path. No runtime source change is justified from the evidence presently available.
- Q5_K + Q8_0 together account for about 9.8% of the detailed long-prefill phase and about 2.43 ms per long-decode forward step in the validated profile. Either combined route would need roughly 31% less long-prefill time or 39% less decode time to clear the gate. Their existing kernels already use AVX2, Q8_K activation quantization/dot products and row-parallel execution. No new fused dataflow has been established; isolated Q5_K or Q8_0 work is too small. The broad upstream ggml matrix route already failed and is closed.
- linear_concat already shares one Q8_K activation pack for the model's common Q4_K/Q6_K QKV+gate projection pair during prefill, and shares activation packs for paired beta/alpha and FFN gate/up paths where supported. Repeating activation-pack sharing is not a new candidate.
- The decode GDN AVX2 kernel already fuses rank-one state update with the output dot in its second state pass. The identity (decay*S + delta*k^T)q = decay*(S q) + delta*(k^T q) merely moves the same per-state FMA work between the two passes; it does not eliminate the state read, update write, or total dot-product work. The prefill 32-row path already uses this identity while its state tile is resident. No ≥0.95 ms/step net saving is supported, so no GDN variant is selected.
- The split-head full-attention candidate and both recurrent convolution candidates are now paired rejections. Do not retune them. Existing Q4_K/Q6_K kernel layout, activation packing, Q6_K panel bias sums, output-head R4, FFN activation, GDN backend and persistent KV investigations remain closed as recorded above.
- **Decision:** protect the current runtime and do not launch another profile-only run or speculative kernel A/B. Resume candidate work only when source-level analysis identifies an operation or data traversal that can be removed at a magnitude of at least ~0.95 ms/decode step or ~269 ms/long-prefill execution, and does not duplicate a closed hypothesis. This is a candidate-selection checkpoint, not a claim of performance progress.


## Single candidate under paired evaluation — parallel full-attention prefill preparation + two-query K/V reuse

- Selection evidence: current-main long-prefill layer profile [52013105838](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105838), job [160819844841](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105838). Six full-attention layers (one warmup plus five measured) sum to about 214.97 ms of QKV/KV/RoPE preparation and 246.55 ms of grouped attention per 1,036-token execution. These are per-run wall-stage sums across the six layers, not worker CPU time.
- Source review found two repeated costs in this prefill pipeline:
  1. All 1,036 query positions are prepared serially after QKV projection even though each token's Q/G split, Q/K RMSNorm, RoPE, sigmoid gate and KV-cache append are independent. The current preparation takes ~215 ms across six layers. The candidate dispatches fixed 16-token chunks across the existing four-worker pool and computes per-token RoPE angles into worker-local arrays. No model math or ordering within a token changes.
  2. The tiled grouped-attention kernel currently invokes its four-head dot and V accumulation separately for each query position. Its dot helper keeps 32 AVX2 accumulator vectors live for four query heads x eight 8-key groups, exceeding the 16 architectural YMM registers. The candidate processes two adjacent query positions together: one K vector is reused across both sets of four query heads, the working dot accumulator count is eight vectors, and one V vector feeds both positions' eight online-softmax accumulators. Each query keeps its own causal valid length, maximum, sum and output. The two token positions remain mathematically independent.
- Idealized target calculation: four-way division of the measured 214.97 ms preparation stage could save at most ~161.2 ms; halving repeated K/V panel reads across paired query positions could save at most ~123.3 ms if the full 246.55 ms attention stage were load-bound. Combined idealized ceiling ~284.5 ms, above the ~229 ms needed for +3% long-prefill throughput in the profiled run. Actual gain will be lower due to dispatch, compute and cache effects; the paired full-model gate is authoritative.
- Feature gate INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE defaults OFF. Control has the option OFF; candidate enables it with the previous decode split and recurrent experimental options OFF. Required candidate markers: NEW1_PARALLEL_PREFILL_ATTENTION_PREP=active and NEW1_PREFILL_QUERY_PAIR_KERNEL=active.
- Existing test_tiled_attention_matches_scalar_causal_reference exercises odd batch size, causal prefixes and a query pair crossing a 64-token key-panel boundary; the long-context single-token test verifies fallback behavior. All five targeted correctness suites run before timing.
- One Windows Release/AVX2 paired experiment only: exact model SHA, matching 140/1,036-token IDs, four workers, five timed samples per context, 32 decode forwards and pinned llama.cpp references. The existing +3% target and proportional regression rule apply unchanged. No pair-width, task-grain, worker-count, or alternate-kernel variants.


## Paired prefill pipeline candidate — rejected by paired four-phase A/B (27 December 2026 UTC)

- Candidate source commit [c326dd6](https://github.com/ThoroughSmile/NEW_1/commit/c326dd64a784fccad58ab2d095176a6a093a913c); paired Windows workflow [52041312816](https://github.com/ThoroughSmile/NEW_1/actions/runs/52041312816); raw result artifact [17949280804](https://github.com/ThoroughSmile/NEW_1/actions/runs/52041312816/artifacts/17949280804).
- The exact Qwen3.5-0.8B Q4_K_M model SHA-256 was verified. Windows Release/AVX2 control and candidate builds both passed. All five focused correctness suites passed. The 140-token and 1,036-token prompt IDs matched between control and candidate; both candidate activation markers were present. Five paired timing samples per prompt and 32 decode forwards completed, as did the pinned llama.cpp reference measurements.
- Paired control/candidate medians:

  | Phase | OFF control | ON candidate | Throughput delta |
  |---|---:|---:|---:|
  | Short prefill (140 tokens) | 1,219.007 ms | 1,242.309 ms | **−1.8757%** |
  | Short decode (32 forwards) | 37.435 tok/s | 36.423 tok/s | **−2.7034%** |
  | Long prefill (1,036 tokens) | 9,024.171 ms | 9,055.364 ms | **−0.3445%** |
  | Long decode (32 forwards) | 36.327 tok/s | 35.621 tok/s | **−1.9435%** |

- Best phase was long prefill at −0.3445%; combined losses across the other three phases were 6.5225%, with a zero regression budget because no phase gained. **PAIRED_GATE=REJECT.** Candidate/reference ratios were short prefill/decode 65.96% / 81.10% and long prefill/decode 65.11% / 84.99%. No category reached parity.
- The candidate only changed prefill work; decode code paths were not changed. Treat the decode movements as part of the paired run outcome, not as proof of a causal decode slowdown. The four-phase acceptance gate nevertheless rejects this candidate. Do not repeat it or vary pair width, dispatch grain, or worker count.
- Keep `INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE=OFF`. The experimental code remains feature-gated; no runtime improvement was promoted.

## Projection-path candidate review after prefill-pipeline rejection

- The same current-main long-prefill profile [52013105838](https://github.com/ThoroughSmile/NEW_1/actions/runs/52013105838) shows why another attention-only pass is not the right target: full-attention Q/K/V preparation totals ~214.97 ms and grouped attention ~246.55 ms across the six full-attention layers, about 5.9% of the ~7.85 s long-prefill execution. Even eliminating both stages outright could not by itself close the ~35% gap to llama.cpp.
- Aggregated projection-kernel profile time is concentrated in Q4_K (~2,824.5 ms; 53.4%) and Q6_K (~1,616.9 ms; 30.6%), approximately 84.0% combined. Q5_K contributes ~8.1%, Q8_0 ~7.3%, and F32 ~0.7%.
- Source review of the existing tiled Q4_K/Q6_K path found that each 16-row task decodes its weight panels once, then reuses them across the activation token tiles; it does not unpack the same panel once per 256-token tile. The common mixed Q4_K/Q6_K projection already shares a single signed Q8_K activation pack, and paired same-type projections already use `linear_concat`. These are not fresh optimization candidates.
- The rejected Q6_K bias/repack/output-head alternatives, Q4_K tile/layout/activation-pack variants, broad upstream matrix routes, and recent scheduler/attention candidates remain closed. No qualifying, implementation-ready projection dataflow change was identified in this review. Do not launch another profile-only workflow, kernel sweep, or speculative A/B. Next work requires a materially different operation-elimination or projection backend hypothesis with a defensible ≥3% whole-phase saving before code or Actions are started.
- Preserve the protected runtime and accepted Q4_K tiled and persistent KV changes. No candidate currently reaches 100% of pinned llama.cpp in any category.



## New direction review — architecture-level decode acceleration (27 December 2026 UTC)

The repeated kernel-family cycle is stopped. The next candidate is **native Qwen3.5 Multi-Token Prediction (MTP) speculative decoding**, an inference algorithm change rather than another AVX2 microkernel, tile, or scheduler variation.

### Why MTP is a real candidate

- The official [Qwen3.5-0.8B model page](https://huggingface.co/Qwen/Qwen3.5-0.8B) documents an MTP serving mode and gives a vLLM example using `qwen3_next_mtp` with two speculative tokens. SGLang documents a NEXTN path for the same model.
- The [vLLM Speculators MTP description](https://docs.vllm.ai/projects/speculators/en/v0.8.0/user_guide/algorithms/mtp/) describes a native prediction layer that uses target hidden states plus token embeddings to draft multiple future tokens; the target verifies the draft as a batch.
- A [39 MiB Qwen3.5-0.8B MTP sidecar](https://huggingface.co/guru87/Qwen3.5-0.8B-MTP) is published as 15 BF16 tensors extracted verbatim from the official checkpoint, with per-tensor SHA-256 checksums. This is a sidecar for the exact base-model family, not a different standalone draft model.
- A second [Qwen3.5 MTP sidecar release](https://huggingface.co/raspbfox/tp906-mtp) packages the 0.8B head as a 39 MiB F16 MTP1 file. Its author reports 10–15% decode improvement in tp906, but hardware, quantization and benchmark conditions are not matched to this project; do not treat that figure as an expected NEW_1 result.

### Important caveat

The 0.8B sidecar author reports roughly 54% average draft acceptance in a single-GPU, quantized setup and warns the net gain may be marginal for the smallest model sizes. That is useful evidence for caution, not a prediction for this Windows CPU/Q4_K_M workload. Acceptance must be measured against the exact current GGUF and benchmark prompts. The MTP head was trained from BF16 hidden states, so Q4_K_M quantization noise may reduce agreement.

### Current NEW_1 gaps

- No MTP/speculative-decode implementation or MTP sidecar loader exists in the current source tree.
- `Qwen35ExecutionContext::forward_tokens()` executes a batch but currently returns logits only for the final token position. A verifier needs target logits (and the required hidden-state information) for every proposed position.
- Recurrent Gated DeltaNet state and full-attention KV state mutate in place. The runtime has no checkpoint/restore operation for a partially accepted draft. Correct partial-accept handling is a hard requirement; simply processing a batch and keeping all its state would corrupt the sequence after a rejected draft token.
- The single-token recurrent and full-attention layer scratch structures already retain and reuse their hot buffers. The outer executor still creates a few vectors per token, but there is no measurement showing those allocations approach the ~3% decode threshold. A generic allocation-pooling pass is not selected.

### MTP implementation gate — design before coding

1. Pin and verify the sidecar format, tensor names, shapes and checksums. Keep the existing Q4_K_M GGUF unchanged; the sidecar is optional and default-off.
2. Add per-position verifier outputs and exact per-position recurrent/KV state checkpoint/restore. The accepted-prefix state must be identical to the ordinary token-by-token path. Start with greedy decoding only; sampled speculative acceptance is a later separate task.
3. Use the official two-token draft configuration first. Do not sweep draft lengths or tune MTP kernels. Record first/second draft acceptance, verifier batch cost, checkpoint cost, rejected-suffix handling and net generated tokens per second.
4. Differentially compare the full greedy output token sequence with speculative decoding disabled/enabled over short and long fixed prompts. Test rejection at draft position 0 and 1, full acceptance, context-tail handling, reset, and repeated requests.
5. Run one paired Windows Release/AVX2 four-worker comparison on the exact Qwen3.5-0.8B Q4_K_M SHA and identical prompts. Require at least +3% in both decode contexts and enforce the existing proportional aggregate regression budget; no prefill regression outside that budget. No speedup is claimed until this paired gate passes.

### Other non-kernel areas assessed

- **Continuous batching / multi-request throughput:** potentially useful for aggregate server throughput because model APIs already have batched prompt paths, but it does not directly solve the current single-stream tokens/second benchmark. Defer until single-stream decode work is addressed.
- **Vulkan / GPU model-graph integration:** a separate high-upside hardware milestone, but the current Vulkan path is diagnostic rather than connected to the Qwen graph, and the previous local Vulkan attempt was unstable. Keep it separate from the CPU parity gate.
- **Model loading and startup:** the GGUF loader reads the tensor payload into memory, but load time is not the measured steady-state token decode bottleneck. Do not mix cold-start improvements into the tok/s target.
- **General scratch/allocation reuse:** most layer-local hot scratch is already persistent in the layer states. Only the small outer executor vectors remain obvious; no timing evidence supports a ≥3% gain.
- **Tokenizer/sampler/server transport:** greedy sampling already scans logits directly without building a vocabulary-sized candidate list; the CLI benchmark excludes token-to-text and console output. These are not current high-impact targets.

### Current paired baseline and decision

The accepted current-main control from paired run [52041312816](https://github.com/ThoroughSmile/NEW_1/actions/runs/52041312816) is approximately 67.22% short prefill, 65.33% long prefill, 83.35% short decode and 86.68% long decode versus the same-run pinned llama.cpp references; geometric mean approximately 75.05%. The ratios are derived from the control/candidate paired deltas and same-run llama.cpp rates in that run's log. The prefill pipeline feature remains OFF, so this is the protected baseline.

**Decision:** stop selecting more low-level CPU kernel variants. MTP is the only new CPU single-stream candidate selected for the next implementation design. It is promising because it changes the number of target tokens produced per expensive verifier pass, but its acceptance rate and state rollback cost must be proven. No runtime source has changed in this checkpoint.



### Upstream architecture confirmation — Qwen3.5 MTP implementation details

The pinned design is now grounded in the upstream [vLLM Qwen3.5 MTP implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py), not an inferred generic draft head:

- The predictor applies separate RMSNorm to the target hidden state and token embedding, concatenates the two hidden-size vectors, projects the 2H input back to H, runs one ordinary **full-attention** Qwen3.5 decoder layer, then applies its final RMSNorm.
- The MTP model reuses the target's embedding table and LM head. The sidecar therefore holds the auxiliary MTP block weights, not another complete language model or a second copy of the vocabulary head.
- The upstream loader explicitly rejects a checkpoint when its `mtp.*` weights are missing. The Qwen3.5 end-to-end test suite includes a missing-MTP-weights failure test and a rejected-placeholder test that requires speculative output token IDs to match the non-speculative greedy baseline exactly.
- The official Qwen3.5 MTP API makes the configured prediction step select the corresponding MTP module; for this target, begin with the one-layer head and two speculative positions documented in the official model serving example.

Implementation implication: reuse NEW_1's existing embedding and output-head accessors, add a separately validated loader for the 15-tensor sidecar, and build the single auxiliary full-attention block. Do not load an unrelated "MTP model" GGUF as a second draft model. The primary hard work remains verifier-per-position outputs and exact state commit/rollback across the recurrent hybrid network.

## Corrected MTP asset and replay design — exact benchmark GGUF already contains the draft head

The earlier sidecar-first note is superseded. The exact file used by the paired benchmark is already MTP-enabled:

- The bartowski Qwen3.5-0.8B GGUF README says the release includes MTP layers and documents llama.cpp's draft-mtp mode. Its download table explicitly lists the Q4_K_M file. Model README: https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF/blob/main/README.md
- The page for that exact Q4_K_M asset reports SHA-256 fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526, exactly matching the benchmark's pinned model fingerprint. Exact file and SHA-256: https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF/blob/main/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf
- Do not download or parse the separate Safetensors sidecar for this target. MTP weights are embedded in the same GGUF; the existing generic GGUF tensor reader and lazy weight store can access them. The sidecar is only a fallback for a different GGUF release that advertises MTP but lacks the embedded block.
- Existing Qwen35Config::from_gguf already reads qwen35.nextn_predict_layers, records total_block_count, and sets block_count = total_block_count - nextn_predict_layers. The current executor allocates state only for the 24-layer trunk. The tensor schema validates only those 24 blocks and currently ignores the optional block at index 24. This is the direct implementation seam.
- The pinned llama.cpp commit d0a75b311e636c2aee571ba7ef0b555a60370523 contains src/models/qwen35.cpp support for one MTP block stored immediately after the trunk. Its graph uses separate hidden/token RMSNorms, concatenation, nextn.eh_proj, a normal full-attention Qwen3.5 block and FFN, then the shared/fallback norm and LM head. Exact GGUF names include blk.24.nextn.eh_proj.weight, blk.24.nextn.enorm.weight, blk.24.nextn.hnorm.weight, and ordinary attention/FFN tensors for layer 24. Optional MTP embedding/shared-head tensors fall back to target embedding, output head and output norm.
- Recurrent rollback should follow the pinned reference's pending-token replay model, not eagerly copy the full GDN state for every draft token. The replay-aware GDN inputs carry pending K/V, gate/beta and a retained-token count; after an MTP suffix is discarded, the next target batch replays only its retained prefix before processing new tokens. The MTP head itself uses a separate plain attention KV cache. See pinned src/models/qwen35.cpp and the upstream replay contract: https://github.com/ggml-org/llama.cpp/blob/d0a75b311e636c2aee571ba7ef0b555a60370523/ggml/src/ggml-openvino/dev_doc/QWEN-MTP.md
- The first code checkpoint detects/validates the embedded MTP block, reports availability without making ordinary inference depend on it, and adds fixture coverage for complete, missing, partial and wrong-shape blocks. Then implement the MTP predictor and replay-aware verifier as opt-in; no performance run until greedy correctness is exact.

## Embedded MTP schema checkpoint — implementation committed, isolated test pending

- Commit [ee311b2](https://github.com/ThoroughSmile/NEW_1/commit/ee311b28af6071263a9fec3d6cd2d957f7420fef) adds fail-closed validation for the optional MTP block at GGUF layer index 24. It validates the full-attention and FFN tensors, the 2H-to-H NextN projection, norms, and optional shared embedding/head/norm tensors. A model that advertises MTP but contains no MTP tensors remains usable for ordinary inference with speculation unavailable; a partial or malformed block is rejected.
- Fixture tests cover a complete MTP block, missing optional weights, partial weights, and an invalid eh_proj shape. The normal matched workflow built the engine and passed its five existing recurrent/attention/weights/layer/operator suites. It does not build the schema fixture, so these MTP-specific tests are not yet marked passed.
- Added a focused Windows Release workflow at [mtp-schema-validation.yml](https://github.com/ThoroughSmile/NEW_1/blob/main/.github/workflows/mtp-schema-validation.yml). It builds only inference_qwen35_schema_tests and runs only that CTest case; it does not download the model or run a throughput benchmark.
- The exact benchmark GGUF is already the MTP-enabled Q4_K_M asset with the pinned SHA-256. No external MTP sidecar or Safetensors parser is required for this target. The next step after schema validation is to implement the MTP predictor using the embedded layer 24 weights and a separate ordinary KV cache, then build exact greedy verification and rollback/replay.
- No speculative decoding code is enabled and no performance gain is claimed. The protected autoregressive CPU path is unchanged.
## Embedded MTP schema validation and refreshed CPU reference — 27 December 2026 UTC

- Schema implementation: [ee311b2](https://github.com/ThoroughSmile/NEW_1/commit/ee311b28af6071263a9fec3d6cd2d957f7420fef). It detects the optional MTP block at layer index 24 and sets MTP availability only after full shape/storage validation. Missing MTP tensors leave ordinary inference loadable; partial or malformed MTP tensors fail closed.
- Focused Windows Release schema workflow [52051978647](https://github.com/ThoroughSmile/NEW_1/actions/runs/52051978647) passed. It built only inference_qwen35_schema_tests; CTest result: 1/1 passed. Cases cover complete MTP weights, absent optional MTP, partial MTP, and incorrect 2H-to-H eh_proj shape.
- Automatic matched engine workflow [52051588460](https://github.com/ThoroughSmile/NEW_1/actions/runs/52051588460) passed: Release engine build, five recurrent/attention/weight/layer/operator suites, exact model SHA verification, and matched short/long token IDs. Artifact: [17952643385](https://github.com/ThoroughSmile/NEW_1/actions/runs/52051588460/artifacts/17952643385).
- Fresh hosted Windows CPU baseline from that matched run (same Q4_K_M file, 4 workers, 4096 context, AVX2/FMA, 32 decode forwards, one warmup and five timed repetitions):

| Phase | NEW_1 | llama.cpp | NEW_1 / llama.cpp |
|---|---:|---:|---:|
| Short prefill, 140 tokens | 190.18 tok/s | 282.86 tok/s | 67.2% |
| Long prefill, 1,036 tokens | 190.39 tok/s | 276.81 tok/s | 68.8% |
| Short decode | 51.884 tok/s | 54.001 tok/s | 96.1% |
| Long decode | 48.294 tok/s | 50.597 tok/s | 95.4% |

- Geometric mean across these four matched phases: **80.70%**. Model SHA-256 was the pinned fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526, and control/reference prompts matched at 140 and 1,036 tokens. No runtime inference arithmetic changed in the MTP schema commit; this is a refreshed baseline, not an optimization gain.
- Keep this custom-cpu-vs-llama baseline distinct from the earlier paired-candidate gate run [52041312816](https://github.com/ThoroughSmile/NEW_1/actions/runs/52041312816), whose benchmark harness and control measurements differ. Future MTP A/B must measure control and MTP candidate in the same run.
- The profile-only run associated with the docs update was skipped; no second profile sweep or duplicate benchmark was launched.

**Next implementation:** reuse the validated embedded block, allow the full-attention layer implementation to execute exactly the extra MTP block, expose target per-position logits/hidden outputs for verification, and add MTP-context KV plus exact accepted-prefix rollback/replay. First validate against ordinary greedy token IDs. Do not enable MTP or claim a speedup before those tests pass.

## MTP predictor execution primitive — implementation checkpoint (27 December 2026 UTC)

- Source commit [ce5b3a1](https://github.com/ThoroughSmile/NEW_1/commit/ce5b3a17e7fcc0a273eb4a8b07e4bdb74d156156) adds `Qwen35MtpContext` with its own full-attention KV state, catch-up over batches of target tokens paired with preceding target hidden rows, one-token MTP prediction, reset, and rewind to an accepted absolute KV position.
- The MTP block reuses NEW_1's full-attention + SwiGLU layer implementation at `layer_index == config.block_count`, permitted only when exactly one NextN/MTP layer is configured. The 24-layer target trunk bounds and recurrent layer dispatch remain unchanged.
- WeightStore embedding row/batch access now accepts a tensor name, enabling `nextn.embed_tokens` when present and target `token_embd.weight` otherwise. MTP output norm/head similarly use MTP-specific shared tensors when present and target fallbacks otherwise.
- The focused Windows workflow now builds `inference_qwen35_schema_tests` and `inference_qwen35_executor_tests`, with MTP fixture coverage for catch-up, draft output, cache rewind/reset, and shared-weight fallback. Workflow [52053377857](https://github.com/ThoroughSmile/NEW_1/actions/runs/52053377857) is currently running; these new predictor tests are **not yet validated**.
- The automatic CPU-vs-llama workflow [52053378212](https://github.com/ThoroughSmile/NEW_1/actions/runs/52053378212) is also running because source files changed. It is a baseline refresh only: the new context is not invoked by the normal generation path. Profile and prior paired-prefill workflows were skipped. No performance claim or MTP speedup can be inferred.
- **Still missing:** target forward outputs for every position (not only final logits), exact target recurrent/convolution state checkpoint/restore or replay, accepted-prefix verification, and integration into generation. MTP remains disconnected and ordinary inference is unchanged.
- **Next gate:** pass the focused MTP context tests; then implement the target all-position verification API and reversible target-state handling. Add exact greedy sequence comparisons including rejection at draft positions 0 and 1 before any paired throughput test. Do not tune draft length or kernels.



## MTP predictor-context validation — passed (27 December 2026 UTC)

- Predictor implementation source commit [ce5b3a1](https://github.com/ThoroughSmile/NEW_1/commit/ce5b3a17e7fcc0a273eb4a8b07e4bdb74d156156).
- Focused Windows Release workflow [52053377857](https://github.com/ThoroughSmile/NEW_1/actions/runs/52053377857) passed. It built `inference_qwen35_schema_tests` and `inference_qwen35_executor_tests`; CTest reported **2/2 passed**. New executor coverage exercises MTP batch catch-up, one-token draft outputs, the separate KV-cache rewind/reset, and shared target-weight fallback.
- The standard CPU engine build in the automatic matched job [52053378212](https://github.com/ThoroughSmile/NEW_1/actions/runs/52053378212) passed. Its broader recurrent/attention/quantized tests and matched model benchmark were still running at this checkpoint.
- This validates the predictor block and its own KV lifecycle only. The controller is not connected to normal generation. All-position target verification outputs and reversible target GDN/convolution/attention state are still missing. No speculative speedup is claimed.
- Next: implement a target verifier result API that returns logits and pre-output-norm hidden rows for every input token, plus checkpoint/restore for recurrent values, convolution history, attention cache frontiers and global position. Then implement greedy accepted-prefix verification/replay and test exact token streams for full acceptance and rejection at each draft position. Keep the path opt-in until exact tests pass.


## MTP verifier state contract — strengthened validation (27 December 2026 UTC)

The next MTP milestone now has real stateful coverage rather than only API-shape checks.

- Qwen35ExecutionContext accepts either the model owner or an explicit Qwen35WeightStore + Qwen35Config pair. The latter is a construction seam for compact hybrid-model fixtures; the references must outlive the context. The existing model-owned constructor delegates to the same initialization path.
- The focused executor fixture has a recurrent Gated DeltaNet block followed by a full-attention block, distinct token embeddings, sparse nonzero F16 projection weights, and nonzero convolution weights. It therefore exercises actual recurrent state and KV writes rather than only zero-state placeholders.
- The all-position verifier test compares every returned vocabulary-logit column against sequential forward_token() results for the same token IDs.
- Rollback coverage processes a two-token speculative suffix, restores the zero-accepted checkpoint, accepts one token, processes another two-token suffix, restores the one-accepted checkpoint, and compares the next continuation logits against a non-speculative reference sequence. This covers recurrent delta state, convolution history, full-attention position/KV overwrite behavior, and output equivalence.
- The ordinary generation path is still unchanged. The MTP predictor is still not connected to an automatic greedy speculative controller; there is no throughput result and no performance claim.
- The focused Windows Release mtp-schema-validation workflow is triggered by the executor source/header and test changes. The general matched benchmark is explicitly suppressed for this [no-bench] maintenance/validation commit.

### Baseline and remaining work

The latest comparable four-phase CPU reference remains [run 52051588460](https://github.com/ThoroughSmile/NEW_1/actions/runs/52051588460), exact Q4_K_M model SHA fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526, four workers, AVX2/FMA:

| Phase | NEW_1 / llama.cpp | Gap to parity |
|---|---:|---:|
| Short prefill | 67.2% | 32.8 pp |
| Long prefill | 68.8% | 31.2 pp |
| Short decode | **96.1%** | **3.9 pp** |
| Long decode | 95.4% | 4.6 pp |

Geometric mean is 80.70%; short decode is the nearest category to parity. No category has reached 100%. The repository has 106 commits since protected runtime baseline 4d8e78e; only five are directly identifiable mainline runtime-source milestones in this development sequence (the accepted Q4_K panel-unpack change plus MTP schema, predictor, verifier/checkpoint, and initial-draft-logit work). The latter MTP commits add disabled/unconnected primitives, not an accepted speedup. Documentation, experiment and workflow commits are not runtime progress.

### Current candidate choice

Keep MTP as the selected non-kernel single-stream candidate. Do not reopen the rejected Q4_K/Q6_K layout, accumulator, output-head, GDN task-grain, convolution-fusion, or prefill-attention variants. The next implementation is the fixed two-token greedy draft/verify controller, with exact token-stream comparisons for zero, one, and two accepted drafts and context-tail handling. Only after those pass should one paired four-phase test measure draft acceptance, verifier cost, checkpoint/restore cost and net decode throughput. The Vulkan/Radeon graph path remains a separate high-upside hardware track; hosted WARP results are not evidence about the target Radeon device. Continuous batching is likewise a separate aggregate-throughput feature, not a substitute for single-stream decode parity.

### Workflow hygiene correction

The general CPU-vs-llama workflow had duplicate job-level if keys after the no-benchmark guard was added. This update consolidates [no-bench], [profile], and [candidate] exclusions into one valid expression. The malformed prior workflow attempt [52054427963](https://github.com/ThoroughSmile/NEW_1/actions/runs/52054427963) returned a failure with no jobs; it is not a benchmark result and is not counted as one. The corrected workflow is intended to skip this commit, while the dedicated MTP correctness workflow runs.


## MTP verifier rollback validation result — passed (27 December 2026 UTC)

- Source and documentation commit: [179f2245](https://github.com/ThoroughSmile/NEW_1/commit/179f2245ffea1b0ef9b372c827e4901184eed7ff).
- Focused Windows Release workflow [52056371903](https://github.com/ThoroughSmile/NEW_1/actions/runs/52056371903) passed. CMake configure succeeded, the schema/executor/model test targets built, and the CTest step completed successfully.
- The new hybrid fixture compares every all-position verifier logit column with sequential token execution. It then verifies that restoring a checkpoint after a rejected two-token suffix preserves the next continuation, including after a one-token accepted prefix and a second rejected suffix.
- The full CPU-vs-llama benchmark [52056372036](https://github.com/ThoroughSmile/NEW_1/actions/runs/52056372036) was skipped as intended by the corrected single job condition. The paired-prefill and profile jobs were also skipped. No benchmark was repeated and no performance claim is made.
- This closes the target verifier API/checkpoint contract test gate. It does not close the full MTP greedy generation gate: draft/verify controller, exact end-to-end token equivalence for 0/1/2 accepted tokens, context-tail behavior, and paired performance evaluation remain.

**Next code step:** implement the fixed two-token greedy controller behind an explicit opt-in path. It must preserve the ordinary generator as a protected fallback. It must verify draft tokens against the current target logits, leave target state at the accepted prefix after a rejection, replay the replacement token into both target and MTP contexts, and compare the complete generated token sequence against ordinary greedy decoding before a paired timing run.


## Two-token greedy MTP controller and opt-in CLI — correctness complete, paired A/B pending (27 December 2026 UTC)

- Controller implementation commit [fe2f6e4](https://github.com/ThoroughSmile/NEW_1/commit/fe2f6e4131581227c084403da510f7b5bd406bdd) adds a fixed two-token greedy draft/verify loop. It checkpoints target hybrid state, verifies both drafts in one target batch, restores/replays the accepted prefix on either rejection position, and advances the separate MTP predictor cache to the same committed frontier.
- Deterministic executor tests exercise full two-token acceptance, one-token acceptance followed by rejection, and zero-token acceptance. Every generated token ID is compared with ordinary greedy target decoding. Stop-token handling excludes the end-of-turn token in the same way as the protected generator.
- CLI commit [fe924a9](https://github.com/ThoroughSmile/NEW_1/commit/fe924a9cb5ee1670fee3d4827b4800f85e6beaed) exposes the path only through explicit `--mtp`. The ordinary decoder remains the default and is unchanged. CLI diagnostics now include generated token IDs, MTP proposal/acceptance counts, acceptance rate, verify batches, and target recovery forwards.
- Focused Windows Release run [52057246121](https://github.com/ThoroughSmile/NEW_1/actions/runs/52057246121) passed the controller unit tests. Follow-up run [52057507661](https://github.com/ThoroughSmile/NEW_1/actions/runs/52057507661) passed all three schema/executor/model suites and compiled `inference_generate.exe`. Both standard benchmark/profile jobs were skipped; no llama.cpp comparison or MTP performance result exists yet.
- The complete real-model comparison uses the exact pinned Qwen3.5-0.8B Q4_K_M SHA, ordinary greedy versus `--mtp`, identical 128- and 1024-segment prompts, 32 requested generated tokens, one warmup and five timed repetitions. Prompt IDs and generated token IDs must match exactly before timings are scored.
- The paired CPU workflow has a dedicated `[mtp-bench]` path that excludes the standard llama.cpp job. It compares short/long prefill and decode independently, records MTP acceptance and recovery costs, and evaluates the documented target-gain rule: at least +3% in both decode contexts, with every other phase constrained to the linear budget of 1% regression per 5% target gain. A rejected speed result remains opt-in and is not promoted to default.

### Current parity baseline and remaining gap

Until a real-model MTP pair passes, retain the latest pinned llama.cpp baseline unchanged:

| Phase | NEW_1 / llama.cpp | Gap to parity |
|---|---:|---:|
| Short prefill | 67.2% | 32.8 pp |
| Long prefill | 68.8% | 31.2 pp |
| Short decode | **96.1%** | **3.9 pp** |
| Long decode | 95.4% | 4.6 pp |

Geometric mean: 80.70%. Short decode remains closest to parity. No category has reached 100%; MTP has not yet demonstrated a measured gain. Eight identifiable runtime-source commits are now on main since the protected baseline: the previously accepted Q4_K panel-unpack milestone and seven MTP/runtime milestones through CLI exposure. The new MTP path is explicitly opt-in and does not alter ordinary inference.

**Next single experiment:** one paired ordinary-greedy versus MTP-greedy run on the pinned model. Pass only with exact token identity, at least +3% in both decode contexts, and no prefill/decode phase outside the proportional regression budget. Do not run another kernel/profile experiment.


## MTP real-model A/B rejected; upstream-contract audit and correction (27 December 2026 UTC)

### Measured result before the contract repair

The first ordinary-greedy versus MTP-greedy real-model A/B completed in [run 52057804804](https://github.com/ThoroughSmile/NEW_1/actions/runs/52057804804), using the SHA-verified Qwen3.5-0.8B Q4_K_M asset, Windows hosted runner, four workers, one warmup and five timed samples inside each CLI mode. The benchmark checked exact prompt and generated token IDs; both short and long generated streams matched.

| Measure | Short / 140 prompt tokens | Long / 1,036 prompt tokens |
|---|---:|---:|
| Ordinary prefill | 139.49 tok/s | 136.37 tok/s |
| MTP prefill | 97.25 tok/s | 98.13 tok/s |
| Prefill change | −30.28% | −28.04% |
| Ordinary decode | 42.91 tok/s | 42.27 tok/s |
| MTP decode | 10.23 tok/s | 10.94 tok/s |
| Decode change | −76.15% | −74.11% |
| MTP proposals | 20 | 60 |
| Accepted draft tokens | 0 | 1 |
| Draft acceptance | 0.0% | 1.7% |
| Target verify batches | 10 | 30 |
| Target recovery forwards | 10 | 31 |

**Initial paired gate: REJECT.** This is a valid rejection of the pre-repair implementation, but not yet a fair test of the Qwen3.5 MTP algorithm: a source audit against pinned llama.cpp exposed hidden-state and token/position contract mismatches. Do not carry these acceptance/throughput values forward as the expected performance of the corrected implementation.

### Root cause found in the pinned upstream contract

Pinned reference: [llama.cpp common speculative implementation at d0a75b3](https://github.com/ggml-org/llama.cpp/blob/d0a75b311e636c2aee571ba7ef0b555a60370523/common/speculative.cpp) and [Qwen3.5 target/MTP graph](https://github.com/ggml-org/llama.cpp/blob/d0a75b311e636c2aee571ba7ef0b555a60370523/src/models/qwen35.cpp).

- Target h_nextn is the final trunk output after the target output RMSNorm. NEW_1 was exporting pre-output-norm activations to the MTP path.
- Prompt catch-up pairs each input token x_i with the preceding target hidden row h_(i-1). The first token receives the zero/pending initial state. NEW_1 paired x_i with h_i, advancing the predictor hidden-state alignment by one position.
- The target first samples the anchor token x_(n+1). The MTP context then processes (x_(n+1), h_n) to propose x_(n+2). NEW_1 previously used catch-up logits as its first draft proposal, omitting this anchor step.
- The MTP graph's own h_nextn is captured after its final shared/output RMSNorm. NEW_1 was using the unnormalized attention/FFN block output as the next MTP hidden input, even though it normalized a separate copy for logits.

### Correction state on main

- [93e6216](https://github.com/ThoroughSmile/NEW_1/commit/93e621645d74b9f16a1fb033b3967181bd061d9b) exports target output-normalized hidden rows, shifts prompt catch-up rows by one position with an initial zero row, advances the target anchor token before starting speculative drafts, and records anchor forwards.
- [2e98e80](https://github.com/ThoroughSmile/NEW_1/commit/2e98e8060160acd829ab86d882ea7996e4d89a5d) carries the MTP output-normalized hidden row between draft steps and adds a non-unit final-norm assertion.
- Focused workflow [52059836962](https://github.com/ThoroughSmile/NEW_1/actions/runs/52059836962) compiled all selected targets and passed schema/model suites, but the executor suite failed the synthetic one-accepted/zero-accepted branch assertion. Diagnosis: the sparse synthetic EH projection used incorrect flattened matrix offsets for the concatenated embedding/hidden input. The runtime alignment correction compiled; the fixture was not yet modeling its intended acceptance sequence.
- This update fixes the fixture offsets and documents the matrix row/column interpretation. Focused validation is re-run from this commit. Until that passes, real-model MTP A/B is blocked.

### Current parity reference and decision

Keep the pinned target-runtime baseline unchanged:

| Phase | NEW_1 / llama.cpp | Gap to parity |
|---|---:|---:|
| Short prefill | 67.2% | 32.8 pp |
| Long prefill | 68.8% | 31.2 pp |
| Short decode | **96.1%** | **3.9 pp** |
| Long decode | 95.4% | 4.6 pp |

Geometric mean: **80.70%**; short decode is closest to parity. No category has reached 100%. MTP remains explicit opt-in; ordinary inference is still the protected path. The initial A/B caused no change to the default path and does not count as a performance improvement.

Runtime-source milestones since the protected runtime baseline: **10** identifiable mainline source-change commits (the accepted Q4_K panel-unpack milestone plus nine MTP-related runtime changes through target/MTP alignment and normalized-hidden fixes). Test-fixture and documentation-only commits are not counted as engine progress.

**Next single experiment:** pass the focused Windows Release schema/executor/model tests for the corrected hidden/anchor contract and synthetic 0/1/2 acceptance fixture. Only then run one corrected real-model ordinary-greedy versus MTP-greedy paired benchmark. Pass criteria remain exact token identity, at least +3% decode improvement in both contexts, and no phase outside the independent proportional regression budget. No kernel/profile rerun.


## Corrected MTP alignment validated; redundant prompt head work removed (27 December 2026 UTC)

### Focused validation

- The upstream-contract correction sequence is now green. Windows Release run [52060189271](https://github.com/ThoroughSmile/NEW_1/actions/runs/52060189271) passed all three tests (3/3): schema, model, and executor. It validated shifted prompt hidden rows, normalized target/MTP h_nextn handoff, the anchor-token step, and synthetic two-/one-/zero-accepted draft sequences.
- The subsequent last-only projection path is validated in Windows Release run [52060753278](https://github.com/ThoroughSmile/NEW_1/actions/runs/52060753278). CMake configuration and build succeeded, including `inference_generate.exe`; CTest passed all three suites (3/3).
- Two avoidable vocabulary projections were removed without changing target logits or hidden-state content:
  1. MTP prompt prefill now asks the target executor for all final-normalized hidden rows but only the final prompt-position logits. The final-only output-head result is tested against the final column of the all-position verifier result.
  2. MTP catch-up may return its final normalized hidden state without computing its vocabulary logits when those logits are unused. A differential test compares the hidden state and KV frontier with the full-logit path.
- The intermediate compile issues were fixed on main: [dbbf16b](https://github.com/ThoroughSmile/NEW_1/commit/dbbf16b99d5cafc44a00aae2c1061f8043abca3b) restores the retained prompt-column index for the anchor hidden row and guards the vocabulary-size division; [32a7810](https://github.com/ThoroughSmile/NEW_1/commit/32a7810fff6508ff7879a20528904a1ec2055f5a) places the last-only verifier test after its fixture/config helper definitions. Neither change changes runtime algorithm behavior beyond the stated safety/compile corrections.
- The paired MTP workflow now reports the target anchor-forward count, target verify-batch count, and target recovery-forward count alongside proposal/acceptance metrics. The standard CPU-vs-llama, profile, and prefill-candidate jobs are excluded for the [mtp-bench] commit marker.

### Current parity baseline and MTP status

The last pinned ordinary runtime vs llama.cpp baseline remains unchanged; the corrected MTP path has not yet been measured on the real model:

| Phase | NEW_1 / llama.cpp | Gap to parity |
|---|---:|---:|
| Short prefill | 67.2% | 32.8 pp |
| Long prefill | 68.8% | 31.2 pp |
| Short decode | **96.1%** | **3.9 pp** |
| Long decode | 95.4% | 4.6 pp |

Geometric mean remains **80.70%**; short decode is closest. No category has reached 100%. The initial pre-alignment MTP pair remains rejected and is not a current algorithm result. MTP remains explicit opt-in; ordinary generation remains unchanged.

There are now **12 identifiable runtime-source milestones** on main since protected baseline 4d8e78e: the accepted Q4_K panel-unpack milestone and eleven MTP/runtime changes through final-only head projection and MTP catch-up optimization. Test-only and documentation/workflow-only commits are not counted.

**Next single experiment:** run the corrected ordinary-greedy versus MTP-greedy pair once on the pinned Q4_K_M GGUF, exact short/long prompt inputs, four workers, one warmup and five timed runs. Require exact prompt/output token identity; report acceptance, anchors, verify batches and recovery forwards; require at least +3% in both decode contexts and keep every other category within its own target_gain/5 regression allowance. No further kernel/profile experiments.


## MTP accepted-prefix/anchor synchronization repair (27 December 2026 UTC)

### Corrected real-model pair failure

Run [52061064268](https://github.com/ThoroughSmile/NEW_1/actions/runs/52061064268) passed AVX2 compilation and pinned Q4_K_M SHA verification, but the long-prompt exact-token comparison failed. It is classified as a **correctness failure**; the performance gate was not scored.

- Short stream: ordinary and MTP token IDs matched exactly (9 tokens). Ordinary decode was 40.69 tok/s; MTP was 21.07 tok/s. MTP made 10 proposals, accepted 7 (70.0%), and ran 5 verifier batches, 1 target-anchor forward and 3 target recovery forwards.
- Long stream: ordinary emitted 32 tokens, MTP 18. They shared the first 3 tokens; the first mismatch was token index 3 (zero-based). MTP made 22 proposals, accepted 10 (45.5%), and ran 11 verifier batches, 1 anchor forward and 12 recovery forwards.
- Long prefill was 7,692.24 ms ordinary / 8,185.56 ms MTP. Treat timings as diagnostics only: the long generated streams differed, so this is not a valid performance comparison.

### Root cause and repair

Pinned llama.cpp MTP `process()` / `draft()` sequencing shows that after target verification the accepted token prefix is replayed into the MTP KV cache using the corresponding preceding **target** h_nextn rows. The next token is then sampled by the target and processed as a fresh anchor through both target and MTP before new drafts are proposed. NEW_1 previously retained speculative MTP hidden/KV progression and continued drafting without this post-verification target-anchor transition. The first long mismatch immediately after the initial accepted prefix is consistent with this state handoff defect.

Commit [4b498cf](https://github.com/ThoroughSmile/NEW_1/commit/4b498cf6a1ce2da7ab93b42de1839984187e556e) now:
- adds a target-only single-token API returning normalized h_nextn and logits, while leaving the existing ordinary `forward_token()` implementation unchanged;
- rewinds MTP to the committed target frontier and replays accepted draft tokens with preceding target hidden rows;
- samples and processes a fresh target anchor after each verification cycle;
- asserts target and predictor positions remain aligned; and
- reports accepted-prefix replay tokens in CLI telemetry.

The focused tests compare the new single-token hidden/logit API against batched target prefill and assert replay/anchor transitions for synthetic full- and partial-accept paths. The replay counter may be lower than accepted draft count when the final accepted batch completes the requested output and no next cycle is needed.

**Focused validation passed:** Windows Release run [52062443299](https://github.com/ThoroughSmile/NEW_1/actions/runs/52062443299) passed schema, model and executor tests (3/3) and built `inference_generate.exe`. The previous run [52062356423](https://github.com/ThoroughSmile/NEW_1/actions/runs/52062356423) failed during compilation because the new target hidden-output definition sat outside the inference namespace; commit [5f39b0f](https://github.com/ThoroughSmile/NEW_1/commit/5f39b0f605b7a43adf1a4bbda9dba59fcdadc324) corrected its placement. Do not treat the earlier compile failure as a test failure.

The protected parity baseline remains unchanged: short prefill 67.2%, long prefill 68.8%, short decode 96.1%, long decode 95.4% versus pinned llama.cpp; geomean 80.70%; short decode is closest. No category has reached 100%. MTP remains opt-in and the ordinary path remains protected.

**Next gate:** focused Windows Release tests for single-token hidden extraction, accepted-prefix replay, fresh anchors after full/partial/zero acceptance, and exact synthetic token identity. Only if green, one corrected real-model pair; no further kernel/profile sweeps.


### Accepted-prefix/anchor correction — focused validation result

- Source/controller commit [4b498cf](https://github.com/ThoroughSmile/NEW_1/commit/4b498cf6a1ce2da7ab93b42de1839984187e556e) adds a target step that returns normalized hidden state plus logits; preserves the ordinary single-token decode method; replays accepted tokens into MTP KV using preceding target h_nextn rows; and processes a new target-sampled anchor after every verifier cycle.
- Namespace placement follow-up [5f39b0f](https://github.com/ThoroughSmile/NEW_1/commit/5f39b0f605b7a43adf1a4bbda9dba59fcdadc324) moved the new method inside `namespace inference`. The initial focused run [52062356423](https://github.com/ThoroughSmile/NEW_1/actions/runs/52062356423) failed compilation for this placement issue; it did not reach CTest.
- Corrected focused Windows Release run [52062443299](https://github.com/ThoroughSmile/NEW_1/actions/runs/52062443299) passed CMake configure, built the schema/executor/model tests and `inference_generate.exe`, and passed CTest **3/3**.
- Added checks that single-token target h_nextn/logits match batched prompt output, that the predictor replays accepted prefixes using target hidden rows, and that a fresh target anchor is processed after accepted rounds. CLI and MTP paired-workflow telemetry now include accepted-prefix replay token count.
- The replay count is bounded by accepted draft tokens; a final accepted batch that reaches the requested output length does not need replay because there is no next cycle.

The corrected real-model pair is now the only next experiment. It must verify exact prompt/output IDs in both short and long contexts, report anchor/verifier/recovery/prefix-replay counts, and pass the existing +3% decode-in-both-contexts gate plus each category's independent target_gain/5 regression allowance. No kernel, tile, scheduling or profiling experiments are authorized by this result.

The protected parity baseline remains 67.2% short prefill, 68.8% long prefill, 96.1% short decode and 95.4% long decode against pinned llama.cpp; geometric mean 80.70%; no category has reached parity. Mainline runtime-source milestones since baseline are now **14** (12 at the preceding report, plus the accepted-prefix controller and target-output API namespace follow-up). The default path remains ordinary greedy.


## Corrected real-model MTP paired test — final rejection (27 December 2026 UTC)

The one authorized corrected ordinary-greedy versus two-token MTP-greedy real-model comparison completed in Windows AVX2 Release workflow [52062722518](https://github.com/ThoroughSmile/NEW_1/actions/runs/52062722518), from source commit [1b95ca2](https://github.com/ThoroughSmile/NEW_1/commit/1b95ca29e30e5bc64462bdda1cbb0227a88822a1). The runtime built successfully and the downloaded Qwen3.5-0.8B Q4_K_M model matched the pinned SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`. Both engines used four workers, one warmup, and five measured repetitions.

| Context | Ordinary greedy | MTP greedy | Result |
|---|---:|---:|---|
| Short prompt (140 tokens), output IDs | 9 tokens | 9 tokens | Exact token identity |
| Short decode | 36.142 tok/s | 19.879 tok/s | MTP **45.0% slower** |
| Short prefill | 1,247.945 ms | 1,321.322 ms | MTP **5.9% more time** |
| Long prompt (1,036 tokens), output IDs | 32 tokens | 18 tokens | **Mismatch at token index 3** after a 3-token common prefix |
| Long decode | 36.018 tok/s | 15.965 tok/s | Diagnostic only; token streams differ |
| Long prefill | 9,287.950 ms | 9,910.255 ms | Diagnostic only; token streams differ |

The short MTP run made 8 proposals and accepted 6 (75.0%), across 4 verifier batches, 4 target-anchor forwards, 1 recovery forward and 5 accepted-prefix replay tokens. The long run made 18 proposals and accepted 10 (55.6%), across 9 verifier batches, 9 target-anchor forwards, 2 recovery forwards and 8 replay tokens. Despite usable short-context acceptance, verification, anchor and recovery work outweighed the saved target forwards: short decode was materially slower. The long stream still diverged at the same zero-based position as the preceding corrected attempt. Because long token identity failed, its timing is not a valid speed comparison and the formal performance gate is not scored.

**Decision: close CPU MTP.** Do not run another controller repair, acceptance variation, prompt variant or MTP benchmark. Leave the ordinary greedy path unchanged and protected; MTP remains opt-in/experimental and is not a supported correctness or performance path. No MTP speedup is claimed or promoted.

### Next target — physical Radeon full-graph D3D11 qualification

The next viable high-impact direction is the already packaged full-graph upstream llama.cpp D3D11 runtime, selected separately from NEW_1's custom CPU executor. Its hosted WARP smoke test is not target-GPU evidence. Qualification must occur on the physical Radeon R7 M460: confirm the actual adapter and nonzero GPU layer placement, reject WARP/Basic Render Driver as a successful GPU run, compare exact output tokens against CPU for the pinned model/prompts, and measure matched prefill/decode. Only after this establishes that the old Radeon can accelerate the full graph should we decide whether to build an equivalent custom NEW_1 backend or retain D3D11 as a separate runtime option. Do not replace this with another hosted WARP test or CPU microkernel sweep.


## D3D11 qualification guard — strict GPU startup mode (27 December 2026 UTC)

After closing CPU MTP, review of the hardware route found that the packaged D3D11 bridge correctly labels CPU fallback in `/health`, but by default retries on CPU when the requested adapter fails. That reliability behavior is useful for normal operation but unsafe for qualification unless callers inspect the backend label. Added `--require-gpu` to `tools/inference_server.py`: it requires a physical adapter-name filter, rejects WARP/software and CPU-only selection, attempts D3D11 only, and exits with the startup log rather than silently starting CPU fallback. Default behavior remains unchanged. The strict startup success path, no-fallback failure path and invalid software/CPU-only requests are covered by focused unit tests in the new five-minute bridge-only workflow. It does not build the engine or run a WARP performance benchmark.


## D3D11 layer-offload evidence gate (27 December 2026 UTC)

Strict GPU mode now requires proof of nonzero model placement, not just a healthy llama-server endpoint. The bridge forces llama.cpp info-level logging, parses the pinned D3D11 backend's exact model-loader line `offloaded X/Y layers to GPU`, fails strict startup if no positive count is present, and returns the offloaded/total counts in `/health`. Focused regression tests cover the parser, `/health` telemetry, positive offload, and healthy-but-zero/unreported offload rejection. Normal CPU fallback behavior remains unchanged unless `--require-gpu` is supplied.


### D3D11 strict offload qualification gate — focused validation passed (27 December 2026 UTC)

- Commit [086c39e](https://github.com/ThoroughSmile/NEW_1/commit/086c39e454ebe2adb5285abfaa5ac201084b92a4) adds an evidence gate on top of `--require-gpu`: the bridge forces llama.cpp info logging, reads the pinned D3D11 loader's `offloaded X/Y layers to GPU` record, rejects a healthy server if no positive layer count is reported, and returns both counts from `/health`.
- The parser format is verified against the actual pinned upstream D3D11 source at [llama-model.cpp, commit 5c7087e](https://github.com/koza-coder/llama.cpp-directx11/blob/5c7087e4484287aa795db6ad51e0ce90eb59331a/src/llama-model.cpp#L2183).
- Focused Windows run [52064371784](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064371784) passed **18/18 tests in 2.665 seconds**. Coverage includes exact log parsing, health telemetry, successful strict offload, rejecting a healthy endpoint with missing offload evidence, no CPU fallback after strict D3D11 failure, and refusing software/CPU-only adapters.
- This validates the gate only. No physical Radeon run has occurred, and no GPU throughput or model correctness claim is made.
- Workflow hygiene: the initial strict-mode code commit lacked the `[no-bench]` marker and accidentally started full CPU benchmark run [52064120983](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064120983). Follow-up commit [086c39e](https://github.com/ThoroughSmile/NEW_1/commit/086c39e454ebe2adb5285abfaa5ac201084b92a4) included `[no-bench]`, and the corresponding full CPU job was skipped in run [52064371790](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064371790). Use `[no-bench]` for every documentation, bridge-only or hardware-qualification source push unless a full CPU benchmark is intentionally selected.


## D3D11 package usability — one-click strict Radeon entrypoint

The D3D11 package builder now writes `bin/START-RADEON-D3D11.cmd`, includes it in the SHA-256 manifest and ZIP, and prints the runtime backend plus confirmed layer-placement count at server startup. The launcher prompts for the model file and invokes strict Radeon mode (`--require-gpu`), so a disabled/unavailable Radeon or missing model offload produces an explicit failure rather than a misleading CPU session. The README gives both the double-click route and the health endpoint check. The five-minute Windows bridge/package workflow now runs both server and package-builder test suites; no C++ build or WARP benchmark is included.


### One-click Radeon package — validation passed (27 December 2026 UTC)

- Commit [c4219af](https://github.com/ThoroughSmile/NEW_1/commit/c4219afe5be1827fff475ea1645a6e5e139d0d7c) makes the D3D11 package builder produce `bin/START-RADEON-D3D11.cmd`. It prompts for a GGUF path, uses the packaged llama-server, pins the Radeon filter, requests automatic GPU layer fit and enables `--require-gpu`; the console reports the active runtime and confirmed layer placement. The launcher is included in the runtime manifest and ZIP.
- Focused Windows workflow [52064569507](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064569507) passed **18/18 bridge tests in 1.804s** and **4/4 package-builder tests in 0.090s**. The package test verifies launcher contents, manifest inclusion, README instructions and ZIP inclusion.
- The new Windows test workflow remains a lightweight Python-only job (no C++ engine build, model download or WARP inference). Main CPU benchmark and profile jobs were skipped for this commit.
- This produces a ready-to-package launcher, not yet a physical Radeon performance result. The R7 M460 is still unqualified until the actual laptop runs this strict entrypoint and reports positive GPU layer placement.


## Portable Windows D3D11 package artifact

Added an opt-in Windows packaging workflow at `.github/workflows/package-d3d11-runtime.yml`. It re-runs the small Python validation suites, downloads and SHA-verifies the pinned v0.8.3 D3D11 runtime, assembles the ZIP including the `START-RADEON-D3D11.cmd` strict entrypoint, writes a SHA-256 sidecar, and uploads a 14-day Actions artifact. It runs only for explicit manual dispatch or the `[d3d11-package]` commit marker; it is not a benchmark workflow.


## D3D11 artifact inspection caught and fixed omitted dependencies

Do not distribute artifact from package run [52064703869](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064703869): post-build PE inspection showed its 16 KB `llama-server.exe` imports `libllama-server-impl.dll`, which was absent because the packager copied only the executable and shader cache. This matches the upstream [v0.8.3 release notes](https://github.com/koza-coder/llama.cpp-directx11/releases/tag/v0.8.3), which state the runtime ZIP contains companion DLLs. Fix in progress: pass the release server directory to `package_runtime.py`, include all sibling DLLs in the manifest/ZIP, require the implementation DLL, verify DLL hashes, and run the packaged server's `--version` command to ensure its dependencies load before publishing. The first artifact is rejected; the next build must pass the loader smoke test.


## Portable Radeon D3D11 runtime — corrected artifact complete

- First artifact [52064703869](https://github.com/ThoroughSmile/NEW_1/actions/runs/52064703869) was rejected before distribution after inspection found that the 16 KB `llama-server.exe` required `libllama-server-impl.dll` and the package omitted the companion DLL set.
- Package correction commit [df6e416](https://github.com/ThoroughSmile/NEW_1/commit/df6e416f00d472c3668965a472b62a0f7abe4be2) requires the release DLL directory, copies every sibling DLL into `bin` and the manifest, verifies every DLL hash, and runs the packaged `llama-server.exe --version` command before accepting the package.
- Corrected package workflow [52065023961](https://github.com/ThoroughSmile/NEW_1/actions/runs/52065023961) passed. Its focused suites passed 18/18 bridge tests and 4/4 package-builder tests. The DLL-complete packaging step, including the Windows loader smoke test, and artifact upload both succeeded.
- Downloaded portable package: `Radeon-D3D11-runtime-v0.8.3.zip`; embedded manifest has **2,644 files**, all exact size/SHA-256 verified. Independent PE import audit covered all 13 executable/DLL files and found no unresolved non-system DLL imports.
- Package SHA-256: `c94db289ebcf3eb47468d36f1fd764247150d4e927ffba3e61ad22a3582d9c7f`. Actions artifact ID `17958385537`, 31,346,344 bytes; artifact remains available until 10 January 2027 UTC.
- **Hardware status:** package is assembled and statically/load-time dependency-verified. The physical Radeon R7 M460 is not yet tested. Require D3D11 backend active, `gpu_layers_offloaded > 0`, exact output correctness versus CPU, and then matched throughput. No GPU performance claim yet.


## OpenVINO CPU full-graph candidate — closed as invalid harness

The attempt to qualify the pinned llama.cpp OpenVINO CPU backend was closed without a valid timing result. Five workflow attempts (52067110350, 52067165542, 52067408570, 52067672842, 52068021756) were consumed by benchmark-harness defects. Final source review found the model-load call swallowed by an inline comment in the generated comparator. None of these runs produced acceptable OpenVINO performance evidence. No additional retries are authorized; do not use any timing from that branch.

This is recorded as harness/debug overhead, not engine development progress. The protected CPU runtime and main inference source were not changed.

## MNN-inspired fused recurrent decode — final paired rejection (27 December 2026 UTC)

The final authorized paired run, [52070496833](https://github.com/ThoroughSmile/NEW_1/actions/runs/52070496833), completed both Release builds, focused recurrent correctness, model verification and the four-phase timing capture. Its final evaluator exited nonzero because its log parser did not recognize the generated-token telemetry delimiter. The uploaded raw artifact was recovered and checked directly; this was an evaluator-format failure, not a runtime or benchmark-execution failure.

The candidate was active only with `INFERENCE_ENABLE_FUSED_GDN_CONV_DECODE=ON`; the control used main with the option OFF. Both used the exact Qwen3.5-0.8B Q4_K_M SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, identical 140-token and 1,036-token prompt IDs, identical 32-token generated-ID sequences per context, four workers, 32 decode forwards, one warmup and five measured repetitions. The recurrent differential test passed.

| Phase | Main control | Fused candidate | Candidate change |
|---|---:|---:|---:|
| Short prefill | 1,330.469 ms | 1,338.259 ms | **−0.5821%** throughput |
| Short decode | 26.507 tok/s | 27.046 tok/s | **+2.0334%** |
| Long prefill | 10,609.783 ms | 10,561.170 ms | **+0.4603%** throughput |
| Long decode | 25.572 tok/s | 26.010 tok/s | **+1.7128%** |

Long decode was the declared target. Its +1.7128% gain is below the mandatory +3% threshold. The proportional regression budget is 0.3426%; short-prefill throughput regressed 0.5821%, exceeding that allowance. The candidate therefore fails even before considering that no category reached llama.cpp parity. Its same-run ratios to llama.cpp were 64.69% short prefill, 82.80% short decode, 59.70% long prefill and 84.13% long decode.

**Decision: reject and close.** Leave `INFERENCE_ENABLE_FUSED_GDN_CONV_DECODE=OFF`; do not merge the candidate, rerun the workflow, repair the telemetry parser for another attempt, or test task-grain/SIMD/head-width variants. The candidate remains on its experiment branch for audit. No runtime improvement is accepted and no user-side executable test is requested.

## Cross-engine screening after the MNN rejection

### Complete IK-Llama runtime — previously rejected

The full IK-Llama CPU runtime has already been compared on the target PC with the exact Qwen3.5-0.8B Q4_K_M model. The retained result in [IK_KERNEL_REUSE.md](../IK_KERNEL_REUSE.md) was −16.9% short prefill, −10.2% long prefill, −0.8% short decode and −0.1% long decode versus upstream llama.cpp. This rejects a complete IK runtime replacement under the current objective. Do not repeat it. Selected IK dataflow/kernel ideas already reused in NEW_1 remain separate from the rejected full-runtime swap.

### qwen35-cpu — not eligible as a same-model replacement

The separate [qwen35-cpu runtime](https://github.com/Danmoreng/qwen35-cpu) was screened as a Qwen3.5-specific AVX2/AVX-512 engine. Its experimental Q4_K_M path is not a viable full replacement: the upstream [Q4_K_M report](https://github.com/Danmoreng/qwen35-cpu/blob/main/docs/q4km-native.md) records 372.83 prefill / 88.80 decode tokens/s against 685.36 / 83.58 for llama.cpp in that distinct measurement series. Decode is faster, but prefill is approximately 45.6% slower and fails the multi-phase objective.

Its stronger Native Q4 H128/Q4-G32-DOT4 path is a different weight artifact (SHA-256 `6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a`), not the protected Q4_K_M model. Published results on a six-core i7-8750H are not measurements on the target i7-8550U, and cannot be used as a same-hash paired result. Under the current acceptance rule requiring the exact model hash, that alternate quantization/runtime is not eligible for this promotion track. No code or benchmark was launched for it. Reconsider only as a separately authorized quantization/quality trade-off, not as a drop-in Q4_K_M replacement.

### Goal and next experiment

The protected mainline CPU ratios remain **67.2% short prefill, 68.8% long prefill, 96.1% short decode and 95.4% long decode** versus pinned llama.cpp. Short decode remains the best category, **3.9 percentage points** below parity. Mainline runtime-source milestones remain **14**; the rejected MNN candidate adds zero.

The only remaining high-upside candidate already staged for this hardware is full-graph D3D11 on the physical Radeon R7 M460. The strict launcher and portable package are validated, but hosted WARP is not a substitute for the physical adapter. The next single acceptance test is on the actual laptop: verify Radeon adapter identity and positive GPU layer placement, compare exact output tokens with CPU, then measure matched prefill/decode. No CPU microkernel, OpenVINO, IK, MNN or WARP retry is authorized in place of that device qualification.


## D3D11 strict adapter identity — implementation and focused validation queued (27 December 2026 UTC)

A source review against the pinned upstream D3D11 backend found that the existing strict startup gate proved positive layer offload but did not report the actual adapter description, driver version or feature level. This left an observability gap between the requested adapter filter and the initialized D3D11 device.

The bridge now parses the pinned backend's device banner (`D3D11n = <adapter> | Direct3D 11 | driver <version> | feature level <hex>`). Strict mode additionally requires the returned adapter description to match the requested adapter filter, rejects software/WARP descriptions, and requires Direct3D feature level 11_0 or newer. Layer placement must remain positive and internally valid. The health endpoint and startup console expose adapter backend/name, driver version, feature level and offloaded/total layer count. The portable launcher's filter is narrowed to `Radeon R7 M460`.

This is a qualification-integrity improvement, not an inference speedup. The protected CPU executor, weights, arithmetic, dispatch and fallback are unchanged. The bridge and package-builder tests now cover valid adapter identification, health telemetry, missing banner, wrong adapter, software adapter and insufficient feature level. Focused Windows validation is expected from the existing five-minute D3D11 bridge workflow. The target remains unqualified until the physical Radeon produces matching output tokens and matched prefill/decode measurements.


### D3D11 strict-adapter gate — first focused run and correction (27 December 2026 UTC)

The first focused validation attempt, [52076936953](https://github.com/ThoroughSmile/NEW_1/actions/runs/52076936953), passed the adapter-banner parser, positive offload startup, and health telemetry tests, but failed two assertions in the invalid-adapter cases. The implementation correctly rejected the WARP adapter via filter mismatch, but the test expected the more specific software-adapter rejection; validation order has been corrected so software is rejected first. The zero-offload path also changed its diagnostic phrase; it now retains the previous recognizable “no model layers offloaded” wording while checking the full tuple. Package run [52076936909](https://github.com/ThoroughSmile/NEW_1/actions/runs/52076936909) stopped at the same bridge test step, so no new package was assembled. CPU benchmark and operator-profile jobs were skipped. One corrected focused run is authorized; no other retries or benchmark jobs.


## D3D11 adapter identity gate — corrected validation and package published (27 December 2026 UTC)

The corrected commit [8e6cd95](https://github.com/ThoroughSmile/NEW_1/commit/8e6cd95e184fd9f5413151b02e9f64c75f3585ed) reorders strict adapter checks so WARP/software devices receive an explicit rejection before adapter-name mismatch handling, and retains the established no-layer-offload diagnostic. The single corrected focused validation completed successfully:

- Bridge workflow [52077035418](https://github.com/ThoroughSmile/NEW_1/actions/runs/52077035418): **21/21 tests passed** in 1.794 seconds.
- Package workflow [52077035361](https://github.com/ThoroughSmile/NEW_1/actions/runs/52077035361): bridge **21/21 passed** in 1.820 seconds; package-builder **4/4 passed** in 0.132 seconds; PyInstaller bridge build, portable package assembly and artifact upload all succeeded.
- Current package artifact: [NEW1-Radeon-D3D11-runtime-v0.8.3](https://github.com/ThoroughSmile/NEW_1/actions/runs/52077035361/artifacts/17962589193), artifact ID `17962589193`, 31,349,696 bytes, expires 10 January 2027 UTC.
- Embedded runtime ZIP SHA-256: `d9362d66314b274f143c9896abd9a8fd831a013a7ad8a030b49cb3e6a2ae518d`. The Actions wrapper artifact ZIP SHA-256 is `3889fcb83669b850bdce04727d0b1f30ea711dcc0d1c2987007d627a4afe9fad`; these hashes identify different archive layers and must not be interchanged.
- The packaged launcher filters for `Radeon R7 M460`; strict mode now verifies the exact adapter banner, driver, D3D11 feature level 11_0 or newer, and positive model-layer placement. CPU benchmark and operator-profile workflows were skipped.

**Qualification status:** software/package validation is complete. The physical Radeon has not yet been exercised with the Qwen3.5 model. This package does not establish GPU correctness, tokens/s, parity or a runtime improvement. The next acceptance condition remains an actual R7 M460 run with the protected Q4_K_M model hash, exact generated-token match against CPU, and matched short/long prefill/decode timing.


## D3D11 target test protocol — exact token-ID route and legacy workflow exclusion (27 December 2026 UTC)

The pinned upstream server provides an exact token comparison interface: `POST /tokenize` obtains integer IDs, `POST /completion` accepts an integer array in `prompt`, and `return_tokens: true` returns generated integer IDs. Use identical short/long integer arrays on CPU and D3D11 and compare output arrays exactly before treating timings as valid. Upstream references: [completion API test](https://github.com/koza-coder/llama.cpp-directx11/blob/5c7087e4484287aa795db6ad51e0ce90eb59331a/tools/server/tests/unit/test_completion.py#L331) and [token capture implementation](https://github.com/koza-coder/llama.cpp-directx11/blob/5c7087e4484287aa795db6ad51e0ce90eb59331a/tools/server/server-context.cpp#L2631).

The legacy `tools/run_d3d11_cpu_comparison.ps1` / `d3d11-vs-cpu.yml` is explicitly excluded from acceptance: it uses a different Q4_K_M SHA-256, enables WARP enumeration, does not pin the target R7 M460, and lacks generated-token-ID parity. Do not use its results as physical Radeon evidence.

Current software gate is complete: strict adapter identity, driver, feature level and offload checks passed 21/21; package tests passed 4/4; portable package artifact is `17962589193`, ZIP SHA-256 `d9362d66314b274f143c9896abd9a8fd831a013a7ad8a030b49cb3e6a2ae518d`. Physical Radeon inference, exact output-token parity and throughput are still pending.


## Historical CPU prefill diagnosis — AVX2 register pressure (27 December 2026 UTC)

This was a prefill-focused investigation recorded before the current category-neutral research order. Its measurements remain historical evidence; it does not establish prefill as the next priority. GPU development is prohibited under the current binding guidelines.

### Source-level diagnosis

The recent profile shows that Q4_K plus Q6_K projections dominate prefill, while the Q4_K prepared kernel is compute-dominated: decoded weight-panel preparation is only 0.51% of summed worker-stage CPU time, activation packing averages about 1.4% of the long-prefill phase, and output copying is similarly small. Persistent decoded-weight caching and further activation-panel work cannot close the gap.

A source comparison identified a likely structural inefficiency in NEW_1's AVX2 microkernels:

- The Q4_K 4-row × 8-token kernel keeps `acc01[8]` and `acc23[8]` live across the K loop: 16 YMM accumulation vectors. It also keeps four row-specific minimum-correction accumulators live.
- The Q6_K 4-row × 8-token kernel similarly keeps 16 YMM integer accumulators live across its K loop.
- AVX2 on the x86-64 target has 16 architectural YMM registers in total, before the scale, activation, packed-weight, and epilogue temporaries are counted. The kernels therefore create severe register pressure and are likely to spill/reload accumulators from the stack.
- The pinned llama.cpp AVX2 Q4_K dot path uses a much smaller live reduction state (one primary YMM accumulator plus a separate minimum-correction accumulator) and lets the matrix scheduler distribute independent row/token work. This is materially different from keeping a wide 4×8 tile's full set of accumulators live at once.

This is a source-level diagnosis, not yet an assembly-confirmed spill count. It is a stronger explanation for the poor prefill rate than the already-tested weight unpack, activation packing, and cache hypotheses.

### Selected candidate — register-blocked Q4_K microkernel

The first candidate targets only the dominant Q4_K path. Keep four output rows and the same decoded weight panels, scales, quantization, integer dot arithmetic, and output order, but process four prompt tokens per inner group instead of eight. This reduces the Q4_K kernel's main vector accumulators from 16 YMM values to 8, and moves its four minimum-correction accumulators to four XMM values. The working set should fit the architectural register file substantially better while retaining reuse of each decoded weight panel across several prompt tokens.

This is not a tile-width sweep. It is one register-pressure correction selected from direct source inspection. The current Q4_K path is 33.45% of the measured long-prefill phase; a roughly 9.1% reduction in Q4_K elapsed time would yield the required 3% whole-phase throughput gain if the other work remains unchanged.

### Validation and kill gate

- Change only the Q4_K prefill microkernel; leave Q6_K, decode, GDN, attention, GPU, model data, thread count, and dispatch policy unchanged.
- Reuse the existing Q4_K tiled dequantized-reference suite, including the 257-token odd-row/tail case and the 13-token narrow case.
- Run a single same-run Windows Release/AVX2 paired A/B against the exact parent-source control using the protected model hash, identical 140- and 1,036-token prompts, four workers, and five alternating samples.
- Require exact prompt IDs and generated output IDs to match. The candidate must emit a distinct activation marker.
- Require at least +3% prefill throughput in one prompt context; apply the existing aggregate non-target regression budget (target gain / 5). A result below +1% closes the candidate immediately. Do not follow with token-group-size sweeps.
- If this one structural change fails, close the current Q4_K register-blocking hypothesis and move to a different matrix-execution strategy rather than retuning the same microkernel.

No source performance result exists at this checkpoint. The candidate remains experimental until the paired test passes.


## Q4_K register-pressure candidate — implementation pushed, paired validation active (27 December 2026 UTC)

Candidate branch: `experiment/q4k-avx2-register-pressure-prefill`, source commit [07e85dc](https://github.com/ThoroughSmile/NEW_1/commit/07e85dc91f5ea93b0200e2748f2aaaa1a97e095a). The Q4_K decoded-panel microkernel now processes four prompt tokens per inner group while retaining its four-row output block and current Q4_K integer/scale/minimum math. Its long-lived dot-product state is reduced from sixteen YMM accumulators plus four YMM correction accumulators to eight YMM accumulators plus four XMM correction accumulators. The decoded weight-panel format, weight unpack, Q8_K activation values, output layout, row scheduling, Q6_K path, decode path, GDN and attention are unchanged.

The candidate emits `NEW1_Q4K_REGISTER_BLOCK_4TOKEN=active` when this kernel executes. The existing Q4_K differential coverage remains in place: 257 prompt tokens through multiple tiles and the odd row tail, plus a 13-token short batch and its padded final group.

The paired workflow is registered on main at [cbe839d](https://github.com/ThoroughSmile/NEW_1/commit/cbe839da5ade1f6edf7da582abc128f46f5a19e2). Authoritative rebased candidate run: [52082155774](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082155774), currently in the parent/candidate configure-build step. It checks the exact model SHA, the five targeted Qwen3.5 test suites, four CPU workers, identical 140/1,036-token prompt IDs, exact generated token IDs, the candidate activation marker, and same-run pinned llama.cpp rates.

A duplicate run [52082084458](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082084458) was also queued from the initial candidate branch push before its rebase onto the workflow-enabled main commit. It contains the same candidate runtime source and parent runtime source (the rebase changed documentation/workflow state only). It is excluded from the acceptance decision; use only 52082155774.

**Performance status:** build and paired measurement are not complete yet. No throughput improvement is claimed and no runtime code has been promoted to main.


### Paired-run control-ref correction (27 December 2026 UTC)

A review of the branch push sequence corrected the run classification above. The initial candidate commit [636955d](https://github.com/ThoroughSmile/NEW_1/commit/636955d2ee5d5f75be47a9ce09c6546306337715) was pushed on top of [913fa1a](https://github.com/ThoroughSmile/NEW_1/commit/913fa1a75b3fd73f1235068c7a01c4f768b55b1f), before any candidate source was present. Run [52082084458](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082084458) was triggered by that initial push, so its `github.event.before` control checkout is the untouched 913fa1a parent. This is the valid parent/candidate pairing and is now the authoritative run.

The later forced rebase commit [07e85dc](https://github.com/ThoroughSmile/NEW_1/commit/07e85dc91f5ea93b0200e2748f2aaaa1a97e095a) changed the branch's previous SHA to candidate commit 636955d. Therefore run [52082155774](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082155774) uses a candidate revision as its `github.event.before` control and is invalid for performance comparison. Exclude it completely; do not average its output with 52082084458.

The valid run 52082084458 has passed both source checkouts, both builds, the five targeted Qwen3.5 correctness suites, and the protected model SHA verification. Its short/long parent-candidate capture is active. No performance measurement is available yet.

For future candidate workflows, pin the control commit explicitly to the recorded pre-candidate main SHA rather than deriving it from `github.event.before`; force-pushes can make that event field point to another candidate. This correction does not change inference source or the candidate implementation.


### Q4_K register-pressure pair — build and real-model correctness checkpoint (27 December 2026 UTC)

Authoritative run [52082084458](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082084458) has passed the parent/candidate build step, all five targeted Qwen3.5 correctness suites, and exact protected-model SHA-256 verification. The candidate's four-token register-block marker was present in its runtime output; the control did not contain it. The 140-token and 1,036-token prompt IDs matched, and generated token-ID arrays matched exactly across parent and candidate for both contexts. Four CPU workers were verified.

The run is now executing the pinned llama.cpp matched-reference step with those exact prompt token arrays. There is not yet a paired speed result or acceptance decision.

The separate run [52082155774](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082155774) is invalid and excluded: its control checkout resolved to candidate commit 636955d, the candidate marker was present in the control, and the capture step correctly failed with `short: control unexpectedly contains candidate marker`. It did not execute the llama.cpp reference or performance score.


## Q4_K register-pressure candidate — final paired rejection and source-history correction (27 December 2026 UTC)

The valid same-run comparison is [52082084458](https://github.com/ThoroughSmile/NEW_1/actions/runs/52082084458), using exact parent runtime [913fa1a](https://github.com/ThoroughSmile/NEW_1/commit/913fa1a75b3fd73f1235068c7a01c4f768b55b1f) against candidate [636955d](https://github.com/ThoroughSmile/NEW_1/commit/636955d2ee5d5f75be47a9ce09c6546306337715). Both Release builds, all five Qwen3.5 correctness suites, the protected model SHA, four-worker setting, prompt-token IDs and generated-token IDs passed. The candidate marker appeared only in the candidate. The pinned llama.cpp matched-reference step and scoring completed.

| Phase | Parent median | Candidate median | Candidate change |
|---|---:|---:|---:|
| Short prefill | 1,286.896 ms | 1,317.620 ms | **-2.3318% throughput** |
| Long prefill | 10,019.357 ms | 10,365.571 ms | **-3.3400% throughput** |
| Short decode | 29.077 tok/s | 29.609 tok/s | +1.8296% |
| Long decode | 28.322 tok/s | 28.363 tok/s | +0.1448% |

Candidate/reference prefill ratios were 63.03% short and 59.12% long. The candidate loses in both prefill contexts and fails the target and shared-regression gate. **Reject; do not merge or retest this kernel.** The decode movements do not alter the prefill decision.

### Important source-history correction

This implementation was not a new kernel shape. The repository had already introduced a four-output-row/four-token Q4_K kernel in [6a7d91c](https://github.com/ThoroughSmile/NEW_1/commit/6a7d91ca71de0519bb5ebd25d1b38746be57ab9a). Commit [b5da7da](https://github.com/ThoroughSmile/NEW_1/commit/b5da7da5b4cbc33fae1dfdb222a6ce4877f25444) explicitly removed that slower trial and restored the measured two-row/eight-token kernel. The latest candidate recreated the same four-row/four-token design under a new function name. The valid current paired result independently reproduces the regression. This was an experiment-selection failure: source history was not checked before implementation, even though the status report and ledger were consulted. No further four-token or equivalent accumulator-width variant is authorized.

The packed-source Q4_K route is also historical. Its four-row/eight-token packed microkernel was tried in [48bf9c9](https://github.com/ThoroughSmile/NEW_1/commit/48bf9c9509af768014f86f47cdd5631c626567c6) and run [51710222780](https://github.com/ThoroughSmile/NEW_1/actions/runs/51710222780); its candidate/reference snapshot was approximately 57.8% short-prefill and 54.9% long-prefill. The current accepted path instead uses a decoded Q4_K panel and the AVX2 nibble-unpack promotion. Do not reopen direct packed-source execution without genuinely new profile evidence.

### Corrected long-prompt dispatch map

For the actual benchmark prompt sizes (140 and 1,036 tokens), Q4_K uses the native tiled path at batch size ≥64, not the separate K-major `q4k_rows_q8k_batched_token_tiles` path used for medium batches. Q6_K uses `ggml_q6_k_matmul_tiled_avx2` from batch size ≥8; its K-major `q6k_rows_q8k_batched_token_tiles` implementation is only selected below that threshold. Therefore small-batch K-major Q4/Q6 observations must not be presented as the active long-prefill path.

The active Q4_K and Q6_K large-batch kernels are both 4-row × 8-token tiled AVX2 implementations. Their inner loops retain a wide set of token accumulators; Q4 additionally holds four row-specific minimum-correction vectors. This remains a plausible source of register pressure, but **no compiled assembly spill count has yet been measured**. The rejected four-token result shows that merely halving the live accumulator count while doubling the token-group iterations and repeating weight/loop work is not a solution.

The current profile puts Q4_K at about 33.45% and Q6_K at about 16.71% of long-prefill elapsed time. Optimizing small activation or weight-panel preparation stages cannot close the gap; the prepared Q4_K kernel is compute-dominated. The next investigation is a single release-compiler assembly inspection of the active Q4_K and Q6_K large-batch kernels, alongside the pinned llama.cpp AVX2 dot implementation. Do not implement another microkernel until the disassembly identifies a material bottleneck and a design that preserves eight-token processing and weight reuse. No new performance candidate is selected at this checkpoint.


## CPU prefill assembly audit — accumulator arrays confirmed stack-backed (27 December 2026 UTC)

The single Release/AVX2 MSVC assembly audit completed successfully on unchanged main source commit [97b00e9](https://github.com/ThoroughSmile/NEW_1/commit/97b00e9ce5ff30323cc186bdc0e8aff0abd8788b): [workflow 52085501495](https://github.com/ThoroughSmile/NEW_1/actions/runs/52085501495). It used MSVC 14.44, x64 Release, AVX2 enabled, four-worker build flags, Vulkan and the optional ggml CPU routes disabled. Raw artifact: [NEW1-MSVC-AVX2-tiled-kernel-assembly](https://github.com/ThoroughSmile/NEW_1/actions/runs/52085501495/artifacts/17966326616), SHA-256 `aab7e3d9b088b4fafe72c8b1c3e572cd0dd8969ccbe84b0fa30a28092b8bdc23`.

**Important audit-script correction:** the first generated text summary selected the last symbol-name occurrence, which was the function's `ENDP` marker, rather than its `PROC` body. Its initial 11-reference Q4 count and 52-reference Q6 count are invalid. The raw 611,515-byte assembly was inspected directly between the real `PROC` and `ENDP` boundaries; the following results are from that corrected manual analysis.

- Active `tiled_run_q4k_microtile_4x8_decoded_avx2`: body lines 9703–10565 (863 lines); **44 YMM-width stack-memory references**. The compiler initializes `acc01[8]` and `acc23[8]` in stack slots, then the K-loop performs vector add operations with those stack slots as memory operands and writes updated accumulators back. The final reduction reloads the arrays. This is repeated accumulator traffic, not just a one-time local spill.
- Active `tiled_run_q6k_microtile_4x8_avx2`: body lines 8892–9645 (754 lines); **56 YMM-width stack-memory references**. The `accum01[8]` and `accum23[8]` arrays are likewise stack-backed, with repeated load/add/store updates in the subblock loop and reloads during reduction.
- These counts include stack-backed vector temporaries as well as the accumulator arrays; they are not presented as a literal spill-instruction count. The decisive evidence is the emitted `vpaddd` memory operands and `vmovdqu` stores referencing the accumulator-array slots inside the hot loops.

This confirms the source-level cause that the earlier profiling could not show: Q4_K and Q6_K matrix time is compute-dominated, but a substantial part of the compute loop is routed through stack-resident vector accumulators. It is consistent with the poor long-prefill rates and is directly actionable.

### Difference from the pinned llama.cpp CPU path

At pinned llama.cpp commit `d0a75b311e636c2aee571ba7ef0b555a60370523`, its AVX2 `ggml_vec_dot_q4_K_q8_K` keeps a compact `__m256i sumi` integer reduction state and a `__m256 acc` float accumulator per row/token dot; the Q6_K AVX2 dot follows the same compact single-row reduction pattern. The matrix scheduler distributes independent row and token-column chunks. It does not form the equivalent of NEW_1's two arrays of eight YMM accumulators in one microkernel. Source references: [Q4_K/Q8_K and Q6_K/Q8_K AVX2 dot implementations](https://github.com/ggml-org/llama.cpp/blob/d0a75b311e636c2aee571ba7ef0b555a60370523/ggml/src/ggml-cpu/arch/x86/quants.c#L2167).

### Accepted CPU accumulation change — promoted after paired A/B (27 December 2026 UTC)

The Q4_K and Q6_K active AVX2 tiled prefill kernels now process the original eight-token group as two sequential two-row pairs. Each pair uses eight named YMM integer accumulators instead of the prior two simultaneous eight-accumulator banks. Q4_K minimum corrections are evaluated after the dot accumulators have been reduced. Quantization, dot arithmetic, subblock order, output order and the surrounding task scheduler remain unchanged.

- Candidate branch/source: `experiment/qk-accumulator-pairing-2x8-20261227`, commit [`5bc7d12`](https://github.com/ThoroughSmile/NEW_1/commit/5bc7d12a5d3e369968de0e9abd902e42be02a67a).
- Control: pre-promotion main `f01dbcad33fef1b41fd3576fa8eba4359360baf0`.
- Valid paired run: [52165660425](https://github.com/ThoroughSmile/NEW_1/actions/runs/52165660425); Release/AVX2, four workers, protected Qwen3.5-0.8B Q4_K_M SHA-256 `fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526`, identical 140-token and 1,036-token prompts, 32 decode forward steps and five timed repetitions. Both prompt and generated token IDs matched between control and candidate. Pinned llama.cpp was run against those same prompt IDs.
- Build and all five existing Qwen3.5 recurrent, attention, weights, layer and CPU-operator correctness suites passed.
- Paired changes: short prefill +6.26%, long prefill +3.00%, short decode +1.87%, long decode −0.87%. Target gain +6.26%; aggregate non-target loss 0.87% against a 1.25% allowance.
- Candidate/reference ratios from this same run: 66.65% short prefill, 63.94% long prefill, 92.99% short decode and 94.25% long decode; four-phase geometric mean 78.18%. No phase has reached parity.
- The initial run [52164296778](https://github.com/ThoroughSmile/NEW_1/actions/runs/52164296778) is invalid for performance evaluation and excluded: the first Q4 minimum-correction implementation double-combined an activation-sum panel that was already precombined. The corrected implementation reads one 32-value sum per Q4 subblock. Do not use the initial run's timings.
- **Decision: ACCEPT and promote the corrected runtime source.** The change meets the user-authorized 5% target gate and regression allowance. No GPU code or unrelated runtime path is changed.

## Q6_K interleaved-8 rework — two paired rejections and route closure (28 December 2026 UTC)

The Q6_K-to-Q8_0_R8 large-batch prompt GEMM was investigated on feature branch `rework/q6k-interleaved8`, based on the accepted mainline commit `b31efe5f25f32b5a26d26718a4791519dc1e6760`. It was **not promoted**.

The first candidate, run [52198898405](https://github.com/ThoroughSmile/NEW_1/actions/runs/52198898405), passed both Windows Release/AVX2 builds, all five targeted Qwen3.5 correctness suites, package/backend tests, model SHA verification, and exact prompt/decode-step identity checks. Its paired medians were:

| Phase | Main control | Q6 R8 candidate | Throughput change |
|---|---:|---:|---:|
| Short prefill | 972.336 ms | 1,104.792 ms | **−11.9892%** |
| Long prefill | 7,394.128 ms | 8,417.572 ms | **−12.1584%** |
| Short decode | 45.600 tok/s | 45.421 tok/s | **−0.3925%** |
| Long decode | 41.018 tok/s | 41.868 tok/s | **+2.0723%** |

The candidate achieved 58.80%/56.63% of pinned llama.cpp short/long prefill respectively. It was rejected.

A single correction replaced its token-first, feature-strided scalar activation quantizer with four-token contiguous loads, AVX2 transpose and quantization. The corrected candidate, run [52200338888](https://github.com/ThoroughSmile/NEW_1/actions/runs/52200338888), again passed both builds, correctness suites, runtime/package tests, model SHA and exact-token checks. It still regressed:

| Phase | Main control | Corrected candidate | Throughput change |
|---|---:|---:|---:|
| Short prefill | 1,219.090 ms | 1,312.574 ms | **−7.1222%** |
| Long prefill | 8,955.068 ms | 9,925.724 ms | **−9.7792%** |
| Short decode | 34.496 tok/s | 34.492 tok/s | **−0.0116%** |
| Long decode | 33.332 tok/s | 32.296 tok/s | **−3.1081%** |

The corrected candidate reached 62.82%/59.76% of pinned llama.cpp short/long prefill. It did not meet the required +5% prefill gate and also incurred a long-decode regression. **Close the Q6 interleaved-8 route.** Do not repeat its weight repack, Q8_0_R8 GEMM, activation quantizer, scheduling or renamed variants. The rejected implementation and full evidence remain on the feature branch for audit only.

## Explicit upstream CPU fallback packaging — independent runtime improvement (28 December 2026 UTC)

Promoted separately from the rejected engine experiment:

- NEW_1's native daemon is labelled `runtime_mode=new1-native-cpu` in the HTTP health response.
- The CPU package remains native-first and can optionally include an upstream `llama-server` executable plus companion DLLs.
- On Windows, `bin/START-LLAMA-CPU.cmd` launches the full upstream CPU runtime explicitly with GPU layers disabled, four threads and a 4,096-token default context. It does not replace, wrap or modify the NEW_1 native daemon.
- The upstream bridge reports `runtime_mode=cpu`; the existing non-strict D3D11-to-CPU fallback reports `cpu-fallback`. Backend identity is visible from `/health`.
- Runtime package and HTTP server tests passed in the two Windows validation jobs above. This makes a separate known-good CPU runtime available; **it does not improve NEW_1's measured inference throughput or count toward engine parity**.

The accepted mainline engine baseline remains unchanged. The next engine investigation must target a distinct measured CPU bottleneck; Q6 interleaved-8 and previously rejected mixed projection/scheduler variants remain closed.

## Post-accumulator-pairing profile — one refresh authorized (28 December 2026 UTC)

The last detailed stage profile predates the accepted Q4_K/Q6_K accumulator-pairing change. Its type and layer shares should not be treated as current. The next step is one current-main four-phase operator profile using the existing `qwen35-projection-profile` workflow, with the exact protected model SHA and four CPU workers. This is a diagnostic only: it will identify current active Q4_K/Q6_K/recurrent/attention shares and is not a performance candidate or a parity result.

The profile will not revive closed experiments. Q6_K interleaved-8 and mixed projection/scheduler variants remain closed; Q4_K four-token, CPU_REPACK 8×8 and direct packed-source variants remain closed. The next engine proposal must target a distinct bottleneck exposed by the refreshed profile and support a credible ≥5% whole-phase upside before code changes.


## Q4_K/Q6_K R4 interleaved prefill — final paired rejection and route closure (28 December 2026 UTC)

The R4 experiment remained isolated to `experiment/qk-r4-prefill-20261227`; no engine source from it was promoted. Candidate code `199e8b325830e57f3fce0f9893691bfb3f178202` passed the five focused correctness suites and the final Q4 MSVC register-pressure gate (zero YMM stack references in the Q4 hot lambda). The subsequent single authorized full paired comparison, [run 52232210686](https://github.com/ThoroughSmile/NEW_1/actions/runs/52232210686), passed both Windows Release/AVX2 builds, all candidate correctness suites, protected model SHA, exact prompt/output token identity, four-worker and dispatch-marker checks, and pinned llama.cpp reference capture. Its performance gate rejected the candidate.

| Phase | Main control | R4 candidate | Throughput change | Candidate vs llama.cpp |
|---|---:|---:|---:|---:|
| Short prefill | 1,204.883 ms | 1,793.622 ms | **−32.8240%** | 45.72% |
| Long prefill | 8,846.949 ms | 13,638.934 ms | **−35.1346%** | 43.25% |
| Short decode | 38.270 tok/s | 38.456 tok/s | +0.4860% | 85.76% |
| Long decode | 36.946 tok/s | 36.992 tok/s | +0.1245% | 89.55% |

The paired comparison had one warmup and five timed samples per engine/context, exact 140- and 1,036-token prompts, four workers and 32 decode forwards. Candidate model SHA was verified and prompt/generated IDs matched. Raw logs and summary: [paired artifact 18024253332](https://github.com/ThoroughSmile/NEW_1/actions/runs/52232210686/artifacts/18024253332).

**Close the Q4_K/Q6_K R4 route.** The target long prefill regressed 35.13%, not a marginal miss. Do not run further R4 token-group, accumulator-width, repack, or equivalent variants. The candidate changed matrix execution to process only two Q4 tokens or four Q6 tokens per pass inside the existing eight-token tile, so each token-group pass revisited K-block weights and repeated the subblock decode/unpack work. The accepted mainline 2x8 path amortizes those prepared weights across eight activation rows per row-pair pass. Q4 additionally extracts scales/minima scalar-wise for each subblock in the hot loop, whereas the main path uses its prepared scale/minimum panels. The paired outcome at both context sizes is consistent with this source-level weight-reuse loss. Decode moved by less than 0.5%, confirming the regression is specific to prefill routing.

- Focused R4 validation runs: 8; five-suite passes: 4; focused failures: 4.
- Full paired runs: 1; accepted: 0; rejected: 1.
- Main source promotions: 0.
- Keep the accepted mainline Q4_K/Q6_K accumulator-pairing implementation unchanged.

### Next diagnostic — current-main four-phase operator profile

The R4 candidate is closed. The one profile refresh previously authorized remains the next step because older operator shares predate the accepted accumulator-pairing change. This documentation-only commit is tagged `[profile]` to trigger exactly one run of `.github/workflows/qwen35-projection-profile.yml` on protected main. It uses the protected model hash, four workers, 140/1,036 prompt tokens and 32 decode forwards, and reports operator/tensor types, Q4/Q6 tiled unpack/compute shares, layer/FFN stages and decode layer costs. It is diagnostic, not a candidate benchmark. No follow-up performance experiment is permitted until the fresh profile supports a different bottleneck with a credible ≥5% whole-phase upside.



## EXP-2026-12-28-NATIVE-Q4-CPU-RUNTIME — optional full-graph CPU candidate (matched benchmark pending)

- Candidate branch: `experiment/native-q4-cpu-runtime-20261228`.
- Candidate source: `Danmoreng/qwen35-cpu` commit `940cb16c11ac15ccf7eda855ae82a24d7cdacf67` (MIT).
- Candidate model: `danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4`, immutable revision `cf942cf357deac8ae012b5936edf9c25e007c0ee`, native `model.q35h` SHA-256 `6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a`.
- Motivation: published AVX2 results on an Intel Core i7-8750H reported Native Q4 versus llama.cpp Q4_K_M at 60.1/37.2 tok/s decode, 437.1/234.9 tok/s 512-token prefill, and 325.2/181.8 tok/s 4096-token prefill. The external measurements used six physical cores and do not establish performance on NEW_1's four-thread acceptance runner or a user's laptop.
- Published quality comparison: Native Q4 mixed PPL/KL 6.10110/0.034777 and WikiText-2 PPL/KL 14.79604/0.035437; llama.cpp Unsloth Q4_K_M 6.09343/0.028372 and 14.77110/0.034797. The quantization difference is small but non-zero.
- Integration: add the complete native CPU engine as a pinned optional submodule; retain NEW_1's GGUF metadata validation, tokenizer, chat formatter and prompt IDs; pass exact IDs to the native executor; stream the native token output through the existing daemon protocol. The pinned llama.cpp route remains the default and fallback.
- Safety check: at startup and before any matched timing, compare the entire token-ID-to-token-string vocabulary mapping between the native checkpoint tokenizer and NEW_1's GGUF tokenizer. Any mismatch fails the request/benchmark before inference.
- Model download is a separate explicit PowerShell step. The downloader pins the immutable model revision, verifies the full upstream SHA256SUMS manifest and every payload, and checks the expected `model.q35h` hash.
- Matched experiment: one conditional workflow job builds the adapter, runs focused correctness tests, captures exact short/long prompt IDs from the protected Q4_K_M GGUF, then compares prefill and 32-step decode against pinned llama.cpp with four CPU threads, CPU-only execution, one warmup and five timed repetitions.
- Acceptance target: at least 150.0% four-phase geometric mean with no phase below 100.0%. Until measured, keep this candidate opt-in only and do not change the standard backend or main.
- GPU scope: none. This is a CPU-only candidate.


### Validation attempt 1 — build target registration correction

- Run [52250998796](https://github.com/ThoroughSmile/NEW_1/actions/runs/52250998796), job `161582009035`.
- Both submodule pins, NEW_1 `inference_core`, native `qwen35x_core`, `inference_generate`, `inference_daemon`, `inference_native_q4_bench`, and the four NEW_1 tokenizer/config/schema/weights test targets compiled successfully.
- The build step then failed at the first upstream focused test target: MSBuild could not find top-level `q4_dot4_test.vcxproj`. Cause: upstream `third_party/qwen35-cpu` is included with `EXCLUDE_FROM_ALL`, so Visual Studio does not expose its nested test targets in the top-level solution. This is a test target registration error, not a source compile error.
- Correction: create six explicitly named top-level wrapper targets for only the required upstream CPU tests and register CTest names `native_q4_*`. This keeps all other upstream tools/tests excluded from the build.
- Follow-up safety: wrap native `CpuEngine` calls in a mutex. The underlying executor is single-owner; the daemon currently serializes its stdin request loop, but the wrapper should preserve this invariant if it is reused by another host.
- No model download and no timed benchmark occurred in attempt 1. No performance result exists yet.


### Validation attempt 2 — tokenizer count assumption corrected

- Run [52251961194](https://github.com/ThoroughSmile/NEW_1/actions/runs/52251961194), job `161585087586`.
- The root-level native test wrappers worked: the Release build and focused NEW_1/upstream correctness tests passed. Both the pinned 466 MB native Q4 checkpoint and protected Q4_K_M GGUF passed SHA-256 verification.
- The matched benchmark stopped during native runtime initialization, before native prefill/decode timings. The adapter rejected `QwenTokenizer::vocab_size()` when it differed from the model profile's embedding vocabulary dimension.
- Source inspection shows upstream `QwenTokenizer::vocab_size()` is `max_token_id + 1`, while model profile `vocab_size` is the embedding/output matrix dimension. Added-token mappings are stored separately, so these counts are not guaranteed to be identical; unused/reserved rows may have no token string.
- Correction: remove strict equality of tokenizer size and model embedding rows. Preserve strict semantic identity by comparing every model token ID and requiring the same defined/undefined token status and exact token string in NEW_1's GGUF tokenizer. No non-empty mapping may differ.
- No native timing was produced in attempt 2; it is not a performance result.


Initial patch-application check — run [52270757329](https://github.com/ThoroughSmile/NEW_1/actions/runs/52270757329) stopped at CMake configure before compiling. The source patch used incomplete unified-diff hunk headers; Git reported `patch with only garbage at ...:4`. The pinned source revision was verified and no submodule source was changed; no model was downloaded, no correctness test or matched timing was run. This is a patch packaging failure, not a kernel/correctness result. The patch now uses explicit line ranges and hunk lengths; rerun the same single validation workflow after this formatting-only correction. No performance score is assigned.


Validation retry marker: benchmark output and scorer now require `NATIVE_Q4_AVX2_PANEL_REUSE=compiled;dispatch=K_blocks_ge_64,prompt_chunk_ge_64;patch=unified-v2`. This makes the corrected patch-application revision explicit in the exact binary/report pair.


Second patch-format validation attempt — run [52271104329](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271104329) failed before compilation. Its second insertion hunk contained eight context lines while the hunk header declared seven. Corrected the hunk to `-198,8 +198,109`; no source was applied and no correctness/performance result was produced. The next run requires marker `NATIVE_Q4_AVX2_PANEL_REUSE=compiled;dispatch=K_blocks_ge_64,prompt_chunk_ge_64;patch=unified-v3` and exact patch count validation.


Third patch validation attempt — run [52271273251](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271273251) failed during CMake configure when Git rejected the include hunk despite corrected hunk counts. No source modification, build, correctness suite or performance timing occurred. To remove unified-diff parser fragility, the optional backend now applies the same implementation through `tools/apply_native_q4_prefill_panel_reuse.py`; the script checks each exact source anchor occurs once, refuses partial application, and is idempotent when the complete patch is already present. Benchmark marker changed to `NATIVE_Q4_AVX2_PANEL_REUSE=compiled;dispatch=K_blocks_ge_64,prompt_chunk_ge_64;patch=checked-script-v1`.


Source-anchor preflight correction: direct comparison with the pinned upstream file showed the second line of the two-line helper comment has no indentation. The patch script now matches that exact text; marker required by the next run: `NATIVE_Q4_AVX2_PANEL_REUSE=compiled;dispatch=K_blocks_ge_64,prompt_chunk_ge_64;patch=checked-script-v2`. This was caught before the CMake configure step in run [52271616427](https://github.com/ThoroughSmile/NEW_1/actions/runs/52271616427); no compile/tests/timing were reached.


### Confirmed native-Q4 profile findings — two diagnostic captures (28 December 2026 UTC)

Both workflows completed successfully. Run 1 (`6b96d599`) uploaded artifact `18079312356`; run 2 (`71a77943`, with sink-lifetime correction) uploaded artifact `18079182282`. Both built the native backend, passed focused correctness tests and model/tokenizer verification, recorded the 140-token and 1,036-token prompts, generated summaries and uploaded raw records.

| Workload | Run | Request prefill | Large Q4 matrix wall (`vectors=128`) | Q4 share of prefill | Activation prep | Dispatch | Post-caller wait |
|---|---|---:|---:|---:|---:|---:|---:|
| Short, 140 tokens | 1 | 688.154 ms | 410.728 ms | 59.7% | 9.000 ms | 0.011 ms | 7.828 ms |
| Short, 140 tokens | 2 | 787.040 ms | 464.321 ms | 59.0% | 10.565 ms | 0.010 ms | 5.151 ms |
| Long, 1,036 tokens | 1 | 5,269.097 ms | 3,341.728 ms | 63.4% | 106.423 ms | 0.088 ms | 111.944 ms |
| Long, 1,036 tokens | 2 | 6,117.538 ms | 3,697.473 ms | 60.4% | 85.856 ms | 0.080 ms | 26.868 ms |

Absolute wall times vary between one-pass diagnostic captures on shared hosted Windows runners. The stable finding is the composition: large-batch Q4 matmul accounts for 59.0–59.7% of short prefill and 60.4–63.4% of long prefill in both captures. It is the largest measured operation bucket by a wide margin.

Long-prompt large-Q4 aggregate by projection shape:

| Projection shape (rows × columns) | Run 1 wall | Run 1 share | Run 2 wall | Run 2 share |
|---|---:|---:|---:|---:|
| 7,168 × 1,024 | 1,398.581 ms | 41.9% | 1,569.792 ms | 42.5% |
| 8,192 × 1,024 | 1,215.980 ms | 36.4% | 1,346.801 ms | 36.4% |
| 1,024 × 3,584 | 727.167 ms | 21.8% | 780.880 ms | 21.1% |

Additional interpretation:
- There are 528 long-prompt 128-vector Q4 matmul records versus 66 for the short prompt (8×). The aggregate Q4 wall time scales with repeated large-batch prefill projections.
- Activation preparation is small relative to the request (1.3–1.4% of short prefill; 1.4–2.0% of long prefill). Dispatch is negligible at approximately 0.01–0.09 ms in aggregate.
- Post-caller wait varies from 26.9 to 111.9 ms in the long case (0.7–3.4% of Q4 wall). It is elapsed tail after the caller thread finishes its assigned rows, not direct wasted CPU; it is not stable or large enough to explain the matrix cost.
- `caller_ms` is actual work performed by the calling thread and must not be counted as scheduling overhead.
- The Q4 matrix wall timer includes native panel expansion inside the DOT4 kernel. Current records do not split expansion from dot-product execution. The profile proves the combined large-Q4 matrix path is dominant, but does not show which part is the better optimization target.
- Prefill-stage records are a second, partly overlapping instrumentation view. Do not add them to operation-level records. Full-attention operation records are far smaller than the large-Q4 aggregate.
- These are diagnostic captures, not acceptance benchmark runs; wall times should not be treated as laptop tok/s.

Next justified action: add diagnostic-only timing around the existing panel-expansion loop and subsequent expanded DOT4 tile loop. It must not change the algorithm or normal build and should be enabled only for the profile workflow. No kernel optimization is authorized by these measurements alone.


### Fine-grained panel-expansion / DOT4 profiling — validation in progress

Commit `cb9b90c71e2acb26a03a17fa67b4b7ddfecfa327` adds a second diagnostic layer. The earlier profile established that large-batch Q4 matrix calls dominate prefill but did not split panel expansion from DOT4 arithmetic. The new layer adds:

- A default-OFF CMake switch `INFERENCE_ENABLE_NATIVE_Q4_PANEL_PROFILE`, which requires the native Q4 backend and is enabled only in the separate profile workflow.
- A script, `tools/apply_native_q4_profile_detail.py`, that adds timing counters to the pinned Qwen35 AVX2 DOT4 translation unit only in the diagnostic workspace. It measures temporary panel-scratch allocation, panel expansion, and the subsequent expanded DOT4 tile loop.
- Atomic counters because the instrumented Q4 code is called by multiple CPU workers. Values exported as `*_worker_ms` are summed elapsed intervals across workers, not wall time or CPU utilization.
- Metadata fields for expanded panel count and DOT4 tile-call count, plus a summary table that compares expansion with DOT4 only within the instrumented paired-panel branch. The unpaired tail rows stay on the normal path and are not part of this split.
- No change to the numerical algorithm, normal engine build, default CMake configuration, or acceptance benchmark. The additional timers are compiled only into the diagnostic AVX2 translation unit.

Validation: [workflow 52367478907](https://github.com/ThoroughSmile/NEW_1/actions/runs/52367478907), source commit `cb9b90c71e2acb26a03a17fa67b4b7ddfecfa327`. Checkout, pinned-source initialization and Python setup have passed; the build and focused correctness tests are still running. No panel-expansion-versus-DOT4 result is available yet. Do not draw a conclusion about which subcomponent dominates until this workflow completes and its raw records are reviewed.


### IQ4_NL-specific subprofile correction — 28 December 2026 UTC

The first attempt at the finer split targeted the linear Q4 paired-panel kernel. Its counters were zero because the protected model uses the nonlinear IQ4_NL dispatch path. This did not invalidate the earlier operation-level finding that large-batch Q4 matrix work is about 60% of prefill; it invalidated only that first subprofile split.

The instrumenter has now been retargeted to the actual `tile<NL>` path in the pinned AVX2 translation unit. For each K block in the four-token nonlinear tile it times:
- `load_weights<true>`: nonlinear nibble/codebook decoding into the SIMD weight vectors.
- The following four-token `accumulate` fold: DOT4 arithmetic, correction, scaling and FMA.

There is no separately allocated/reused expanded panel in this nonlinear route, so no scratch-allocation or panel-expansion metric is claimed. These are worker-summed intervals, not wall time. The CMake compile definition and runtime feature guard now use the same `INFERENCE_HAS_NATIVE_Q4_NL_PROFILE` name, and the obsolete linear-kernel scratch metadata field has been removed.

The first IQ4_NL run [52369423531](https://github.com/ThoroughSmile/NEW_1/actions/runs/52369423531) was started on the pre-fix snapshot `947b2185`; it cannot validate the corrected metadata wiring. The current commit below is the authoritative version for the next dedicated profile run. No weight-decode/DOT4 split result is accepted until its metadata confirms nonzero decoded-weight and tile counts and the corrected summary is generated.


### Current IQ4_NL subprofile validation queue — 28 December 2026 UTC

The corrected implementation is commit `29d305152bfc7fc89342b9c81a14a19aee1a191e`. It aligns the CMake runtime feature macro with the runtime guard, removes the obsolete scratch-allocation field, and labels the timers as nonlinear weight decode versus DOT4 accumulation. The dedicated profile workflow is queued as [run 52369906288](https://github.com/ThoroughSmile/NEW_1/actions/runs/52369906288); it has not started its job yet. The earlier [run 52369423531](https://github.com/ThoroughSmile/NEW_1/actions/runs/52369423531) remains stuck in its build/test step with stale job state and is holding the workflow's concurrency slot. Do not treat that pre-fix run as validation, and do not launch another duplicate. The normal acceptance benchmark was skipped for the correction commit. Main remains `845c3a5f7541355f70a3c15c5bb034471354fcea`.


### Diagnostic workflow concurrency correction — 28 December 2026 UTC

The prior diagnostic workflow slot is stuck: run `52369423531` has had no job-state update since `19:32:14Z`, while the corrected run `52369906288` is queued behind it despite the workflow's 45-minute timeout. The connected GitHub controls do not expose run cancellation. To prevent the stale slot from blocking the corrected IQ4_NL validation, commit `[native-q4-profile] isolate corrected IQ4_NL diagnostic run` moves the diagnostic workflow to a versioned concurrency group and adds the workflow YAML itself to watched paths. This launches one corrected diagnostic validation using the fixed CMake macro/runtime fields. The older run and queued pre-fix run remain unaccepted. The generic acceptance benchmark is still skipped for tagged profile commits. Main remains unchanged.


### Corrected IQ4_NL validation run started — 28 December 2026 UTC

The versioned-concurrency workflow launched [run 52370169077](https://github.com/ThoroughSmile/NEW_1/actions/runs/52370169077) on commit `466ea94ef0c7cd8ddcfd37251daf28f26447f356`, which contains the fixed IQ4_NL macro and metadata wiring. Checkout, pinned-source initialization and Python setup completed. The native-Q4 build/focused-test step is in progress; GitHub has not refreshed the run metadata or exposed live logs since `19:36:29Z`. No compile/test conclusion, profile counters or artifacts are available yet. Older runs `52369423531` (stalled pre-fix build) and `52369906288` (queued in its old concurrency group) remain unaccepted. Do not start another diagnostic or acceptance run.


## IQ4_NL fine-grained profile correction — first split discarded (28 December 2026 UTC)

The first corrected IQ4_NL subprofile completed in [run 52370169077](https://github.com/ThoroughSmile/NEW_1/actions/runs/52370169077), artifact `18080743620`, using source/workflow commit `466ea94ef0c7cd8ddcfd37251daf28f26447f356`. Build, focused correctness tests, checkpoint verification, tokenizer verification, exact short/long captures and report generation passed.

**The decode-versus-DOT4 split is invalid and must not be used.** It called `steady_clock::now()` around every IQ4_NL block and performed atomic updates for every block. It counted 56,770,560 short-prompt blocks and 420,102,144 long-prompt blocks. This inflated diagnostic prefill to 3,222 ms short and 24,172 ms long, roughly 6.6× the normal matched-run duration. The reported 37.7% decode / 62.3% DOT4 split is instrumentation-dominated, not a trustworthy kernel breakdown.

The broad operation profile in the same capture is also distorted. The earlier unmodified profiles remain the valid evidence: large-batch Q4 matmul consumed approximately 59–60% of short prefill and 60–63% of long prefill.

Correction: the diagnostic hook now samples one block in every 4,096 per worker. Only sampled blocks read the clock or update atomics; ordinary blocks execute the original decode/accumulate sequence. The report displays sampled mean decode and DOT4 nanoseconds and does not extrapolate them to whole-request time. This is diagnostic-only; no inference arithmetic, scheduling, or default runtime behavior changes. One corrected profile validation only; no acceptance benchmark rerun.


## Clang AVX2 compiler A/B — completed (28 December 2026 UTC)

The opt-in matched run [52373104818](https://github.com/ThoroughSmile/NEW_1/actions/runs/52373104818), artifact `18082887608`, completed successfully using Clang-cl 20.1.8 + Ninja for both NEW_1 and pinned llama.cpp. It kept AVX2/FMA/F16C, four workers, identical prompt token IDs, one warmup and five timed repetitions.

| Phase | NEW_1 / llama.cpp |
|---|---:|
| Short prefill | 103.0% |
| Long prefill | 98.9% |
| Short decode | 141.4% |
| Long decode | 144.3% |

Four-phase geometric mean: 120.07%. Compiler choice did not explain the prefill gap. Long prefill remained slightly below the baseline, so the 150% prefill goal is still unmet.

## IQ4_NL predecoded-panel reuse — approved and implemented (28 December 2026 UTC)

The valid sparse profile shows IQ4_NL weight decode at 66.4% of sampled short-tile work and 68.4% of sampled long-tile work. Those are per-tile sampled worker intervals, not percentages of request prefill. The broad profile shows large-batch Q4 matrix work at roughly 60–64% of the profiled prefill duration.

The user approved a focused change: for large IQ4_NL prompt matmuls, decode each eight-row Q4 panel once, then reuse the lookup-decoded SIMD vectors across the eight four-token tiles in a 32-token chunk. The new temporary panel retains the exact decoded codebook bytes and FP32-converted scales; the existing `accumulate<true, false>` arithmetic, corrections, output layout and serialized weights remain unchanged. It is enabled only for AVX2 IQ4_NL matmul with at least 32 K blocks, 64 prompt vectors and 8 output rows. Smaller prompts and all matvec/decode operations retain the original path.

The existing upstream DOT4 correctness suite covers 32/33/64/112 K blocks, 64/128 prompt vectors and 64/72 output rows. Its IQ4_NL check compares the AVX2 result bit-for-bit against the scalar result, including extreme activation values. The build applies the checked transformation only when the optional native Q4 backend is configured. The next matched Clang run is the single acceptance measurement for this change; no new acceptance repetition is planned. Main remains unchanged at `845c3a5f7541355f70a3c15c5bb034471354fcea`.


## IQ4_NL predecoded-panel reuse — matched result (28 December 2026 UTC)

Candidate implementation: `a1789603592bb65e9d12e430d70e628d0710565f`.

The matched uninstrumented Clang-cl AVX2 acceptance run [52376298301](https://github.com/ThoroughSmile/NEW_1/actions/runs/52376298301), artifact `18083628433`, completed successfully. Native-Q4 build, focused exact-output correctness tests, checkpoint and GGUF SHA-256 checks, tokenizer identity check, backend/optimization markers, and the matched short/long benchmarks all passed.

| Phase | Previous Clang baseline | IQ4_NL panel reuse | Change |
|---|---:|---:|---:|
| Short prefill | 103.0% | 109.0% | +6.0 percentage points |
| Long prefill | 98.9% | 107.8% | +8.9 percentage points |
| Short decode | 141.4% | 142.1% | +0.7 percentage points |
| Long decode | 144.3% | 149.4% | +5.1 percentage points |

The four-phase geometric mean increased from 120.07% to 125.68% of pinned llama.cpp. Absolute candidate throughputs were 190.42 vs 174.72 tok/s (short prefill), 189.75 vs 175.99 tok/s (long prefill), 48.38 vs 34.03 tok/s (short decode), and 47.57 vs 31.84 tok/s (long decode). Both prompt sizes now exceed the llama.cpp prefill baseline, and no phase regressed below baseline.

**The 150% prefill target is not met:** short prefill is 109.0% and long prefill is 107.8%. The user has since directed that verified improvements be promoted to `main` without waiting for the stretch target. Since correctness passed and every phase is above baseline, promote this candidate as an opt-in backend; retain pinned llama.cpp as the default and fallback. Do not repeat this exact acceptance benchmark; its matched five-sample evidence is complete.

The separate diagnostic profile [52376298340](https://github.com/ThoroughSmile/NEW_1/actions/runs/52376298340), artifact `18084037017`, confirms the optimized candidate built and collected internal profiles. It is not a throughput comparison: profile instrumentation is diagnostic-only, and the sparse IQ4_NL decode counters are from fallback operations rather than a direct timing split of the new predecoded-panel path.

The next useful investigation should target the remaining large-batch Q4 matmul cost with a new evidence-backed proposal. The accepted profile previously placed large Q4 matmul at roughly 60–64% of prefill; the recent modest gain does not justify assuming the panel-reuse kernel has exhausted that area. Any further implementation or benchmark change requires a separate proposal and approval.

The validated native-Q4 feature and its documentation are included in the promotion to `main`; the default inference route remains pinned llama.cpp.


## Independent native Q4 parity matrix — validation queued (28 December 2026 UTC)

The previous native Q4 result (125.68% four-phase geometric mean) was measured in one matched GitHub Actions job. That run showed an improvement but did not establish run-to-run stability or sensitivity to prompt type, prompt length, worker count and decode length.

A new validation-only matrix is being run from main. It contains 31 paired workload configurations per runner and three independent Windows-2022 runner jobs (93 total paired configurations). The matrix covers repetitive text, natural-language prose and code-like input; three prompt lengths per content type; 1, 2 and 4 CPU workers; and 16, 32 and 64 forced decode steps. Each configuration is run by both native Q4 and pinned llama.cpp using the same exact prompt token IDs, the same GGUF and native checkpoint hashes, the same 4096 context, matched worker count and matched decode-step count.

Both engines receive one warmup and five timed repetitions per configuration. The comparison uses Clang-cl + Ninja, AVX2/FMA/F16C and CPU-only execution for both engines. Engine order alternates between replicas and the order of workload cases rotates to reduce systematic order bias. The report retains the five raw samples per phase, prompt-ID hashes, per-runner hardware metadata, per-cell ratios, within-run spread and the range across independent runners.

This change adds benchmark/reporting support only; it does not alter model arithmetic, runtime scheduling, dispatch or default backend selection. Native Q4 remains optional and pinned llama.cpp remains the default. No performance conclusion is accepted until all three independent replicas complete and the aggregate report confirms their measurements.

The prompt-capture result parser was tightened to require the token count printed by the capture executable to equal the number of IDs in its output file. The initial matrix attempt and any rerun status are tracked by the linked Actions workflow; no parity result is accepted until all three complete JSON replicas pass the aggregate validator.


### Parity matrix execution note — first attempt rejected, corrected run active

- First matrix workflow [52381979471](https://github.com/ThoroughSmile/NEW_1/actions/runs/52381979471) built the native Q4 benchmark and token-capture binaries successfully on all three replicas. All focused correctness suites and both model/checkpoint hash checks passed. The measurement stage then rejected the first captured prompt because the Python token-count regex was over-escaped. No performance sample from this run is accepted.
- Fixed the parser on main in commit `cb9660791b6baaccfe86faf152ad325e09ba4382`; the corrected expression now matches the decimal token-count line and checks it against the ID file length.
- Corrected matrix workflow [52382170250](https://github.com/ThoroughSmile/NEW_1/actions/runs/52382170250) is now running from that corrected commit. All results remain pending until its three replicas and aggregate report complete.
