# Inference engine status report — 25 December 2026

**Repository:** ThoroughSmile/NEW_1  
**Branch assessed:** main  
**Main HEAD at assessment:** 4d8e78e0a7e1f47d674b55018f027146ec1fd1f3  
**Status:** CPU runtime builds and passes the Windows correctness gate; measured performance remains below the 100% llama.cpp CPU target.

## Current mainline

The main branch includes the Qwen3.5 0.8B CPU execution path, the compact Q6_K four-row (R4) AVX2 output-head kernel, 32-row AVX2 Gated DeltaNet prompt prefill, and reuse of FFN/attention buffers during prompt processing.

The most recent matched Windows run available for main at this assessment is [Actions run 51851654545](https://github.com/ThoroughSmile/NEW_1/actions/runs/51851654545), on commit 4d8e78e. The build, six correctness suites, matched-model checks, benchmark, and artifact upload all completed successfully.

| Matched phase | NEW_1 | llama.cpp | Relative |
|---|---:|---:|---:|
| Short prefill (140 tokens) | 170.05 t/s | 268.97 t/s | 63.2% |
| Short decode | 47.91 t/s | 54.40 t/s | 88.1% |
| Long prefill (1,036 tokens) | 184.21 t/s | 272.75 t/s | 67.5% |
| Long decode | 38.02 t/s | 50.92 t/s | 74.7% |

**Combined geometric-mean score: 72.79%.** This is a hosted Windows runner result, not a prediction of local laptop throughput. It is one run; separate hosted jobs show enough variance that small score differences should not be treated as wins without a repeated same-run A/B.

## Latest experiments and decisions

| Experiment | Measured result | Decision |
|---|---|---|
| Q6_K R4 activation-broadcast precomputation, run [51878581999](https://github.com/ThoroughSmile/NEW_1/actions/runs/51878581999) | 69.89% combined; 83.5% short decode and 70.3% long decode | Rejected; slower than the compact R4 predecessor. |
| Q6_K R4 aligned allocation, run [51876246146](https://github.com/ThoroughSmile/NEW_1/actions/runs/51876246146) | 70.22% combined; 87.0% short decode and 71.3% long decode | Rejected; compact layout restored. |
| Upstream ggml Gated DeltaNet prompt operation, run [51857652307](https://github.com/ThoroughSmile/NEW_1/actions/runs/51857652307) | 63.39% combined | Rejected; do not enable this path by default. |
| Experimental Q6_K batched projection/R4 path, run [51726416562](https://github.com/ThoroughSmile/NEW_1/actions/runs/51726416562) | 65.23% combined | Rejected for the full-model path. |
| Restored compact R4 layout, run [51877041931](https://github.com/ThoroughSmile/NEW_1/actions/runs/51877041931) | 75.64% combined; 91.3% short decode and 81.3% long decode | Best measured result among the recent R4 experiment runs, but not promoted: it is an older experimental revision and needs a repeat against the current main HEAD. |

These failed candidates remain on their experiment branches for traceability. They are not included in main. The current mainline keeps the compact R4 path; no slower broadcast or aligned layout was promoted.

## What is actually achieved

- Windows Release build and correctness acceptance passed on the latest main run.
- Matched real-model comparison is automated and checks identical prompt token IDs, model hash, thread count, and decode steps.
- The current matched run is 72.79% of llama.cpp across the four phases, with short decode closest to parity at 88.1%.
- The 100% CPU target has **not** been met. No parity or superiority claim is justified.
- GPU offload is still a separate unverified milestone on the target Radeon hardware; the Windows hosted CPU workflow does not validate it.

## Next engineering work

1. Re-profile the exact current main commit by tensor and layer, with separate prefill and decode breakdowns. Do not use old profiles as a substitute for current measurements.
2. Re-test the compact Q6_K R4 output-head implementation against the current main commit using paired control/candidate measurements in the same workflow run. Retain it only if it improves repeatably.
3. Attack the largest measured projection costs with a full-model path change, not small layout perturbations. Keep prefill and decode as separate targets and preserve the llama.cpp CPU fallback.
4. Keep all positive code changes on main only after correctness and matched throughput acceptance. Keep rejected or unmeasured experiments isolated.

## Reportkeeping rule

Append a dated report under docs/status/ for each substantial inference-engine development session. Record the main commit, exact workflow run IDs, correctness outcome, measured phase ratios, rejected experiments, and the next measurable target. Update the current report when a profile or acceptance run completes; never describe a build-only result as a performance improvement.
