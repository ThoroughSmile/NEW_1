# Protected CPU performance baseline

**Status:** protected and promoted to `main` on 2026-12-23.

## Reference build

- Repository: `ThoroughSmile/NEW_1`
- Tested candidate: `5a66fe0edcf7516075c4a9f1a638aaed98507eae`
- Protected fallback branch: `baseline/protected-cpu-74-09`
- Prior comparison baseline: `9f7edc04051986842e9e83f4c9b2d92e08e57744`
- Model: Qwen3.5 0.8B Q4_K_M
- CPU benchmark: Windows GitHub Actions runner, four threads, AVX2; pinned llama.cpp commit `d0a75b311e636c2aee571ba7ef0b555a60370523`

## Measured result

| Matched phase | Custom engine | llama.cpp | Relative performance |
|---|---:|---:|---:|
| Short prefill | 1,240.666 ms | 832.975 ms | 67.14% |
| Short decode | 37.438 tokens/s | 42.663 tokens/s | 87.75% |
| Long prefill (1,036 prompt tokens) | 9,609.194 ms | 6,062.380 ms | 63.09% |
| Long decode | 32.287 tokens/s | 39.836 tokens/s | 81.05% |

**Combined score: 74.09%** (geometric mean of the four relative phase scores).

The combined Q8/Q6 candidate also measured 104.48% of the prior protected engine on prefill and 103.47% on decode. Linux and Windows builds/tests passed; Linux AddressSanitizer passed. The full benchmark job completed successfully.

## Promotion and future comparisons

The exact tested candidate remains available on `baseline/protected-cpu-74-09`. The acceptance workflow now compares future full-model candidates against this commit, not the older 9f7edc baseline.

This baseline is not a claim of parity with llama.cpp. It is the known-good fallback while the next phase evaluates complete, existing inference systems and backend replacements.

## Development strategy reset

Pause incremental kernel tuning as the main development track. Work from the protected baseline and run broad replacement experiments: replace a complete subsystem or execution runtime with a mature implementation, wire it into the existing entry points, and measure whether it materially improves the model-level result. Keep each replacement isolated and reversible. Reject an approach quickly when integration cost or measured results do not justify continuing.
