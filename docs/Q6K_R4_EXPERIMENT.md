# Q6_K four-row decode experiment

## Hypothesis

The tied `token_embd.weight` projection is the largest measured Q6_K decode projection. The existing AVX2 matrix-vector path visits one output row at a time. A four-row packed layout may reduce repeated activation and scale work by allowing one kernel to calculate four output logits together.

## Implementation

- Repack groups of four Q6_K rows into an R4 layout without changing quantized values.
- Preserve the original compressed storage size: four 210-byte Q6_K blocks become one 840-byte R4 block per 256 input features.
- Cache the repacked tied vocabulary projection on first use.
- Dispatch only single-token `token_embd.weight` decode on CPUs supporting AVX2, FMA, and F16C.
- Keep the original Q6_K path as the fallback and leave prefill kernels unchanged.

The packed layout and four-row kernel are adapted from ik_llama.cpp commit `42998ef142799c66f7ef42e920228913e2786cf5` under its MIT license. The existing llama.cpp MIT notice already covers the project's Q6_K implementation; the source attribution is retained alongside the new code.

## Validation and acceptance

The new unit test compares all four output rows with the decoded Q6_K reference and checks the R4 kernel against the weight-store dispatch.

The full-model workflow compares the candidate against the exact pre-change commit `5a66fe0edcf7516075c4a9f1a638aaed98507eae` on the same Windows runner, using identical short and long prompts.

Acceptance requires:
- At least 5% decode geometric-mean improvement across both contexts.
- At least 3% decode improvement in each context.
- No more than 3% prefill regression in either context.

A candidate that misses these thresholds is rejected or reworked; it is not promoted to the protected baseline.
