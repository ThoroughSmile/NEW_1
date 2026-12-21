# CPU inference performance notes

## Qwen3.5 0.8B Q4_K_M execution path

The CPU runtime now has direct single-token matrix-vector paths for the model's
main quantized weight formats:

- Q4_K: portable scalar and AVX2 implementations.
- Q5_K: portable scalar and AVX2 implementations.
- Q6_K: portable scalar and AVX2 implementations.
- Q8_0: portable scalar and AVX2 implementations.

These paths operate directly on packed GGUF blocks. They do not retain full
FP32 copies of those projection matrices. Multi-token prompt prefill uses
bounded row tiles, so quantized weights are not expanded into a persistent
model-sized FP32 cache.

The Qwen3.5 prompt path batches projection work across the prompt, while
recurrent convolution/state updates and causal attention KV updates are still
applied in token order. Sequential-versus-batched layer equivalence tests cover
both recurrent and full-attention layers.

A process-wide CPU worker pool reuses a bounded set of worker threads across
large projections. The calling thread participates in each dispatch.

RMSNorm and L2 normalization now combine finite-value validation with the
existing double-precision sum-of-squares pass, removing redundant full-vector
reads while preserving validation-before-output behavior. Regression tests
verify that non-finite inputs or weights are rejected without partially
modifying the output buffer.

The AVX2 Q4_K and Q5_K dot products now use separate accumulators for
alternating 64-value chunks, reducing the dependency depth of each partial
sum. Q8_0 processes its four 8-value groups independently before combining
the partial vectors. Q6_K similarly keeps one accumulator per quantized
substream. Its AVX2 dot product also combines the two adjacent 8-value
fragments that share a 16-value scale before applying that scale, reducing
vector multiplications in the inner loop. The operation order changes, but the
packed quantized values do not; the Q6_K direct-projection test compares the
result with the reference dequantizer.

The AVX2 Q4_K projection accumulates the quantized dot product and input
sum separately for each 32-value scale group, then applies the group as
`d * dot(q, x) - dmin * minimum * sum(x)`. This is algebraically equivalent
to applying `d * q - dmin * minimum` to every weight before multiplying by
the input, but avoids repeating both scale multiplications for each element.
A multi-superblock reference test includes nonzero minimum scales and compares
the direct projection with the reference dequantizer.

## Per-projection profiling

The opt-in profiling build records elapsed wall time for each linear projection,
separately for prompt prefill and generated-token decode. It reports calls,
average elapsed microseconds per measured run, and the logical encoded weight
bytes visited per run, grouped by tensor and GGML type. Elapsed time includes
any worker-pool dispatch and synchronization. Logical encoded bytes are not
hardware cache or DRAM traffic.

Enable it only for diagnostics with
`-DINFERENCE_ENABLE_WEIGHT_PROFILING=ON`. The default is OFF; normal runtime
builds do not execute the timing hooks or collect profile data.

## Cache measurement

On the verified Qwen3.5 0.8B Q4_K_M test model, the persistent decoded-weight
cache fell from approximately 79.9 MB across 178 tensors to 4.35 MB across
169 tensors after Q8_0 was moved to direct/bounded execution. The remaining
cached tensors are F32 parameters. This is the decoded-weight cache size, not
the model's total resident memory.

## Benchmark methodology and limits

The real-model benchmark loads the same verified Qwen3.5 0.8B Q4_K_M GGUF.
It performs one warmup generation, then five identical greedy generations and
reports median prefill and decode times plus their observed min/max values.
Decode timing includes greedy logit selection and model forward passes, but
excludes token-to-text conversion and console output.

The first per-projection profile identified Q6_K and Q4_K as the largest
decode costs. The tied Q6_K `token_embd.weight` output projection was the
single most expensive projection. The grouped-scale Q6_K change reduced that
projection's measured time on the Linux runner; Windows measurements varied
with the hosted CPU allocation, so no fixed cross-platform speedup is claimed.
The subsequent Q4_K scale-group accumulation change also reduced the Q4_K
share of decode time in the Intel Linux-hosted profile. Windows showed a
smaller relative change. The profiler and benchmark are retained for diagnosis;
the temporary workflow used to collect the full-model profile is removed after
each acceptance run.

Hosted GitHub Actions runners have four logical processors in these runs.
Measurements vary between separate hosted jobs, so comparisons should use
repeated runs and should not be treated as a prediction of local laptop
throughput. The target of 20 generated tokens/second has not yet been met.

The Gated DeltaNet recurrent step has a runtime-dispatched AVX2 path.
It vectorizes state decay and key-scaled state updates, and evaluates the
per-column key/query dot products using four independent SIMD accumulators.
The portable scalar implementation remains the fallback. A repeated
two-head, 128-dimensional reference test compares both outputs and updated
state against an independent scalar implementation.

Gated DeltaNet state objects also retain their per-token delta and decay
scratch buffers, avoiding two heap allocations for each recurrent update.
Decay factors are validated and populated before runtime dispatch, so both
the AVX2 implementation and portable scalar fallback use the same validated
scratch values.


The first full-model run with the AVX2 recurrent-state path completed on
both Linux and Windows with all native tests passing and deterministic greedy
output. On the Windows AMD AVX-512 hosted runner, decode measured 19.06
tokens/second versus 17.45 in the preceding run with a similar CPU feature
profile. Quantized projection timings were nearly unchanged, while the
unattributed remainder of decode time dropped. Hosted runner allocation
varies, so this is evidence of a useful improvement rather than a guaranteed
local throughput figure.
