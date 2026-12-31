# IK llama and Vulkan reuse plan

## Decision

Keep the pinned upstream llama.cpp CPU runtime as the protected reference and fallback. Do not replace it with the complete IK runtime: the target-PC matched test for Qwen3.5 0.8B Q4_K_M showed IK behind upstream on short prefill (-16.9%), long prefill (-10.2%), and essentially tied on decode (-0.8% short, -0.1% long).

The useful parts of IK should be evaluated independently rather than assuming the full fork is faster.

## IK patterns selected for reuse

### Shared-input projection fusion

IK's `delta_net::build_qkvz` and `delta_net::build_beta_gate` build independent projections that consume the same normalized activation as part of the same forward graph. This avoids treating each projection as an isolated dispatch.

NEW_1 now applies the same idea in its own execution path:

- When QKV and gate are stored separately, a recurrent decode step uses `linear_concat` for both instead of two independent calls.
- When beta and alpha are stored separately, the step path also uses `linear_concat`.
- The prefill path already joins QKV/gate and now joins beta/alpha as well.

For the Vulkan adapter, each pair becomes one graph submission and one activation upload instead of two. Vulkan dispatch is attempted before the narrower CPU-fusion eligibility checks, so backend-supported Q8_0, Q4_K, Q5_K and Q6_K pairs can be grouped, including same-type Q6_K + Q6_K. The CPU fusion remains limited to its measured Q4_K/Q6_K combinations; mixed Q4_K/Q6_K CPU packing is restricted to the long-batch tiled prefill path. Fused-weight models keep their existing single-projection path. Tests cover the split-weight recurrent step and same-type Q6_K grouped fallback.

### Quantized AVX2 matrix kernels

The pinned IK source contains specialized AVX2 K-quant GEMM kernels in `ggml/src/iqk/iqk_gemm_kquants.cpp`, including Q4_K and Q6_K. Its AVX2 path uses multi-activation (`nrc_y`) kernels and a Q8_2_X4 activation layout, while NEW_1 currently uses a 2-row by 8-token Q4_K tile and its own Q8_K packing. That is the most concrete remaining CPU-kernel comparison. These are candidates for isolated microbenchmarks, not wholesale import: the source depends on IK's quantization helpers and scheduling interfaces. Only a kernel that beats the existing NEW_1 path on the target i7-8550U should be ported.

### Fused KDA / recurrent kernel

IK's `iqk_kda` supports 64- and 128-wide heads and has an AVX2 state-update path. It is relevant to Qwen3.5's 128-wide recurrent heads, but it is not a drop-in replacement: IK stores the recurrent matrix in the transposed key/value orientation and clamps the updated state. NEW_1 already has an AVX2 gated-delta kernel that pre-scales the key and fuses the state update with the output dot product. A wholesale KDA port would duplicate much of that work while changing numerical details. Keep the existing NEW_1 kernel until an isolated IK variant proves parity for both recurrent output and updated state, then wins a local A/B benchmark.

## Vulkan path

The full pinned ggml Vulkan graph scheduler remains the first GPU performance candidate. Its reference runner exposes CPU-only, Radeon-only, Intel-only, and Radeon-plus-Intel profiles. This is the only current path that executes a complete llama.cpp model graph with the scheduler managing persistent layer weights and transfers.

The custom NEW_1 adapter remains an experimental projection offload path. It keeps quantized weights resident on one selected GPU and returns unsupported operations to the CPU. Because it crosses the CPU/GPU boundary around individual projection groups, it must prove that the saved matrix time exceeds activation upload, graph submission, and output readback overhead before becoming the default.

A direct Vulkan link dependency was corrected in the top-level CMake configuration: the custom engine now links both `ggml` and `ggml-vulkan` when the optional GPU path is enabled.

## Validation still required

The recent source changes have not yet been compiled on the user's Windows machine. No GPU throughput claim is made. The next target-device comparison should measure:

1. Protected llama.cpp CPU.
2. NEW_1 custom CPU.
3. NEW_1 custom projection offload on Radeon.
4. Full-graph llama.cpp Vulkan on Radeon.
5. Intel-only and dual-GPU profiles if the Radeon-only result justifies them.

Before that hardware benchmark, re-enable the AMD Radeon GPU. Keep the CPU fallback intact throughout.
