# Function-level llama.cpp CPU replacement experiment

**Branch:** `research/llama-brick-replacement`  
**Protected baseline:** `5a66fe0edcf7516075c4a9f1a638aaed98507eae` (74.09% of the pinned llama.cpp CPU reference)  
**Reference:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), commit `d0a75b311e636c2aee571ba7ef0b555a60370523`  
**Model:** Qwen3.5 0.8B Q4_K_M  
**Target build:** AVX2/FMA/F16C, AVX512 disabled, CPU only.

## Replacement rule

Each function is measured in isolation on the same input shape and data, with correctness checked before performance is considered.

For operations where lower latency is better:

`native_vs_llama_cpp_percent = llama_cpp_median_ms / native_median_ms * 100`

- **Below 90%:** native implementation is classified as a broken brick and becomes a replacement candidate.
- **90% or above:** retain the native implementation unless another correctness or end-to-end issue is found.
- **Native implementation missing or unsupported:** fill the gap with the upstream llama.cpp implementation if it supports the operation.
- **Numerical mismatch or upstream adapter failure:** do not promote either implementation; fix the adapter or classify the operation as blocked.

For stateful operations, both output activations and final state must match. For sampling, greedy output must match exactly and filtered samples must satisfy the configured candidate constraints. Function-level timing is not enough by itself: the resulting mixed engine must also beat the protected build in full-model short and long prefill/decode tests.

## Per-brick controls

The default is the native implementation. Set the overall backend with:

`INFERENCE_CPU_BRICK_BACKEND=native` or `INFERENCE_CPU_BRICK_BACKEND=llama`

Individual operations override the global setting independently:

| Environment variable | Operation |
|---|---|
| `INFERENCE_CPU_BRICK_DEQUANTIZE` | GGUF/GGML dequantization fallback for all types |
| `INFERENCE_CPU_BRICK_LINEAR` | Quantized linear projection fallback for all types |
| `INFERENCE_CPU_BRICK_LINEAR_CONCAT` | Concatenated projection fallback for all types |
| `INFERENCE_CPU_BRICK_F32_MATMUL` | F32 matrix multiplication |
| `INFERENCE_CPU_BRICK_RMS_NORM` | RMSNorm |
| `INFERENCE_CPU_BRICK_RMS_NORM_GATED` | Gated RMSNorm |
| `INFERENCE_CPU_BRICK_L2_NORMALIZE` | L2 normalization |
| `INFERENCE_CPU_BRICK_SILU` | SiLU |
| `INFERENCE_CPU_BRICK_SIGMOID` | Sigmoid |
| `INFERENCE_CPU_BRICK_SOFTPLUS` | Softplus |
| `INFERENCE_CPU_BRICK_SWIGLU` | SwiGLU |
| `INFERENCE_CPU_BRICK_SOFTMAX` | Softmax |
| `INFERENCE_CPU_BRICK_GATED_DELTA_STEP` | One-token Gated DeltaNet |
| `INFERENCE_CPU_BRICK_GATED_DELTA_PREFILL` | Gated DeltaNet prefill |
| `INFERENCE_CPU_BRICK_SSM_CONVOLUTION` | SSM causal convolution |
| `INFERENCE_CPU_BRICK_ATTENTION_DOT` | Attention dot product |
| `INFERENCE_CPU_BRICK_ATTENTION_WEIGHTED_ACCUMULATE` | Attention weighted accumulation |
| `INFERENCE_CPU_BRICK_ATTENTION_DOT4` | Four-head shared-key attention dot |
| `INFERENCE_CPU_BRICK_ATTENTION_WEIGHTED_ACCUMULATE4` | Four-head weighted accumulation |
| `INFERENCE_CPU_BRICK_SAMPLING` | Greedy and top-k/top-p sampling |

For dequantization, linear projections and concatenated projections, a more specific per-type variable overrides its family fallback. The suffix is the numeric GGML type ID, for example `INFERENCE_CPU_BRICK_LINEAR_TYPE_12=llama` selects llama.cpp for Q4_K linear projections without changing Q6_K or other types. Type-specific variables use the same `native` / `llama` values. A variable not set inherits the family selector, then the global selector. Configure overrides before starting inference workers.

## First-pass function inventory

| Function family | Current experiment coverage | Status |
|---|---|---|
| Dequantization | Each model-present GGML type supported by the pinned GGML traits; single-row correctness and timing | Wired; awaiting measured CI output |
| Quantized linear projections | Model-present supported types at batch sizes 1, 32 and 128 | Wired; awaiting measured CI output |
| Concatenated projections | Matched-weight pairs, batch sizes 1, 32 and 128 | Wired; awaiting measured CI output |
| F32 matrix multiplication | 512×512 projections at batch sizes 1, 32 and 128; per-brick F32Matmul override | Wired; awaiting measured CI output |
| RMSNorm and gated RMSNorm | Native/upstream output comparison | Wired; awaiting measured CI output |
| L2 normalization | Native/upstream output comparison | Wired; awaiting measured CI output |
| SiLU, sigmoid, softplus, SwiGLU, softmax | Native/upstream output comparison | Wired; awaiting measured CI output |
| Attention dot and weighted accumulation | Single-head and four-head primitives | Wired; awaiting measured CI output |
| Gated DeltaNet | Single-token step and 32-token prefill; output and final state compared | Wired; awaiting measured CI output |
| SSM causal convolution | One-token output and state comparison | Wired; awaiting measured CI output |
| Sampling | Greedy and top-k/top-p; greedy parity and top-k membership checks | Wired; awaiting measured CI output |

## Not yet covered by a direct function A/B

These remain explicit gaps, not assumed to be equivalent or fast:

- Full-attention block step and prefill, including KV-cache management.
- Fused flash-attention operation as a replacement for the complete attention core.
- RoPE application and query/gate splitting.
- Gated DeltaNet step timing as a separate case (it currently has correctness coverage).
- Model executor/layer orchestration, residual paths, and scratch/cache management.
- GGUF reading, tokenizer and chat-template processing.
- Any quantized format not present in the tested GGUF is reported separately as unsupported/not exercised, not silently treated as covered.

The next expansion should map these remaining operations to exact upstream functions, add matched-input A/B coverage, and keep the same 90% acceptance rule. Do not claim a brick is replaced until correctness and benchmark results are recorded.

## Decision and promotion

The experiment is isolated from `main`. The protected engine is the native reference. Promote only individual replacements that pass correctness, meet the function-level threshold, and improve or preserve full-model behavior when combined. The benchmark must report:

1. Native function performance.
2. Upstream llama.cpp function performance.
3. Function-level ratio and correctness error.
4. Selected mixed-engine full-model performance versus the protected build.
5. The pinned llama.cpp full-model reference score.

A blanket backend swap is an additional control experiment, not the objective. The intended final result is a hybrid engine whose good native bricks remain and whose broken or missing bricks are supplied by the mature upstream implementation.
