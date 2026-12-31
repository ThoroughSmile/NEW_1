# Engine architecture and heterogeneous execution

## Project boundary

The engine is a standalone native project. It must build, test, load models, and benchmark without importing or modifying the AI Workspace application or either MCP project. Product integration is a later milestone through a small, versioned local interface.

The engine owns model execution, tensor lifetime, graph transformations, device placement, memory planning, token generation, and streaming. The application eventually owns user-facing controls, permissions, conversations, and model selection.

## Runtime pipeline

```text
Model files -> Format readers/tokenizer -> Normalized model + tensor catalog
            -> Architecture implementation -> Engine graph / IR
            -> Graph optimization + kernel selection
            -> Measured-cost planner
                 |                    |
              CPU backend         GPU backend(s)
                 |                    |
                 +---- Memory manager+
                           |
                    Execution + sampler
                           |
                      Token stream/API
```

## Core subsystems

### Model ingestion

Initial import targets are GGUF and Safetensors. These are file formats, not execution engines. No GGML or llama.cpp runtime is linked into this project.

The format reader supplies metadata, tokenizer data, tensor names, shapes, quantization details, alignment, and source offsets. Internally, tensors use engine-owned descriptors. Any optimized model cache must be reproducible and must not modify the original model.

### Architecture definitions

An architecture maps model metadata to a typed graph of operations and state. The first target is Qwen3.5 text inference. It must represent Gated DeltaNet and gated attention explicitly rather than approximating the model as a conventional all-attention Transformer.

The 0.8B model card describes a 24-layer hybrid layout with three Gated DeltaNet blocks followed by one gated-attention block, hidden dimension 1024, and FFN intermediate dimension 3584. See the [official model card](https://huggingface.co/Qwen/Qwen3.5-0.8B).

Vision is out of scope for the first runnable model.

### Engine graph

Use an engine-owned typed graph. Nodes describe semantic operations, tensor shapes, precision, dependencies, and mutable recurrent state. The graph must support operation fusion, tiled execution, subgraph placement, persistent device residency, separate prefill/decode plans, and cooperative CPU/GPU partitioning where supported.

The graph must not depend on Vulkan, CUDA, Metal, or CPU instruction-set types.

### Kernel registry and backends

Each backend advertises the operations, shapes, data types, and features it actually implements. Hardware feature support alone is insufficient: a device is eligible only when a compatible engine kernel exists.

The native CPU backend is mandatory. Vulkan is the first portable GPU backend. CUDA and Metal are separate backend implementations. Optional features such as subgroup operations, reduced precision, integer dot products, and cooperative matrices are queried per device, never assumed.

Capability reporting uses three states: supported, unsupported, and unknown. An unqueried feature is not treated as unsupported or safe to use. The discovery utility reports physical device type, vendor, API and driver versions, compute queue family, device-local memory heaps, integrated/discrete classification, and subgroup capabilities where queryable.

The VK_EXT_memory_budget extension can provide a changing memory budget and usage estimate. When it is absent, available GPU memory remains unknown; the engine does not infer free memory from total heap capacity. See the Vulkan memory budget specification: https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_memory_budget.html.

Device discovery is not GPU execution. The Vulkan backend does not advertise an inference kernel until an actual implementation is registered and tested.

The initial F32 executor uses an 8×8 shared-memory-tiled F32 matrix kernel, with tail handling for dimensions that are not multiples of the tile size. The reduction tiles are processed in ascending order to preserve the reference accumulation sequence. Kernel performance remains unverified on physical GPUs. The executor also has a one-shot path, a legacy single-RHS path for repeated host activations, and a device-resident activation chain. Where the selected compute queue supports timestamps, two Vulkan timestamp queries measure device-side compute duration; the result is reported separately from host submit-to-fence wall-clock time, and unsupported queues report timing as unavailable rather than estimating it. The chain can select among multiple independently uploaded weight slots by handle, allowing several projection matrices to remain allocated on the GPU simultaneously. Activation inputs and shader-generated outputs are suballocated from the same aligned device-local tensor pool as persistent weights and generic tensors. Each operation writes to a non-overlapping output slice, waits for completion, then retires the previous internal activation slot; intermediate results remain resident, and only an explicit final download copies the current activation through host-visible staging memory. Rank-one through rank-eight F32 tensors can be uploaded, queried, and released from the pool using the device's storage-buffer offset alignment. Released ranges are coalesced, pool growth preserves existing handles and contents, and optional VK_EXT_memory_budget queries enforce a 10% headroom reserve when enabled. The F32 matrix path accepts rank-two tensors as projection weights. Host-visible staging buffers and the legacy single-RHS weight buffer remain separate; the activation chain no longer allocates separate device-local activation ping-pong buffers. This is not yet a complete graph executor or model-wide memory manager.

Correctness-first reference kernels establish expected behavior. Optimized kernels must pass differential tests against them.

### Memory manager

Track model weights, quantization metadata, activations, recurrent state, attention cache, scratch space, staging buffers, and in-flight transfers separately. Track the residency and ownership of every tensor.

Unified memory does not make transfers, cache effects, synchronization, or bandwidth contention free. Discrete GPU memory capacity and system memory capacity must be budgeted independently.

## CPU/GPU execution modes

1. **CPU-only:** production model inference executes through mandatory Native Q4. Unsupported model profiles fail loading; no alternate inference engine is started.
2. **GPU-assisted:** selected operations or subgraphs execute on a GPU. Keep weights and intermediates resident on that GPU across compatible operations.
3. **Cooperative:** eligible operations are divided into tiles or partitions executed concurrently by CPU and GPU. Initial candidates are output-channel/row partitions of suitable matrix operations. Reduction partitions must include their merge cost.

A detected GPU is not proof of acceleration. End-to-end latency includes dispatch, kernel execution, transfers, synchronization, memory pressure, and merge costs.

## Why fixed layer-offload counts are insufficient

A layer-count setting ignores different operation types, different kernel support, device memory, prefill/decode differences, launch cost, tensor residency, and the fact that some operations may be slower on a GPU.

The planner works with graph operations and eligible tiles, not a single number of layers.

## Prefill and decode are separate workloads

Prefill processes many prompt tokens and tends to expose larger parallel matrix operations. Decode often processes one new token per sequence and is more sensitive to memory bandwidth, dispatch overhead, and synchronization.

Maintain separate kernel measurements, graph-fusion decisions, placement plans, and benchmarks for prefill and decode. A plan that wins during prefill is not assumed to win during decode.

## Measured placement cost

For an eligible candidate:

`total = dispatch + execution + required transfers + synchronization + merge`

The first cost model uses exact measured workload profiles. Unknown shapes and devices receive no invented estimates. Later interpolation or online adaptation must be checked against held-out measurements.

Consider median and tail latency. A small median improvement with unstable p90 latency may not be a worthwhile placement.

## Portability

- C++20 core with CMake.
- Platform API types stay inside backend directories.
- CPU kernels use runtime feature detection and safe fallbacks.
- Vulkan extensions and optional capabilities are negotiated per physical device.
- File I/O, threading, and memory mapping use narrow platform abstractions.
- The core does not require an application runtime or inference framework.

## Performance rules

1. Measure prompt prefill and token decode independently.
2. Separate kernel execution from dispatch, transfer, and synchronization time.
3. Keep tensors resident between compatible operations.
4. Fuse operations when this reduces memory traffic without worsening placement.
5. Split work across devices only when total measured latency beats the best single-device plan.
6. Compare against llama.cpp using the same model revision, quantization, prompt, context, batch, sampling, and hardware.

## Benchmark acceptance

For every model compare native CPU, best single-GPU, heterogeneous placement, llama.cpp CPU, and llama.cpp best GPU placement. Report model load, prefill, time-to-first-token, steady decode, end-to-end latency, median, p90, memory, and environment details.

The GPU diagnostic microbenchmark uses the shared tensor pool for a resident weight and generated activation outputs. It measures the full operation path separately from upload, host dispatch/fence, device execution timestamps (when supported), and readback. Its current workloads are diagnostic matrix projections, not token generation. The existing project reference speeds are approximately 20 tokens/sec for Qwen3.5 0.8B Q4_K_M and 4.4–4.6 tokens/sec for Qwen3.5 4B Q4_K_M. These are historical references, not measurements of this engine. No claim of superiority is valid until correctness and repeatable matched benchmarks pass.



## Optional speculative decode controller

Qwen3.5's native MTP path is a model-specific draft controller, not a replacement target model. The Qwen3.5 MTP predictor normalizes the target hidden state and the candidate token embedding separately, concatenates them, projects from 2H to H, runs one full-attention decoder layer, and applies a final norm. The target embedding table and LM head are shared with the predictor; the optional sidecar contains only MTP block weights. See the [upstream vLLM implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py) and the [Qwen3.5 MTP model-serving configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B).

Any NEW_1 speculative controller must preserve the ordinary target model as the sole authority for accepted tokens. It may draft a small fixed number of tokens, but the target must verify all draft positions and commit only the accepted prefix. Recurrent Gated DeltaNet state and attention KV positions require exact per-position checkpoint/restore; rejected suffix state must not leak into the next token. A missing, malformed or checksum-invalid MTP sidecar must disable speculation and retain ordinary greedy/sampled decoding. Start with greedy token-ID equivalence; sampled speculative correction is a later extension.

## Qwen3.5 optional MTP draft block

The exact Qwen3.5-0.8B Q4_K_M GGUF used by NEW_1 contains the single optional NextN/MTP decoder block after the 24-layer target trunk. The schema validates the full-attention and FFN weights plus NextN projection/norm tensors and reports MTP availability separately; missing optional MTP tensors do not prevent ordinary target-model inference, while a partial or malformed MTP block is rejected.

The predictor normalizes target hidden state and input token embedding separately, concatenates them, projects 2H to H through nextn.eh_proj, executes one dense full-attention decoder block, and normalizes the result. Optional MTP-specific embedding/head/norm tensors fall back to the target model's shared embedding, output head and output norm, consistent with the pinned llama.cpp implementation. MTP uses its own ordinary attention KV context; the target model retains its hybrid Gated DeltaNet and full-attention state.

Speculative decoding must treat the target model as authoritative. Draft tokens are verified by the target model; only the accepted prefix may become visible. Recurrent GDN state, convolution history and target KV positions must be restored/replayed exactly after a rejected suffix. Greedy token-ID equivalence and rejection-path tests precede performance work. The MTP path is optional and remains disabled until then.

## Qwen3.5 MTP predictor context — implementation status

`Qwen35MtpContext` owns a separate ordinary full-attention KV cache for the embedded one-layer NextN/MTP block. It can catch up over target tokens paired with the hidden states immediately preceding those tokens, execute one draft token, and rewind its KV frontier after a rejected suffix. It shares the target embedding/output head/norm when MTP-specific variants are absent. Its full-attention block reuses the native layer implementation but only for the optional layer at `block_count`; the target trunk remains unchanged.

This context is not yet wired into generation. A correct speculative controller still requires target hidden/logit outputs at every verification position and exact accepted-prefix handling for recurrent GDN state, convolution history and target KV positions. Greedy equivalence/rejection tests must pass before benchmarking.


## Native MTP predictor context — primitive validated

The optional MTP block can now be executed through `Qwen35MtpContext`, which owns an independent ordinary-attention KV cache and uses target embeddings/output head/norm when MTP-specific variants are absent. The cache can be populated from target token IDs paired with preceding hidden rows, advanced one token at a time, and rewound to a previous accepted position. Its full-attention/SwiGLU layer reuses the target implementation at the optional block index without extending the 24-layer target trunk.

The primitive and MTP tensor schema passed focused Windows Release tests (workflow [52053377857](https://github.com/ThoroughSmile/NEW_1/actions/runs/52053377857), 2/2). This does not yet implement speculative decoding: target per-position outputs and target hybrid-state accepted-prefix restore/replay remain required.
