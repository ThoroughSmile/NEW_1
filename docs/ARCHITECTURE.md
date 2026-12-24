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

Initial import targets are GGUF and Safetensors. These are file formats, not execution engines. The native NEW_1 execution path does not depend on GGML or llama.cpp. An optional, fully pinned upstream llama.cpp CPU runtime is available as a separate backend for complete-runtime inference and matched benchmarking. Its source is maintained as a Git submodule and is not blended into the native kernels.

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

1. **CPU-only:** all operations execute on native CPU kernels. This is the guaranteed fallback and must itself be optimized.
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


## Optional full upstream llama.cpp CPU runtime

The project can build the complete upstream llama.cpp runtime beside NEW_1.
This is a full-runtime backend, not a collection of copied operator fragments:
upstream GGUF loading, model graph construction, quantized kernels, CPU
dispatch, weight repacking, thread scheduling, attention/recurrent memory,
tokenizer and generation paths remain under upstream control.

The source is pinned in `third_party/llama.cpp`. See
[`docs/LLAMA_CPP_FULL_CPU_BACKEND.md`](LLAMA_CPP_FULL_CPU_BACKEND.md) for
build and matched-benchmark instructions. The native engine remains available
for side-by-side tests and selective replacement work.


## Intel UHD 620 hybrid execution (experimental)

The target machine is an Intel UHD 620 integrated GPU with system-shared
memory. The first custom GPU path is deliberately narrow: run quantized
`MUL_MAT` projections for prefill batches of at least 32 tokens through the
pinned upstream `ggml-vulkan` backend, retaining Q8_0/Q4_K/Q5_K/Q6_K weights
in a bounded device-side cache. Activation batches are uploaded, one- or
two-projection graphs are dispatched, and the result tensors are read back
into the NEW_1 layer executor.

Single-token decode, Gated DeltaNet state updates, full attention, normalization
and sampling remain on CPU. The dispatcher chooses only an Intel integrated
Vulkan device, not the discrete Radeon adapter or a software Vulkan device.
Unsupported formats and graph shapes fall back to the native CPU path. A
backend error disables further Vulkan attempts for that process and leaves
CPU execution available.

This avoids treating the UHD 620 like a modern discrete GPU. Large fused
attention or recurrent-state submissions are not part of the initial plan;
older Intel integrated Vulkan drivers have shown sensitivity to large
submissions. The 32-token dispatch threshold and 768 MiB maximum packed-weight
cache are initial guardrails, not tuned optima.

The runtime reports persistent-weight upload, activation upload, output
readback, graph submission count, and synchronous graph-compute wall time
separately. That makes transfer and dispatch overhead visible instead of
calling all time spent in a GPU path "GPU compute". Promote more operations
only after same-machine measurements show an end-to-end prefill or decode
benefit without correctness regressions.
