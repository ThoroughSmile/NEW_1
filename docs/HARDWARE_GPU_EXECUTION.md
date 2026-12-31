# GPU work status

GPU model inference is deferred. NEW_1 production inference remains Native Q4 CPU only. No llama.cpp Vulkan or D3D11 server is packaged, selected, or used as an alternate production backend.

The repository's limited NEW_1-owned Vulkan F32 diagnostic code is for device discovery and matrix microbenchmarks only. It is not a Qwen3.5 graph executor and does not accelerate the production model. Detecting a Vulkan device or passing a matrix microbenchmark is not evidence of full-model GPU support.

The previous bundled D3D11/llama.cpp runtime, its launcher/build scripts, and CPU retry behavior are retired. Any future GPU inference backend must be explicitly selected, expose its actual device/backend identity, and fail clearly when the requested physical GPU path cannot start. It must never retry through another inference engine.
