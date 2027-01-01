# NEW_1 direct-GGUF runtime change — 31 December 2026

## Runtime contract

The production CPU runtime must load the selected GGUF file and execute its tensor payload. It must not substitute a separately downloaded checkpoint, pin a whole-file GGUF SHA-256, or route a model to llama.cpp when the custom engine is selected.

## Compatibility boundary

The first supported profile remains structurally compatible Qwen3.5 0.8B. Preflight checks model architecture, model configuration, expected tensor names and shapes, tensor storage sizes, and quantization types for which NEW_1 has verified CPU decoders.

Supported storage types in the current direct GGUF decoder include F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, and Q6_K. Quantization variants can therefore have different file hashes and tensor payloads while retaining the same supported architecture and shapes.

Unsupported model architectures, tensor layouts, storage types, malformed tensor ranges, and unsupported shape combinations must fail with a specific error before generation. No automatic llama.cpp fallback is allowed.

## Execution path

- The daemon opens the user-selected GGUF through Qwen35Model::load.
- The tokenizer and tensor weight store are created from that same file.
- Qwen35ExecutionContext performs prompt prefill and incremental token decode using those weights.
- The external model.q35h checkpoint, its download and checksum, and the exact GGUF whole-file hash gate are removed from the production package.
- Workspace selects the direct-GGUF CPU execution mode and supplies only the selected model path.

## Verification boundary

Windows build, CTest, package inventory/hash checks, and packaged process tests are required before this package is considered ready to import. A package test using a fake daemon validates process and protocol wiring only; it is not a substitute for running an actual local GGUF through model load and generation.
