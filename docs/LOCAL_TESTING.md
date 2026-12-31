# Local testing

The normal NEW_1 build initializes and verifies only `third_party/qwen35-cpu` at revision `940cb16c11ac15ccf7eda855ae82a24d7cdacf67`. It requires `INFERENCE_ENABLE_NATIVE_Q4_BACKEND=ON` and sets `INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS=OFF`. No llama.cpp source is needed for the runtime or its tests.

Run the standard Native Q4 suite:

```powershell
python .\tools\run_local_tests.py
```

llama.cpp is retained only for explicitly selected CPU-reference benchmarks. Those builds must use a separate directory with `INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS=ON`, `INFERENCE_BUILD_RUNTIME=OFF`, and `INFERENCE_ENABLE_NATIVE_Q4_BACKEND=OFF`. Runtime packaging rejects a reference-benchmark build.

A Native Q4 model-profile, GGUF checksum, native-weight, or tokenizer mismatch stops loading. It must never select another engine or retry through llama.cpp.
