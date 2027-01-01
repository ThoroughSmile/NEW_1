NEW_1 direct-GGUF CPU runtime
Version: 0.1.0-preview.20
Platform: windows-x64
The engine loads and runs the selected GGUF's own tensor payload.
Supported model family: structurally compatible Qwen3.5 0.8B GGUF files.
Tensor names, shapes, encoded ranges, and supported GGML quantization types are validated at load time.
Supported quantizations include F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, and Q6_K.
No exact whole-file model hash or separately downloaded checkpoint is required.
No llama.cpp runtime or automatic fallback backend is included.
The utf8proc license is included under bin/licenses/utf8proc.txt.
