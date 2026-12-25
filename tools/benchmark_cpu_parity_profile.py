#!/usr/bin/env python3
"""Strict matched-input CPU performance gate for NEW_1 vs its pinned llama.cpp."""
from __future__ import annotations

import argparse
import hashlib
import math
import pathlib
import re
import subprocess
import sys
import tempfile

EXPECTED_LLAMA_CPP_COMMIT = "d5805a310531ead22814f7be4c148252bb0bcb4b"
DEFAULT_PROMPT = (
    "Measure the complete inference path. Both engines receive the identical token IDs, "
    "GGUF weights, context limit, CPU worker count, and decode steps."
)


def run(command: list[str]) -> str:
    try:
        result = subprocess.run(
            command,
            check=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except subprocess.CalledProcessError as error:
        output = error.stdout or ""
        raise RuntimeError(
            f"Command failed ({error.returncode}): {command[0]}\n{output[-12000:]}"
        ) from error
    return result.stdout


def parse_value(output: str, key: str, cast=float):
    match = re.search(rf"^{re.escape(key)}=([^\r\n]+)$", output, re.MULTILINE)
    if not match:
        raise RuntimeError(f"Benchmark output is missing {key}.")
    try:
        return cast(match.group(1))
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"Benchmark emitted invalid {key}: {match.group(1)!r}") from error


def median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--custom-exe", type=pathlib.Path, required=True)
    parser.add_argument("--llama-bench-exe", type=pathlib.Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--short-prompt-repetitions", type=int, default=3)
    parser.add_argument("--long-prompt-repetitions", type=int, default=23)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = parser.parse_args()

    for label, path in (
        ("GGUF model", args.model),
        ("NEW_1 executable", args.custom_exe),
        ("llama.cpp benchmark executable", args.llama_bench_exe),
    ):
        if not path.is_file():
            raise RuntimeError(f"{label} was not found: {path}")
    if not 1 <= args.threads <= 64:
        raise RuntimeError("--threads must be between 1 and 64.")
    if not 1 <= args.decode_steps <= 4096:
        raise RuntimeError("--decode-steps must be between 1 and 4096.")
    if not 1 <= args.short_prompt_repetitions < args.long_prompt_repetitions <= 1024:
        raise RuntimeError("Prompt repetition counts must satisfy 1 <= short < long <= 1024.")

    digest = hashlib.sha256()
    with args.model.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)

    cases: list[dict[str, float | int | str]] = []
    with tempfile.TemporaryDirectory(prefix="new1-cpu-parity-") as temporary:
        temp = pathlib.Path(temporary)
        for label, prompt_repetitions in (
            ("short", args.short_prompt_repetitions),
            ("long", args.long_prompt_repetitions),
        ):
            print(f"\n=== {label.upper()} PROMPT: {prompt_repetitions} repetitions ===", flush=True)
            custom_output = run([
                str(args.custom_exe), str(args.model), args.prompt,
                str(args.decode_steps), str(prompt_repetitions), str(args.decode_steps),
            ])
            # Prove the opt-in paths ran, not only that they compiled.
            if "NEW1_NATIVE_Q4K_TILED=active" not in custom_output:
                raise RuntimeError("NEW_1's native AVX2 Q4_K long-batch kernel was never used.")
            if "NEW1_NATIVE_Q4K_FUSED_PAIR=active" not in custom_output:
                raise RuntimeError("NEW_1's fused Q4_K gate/up projection path was never used.")
            if "NEW1_GGML_Q6K_PREFILL=active" not in custom_output:
                raise RuntimeError("The upstream AVX2 Q6_K long-prompt path was never used.")
            if "NEW1_GGML_Q6K_OUTPUT_DECODE=active" not in custom_output:
                raise RuntimeError("The upstream Q6_K tied-output projection path was never used.")
            if "NEW1_GGML_Q5K_PREFILL=active" not in custom_output:
                raise RuntimeError("The upstream AVX2 Q5_K long-prompt path was never used.")
            if "NEW1_GGML_Q8_0_PREFILL=active" not in custom_output:
                raise RuntimeError("The upstream AVX2 Q8_0 long-prompt path was never used.")
            # Preserve profiling output in the CI log and parity report artifact.
            for line in custom_output.splitlines():
                if line.startswith(("KERNEL_PROFILE_", "QWEN_LAYER_PROFILE", "QWEN_FFN_PROFILE", "NEW1_GGML_")):
                    print(f"{label}_{line}", flush=True)
            token_match = re.search(r"^PROMPT_TOKEN_IDS=([0-9,]+)$", custom_output, re.MULTILINE)
            if not token_match:
                raise RuntimeError("NEW_1 did not emit the exact prompt token IDs.")
            token_ids = token_match.group(1)
            token_count = len(token_ids.split(","))
            if token_count + args.decode_steps > 4096:
                raise RuntimeError("Prompt plus decode exceeds the shared 4096-token context.")

            custom_prefill_ms = parse_value(custom_output, "PREFILL_MS")
            custom_decode_ms = parse_value(custom_output, "MODEL_DECODE_MS")
            if parse_value(custom_output, "PROMPT_TOKENS", int) != token_count:
                raise RuntimeError("NEW_1 token count differs from its captured token-ID list.")
            if parse_value(custom_output, "DECODE_FORWARD_STEPS", int) != args.decode_steps:
                raise RuntimeError("NEW_1 did not execute the requested number of decode forwards.")
            if parse_value(custom_output, "CPU_WORKER_POOL_SIZE", int) != args.threads:
                raise RuntimeError("NEW_1 did not use the requested CPU worker count.")
            if parse_value(custom_output, "BENCHMARK_REPETITIONS", int) != 5:
                raise RuntimeError("NEW_1 must use five timed repetitions.")
            if parse_value(custom_output, "BENCHMARK_WARMUP_RUNS", int) != 1:
                raise RuntimeError("NEW_1 must use one warmup run.")
            if parse_value(custom_output, "VULKAN_MEASURED_MATRIX_CALLS", int) != 0:
                raise RuntimeError("NEW_1 used a Vulkan matrix call in this CPU-only test.")
            if parse_value(custom_output, "VULKAN_MEASURED_GRAPH_SUBMISSIONS", int) != 0:
                raise RuntimeError("NEW_1 used a Vulkan graph submission in this CPU-only test.")

            token_file = temp / f"{label}-matched-token-ids.txt"
            token_file.write_text(token_ids + "\n", encoding="ascii")
            llama_output = run([
                str(args.llama_bench_exe), str(args.model), str(token_file),
                str(args.threads), str(args.decode_steps), "5",
            ])
            commit = parse_value(llama_output, "LLAMA_CPP_COMMIT", str)
            if commit != EXPECTED_LLAMA_CPP_COMMIT:
                raise RuntimeError(
                    f"Reference executable was built from {commit}; expected {EXPECTED_LLAMA_CPP_COMMIT}."
                )
            if parse_value(llama_output, "LLAMA_CPP_CPU_THREADS", int) != args.threads:
                raise RuntimeError("llama.cpp did not use the requested decode thread count.")
            if parse_value(llama_output, "LLAMA_CPP_CPU_BATCH_THREADS", int) != args.threads:
                raise RuntimeError("llama.cpp did not use the requested batch thread count.")
            if parse_value(llama_output, "LLAMA_CPP_WARMUP_RUNS", int) != 1:
                raise RuntimeError("llama.cpp must use one warmup run.")
            if parse_value(llama_output, "LLAMA_CPP_MATCHED_REPETITIONS", int) != 5:
                raise RuntimeError("llama.cpp must use five timed repetitions.")
            if parse_value(llama_output, "LLAMA_CPP_MATCHED_PROMPT_TOKENS", int) != token_count:
                raise RuntimeError("llama.cpp did not process the identical prompt token count.")
            if parse_value(llama_output, "LLAMA_CPP_MATCHED_FORWARD_STEPS", int) != args.decode_steps:
                raise RuntimeError("llama.cpp did not execute the requested decode forward count.")

            llama_prefill_ms = parse_value(llama_output, "LLAMA_CPP_MATCHED_PREFILL_MS")
            llama_decode_ms = parse_value(llama_output, "LLAMA_CPP_MATCHED_DECODE_MS")
            timings = (custom_prefill_ms, custom_decode_ms, llama_prefill_ms, llama_decode_ms)
            if any(not math.isfinite(value) or value <= 0 for value in timings):
                raise RuntimeError("A benchmark phase returned a non-positive or invalid duration.")

            cases.append({
                "label": label,
                "tokens": token_count,
                "custom_prefill_ms": custom_prefill_ms,
                "llama_prefill_ms": llama_prefill_ms,
                "prefill_percent": llama_prefill_ms * 100.0 / custom_prefill_ms,
                "custom_decode_ms": custom_decode_ms,
                "llama_decode_ms": llama_decode_ms,
                "decode_percent": llama_decode_ms * 100.0 / custom_decode_ms,
            })

    passed = all(
        float(case[key]) >= 100.0
        for case in cases
        for key in ("prefill_percent", "decode_percent")
    )
    print("\n=== CPU PARITY RESULTS ===")
    print(f"MODEL_SHA256={digest.hexdigest()}")
    print(f"LLAMA_CPP_COMMIT={EXPECTED_LLAMA_CPP_COMMIT}")
    print(f"CPU_THREADS={args.threads}")
    print(f"DECODE_STEPS={args.decode_steps}")
    for case in cases:
        prefix = str(case["label"]).upper()
        print(f"{prefix}_PROMPT_TOKENS={case['tokens']}")
        print(f"{prefix}_CUSTOM_PREFILL_MS={float(case['custom_prefill_ms']):.3f}")
        print(f"{prefix}_LLAMA_CPP_PREFILL_MS={float(case['llama_prefill_ms']):.3f}")
        print(f"{prefix}_PREFILL_PARITY_PERCENT={float(case['prefill_percent']):.2f}")
        print(f"{prefix}_CUSTOM_DECODE_MS={float(case['custom_decode_ms']):.3f}")
        print(f"{prefix}_LLAMA_CPP_DECODE_MS={float(case['llama_decode_ms']):.3f}")
        print(f"{prefix}_DECODE_PARITY_PERCENT={float(case['decode_percent']):.2f}")
    print("PARITY_GATE=" + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"CPU parity benchmark failed: {error}", file=sys.stderr)
        raise SystemExit(2)
++ b/tools/benchmark_llama_cpp_matched.cpp
