#!/usr/bin/env python3
"""Compare the two matched Qwen3.5 benchmark result files."""

from __future__ import annotations

import os
import pathlib
import sys

REQUIRED = (
    "MATCHED_PROMPT_TOKENS",
    "MATCHED_TOKEN_HASH",
    "MATCHED_DECODE_STEPS",
    "MATCHED_REPETITIONS",
    "MATCHED_PREFILL_MS",
    "MATCHED_PREFILL_TOKENS_PER_SECOND",
    "MATCHED_DECODE_MS",
    "MATCHED_DECODE_TOKENS_PER_SECOND",
)


def read_result(path: pathlib.Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        result[key.strip()] = value.strip()
    missing = [key for key in REQUIRED if key not in result]
    if missing:
        raise ValueError(f"{path} is missing fields: {', '.join(missing)}")
    return result


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: compare_ik_benchmark.py upstream.txt ik.txt", file=sys.stderr)
        return 2

    upstream = read_result(pathlib.Path(sys.argv[1]))
    ik = read_result(pathlib.Path(sys.argv[2]))

    for key in ("MATCHED_PROMPT_TOKENS", "MATCHED_TOKEN_HASH",
                "MATCHED_DECODE_STEPS", "MATCHED_REPETITIONS"):
        if upstream[key] != ik[key]:
            raise ValueError(
                f"Matched workload mismatch for {key}: "
                f"upstream={upstream[key]}, IK={ik[key]}"
            )

    metrics = (
        ("Prefill", "MATCHED_PREFILL_TOKENS_PER_SECOND"),
        ("Decode", "MATCHED_DECODE_TOKENS_PER_SECOND"),
    )
    lines = [
        "## IK AVX2 matched Qwen3.5 benchmark",
        "",
        f"Prompt: {upstream['MATCHED_PROMPT_TOKENS']} tokens; "
        f"decode: {upstream['MATCHED_DECODE_STEPS']} steps; "
        f"repetitions: {upstream['MATCHED_REPETITIONS']}; "
        f"token hash: {upstream['MATCHED_TOKEN_HASH']}.",
        "",
        "| Metric | Upstream llama.cpp | IK llama.cpp | IK change |",
        "|---|---:|---:|---:|",
    ]

    for label, key in metrics:
        base = float(upstream[key])
        candidate = float(ik[key])
        if base <= 0.0 or candidate <= 0.0:
            raise ValueError(f"Invalid throughput for {label}.")
        change = (candidate / base - 1.0) * 100.0
        lines.append(
            f"| {label} tokens/s | {base:.2f} | {candidate:.2f} | "
            f"{change:+.1f}% |"
        )

    for label, key in (
        ("Prefill ms", "MATCHED_PREFILL_MS"),
        ("Decode ms", "MATCHED_DECODE_MS"),
    ):
        lines.append(
            f"| {label} | {float(upstream[key]):.2f} | "
            f"{float(ik[key]):.2f} | — |"
        )

    lines.extend([
        "",
        "Both runtimes were compiled for AVX2/FMA with AVX-512 disabled, "
        "using the same GGUF, tokenizer text, exact token-ID hash, thread count, "
        "context size, prompt length, decode steps, warmup, and repetitions.",
        "",
        "This is a hosted-runner comparison, not a measurement of the i7-8550U. "
        "It screens the kernel/runtime advantage before target-device testing.",
    ])

    report = "\n".join(lines) + "\n"
    pathlib.Path("benchmark-comparison.md").write_text(report, encoding="utf-8")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with pathlib.Path(summary_path).open("a", encoding="utf-8") as stream:
            stream.write(report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
