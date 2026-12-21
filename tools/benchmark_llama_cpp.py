#!/usr/bin/env python3
"""Build a pinned llama.cpp AVX2 baseline and benchmark the same Qwen GGUF."""

from __future__ import annotations

import argparse
import csv
import io
import os
import pathlib
import subprocess
import sys
from typing import Sequence

LLAMA_CPP_REPOSITORY = "https://github.com/ggml-org/llama.cpp.git"
LLAMA_CPP_COMMIT = "d0a75b311e636c2aee571ba7ef0b555a60370523"


def run_checked(command: Sequence[str], cwd: pathlib.Path | None = None) -> str:
    printable = " ".join(f'"{part}"' if " " in part else part for part in command)
    print(f"RUN: {printable}", flush=True)
    completed = subprocess.run(
        list(command),
        cwd=str(cwd) if cwd else None,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.stdout:
        print(completed.stdout, end="" if completed.stdout.endswith("\n") else "\n", flush=True)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}: {printable}")
    return completed.stdout


def find_benchmark(build_dir: pathlib.Path) -> pathlib.Path:
    names = ("llama-bench.exe", "llama-bench") if os.name == "nt" else ("llama-bench",)
    candidates = [
        build_dir / "bin" / name for name in names
    ] + [
        build_dir / "bin" / "Release" / name for name in names
    ] + [
        build_dir / "tools" / "llama-bench" / "Release" / name for name in names
    ] + [
        build_dir / "tools" / "llama-bench" / name for name in names
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "llama-bench was not found in the expected CMake output paths: "
        + ", ".join(str(path) for path in candidates)
    )


def parse_csv(output: str) -> list[dict[str, str]]:
    lines = [line for line in output.splitlines() if line.strip()]
    header_index = next(
        (index for index, line in enumerate(lines) if line.startswith("build_commit,")),
        None,
    )
    if header_index is None:
        raise RuntimeError("llama-bench did not emit its expected CSV header.")
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[header_index:]))))
    if not rows:
        raise RuntimeError("llama-bench did not emit benchmark result rows.")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument("--work-dir", required=True, type=pathlib.Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=13)
    parser.add_argument("--generation-tokens", type=int, default=9)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse the pinned checkout and llama-bench binary already built in --work-dir",
    )
    args = parser.parse_args()

    model = args.model.resolve(strict=True)
    if not model.is_file() or model.stat().st_size < 50 * 1024 * 1024:
        raise SystemExit("The baseline requires the complete Qwen3.5 0.8B GGUF model.")
    if not (1 <= args.threads <= 64):
        raise SystemExit("--threads must be between 1 and 64.")
    if not (1 <= args.prompt_tokens <= 4096 and 1 <= args.generation_tokens <= 4096):
        raise SystemExit("Prompt and generation token counts must be between 1 and 4096.")
    if not (3 <= args.repetitions <= 20):
        raise SystemExit("--repetitions must be between 3 and 20.")

    work_dir = args.work_dir.resolve()
    source_dir = work_dir / "llama.cpp"
    build_dir = source_dir / "build"

    if args.reuse_existing:
        if not (source_dir / ".git").is_dir() or not build_dir.is_dir():
            raise SystemExit("--reuse-existing requires an existing llama.cpp checkout and build.")
        current_commit = run_checked(["git", "rev-parse", "HEAD"], cwd=source_dir).strip()
        if current_commit != LLAMA_CPP_COMMIT:
            raise SystemExit(
                f"Existing llama.cpp checkout is not the pinned revision: {current_commit}"
            )
    else:
        work_dir.mkdir(parents=True, exist_ok=True)
        run_checked(["git", "init", str(source_dir)])
        run_checked(["git", "remote", "add", "origin", LLAMA_CPP_REPOSITORY], cwd=source_dir)
        run_checked(["git", "fetch", "--depth", "1", "origin", LLAMA_CPP_COMMIT], cwd=source_dir)
        run_checked(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=source_dir)

        configure = [
            "cmake", "-S", str(source_dir), "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_NATIVE=OFF",
            "-DGGML_AVX2=ON",
            "-DGGML_FMA=ON",
            "-DGGML_F16C=ON",
            "-DGGML_AVX512=OFF",
            "-DGGML_AVX_VNNI=OFF",
            "-DGGML_AVX512_VBMI=OFF",
            "-DGGML_AVX512_VNNI=OFF",
            "-DGGML_CUDA=OFF",
            "-DGGML_VULKAN=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_TOOLS=ON",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=OFF",
            "-DLLAMA_BUILD_APP=OFF",
            "-DLLAMA_BUILD_UI=OFF",
        ]
        run_checked(configure)
        run_checked([
            "cmake", "--build", str(build_dir), "--config", "Release",
            "--parallel", str(args.threads), "--target", "llama-bench",
        ])

    benchmark = find_benchmark(build_dir)
    common = [
        str(benchmark), "-m", str(model),
        "-t", str(args.threads),
        "-r", str(args.repetitions),
        "-ngl", "0",
        "-o", "csv",
    ]

    # Match the engine's two separate phases:
    # 1) prefill from an empty context, then
    # 2) generation with exactly prompt_tokens already present in the KV cache.
    prefill_output = run_checked(
        common + [
            "-p", str(args.prompt_tokens),
            "-n", "0",
            "-d", "0",
        ],
        cwd=source_dir,
    )
    decode_output = run_checked(
        common + [
            "-p", "0",
            "-n", str(args.generation_tokens),
            "-d", str(args.prompt_tokens),
        ],
        cwd=source_dir,
    )
    prefill_rows = parse_csv(prefill_output)
    decode_rows = parse_csv(decode_output)

    print(f"LLAMA_CPP_COMMIT={LLAMA_CPP_COMMIT}", flush=True)
    print(f"LLAMA_CPP_CPU_THREADS={args.threads}", flush=True)
    print("LLAMA_CPP_AVX2=1", flush=True)
    print("LLAMA_CPP_AVX512=0", flush=True)
    print(f"LLAMA_CPP_MODEL={model.name}", flush=True)
    print(f"LLAMA_CPP_REPETITIONS={args.repetitions}", flush=True)

    prefill_row = next(
        (
            row for row in prefill_rows
            if int(row.get("n_prompt", "0") or 0) == args.prompt_tokens
            and int(row.get("n_gen", "0") or 0) == 0
            and int(row.get("n_depth", "0") or 0) == 0
        ),
        None,
    )
    decode_row = next(
        (
            row for row in decode_rows
            if int(row.get("n_prompt", "0") or 0) == 0
            and int(row.get("n_gen", "0") or 0) == args.generation_tokens
            and int(row.get("n_depth", "0") or 0) == args.prompt_tokens
        ),
        None,
    )
    if prefill_row is None:
        raise RuntimeError("llama-bench did not report the requested empty-context prefill test.")
    if decode_row is None:
        raise RuntimeError("llama-bench did not report the requested generation test at the matched context depth.")

    prefill_average = float(prefill_row.get("avg_ts", "0") or 0)
    prefill_deviation = float(prefill_row.get("stddev_ts", "0") or 0)
    decode_average = float(decode_row.get("avg_ts", "0") or 0)
    decode_deviation = float(decode_row.get("stddev_ts", "0") or 0)
    print(
        f"LLAMA_CPP_PREFILL_TOKENS_PER_SECOND={prefill_average:.3f}; "
        f"STDEV={prefill_deviation:.3f}; CONTEXT_DEPTH=0",
        flush=True,
    )
    print(
        f"LLAMA_CPP_DECODE_TOKENS_PER_SECOND={decode_average:.3f}; "
        f"STDEV={decode_deviation:.3f}; PROMPT_TOKENS=0; "
        f"CONTEXT_DEPTH={args.prompt_tokens}; FORWARD_STEPS={args.generation_tokens}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"llama.cpp baseline benchmark failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
