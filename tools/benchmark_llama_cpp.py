#!/usr/bin/env python3
"""Build and run the pinned, complete llama.cpp CPU runtime on matched token IDs."""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
from typing import Sequence

PINNED_COMMIT = "d5805a310531ead22814f7be4c148252bb0bcb4b"


def run(command: Sequence[str], cwd: pathlib.Path | None = None) -> str:
    shown = " ".join(f'"{item}"' if " " in item else item for item in command)
    print("RUN: " + shown, flush=True)
    result = subprocess.run(
        list(command),
        cwd=str(cwd) if cwd else None,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n", flush=True)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {shown}")
    return result.stdout


def find_executable(build: pathlib.Path) -> pathlib.Path:
    names = (
        ("inference_llama_cpp_matched_bench.exe", "inference_llama_cpp_matched_bench")
        if os.name == "nt"
        else ("inference_llama_cpp_matched_bench",)
    )
    candidates = [build / "llama_cpp_bin" / name for name in names]
    candidates += [build / "llama_cpp_bin" / "Release" / name for name in names]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for name in names:
        matches = list(build.rglob(name))
        if matches:
            return matches[0]
    raise FileNotFoundError("The matched benchmark executable was not produced by CMake.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument(
        "--work-dir", required=True, type=pathlib.Path,
        help="CMake build directory; it is reused on subsequent runs",
    )
    parser.add_argument("--token-ids-file", required=True, type=pathlib.Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--generation-tokens", type=int, default=32)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()

    model = args.model.resolve(strict=True)
    token_ids = args.token_ids_file.resolve(strict=True)
    project = pathlib.Path(__file__).resolve().parents[1]
    source = project / "third_party" / "llama.cpp"
    build = args.work_dir.resolve()

    if not model.is_file() or model.stat().st_size < 50 * 1024 * 1024:
        raise SystemExit("A complete Qwen3.5 GGUF model is required.")
    if not token_ids.is_file() or token_ids.stat().st_size == 0:
        raise SystemExit("A non-empty matched token-ID file is required.")
    if not (
        1 <= args.threads <= 64
        and 1 <= args.generation_tokens <= 4096
        and 3 <= args.repetitions <= 20
    ):
        raise SystemExit("Invalid benchmark parameters.")
    if not (source / "CMakeLists.txt").is_file():
        raise SystemExit(
            "Missing llama.cpp submodule. Run: git submodule update --init --recursive"
        )

    commit = run(["git", "rev-parse", "HEAD"], cwd=source).strip()
    if commit != PINNED_COMMIT:
        raise SystemExit(f"llama.cpp submodule is not at the pinned commit: {commit}")

    build.mkdir(parents=True, exist_ok=True)
    run([
        "cmake", "-S", str(project), "-B", str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON",
        "-DINFERENCE_BUILD_TESTS=OFF",
        "-DINFERENCE_BUILD_RUNTIME=OFF",
        "-DINFERENCE_BUILD_BENCHMARKS=OFF",
        "-DINFERENCE_ENABLE_VULKAN=OFF",
    ])
    run([
        "cmake", "--build", str(build), "--config", "Release",
        "--parallel", str(args.threads),
        "--target", "inference_llama_cpp_matched_bench",
    ])

    executable = find_executable(build)
    output = run([
        str(executable), str(model), str(token_ids), str(args.threads),
        str(args.generation_tokens), str(args.repetitions),
    ])
    print(f"LLAMA_CPP_COMMIT={PINNED_COMMIT}", flush=True)
    print(f"LLAMA_CPP_CPU_THREADS={args.threads}", flush=True)
    print("GGML_NATIVE=1", flush=True)
    print("GGML_CPU_REPACK=1", flush=True)
    print("GGML_LLAMAFILE=1", flush=True)
    print("GGML_OPENMP=1", flush=True)
    print("CPU_ONLY=1", flush=True)
    if (
        "LLAMA_CPP_MATCHED_PREFILL_TOKENS_PER_SECOND=" not in output
        or "LLAMA_CPP_MATCHED_DECODE_TOKENS_PER_SECOND=" not in output
    ):
        raise RuntimeError("Matched llama.cpp result fields are missing.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print("Matched llama.cpp benchmark failed: " + str(error), file=sys.stderr)
        raise SystemExit(1)
