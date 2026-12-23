#!/usr/bin/env python3
"""Build a pinned ik_llama.cpp runtime and benchmark it on exact custom-engine token IDs."""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
from typing import Sequence

REPOSITORY = "https://github.com/ikawrakow/ik_llama.cpp.git"
COMMIT = "42998ef142799c66f7ef42e920228913e2786cf5"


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


def add_matched_target(source: pathlib.Path, benchmark_source: pathlib.Path) -> None:
    cmake_file = source / "examples" / "llama-bench" / "CMakeLists.txt"
    content = cmake_file.read_text(encoding="utf-8")
    marker = "INFERENCE_IK_MATCHED_BENCH_TARGET"
    if marker in content:
        return

    path = str(benchmark_source.resolve()).replace("\\", "/")
    content += f"""
# {marker}: compare ik_llama.cpp using the exact token IDs used by the custom engine.
add_executable(inference-ik-matched-bench "{path}")
target_link_libraries(inference-ik-matched-bench PRIVATE llama)
target_compile_features(inference-ik-matched-bench PRIVATE cxx_std_17)
"""
    cmake_file.write_text(content, encoding="utf-8")


def find_executable(build: pathlib.Path) -> pathlib.Path:
    names = ("inference-ik-matched-bench.exe", "inference-ik-matched-bench") if os.name == "nt" else ("inference-ik-matched-bench",)
    candidates = [build / "bin" / name for name in names]
    candidates += [build / "bin" / "Release" / name for name in names]
    candidates += [build / "examples" / "llama-bench" / "Release" / name for name in names]
    candidates += [build / "examples" / "llama-bench" / name for name in names]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for name in names:
        found = list(build.rglob(name))
        if found:
            return found[0]
    raise FileNotFoundError("Could not locate the ik_llama.cpp matched benchmark executable.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument("--work-dir", required=True, type=pathlib.Path)
    parser.add_argument("--token-ids-file", required=True, type=pathlib.Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--generation-tokens", type=int, default=32)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()

    model = args.model.resolve(strict=True)
    token_ids = args.token_ids_file.resolve(strict=True)
    work = args.work_dir.resolve()
    source = work / "ik_llama.cpp"
    build = source / "build"
    benchmark_source = pathlib.Path(__file__).with_name("benchmark_ik_llama_matched.cpp")

    if not model.is_file() or model.stat().st_size < 50 * 1024 * 1024:
        raise SystemExit("A complete Qwen3.5 GGUF model is required.")
    if not token_ids.is_file() or token_ids.stat().st_size == 0:
        raise SystemExit("A non-empty matched token-ID file is required.")
    if not (1 <= args.threads <= 64 and 1 <= args.generation_tokens <= 4096 and 3 <= args.repetitions <= 20):
        raise SystemExit("Invalid benchmark parameters.")

    if args.reuse_existing:
        if not (source / ".git").is_dir() or not build.is_dir():
            raise SystemExit("The existing ik_llama.cpp checkout/build is missing.")
        actual_commit = run(["git", "rev-parse", "HEAD"], cwd=source).strip()
        if actual_commit != COMMIT:
            raise SystemExit(f"Wrong ik_llama.cpp commit: {actual_commit}")
    else:
        work.mkdir(parents=True, exist_ok=True)
        run(["git", "init", str(source)])
        run(["git", "remote", "add", "origin", REPOSITORY], cwd=source)
        run(["git", "fetch", "--depth", "1", "origin", COMMIT], cwd=source)
        run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=source)

    add_matched_target(source, benchmark_source)
    run([
        "cmake", "-S", str(source), "-B", str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_NATIVE=OFF",
        "-DGGML_AVX=ON",
        "-DGGML_AVX2=ON",
        "-DGGML_FMA=ON",
        "-DGGML_F16C=ON",
        "-DGGML_AVX512=OFF",
        "-DGGML_AVXVNNI=OFF",
        "-DGGML_AVX512_VBMI=OFF",
        "-DGGML_AVX512_VNNI=OFF",
        "-DGGML_CUDA=OFF",
        "-DGGML_VULKAN=OFF",
        "-DGGML_OPENMP=OFF",
        "-DGGML_IQK_MUL_MAT=ON",
        "-DGGML_BUILD_TESTS=OFF",
        "-DGGML_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=ON",
        "-DLLAMA_BUILD_SERVER=OFF",
    ])
    run([
        "cmake", "--build", str(build), "--config", "Release",
        "--parallel", str(args.threads), "--target", "inference-ik-matched-bench",
    ])

    executable = find_executable(build)
    output = run([
        str(executable), str(model), str(token_ids),
        str(args.threads), str(args.generation_tokens), str(args.repetitions),
    ], cwd=source)
    print("IK_LLAMA_COMMIT=" + COMMIT, flush=True)
    print(f"IK_LLAMA_CPU_THREADS={args.threads}", flush=True)
    print("IK_LLAMA_AVX2=1", flush=True)
    print("IK_LLAMA_AVX512=0", flush=True)
    if "IK_LLAMA_MATCHED_PREFILL_TOKENS_PER_SECOND=" not in output:
        raise RuntimeError("Matched prefill metric missing from ik_llama.cpp result.")
    if "IK_LLAMA_MATCHED_DECODE_TOKENS_PER_SECOND=" not in output:
        raise RuntimeError("Matched decode metric missing from ik_llama.cpp result.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print("ik_llama.cpp benchmark failed: " + str(error), file=sys.stderr)
        raise SystemExit(1)
