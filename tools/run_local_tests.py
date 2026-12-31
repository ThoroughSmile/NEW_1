#!/usr/bin/env python3
"""Configure, build, and run the inference engine's complete local test suite."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run(command: list[str], *, cwd: Path) -> None:
    print("\n> " + " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=Path("build-local"),
        help="Build directory (default: build-local).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, min(4, os.cpu_count() or 1)),
        help="Parallel build jobs (default: up to 4).",
    )
    parser.add_argument(
        "--enable-vulkan",
        action="store_true",
        help="Attempt to enable Vulkan when the SDK is installed.",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    repository = Path(__file__).resolve().parents[1]
    build_dir = args.build_dir if args.build_dir.is_absolute() else repository / args.build_dir
    build_dir = build_dir.resolve()
    build_type_args = [] if os.name == "nt" else ["-DCMAKE_BUILD_TYPE=Release"]
    vulkan_value = "ON" if args.enable_vulkan else "OFF"

    # Normal inference links the pinned llama.cpp CPU runtime. Initialize the
    # submodule first so clean clones use exactly the same reference source.
    expected_llama = "d0a75b311e636c2aee571ba7ef0b555a60370523"
    llama_source = repository / "third_party" / "llama.cpp"
    native_q4_source = repository / "third_party" / "qwen35-cpu"
    if not (llama_source / "CMakeLists.txt").is_file() or not (native_q4_source / "CMakeLists.txt").is_file():
        run(["git", "submodule", "update", "--init", "--recursive"], cwd=repository)
    revision = subprocess.run(
        ["git", "-C", str(llama_source), "rev-parse", "HEAD"],
        cwd=repository, check=True, text=True, capture_output=True,
    ).stdout.strip()
    if revision != expected_llama:
        parser.error(
            f"third_party/llama.cpp is at {revision}, expected pinned revision {expected_llama}."
        )

    expected_native_q4 = "940cb16c11ac15ccf7eda855ae82a24d7cdacf67"
    native_revision = subprocess.run(
        ["git", "-C", str(native_q4_source), "rev-parse", "HEAD"],
        cwd=repository, check=True, text=True, capture_output=True,
    ).stdout.strip()
    if native_revision != expected_native_q4:
        parser.error(
            f"third_party/qwen35-cpu is at {native_revision}, expected pinned revision {expected_native_q4}."
        )

    try:
        run([
            "cmake", "-S", str(repository), "-B", str(build_dir),
            *build_type_args,
            "-DINFERENCE_ENABLE_VULKAN=" + vulkan_value,
            "-DINFERENCE_BUILD_TESTS=ON",
            "-DINFERENCE_BUILD_RUNTIME=ON",
            "-DINFERENCE_BUILD_BENCHMARKS=ON",
        ], cwd=repository)
        run([
            "cmake", "--build", str(build_dir), "--config", "Release",
            "--parallel", str(args.jobs),
        ], cwd=repository)
        run([
            "ctest", "--test-dir", str(build_dir), "-C", "Release",
            "--output-on-failure",
        ], cwd=repository)
    except FileNotFoundError as error:
        print(f"Required build tool was not found: {error.filename}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as error:
        print(f"Local build/test step failed with exit code {error.returncode}.", file=sys.stderr)
        return error.returncode or 1

    print("\nLocal build and test suite completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
