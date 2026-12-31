#!/usr/bin/env python3
"""Configure, build, and test the NEW_1 Native Q4 CPU runtime."""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path

def run(command: list[str], cwd: Path) -> None:
    print("\n> " + " ".join(str(item) for item in command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)

def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir",type=Path,default=Path("build-local"))
    parser.add_argument("--jobs",type=int,default=max(1,min(4,os.cpu_count() or 1)))
    parser.add_argument("--enable-vulkan",action="store_true",help="Enable NEW_1's standalone F32 Vulkan diagnostic only.")
    args=parser.parse_args()
    if args.jobs<1: parser.error("--jobs must be at least 1")
    repo=Path(__file__).resolve().parents[1]
    build=(args.build_dir if args.build_dir.is_absolute() else repo/args.build_dir).resolve()
    native=repo/"third_party"/"qwen35-cpu"
    expected="940cb16c11ac15ccf7eda855ae82a24d7cdacf67"
    if not (native/"CMakeLists.txt").is_file():
        run(["git","submodule","update","--init","--recursive","--","third_party/qwen35-cpu"],repo)
    actual=subprocess.run(["git","-C",str(native),"rev-parse","HEAD"],cwd=repo,check=True,text=True,capture_output=True).stdout.strip()
    if actual!=expected: parser.error(f"Native Q4 source is at {actual}, expected {expected}.")
    try:
        run(["cmake","-S",str(repo),"-B",str(build),*([] if os.name=="nt" else ["-DCMAKE_BUILD_TYPE=Release"]),
             "-DINFERENCE_ENABLE_VULKAN="+("ON" if args.enable_vulkan else "OFF"),
             "-DINFERENCE_BUILD_TESTS=ON","-DINFERENCE_BUILD_RUNTIME=ON","-DINFERENCE_BUILD_BENCHMARKS=ON",
             "-DINFERENCE_ENABLE_NATIVE_Q4_BACKEND=ON","-DINFERENCE_BUILD_LLAMA_CPP_BENCHMARKS=OFF"],repo)
        run(["cmake","--build",str(build),"--config","Release","--parallel",str(args.jobs)],repo)
        run(["ctest","--test-dir",str(build),"-C","Release","--output-on-failure"],repo)
    except FileNotFoundError as error:
        print(f"Required build tool was not found: {error.filename}",file=sys.stderr);return 2
    except subprocess.CalledProcessError as error:
        print(f"Native Q4 build/test step failed with exit code {error.returncode}.",file=sys.stderr);return error.returncode or 1
    print("NEW_1 Native Q4 build and test suite completed successfully.")
    return 0
if __name__=="__main__": raise SystemExit(main())
