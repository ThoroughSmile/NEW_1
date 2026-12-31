#!/usr/bin/env python3
"""Run pinned llama.cpp using the exact prompt and decode token IDs used by the custom engine."""
from __future__ import annotations
import argparse,os,pathlib,subprocess,sys
from typing import Sequence
REPO="https://github.com/ggml-org/llama.cpp.git"
SHA="d0a75b311e636c2aee571ba7ef0b555a60370523"
def run(cmd:Sequence[str],cwd:pathlib.Path|None=None)->str:
    shown=" ".join(f'"{x}"' if " " in x else x for x in cmd);print("RUN: "+shown,flush=True)
    p=subprocess.run(list(cmd),cwd=str(cwd) if cwd else None,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=False)
    if p.stdout:print(p.stdout,end="" if p.stdout.endswith("\n") else "\n",flush=True)
    if p.returncode:raise RuntimeError("Command failed: "+shown)
    return p.stdout
def add_target(src:pathlib.Path)->None:
    f=src/"tools"/"llama-bench"/"CMakeLists.txt";s=f.read_text(encoding="utf-8");mark="INFERENCE_MATCHED_BENCH_TARGET"
    if mark not in s:
        s+="""
# INFERENCE_MATCHED_BENCH_TARGET: use identical token IDs for both inference engines.
add_executable(inference-matched-bench "../../../../tools/benchmark_llama_cpp_matched.cpp")
target_link_libraries(inference-matched-bench PRIVATE llama)
target_compile_features(inference-matched-bench PRIVATE cxx_std_17)
"""
        f.write_text(s,encoding="utf-8")
def find(build:pathlib.Path)->pathlib.Path:
    names=("inference-matched-bench.exe","inference-matched-bench") if os.name=="nt" else ("inference-matched-bench",)
    options=[build/"bin"/n for n in names]+[build/"bin"/"Release"/n for n in names]+[build/"tools"/"llama-bench"/"Release"/n for n in names]+[build/"tools"/"llama-bench"/n for n in names]
    for p in options:
        if p.is_file():return p
    raise FileNotFoundError("Matched llama.cpp executable not found.")
def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--model",required=True,type=pathlib.Path);p.add_argument("--work-dir",required=True,type=pathlib.Path);p.add_argument("--token-ids-file",required=True,type=pathlib.Path);p.add_argument("--threads",type=int,default=4);p.add_argument("--generation-tokens",type=int,default=9);p.add_argument("--repetitions",type=int,default=5);p.add_argument("--reuse-existing",action="store_true");p.add_argument("--cmake-generator");p.add_argument("--c-compiler");p.add_argument("--cxx-compiler");p.add_argument("--build-only",action="store_true");a=p.parse_args()
    model=a.model.resolve(strict=True);ids=a.token_ids_file.resolve(strict=True);work=a.work_dir.resolve();src=work/"llama.cpp";build=src/"build"
    if not model.is_file() or model.stat().st_size<50*1024*1024:raise SystemExit("Complete Qwen GGUF required.")
    if not(1<=a.threads<=64 and 1<=a.generation_tokens<=4096 and 3<=a.repetitions<=20):raise SystemExit("Invalid benchmark parameters.")
    if a.reuse_existing:
        if not(src/".git").is_dir() or not build.is_dir():raise SystemExit("Missing existing pinned llama.cpp build.")
        sha=run(["git","rev-parse","HEAD"],cwd=src).strip()
        if sha!=SHA:raise SystemExit("Wrong llama.cpp commit: "+sha)
    else:
        work.mkdir(parents=True,exist_ok=True);run(["git","init",str(src)]);run(["git","remote","add","origin",REPO],cwd=src);run(["git","fetch","--depth","1","origin",SHA],cwd=src);run(["git","checkout","--detach","FETCH_HEAD"],cwd=src)
    add_target(src)
    cmake_args=["cmake","-S",str(src),"-B",str(build),"-DCMAKE_BUILD_TYPE=Release","-DGGML_NATIVE=OFF","-DGGML_AVX2=ON","-DGGML_FMA=ON","-DGGML_F16C=ON","-DGGML_AVX512=OFF","-DGGML_AVX_VNNI=OFF","-DGGML_AVX512_VBMI=OFF","-DGGML_AVX512_VNNI=OFF","-DGGML_CUDA=OFF","-DGGML_VULKAN=OFF","-DLLAMA_BUILD_TESTS=OFF","-DLLAMA_BUILD_TOOLS=ON","-DLLAMA_BUILD_EXAMPLES=OFF","-DLLAMA_BUILD_SERVER=OFF","-DLLAMA_BUILD_APP=OFF","-DLLAMA_BUILD_UI=OFF"]
    if a.cmake_generator: cmake_args += ["-G",a.cmake_generator]
    if a.c_compiler: cmake_args += ["-DCMAKE_C_COMPILER="+a.c_compiler]
    if a.cxx_compiler: cmake_args += ["-DCMAKE_CXX_COMPILER="+a.cxx_compiler]
    run(cmake_args,cwd=src)
    run(["cmake","--build",str(build),"--config","Release","--parallel",str(a.threads),"--target","inference-matched-bench"],cwd=src)
    exe=find(build)
    if a.build_only:
        print("LLAMA_CPP_COMMIT="+SHA,flush=True)
        print("LLAMA_CPP_AVX2=1",flush=True)
        print("LLAMA_CPP_AVX512=0",flush=True)
        print("LLAMA_CPP_BUILD_ONLY=1",flush=True)
        if a.cxx_compiler: print("LLAMA_CPP_CXX_COMPILER="+a.cxx_compiler,flush=True)
        if a.cmake_generator: print("LLAMA_CPP_CMAKE_GENERATOR="+a.cmake_generator,flush=True)
        return 0
    out=run([str(exe),str(model),str(ids),str(a.threads),str(a.generation_tokens),str(a.repetitions)],cwd=src)
    print("LLAMA_CPP_COMMIT="+SHA,flush=True);print(f"LLAMA_CPP_CPU_THREADS={a.threads}",flush=True);print("LLAMA_CPP_AVX2=1",flush=True);print("LLAMA_CPP_AVX512=0",flush=True)
    if a.cxx_compiler: print("LLAMA_CPP_CXX_COMPILER="+a.cxx_compiler,flush=True)
    if a.cmake_generator: print("LLAMA_CPP_CMAKE_GENERATOR="+a.cmake_generator,flush=True)
    if "LLAMA_CPP_MATCHED_PREFILL_TOKENS_PER_SECOND=" not in out or "LLAMA_CPP_MATCHED_DECODE_TOKENS_PER_SECOND=" not in out:raise RuntimeError("Matched result fields missing.")
    return 0
if __name__=="__main__":
    try:raise SystemExit(main())
    except Exception as e:print("Matched llama.cpp benchmark failed: "+str(e),file=sys.stderr);raise SystemExit(1)
