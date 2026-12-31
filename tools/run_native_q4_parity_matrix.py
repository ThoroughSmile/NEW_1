#!/usr/bin/env python3
"""Run a paired, multi-variable native-Q4 vs pinned llama.cpp CPU matrix."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import socket
import statistics
import subprocess
import sys
from typing import Any

LLAMA_SHA = "d0a75b311e636c2aee571ba7ef0b555a60370523"
NATIVE_SHA = "940cb16c11ac15ccf7eda855ae82a24d7cdacf67"
NATIVE_MODEL_SHA = "6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a"
GGUF_SHA = "fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526"
REPETITIONS = 5
THREAD_COUNTS = (1, 2, 4)

PROMPTS = [
    ("hello_r128", "Hello", 128, "repetitive"),
    ("hello_r512", "Hello", 512, "repetitive"),
    ("hello_r1024", "Hello", 1024, "repetitive"),
    ("prose_r8", "Explain how cache locality, vectorized dot products, and thread scheduling influence the prefill and decode performance of a transformer inference engine.", 8, "prose"),
    ("prose_r32", "Explain how cache locality, vectorized dot products, and thread scheduling influence the prefill and decode performance of a transformer inference engine.", 32, "prose"),
    ("prose_r64", "Explain how cache locality, vectorized dot products, and thread scheduling influence the prefill and decode performance of a transformer inference engine.", 64, "prose"),
    ("code_r8", "for (int row = 0; row != rows; ++row) { dot4(weights[row], activations); }", 8, "code"),
    ("code_r32", "for (int row = 0; row != rows; ++row) { dot4(weights[row], activations); }", 32, "code"),
    ("code_r64", "for (int row = 0; row != rows; ++row) { dot4(weights[row], activations); }", 64, "code"),
]


def run_logged(command: list[str], log_path: pathlib.Path, cwd: pathlib.Path | None = None) -> str:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    output = completed.stdout or ""
    log_path.write_text(output, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(command)}; "
            f"see {log_path}"
        )
    return output


def parse_fields(output: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in output.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            if re.fullmatch(r"[A-Z0-9_]+", key):
                fields[key] = value.strip()
    return fields


def get_number(fields: dict[str, str], key: str) -> float:
    try:
        value = float(fields[key])
    except (KeyError, ValueError) as exc:
        raise RuntimeError(f"Missing or invalid benchmark field {key}") from exc
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"Benchmark field {key} is not positive and finite: {value}")
    return value


def get_samples(fields: dict[str, str], key: str) -> list[float]:
    try:
        samples = [float(value) for value in fields[key].split(",") if value]
    except (KeyError, ValueError) as exc:
        raise RuntimeError(f"Missing or invalid timed sample list {key}") from exc
    if len(samples) != REPETITIONS or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise RuntimeError(f"{key} must contain exactly {REPETITIONS} positive finite samples")
    return samples


def spread_percent(samples: list[float]) -> float:
    middle = statistics.median(samples)
    return (max(samples) - min(samples)) / middle * 100.0


def write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_replica_report(path: pathlib.Path, payload: dict[str, Any]) -> None:
    rows = payload["workloads"]
    prefill = [item["prefill_ratio"] for item in rows]
    decode = [item["decode_ratio"] for item in rows]
    gm = math.exp(sum(math.log(x) for x in prefill + decode) / (len(prefill) + len(decode)))
    lines = [
        f"# Native Q4 parity matrix — replica {payload['replica']}",
        "",
        f"Independent hosted runner: {payload['runner']['hostname']}; "
        f"OS: {payload['runner']['platform']}; CPU: {payload['runner']['cpu']}; "
        f"logical processors: {payload['runner']['logical_cpu_count']}.",
        "",
        f"Commit: {payload['commit']}; pinned llama.cpp: {LLAMA_SHA}; "
        f"native Qwen source: {NATIVE_SHA}.",
        "",
        "Each row is a paired comparison using the same exact prompt token IDs, "
        "same thread count, 4096 context and same forced decode IDs. Both engines "
        "use one warmup and five timed samples. The engine order alternates between "
        "replicas to reduce order bias.",
        "",
        "| Suite | Prompt | Tokens | Threads | Decode steps | Prefill parity | Decode parity | Native prefill spread | llama.cpp prefill spread |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in rows:
        lines.append(
            f"| {item['suite']} | {item['prompt_label']} | {item['prompt_tokens']} | "
            f"{item['threads']} | {item['decode_steps']} | {item['prefill_ratio']*100:.1f}% | "
            f"{item['decode_ratio']*100:.1f}% | {item['native_prefill_spread_percent']:.1f}% | "
            f"{item['llama_prefill_spread_percent']:.1f}% |"
        )
    lines += [
        "",
        f"This replica's matrix-wide geometric-mean parity: {gm*100:.2f}%.",
        f"Prefill geometric mean: {math.exp(sum(math.log(x) for x in prefill)/len(prefill))*100:.2f}%.",
        f"Decode geometric mean: {math.exp(sum(math.log(x) for x in decode)/len(decode))*100:.2f}%.",
        "",
        "This is a hosted Windows CPU result, not a prediction of local laptop throughput.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replica", required=True, type=int, choices=(1, 2, 3))
    parser.add_argument("--generator", required=True, type=pathlib.Path)
    parser.add_argument("--native-bench", required=True, type=pathlib.Path)
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument("--native-model-dir", required=True, type=pathlib.Path)
    parser.add_argument("--native-weights", required=True, type=pathlib.Path)
    parser.add_argument("--llama-script", required=True, type=pathlib.Path)
    parser.add_argument("--llama-work-dir", required=True, type=pathlib.Path)
    parser.add_argument("--output-dir", required=True, type=pathlib.Path)
    args = parser.parse_args()

    args.model = args.model.resolve(strict=True)
    args.generator = args.generator.resolve(strict=True)
    args.native_bench = args.native_bench.resolve(strict=True)
    args.native_model_dir = args.native_model_dir.resolve(strict=True)
    args.native_weights = args.native_weights.resolve(strict=True)
    args.llama_script = args.llama_script.resolve(strict=True)
    args.llama_work_dir = args.llama_work_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ids_dir = args.output_dir / "prompt_ids"
    logs_dir = args.output_dir / "logs"
    ids_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    replica_path = args.output_dir / f"replica_{args.replica}.json"
    report_path = args.output_dir / f"replica_{args.replica}.md"
    payload: dict[str, Any] = {
        "replica": args.replica,
        "commit": os.environ.get("GITHUB_SHA", "unknown"),
        "run_id": os.environ.get("GITHUB_RUN_ID", "unknown"),
        "runner": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "cpu": platform.processor() or "unknown",
            "logical_cpu_count": os.cpu_count(),
        },
        "llama_cpp_sha": LLAMA_SHA,
        "native_qwen_sha": NATIVE_SHA,
        "native_model_sha256": NATIVE_MODEL_SHA,
        "gguf_sha256": GGUF_SHA,
        "warmups": 1,
        "timed_repetitions": REPETITIONS,
        "complete": False,
        "workloads": [],
    }
    try:
        prompt_files: dict[str, pathlib.Path] = {}
        prompt_info: dict[str, dict[str, Any]] = {}
        for label, text, repetitions, style in PROMPTS:
            ids_path = ids_dir / f"{label}.txt"
            output = run_logged(
                [str(args.generator), str(args.model), text, str(repetitions), str(ids_path)],
                logs_dir / f"capture_{label}.log",
            )
            token_string = ids_path.read_text(encoding="utf-8").strip()
            if not token_string:
                raise RuntimeError(f"{label}: tokenizer capture emitted no prompt IDs")
            token_ids = [int(value) for value in token_string.split(",") if value]
            count_match = re.findall(r"^PROMPT_TOKENS=(\d+)$", output, flags=re.MULTILINE)
            if not count_match or int(count_match[-1]) != len(token_ids):
                raise RuntimeError(f"{label}: token-capture count did not match the written ID file")
            if not token_ids or len(token_ids) + 64 > 4096:
                raise RuntimeError(f"{label}: prompt has invalid length for the 4096-token context")
            ids_path.write_text(",".join(str(value) for value in token_ids) + "\n", encoding="utf-8")
            digest = hashlib.sha256(ids_path.read_bytes()).hexdigest()
            prompt_files[label] = ids_path
            prompt_info[label] = {
                "prompt_label": label,
                "content_style": style,
                "prompt_tokens": len(token_ids),
                "prompt_id_sha256": digest,
                "prompt_ids_file": str(ids_path),
            }

        workloads: list[dict[str, Any]] = []
        for label, _, _, _ in PROMPTS:
            for threads in THREAD_COUNTS:
                workloads.append({
                    "suite": "core",
                    **prompt_info[label],
                    "threads": threads,
                    "decode_steps": 32,
                })
        for threads in (1, 4):
            for steps in (16, 64):
                workloads.append({
                    "suite": "decode-scaling",
                    **prompt_info["prose_r32"],
                    "threads": threads,
                    "decode_steps": steps,
                })

        for item in workloads:
            item["key"] = (
                f"{item['suite']}_{item['prompt_label']}_t{item['threads']}_d{item['decode_steps']}"
            )

        # Compile the pinned reference executable once without recording a timing sample.
        first_ids = prompt_files["hello_r128"]
        build_log = run_logged(
            [
                sys.executable, str(args.llama_script),
                "--model", str(args.model),
                "--work-dir", str(args.llama_work_dir),
                "--token-ids-file", str(first_ids),
                "--threads", "4",
                "--generation-tokens", "32",
                "--repetitions", str(REPETITIONS),
                "--cmake-generator", "Ninja",
                "--c-compiler", "clang-cl",
                "--cxx-compiler", "clang-cl",
                "--build-only",
            ],
            logs_dir / "llama_cpp_build.log",
        )
        if f"LLAMA_CPP_COMMIT={LLAMA_SHA}" not in build_log or "LLAMA_CPP_BUILD_ONLY=1" not in build_log:
            raise RuntimeError("Pinned llama.cpp matched benchmark was not built from the required source revision.")
        build_dir = args.llama_work_dir / "llama.cpp" / "build"
        candidates = [
            build_dir / "bin" / "inference-matched-bench.exe",
            build_dir / "bin" / "Release" / "inference-matched-bench.exe",
            build_dir / "tools" / "llama-bench" / "Release" / "inference-matched-bench.exe",
            build_dir / "tools" / "llama-bench" / "inference-matched-bench.exe",
        ]
        llama_exe = next((candidate for candidate in candidates if candidate.is_file()), None)
        if llama_exe is None:
            raise RuntimeError("Could not locate the compiled pinned llama.cpp matched benchmark executable.")

        # Rotate case order and alternate engine order across independent runner replicas.
        if args.replica == 2:
            workloads.reverse()
        elif args.replica == 3:
            workloads = workloads[11:] + workloads[:11]

        for index, item in enumerate(workloads, start=1):
            ids_path = prompt_files[item["prompt_label"]]
            native_log = logs_dir / f"{item['key']}_native.log"
            llama_log = logs_dir / f"{item['key']}_llama_cpp.log"
            native_command = [
                str(args.native_bench), str(args.model), str(args.native_model_dir),
                str(args.native_weights), str(ids_path), str(item["threads"]),
                str(item["decode_steps"]),
            ]
            llama_command = [
                str(llama_exe), str(args.model), str(ids_path), str(item["threads"]),
                str(item["decode_steps"]), str(REPETITIONS),
            ]
            if args.replica % 2 == 1:
                native_output = run_logged(native_command, native_log)
                llama_output = run_logged(llama_command, llama_log)
            else:
                llama_output = run_logged(llama_command, llama_log)
                native_output = run_logged(native_command, native_log)

            n = parse_fields(native_output)
            l = parse_fields(llama_output)
            if "avx2" not in n.get("NATIVE_Q4_SELECTED_KERNEL_BACKEND", "").lower():
                raise RuntimeError(f"{item['key']}: native run did not select AVX2")
            if "NATIVE_Q4_AVX2_PANEL_REUSE=compiled;dispatch=K_blocks_ge_64,prompt_chunk_ge_64;patch=checked-script-v2" not in native_output:
                raise RuntimeError(f"{item['key']}: linear AVX2 panel-reuse marker missing")
            if "NATIVE_Q4_AVX2_IQ4NL_PREFILL_REUSE=compiled;dispatch=K_blocks_ge_32,prompt_vectors_ge_64,rows_ge_8;token_chunk=32;patch=checked-script-v1" not in native_output:
                raise RuntimeError(f"{item['key']}: IQ4_NL AVX2 predecoded-panel marker missing")
            if n.get("TOKENIZER_MAPPING_CHECK") != "PASS":
                raise RuntimeError(f"{item['key']}: full tokenizer mapping validation failed")
            prompt_tokens = int(get_number(n, "PROMPT_TOKENS"))
            if prompt_tokens != int(get_number(l, "LLAMA_CPP_MATCHED_PROMPT_TOKENS")):
                raise RuntimeError(f"{item['key']}: prompt token counts differ")
            if prompt_tokens != item["prompt_tokens"]:
                raise RuntimeError(f"{item['key']}: captured prompt-token count changed")
            if int(get_number(n, "CPU_WORKER_POOL_SIZE")) != item["threads"]:
                raise RuntimeError(f"{item['key']}: native worker count mismatch")
            if int(get_number(l, "LLAMA_CPP_CPU_THREADS")) != item["threads"]:
                raise RuntimeError(f"{item['key']}: llama.cpp worker count mismatch")
            if int(get_number(n, "DECODE_FORWARD_STEPS")) != item["decode_steps"]:
                raise RuntimeError(f"{item['key']}: native decode-step count mismatch")
            if int(get_number(l, "LLAMA_CPP_MATCHED_FORWARD_STEPS")) != item["decode_steps"]:
                raise RuntimeError(f"{item['key']}: llama.cpp decode-step count mismatch")
            if int(get_number(n, "BENCHMARK_REPETITIONS")) != REPETITIONS:
                raise RuntimeError(f"{item['key']}: native timed repetition count mismatch")
            if int(get_number(l, "LLAMA_CPP_MATCHED_REPETITIONS")) != REPETITIONS:
                raise RuntimeError(f"{item['key']}: llama.cpp timed repetition count mismatch")
            if n.get("NATIVE_Q4_SOURCE_REVISION") != NATIVE_SHA:
                raise RuntimeError(f"{item['key']}: native source pin mismatch")
            if n.get("NATIVE_Q4_MODEL_SHA256") != NATIVE_MODEL_SHA:
                raise RuntimeError(f"{item['key']}: native checkpoint hash mismatch")

            native_prefill_samples = get_samples(n, "PREFILL_MS_SAMPLES")
            native_decode_samples = get_samples(n, "DECODE_MS_SAMPLES")
            llama_prefill_samples = get_samples(l, "LLAMA_CPP_MATCHED_PREFILL_MS_SAMPLES")
            llama_decode_samples = get_samples(l, "LLAMA_CPP_MATCHED_DECODE_MS_SAMPLES")
            native_prefill_ms = get_number(n, "PREFILL_MS")
            native_decode_ms = get_number(n, "DECODE_MS")
            llama_prefill_ms = get_number(l, "LLAMA_CPP_MATCHED_PREFILL_MS")
            llama_decode_ms = get_number(l, "LLAMA_CPP_MATCHED_DECODE_MS")
            native_prefill_tps = prompt_tokens * 1000.0 / native_prefill_ms
            llama_prefill_tps = get_number(l, "LLAMA_CPP_MATCHED_PREFILL_TOKENS_PER_SECOND")
            native_decode_tps = item["decode_steps"] * 1000.0 / native_decode_ms
            llama_decode_tps = get_number(l, "LLAMA_CPP_MATCHED_DECODE_TOKENS_PER_SECOND")
            result = {
                **item,
                "native_prefill_tokens_per_second": native_prefill_tps,
                "llama_prefill_tokens_per_second": llama_prefill_tps,
                "prefill_ratio": native_prefill_tps / llama_prefill_tps,
                "native_decode_tokens_per_second": native_decode_tps,
                "llama_decode_tokens_per_second": llama_decode_tps,
                "decode_ratio": native_decode_tps / llama_decode_tps,
                "native_prefill_ms_samples": native_prefill_samples,
                "llama_prefill_ms_samples": llama_prefill_samples,
                "native_decode_ms_samples": native_decode_samples,
                "llama_decode_ms_samples": llama_decode_samples,
                "native_prefill_spread_percent": spread_percent(native_prefill_samples),
                "llama_prefill_spread_percent": spread_percent(llama_prefill_samples),
                "native_decode_spread_percent": spread_percent(native_decode_samples),
                "llama_decode_spread_percent": spread_percent(llama_decode_samples),
                "run_order": "native-first" if args.replica % 2 == 1 else "llama-first",
            }
            payload["workloads"].append(result)
            write_json(replica_path, payload)
            print(
                f"[{index}/{len(workloads)}] {item['key']}: "
                f"prefill={result['prefill_ratio']*100:.1f}%, "
                f"decode={result['decode_ratio']*100:.1f}%"
            )

        payload["complete"] = True
        write_json(replica_path, payload)
        write_replica_report(report_path, payload)
        print(report_path.read_text(encoding="utf-8"))
        return 0
    except Exception as error:
        payload["error"] = str(error)
        write_json(replica_path, payload)
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
