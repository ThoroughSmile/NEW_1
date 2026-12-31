#!/usr/bin/env python3
"""Aggregate three independent native-Q4 vs llama.cpp parity matrix replicas."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
from collections import defaultdict


def geometric_mean(values: list[float]) -> float:
    if not values or any(value <= 0 for value in values):
        raise ValueError("Geometric mean requires positive values.")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def median_range(values: list[float]) -> str:
    return f"{pct(statistics.median(values))} ({pct(min(values))}–{pct(max(values))})"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()

    files = sorted(args.input_dir.rglob("replica_*.json"))
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    runs = [run for run in runs if run.get("complete") is True]
    replicas = sorted(run["replica"] for run in runs)
    if replicas != [1, 2, 3]:
        raise SystemExit(f"Expected three completed independent replicas [1,2,3], found {replicas}.")

    by_key: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        for item in run["workloads"]:
            by_key[item["key"]].append(item)
    if not by_key:
        raise SystemExit("No workload rows found.")
    expected_keys = set(by_key)
    for key, items in by_key.items():
        if len(items) != 3:
            raise SystemExit(f"{key}: expected 3 independent measurements, got {len(items)}")
        hashes = {item["prompt_id_sha256"] for item in items}
        token_counts = {item["prompt_tokens"] for item in items}
        if len(hashes) != 1 or len(token_counts) != 1:
            raise SystemExit(f"{key}: prompt IDs/count differ between runner replicas.")
    if any(set(item["key"] for item in run["workloads"]) != expected_keys for run in runs):
        raise SystemExit("Independent replicas did not complete the same workload matrix.")

    keys = sorted(by_key, key=lambda key: (
        by_key[key][0]["suite"], by_key[key][0]["prompt_label"],
        by_key[key][0]["threads"], by_key[key][0]["decode_steps"]
    ))
    per_run_all = []
    per_run_prefill = []
    per_run_decode = []
    for run in runs:
        pref = [item["prefill_ratio"] for item in run["workloads"]]
        dec = [item["decode_ratio"] for item in run["workloads"]]
        per_run_prefill.append(geometric_mean(pref))
        per_run_decode.append(geometric_mean(dec))
        per_run_all.append(geometric_mean(pref + dec))

    def distribution(values: list[float]) -> tuple[float, float, float]:
        return statistics.median(values), min(values), max(values)

    all_keys = [by_key[key] for key in keys]
    stable_pref = sum(min(item["prefill_ratio"] for item in items) > 1.0 for items in all_keys)
    stable_dec = sum(min(item["decode_ratio"] for item in items) > 1.0 for items in all_keys)
    pref_med, pref_min, pref_max = distribution(per_run_prefill)
    dec_med, dec_min, dec_max = distribution(per_run_decode)
    all_med, all_min, all_max = distribution(per_run_all)

    lines = [
        "# Native Q4 vs pinned llama.cpp — independent parity matrix",
        "",
        "## Test coverage",
        "",
        f"- Independent Windows-2022 runner jobs: **{len(runs)}**.",
        f"- Paired workload configurations per runner: **{len(keys)}**.",
        f"- Matched engine comparisons: **{len(keys) * len(runs)}**.",
        f"- Timed samples per engine per configuration: **5** after one warmup.",
        "- Prompt content: repetitive text, natural-language prose and code-like input.",
        "- Prompt lengths: three scales for each of the three content types.",
        "- CPU worker counts: 1, 2 and 4 threads.",
        "- Decode scaling: 16, 32 and 64 forced forward steps, including a dedicated 16/64-step subset.",
        "- Exact same prompt token IDs, Q4_K_M GGUF, native checkpoint, 4096-token context, paired worker count and decode-step count in each comparison.",
        "- Engine order and workload case order rotate across the independent replicas.",
        "",
        "## Overall results",
        "",
        "| Metric | Median across 3 independent runs | Range across runs |",
        "|---|---:|---:|",
        f"| Prefill geometric-mean parity | {pct(pref_med)} | {pct(pref_min)}–{pct(pref_max)} |",
        f"| Decode geometric-mean parity | {pct(dec_med)} | {pct(dec_min)}–{pct(dec_max)} |",
        f"| All-phase matrix geometric mean | **{pct(all_med)}** | {pct(all_min)}–{pct(all_max)} |",
        "",
        f"Prefill configurations where **all three** runners beat llama.cpp: **{stable_pref}/{len(keys)}**.",
        f"Decode configurations where **all three** runners beat llama.cpp: **{stable_dec}/{len(keys)}**.",
        "",
        "## Per-configuration parity",
        "",
        "| Suite | Prompt style / size | Tokens | Threads | Decode steps | Prefill parity (median; range) | Runner wins | Decode parity (median; range) | Runner wins |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in keys:
        items = by_key[key]
        sample = items[0]
        pref = [item["prefill_ratio"] for item in items]
        dec = [item["decode_ratio"] for item in items]
        lines.append(
            f"| {sample['suite']} | {sample['prompt_label']} | {sample['prompt_tokens']} | "
            f"{sample['threads']} | {sample['decode_steps']} | {median_range(pref)} | "
            f"{sum(x > 1.0 for x in pref)}/3 | {median_range(dec)} | "
            f"{sum(x > 1.0 for x in dec)}/3 |"
        )

    lines += [
        "",
        "## Within-run repeatability",
        "",
        "Median max-minus-min range divided by the five-sample median, across all workload cells:",
        "",
        "| Phase | Native Q4 | llama.cpp |",
        "|---|---:|---:|",
    ]
    for phase, native_key, llama_key in (
        ("Prefill", "native_prefill_spread_percent", "llama_prefill_spread_percent"),
        ("Decode", "native_decode_spread_percent", "llama_decode_spread_percent"),
    ):
        native_spread = statistics.median(item[native_key] for items in all_keys for item in items)
        llama_spread = statistics.median(item[llama_key] for items in all_keys for item in items)
        lines.append(f"| {phase} | {native_spread:.2f}% | {llama_spread:.2f}% |")

    lines += [
        "",
        "## Breakdown by CPU thread count",
        "",
        "| Threads | Prefill parity (median; range) | Decode parity (median; range) |",
        "|---:|---:|---:|",
    ]
    for threads in (1, 2, 4):
        cells = [item for items in all_keys for item in items if item["threads"] == threads]
        lines.append(
            f"| {threads} | {median_range([item['prefill_ratio'] for item in cells])} | "
            f"{median_range([item['decode_ratio'] for item in cells])} |"
        )

    lines += [
        "",
        "## Breakdown by prompt content",
        "",
        "| Content type | Prefill parity (median; range) | Decode parity (median; range) |",
        "|---|---:|---:|",
    ]
    for style in ("repetitive", "prose", "code"):
        cells = [item for items in all_keys for item in items if item["content_style"] == style]
        lines.append(
            f"| {style} | {median_range([item['prefill_ratio'] for item in cells])} | "
            f"{median_range([item['decode_ratio'] for item in cells])} |"
        )

    lines += [
        "",
        "## Independent runner details",
        "",
        "| Replica | Host | CPU | Logical processors | Matrix geometric mean |",
        "|---:|---|---|---:|---:|",
    ]
    for run, gm in zip(runs, per_run_all):
        info = run["runner"]
        lines.append(
            f"| {run['replica']} | {info['hostname']} | {info['cpu']} | "
            f"{info['logical_cpu_count']} | {pct(gm)} |"
        )

    lines += [
        "",
        "The matrix-wide geometric mean weights each tested workload configuration equally. "
        "It differs from the earlier four-phase short/long summary. Ratios above 100% indicate "
        "native Q4 throughput exceeded pinned llama.cpp for that measured phase and workload.",
        "",
        "These results characterize the Windows hosted-runner class. They do not predict local laptop throughput.",
        "",
    ]
    report = "\n".join(lines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
