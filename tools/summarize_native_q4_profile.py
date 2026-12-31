#!/usr/bin/env python3
"""Summarize native Q4 diagnostic CSVs; worker intervals are not wall time."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

OP_FIELDS = ("prepare_ms", "wall_ms", "dispatch_ms", "caller_ms", "wait_ms")
PREFILL_FIELDS = (
    "projection_ms", "prepare_ms", "attention_wall_ms", "output_ms",
    "conv_ms", "head_prepare_ms", "activation_ms", "post_ms",
    "pack_worker_ms", "qk_worker_ms", "softmax_worker_ms", "pv_worker_ms",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise RuntimeError(f"Missing profile CSV: {path}")
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError(f"Profile CSV has no data rows: {path}")
    return rows


def numeric(row: dict[str, str], key: str) -> float:
    raw = row.get(key, "")
    return float(raw) if raw else 0.0


def aggregate(rows, key_fields, fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(key, "") for key in key_fields)].append(row)
    output = []
    for key, group in grouped.items():
        totals = {field: sum(numeric(row, field) for row in group) for field in fields}
        participants = max((int(row.get("participants", "0") or 0) for row in group), default=0)
        output.append((key, totals, len(group), participants, group))
    return output


def fmt(number: float) -> str:
    return f"{number:.3f}"


def render(label: str, prefix: Path) -> list[str]:
    metadata_path = Path(str(prefix) + ".metadata.json")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read {metadata_path}: {exc}") from exc

    operations = read_csv(Path(str(prefix) + ".operations.csv"))
    prefill = read_csv(Path(str(prefix) + ".prefill.csv"))
    if not metadata.get("q4_nl_detail_profiled", False):
        raise RuntimeError(f"{label}: IQ4_NL detail profiling was not compiled in")
    for field in ("q4_nl_weight_decode_sampled_worker_ms",
                  "q4_nl_dot4_compute_sampled_worker_ms", "q4_nl_sample_count",
                  "q4_nl_sample_interval_blocks"):
        if field not in metadata:
            raise RuntimeError(f"{label}: missing IQ4_NL detail field {field}")
    sample_count = int(metadata["q4_nl_sample_count"])
    sample_interval = int(metadata["q4_nl_sample_interval_blocks"])
    if sample_count == 0 or sample_interval != 4096:
        raise RuntimeError(f"{label}: IQ4_NL sampled profile is empty or has an unexpected sampling interval")
    if len(operations) != int(metadata.get("operation_record_count", -1)):
        raise RuntimeError(f"{label}: operation row count disagrees with metadata")
    if len(prefill) != int(metadata.get("prefill_record_count", -1)):
        raise RuntimeError(f"{label}: prefill row count disagrees with metadata")

    decode_sampled_ms = float(metadata["q4_nl_weight_decode_sampled_worker_ms"])
    dot4_sampled_ms = float(metadata["q4_nl_dot4_compute_sampled_worker_ms"])
    measured_ms = decode_sampled_ms + dot4_sampled_ms
    if measured_ms <= 0.0:
        raise RuntimeError(f"{label}: IQ4_NL sampled weight-decode and DOT4 timers both reported zero")
    decode_mean_ns = decode_sampled_ms * 1.0e6 / sample_count
    dot4_mean_ns = dot4_sampled_ms * 1.0e6 / sample_count

    lines = [
        f"## {label} prompt ({metadata['prompt_tokens']} tokens)",
        "",
        f"- Backend: {metadata['engine']} / {metadata['selected_backend']}",
        f"- CPU workers: {metadata['cpu_threads']}",
        f"- One recorded pass: prefill {fmt(float(metadata['prefill_ms']))} ms; "
        f"decode {fmt(float(metadata['decode_ms']))} ms ({metadata['decode_forwards']} forwards)",
        f"- Operation records: {len(operations)}; prefill-stage records: {len(prefill)}",
        "",
        "### IQ4_NL sampled weight decode versus DOT4 compute",
        "",
        "| Sampled segment | Worker-summed sample ms | Mean ns per sampled block | Share of sampled decode + DOT4 |",
        "|---|---:|---:|---:|",
        f"| IQ4_NL weight decode | {fmt(decode_sampled_ms)} | {fmt(decode_mean_ns)} | {100.0 * decode_sampled_ms / measured_ms:.1f}% |",
        f"| DOT4 accumulation | {fmt(dot4_sampled_ms)} | {fmt(dot4_mean_ns)} | {100.0 * dot4_sampled_ms / measured_ms:.1f}% |",
        "",
        f"- Sampled blocks: {sample_count:,}; one sample every {sample_interval:,} loop blocks per worker.",
        "- These are sparse sampled worker intervals, not request wall time or extrapolated full-kernel totals. The split estimates average per-block decode/compute balance for sampled four-token IQ4_NL work; non-IQ4_NL and single-token paths are outside it.",
        "",
        "### Q4 operation profile",
        "",
        "| Operation | Vectors | Shapes (rows x columns) | Records | Max workers | Prepare ms | Matrix wall ms | Dispatch ms | Caller ms | Wait ms | Q4 policy |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    op_groups = aggregate(operations, ("kind", "vectors", "q4_policy"), OP_FIELDS)
    op_groups.sort(key=lambda item: item[1]["wall_ms"], reverse=True)
    for (kind, vectors, policy), totals, count, participants, group in op_groups[:25]:
        shapes = sorted({f"{row.get('rows','')}x{row.get('columns','')}" for row in group})
        lines.append(
            f"| {kind} | {vectors} | {', '.join(shapes[:4])} | {count} | {participants} | "
            f"{fmt(totals['prepare_ms'])} | {fmt(totals['wall_ms'])} | "
            f"{fmt(totals['dispatch_ms'])} | {fmt(totals['caller_ms'])} | "
            f"{fmt(totals['wait_ms'])} | {policy} |"
        )

    lines += [
        "",
        "### Prefill-stage profile",
        "",
        "| Stage | Kernel | Records | Max workers | Projection ms | Prepare ms | Attention wall ms | Output ms | Conv ms | Head prep ms | Activation ms | Post ms | Pack worker ms | QK worker ms | Softmax worker ms | PV worker ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    pre_groups = aggregate(prefill, ("kind", "kernel"), PREFILL_FIELDS)
    pre_groups.sort(
        key=lambda item: sum(
            item[1][field] for field in
            ("projection_ms", "prepare_ms", "attention_wall_ms", "output_ms",
             "conv_ms", "head_prepare_ms", "activation_ms", "post_ms")
        ),
        reverse=True,
    )
    for (kind, kernel), totals, count, participants, _group in pre_groups[:35]:
        lines.append(
            f"| {kind} | {kernel} | {count} | {participants} | "
            + " | ".join(fmt(totals[field]) for field in PREFILL_FIELDS)
            + " |"
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="append", required=True, metavar="LABEL:PREFIX")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    report = [
        "# Native Q4 diagnostic profile",
        "",
        "Diagnostic-only measurements: one warmup, cleared profile buffers, one recorded exact forced-token pass.",
        "",
    ]
    for item in args.profile:
        if ":" not in item:
            parser.error(f"Invalid --profile value: {item!r}; expected LABEL:PREFIX")
        label, prefix = item.split(":", 1)
        if not label or not prefix:
            parser.error(f"Invalid --profile value: {item!r}; expected LABEL:PREFIX")
        report.extend(render(label, Path(prefix)))
        report.append("")

    report += [
        "## Interpretation cautions",
        "",
        "- Operation wall time is the matrix-operation wall duration. Executor dispatch, caller and wait fields are separate measurements; do not add them to matrix wall time.",
        "- Worker interval fields are summed elapsed times across workers. They are not wall time, CPU utilization, or a fraction of request duration.",
        "- Operation records and prefill-stage records are separate instrumentation views that can overlap; do not add their tables together.",
        "- Request-level prefill/decode timings provide top-level context. Profile data identifies candidate bottlenecks but does not predict an optimization's speedup.",
        "- This diagnostic measures NEW_1 internals only. It is not a stage-by-stage comparison with llama.cpp.",
        "- IQ4_NL decode / DOT4 percentages use sparse sampled worker intervals (one block in 4096 per worker); they estimate per-block segment balance, not request wall-time shares or total kernel time.",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(report), encoding="utf-8")
    print(f"PROFILE_SUMMARY={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
