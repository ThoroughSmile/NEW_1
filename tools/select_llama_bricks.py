#!/usr/bin/env python3
"""Select safe llama.cpp replacements from per-operation measurements."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

RULES: tuple[tuple[str, str], ...] = (
    ("f32_matmul.", "INFERENCE_CPU_BRICK_F32_MATMUL"),
    ("rms_norm_gated.", "INFERENCE_CPU_BRICK_RMS_NORM_GATED"),
    ("rms_norm.", "INFERENCE_CPU_BRICK_RMS_NORM"),
    ("l2_normalize.", "INFERENCE_CPU_BRICK_L2_NORMALIZE"),
    ("silu.", "INFERENCE_CPU_BRICK_SILU"),
    ("sigmoid.", "INFERENCE_CPU_BRICK_SIGMOID"),
    ("softplus.", "INFERENCE_CPU_BRICK_SOFTPLUS"),
    ("swiglu.", "INFERENCE_CPU_BRICK_SWIGLU"),
    ("softmax.", "INFERENCE_CPU_BRICK_SOFTMAX"),
    ("gated_delta_net.step", "INFERENCE_CPU_BRICK_GATED_DELTA_STEP"),
    ("gated_delta_net.prefill", "INFERENCE_CPU_BRICK_GATED_DELTA_PREFILL"),
    ("ssm_convolution.", "INFERENCE_CPU_BRICK_SSM_CONVOLUTION"),
    ("attention_dot4.", "INFERENCE_CPU_BRICK_ATTENTION_DOT4"),
    ("attention_dot.", "INFERENCE_CPU_BRICK_ATTENTION_DOT"),
    ("attention_weighted_accumulate4.", "INFERENCE_CPU_BRICK_ATTENTION_WEIGHTED_ACCUMULATE4"),
    ("attention_weighted_accumulate.", "INFERENCE_CPU_BRICK_ATTENTION_WEIGHTED_ACCUMULATE"),
    ("sampling.", "INFERENCE_CPU_BRICK_SAMPLING"),
)

EXPECTED_BATCHES = {"1", "32", "128"}


def classify(name: str) -> tuple[str, bool] | None:
    for operation, stem in (
        ("dequantize", "INFERENCE_CPU_BRICK_DEQUANTIZE"),
        ("linear_concat", "INFERENCE_CPU_BRICK_LINEAR_CONCAT"),
        ("linear", "INFERENCE_CPU_BRICK_LINEAR"),
    ):
        marker = f"{operation}.type_"
        if name.startswith(marker):
            type_id = name[len(marker):].split(".", 1)[0]
            if type_id.isdecimal():
                return f"{stem}_TYPE_{type_id}", operation != "dequantize"
    for prefix, variable in RULES:
        if name.startswith(prefix):
            return variable, False
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()

    text = args.input.read_text(encoding="utf-8", errors="replace")
    selected: dict[str, set[str]] = {}
    blocked: list[str] = []
    replacements: list[tuple[str, str]] = []
    batched_rows: dict[str, list[tuple[str, str, str]]] = {}
    seen_rows = 0

    for line in text.splitlines():
        if not line.startswith("BRICK name="):
            continue
        seen_rows += 1
        match = re.search(r"\bname=([^\s]+)", line)
        if not match:
            continue
        name = match.group(1)
        decision = "REPLACE" if "DECISION=REPLACE_WITH_LLAMA_CPP" in line else (
            "BLOCKED" if "DECISION=BLOCKED" in line
            or "STATUS=NUMERICAL_MISMATCH" in line
            or "STATUS=TIMING_BELOW_RESOLUTION" in line
            else "KEEP"
        )
        classification = classify(name)
        if classification is None:
            if decision == "REPLACE":
                blocked.append(f"{name}: no per-brick selector mapping")
            continue
        variable, batched = classification
        if batched:
            batch_match = re.search(r"\.batch_(\d+)(?:\.|$)", name)
            if batch_match is None:
                blocked.append(f"{name}: missing batch-size measurement")
                continue
            batched_rows.setdefault(variable, []).append(
                (batch_match.group(1), decision, name)
            )
            continue
        if decision == "REPLACE":
            selected.setdefault(variable, set()).add(name)
            replacements.append((name, variable))
        elif decision == "BLOCKED":
            blocked.append(name)

    for variable, rows in batched_rows.items():
        by_batch: dict[str, tuple[str, str]] = {}
        duplicate_batches: set[str] = set()
        for batch, decision, name in rows:
            if batch in by_batch:
                duplicate_batches.add(batch)
            by_batch[batch] = (decision, name)
        observed = set(by_batch)
        valid = (
            observed == EXPECTED_BATCHES
            and not duplicate_batches
            and all(decision in {"KEEP", "REPLACE"} for decision, _ in by_batch.values())
        )
        if not valid:
            reason = "incomplete or blocked batch measurements"
            if duplicate_batches:
                reason += f"; duplicate batches {','.join(sorted(duplicate_batches))}"
            blocked.append(f"{variable}: retained native ({reason})")
            continue
        for batch in ("1", "32", "128"):
            decision, name = by_batch[batch]
            value = "llama" if decision == "REPLACE" else "native"
            env_name = f"{variable}_BATCH_GE_{batch}"
            selected[env_name] = {value}
            if decision == "REPLACE":
                replacements.append((name, env_name))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Generated per-GGML-type and per-batch from measured A/B results.",
        "# Linear routing uses explicit native/llama overrides at >=1, >=32, and >=128.",
    ]
    for variable in sorted(selected):
        value = next(iter(selected[variable]))
        lines.append(f"export {variable}={value}")
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"BRICK_ROWS_MEASURED={seen_rows}")
    print(f"BRICK_FAMILIES_REPLACED={len(selected)}")
    print(f"BRICK_REPLACEMENT_ROWS={len(replacements)}")
    for variable in sorted(selected):
        value = next(iter(selected[variable]))
        print(f"SELECT {variable}={value}")
    print(f"BRICK_ROWS_BLOCKED={len(blocked)}")
    for name in blocked:
        print(f"RETAIN_NATIVE {name}")
    print(f"MIXED_ENV_FILE={args.output}")
    if seen_rows == 0:
        raise SystemExit("No BRICK benchmark rows were found.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Brick selector failed: {error}", file=sys.stderr)
        raise SystemExit(1)
