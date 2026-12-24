#!/usr/bin/env python3
"""Select only replacements that beat native at every measured batch size."""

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
BATCHED_TYPE_PREFIXES = (
    "INFERENCE_CPU_BRICK_LINEAR_TYPE_",
    "INFERENCE_CPU_BRICK_LINEAR_CONCAT_TYPE_",
)


def classify(name: str) -> str | None:
    for operation, stem in (
        ("dequantize", "INFERENCE_CPU_BRICK_DEQUANTIZE"),
        ("linear_concat", "INFERENCE_CPU_BRICK_LINEAR_CONCAT"),
        ("linear", "INFERENCE_CPU_BRICK_LINEAR"),
    ):
        marker = f"{operation}.type_"
        if name.startswith(marker):
            type_id = name[len(marker):].split(".", 1)[0]
            if type_id.isdecimal():
                return f"{stem}_TYPE_{type_id}"
    for prefix, variable in RULES:
        if name.startswith(prefix):
            return variable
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
        match = re.search(r"\\bname=([^\\s]+)", line)
        if not match:
            continue
        name = match.group(1)
        decision = "REPLACE" if "DECISION=REPLACE_WITH_LLAMA_CPP" in line else (
            "BLOCKED" if "DECISION=BLOCKED" in line or "STATUS=NUMERICAL_MISMATCH" in line
            else "KEEP"
        )
        variable = classify(name)
        if variable is None:
            if decision == "REPLACE":
                blocked.append(f"{name}: no per-brick selector mapping")
            continue

        if variable.startswith(BATCHED_TYPE_PREFIXES):
            batch_match = re.search(r"\\.batch_(\\d+)(?:\\.|$)", name)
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
        all_replace = (
            observed == EXPECTED_BATCHES
            and not duplicate_batches
            and all(decision == "REPLACE" for decision, _ in by_batch.values())
        )
        if all_replace:
            selected[variable] = {name for _, name in by_batch.values()}
            replacements.extend((name, variable) for _, name in by_batch.values())
        else:
            kept = sorted(
                name for decision, name in by_batch.values() if decision != "REPLACE"
            )
            reason = (
                "not all required batch sizes were measured"
                if observed != EXPECTED_BATCHES
                else "native wins or ties at at least one batch size"
            )
            if duplicate_batches:
                reason += f"; duplicate batch rows: {','.join(sorted(duplicate_batches))}"
            blocked.append(f"{variable}: retained native ({reason})")
            blocked.extend(f"  {name}" for name in kept)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Auto-generated from function-level A/B results using the 90% rule.",
        "# Type-wide linear replacement requires wins at batch sizes 1, 32, and 128.",
        "# A win at only larger batches cannot override a native win in decode-sized batches.",
    ]
    for variable in sorted(selected):
        lines.append(f"export {variable}=llama")
    args.output.write_text("\\n".join(lines) + "\\n", encoding="utf-8")

    print(f"BRICK_ROWS_MEASURED={seen_rows}")
    print(f"BRICK_FAMILIES_REPLACED={len(selected)}")
    print(f"BRICK_REPLACEMENT_ROWS={len(replacements)}")
    for variable in sorted(selected):
        print(f"SELECT {variable}=llama FROM={';'.join(sorted(selected[variable]))}")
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
