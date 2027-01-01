"""Verify deterministic instruction following through the frozen Workspace adapter."""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import httpx


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def deterministic_chat(client: httpx.Client, model_id: str) -> tuple[str, dict[str, Any]]:
    payload = {
        "model": model_id,
        "messages": [{
            "role": "user",
            "content": "What is 2 + 2? Reply with only the number.",
        }],
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "max_output_tokens": 8,
        "thinking_mode": "off",
    }
    answer_parts: list[str] = []
    metrics: dict[str, Any] = {}
    errors: list[str] = []
    timeout = httpx.Timeout(connect=20, read=300, write=60, pool=20)
    with client.stream("POST", "/api/chat/stream", json=payload, timeout=timeout) as response:
        if response.is_error:
            raise RuntimeError(f"Workspace deterministic chat failed: HTTP {response.status_code}: {response.text[:2000]}")
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            encoded = line.partition(":")[2].strip()
            if not encoded or encoded == "[DONE]":
                continue
            try:
                event = json.loads(encoded)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") in {"delta", "replace"} and isinstance(event.get("content"), str):
                if event["type"] == "replace":
                    answer_parts = [event["content"]]
                else:
                    answer_parts.append(event["content"])
            elif event.get("type") == "error":
                errors.append(str(event.get("message") or "Workspace reported an inference error."))
            elif event.get("type") == "metrics" and isinstance(event.get("metrics"), dict):
                metrics = event["metrics"]
            elif event.get("type") == "done" and event.get("error"):
                errors.append(str(event["error"]))

    answer = "".join(answer_parts).strip()
    require(not errors, "Workspace returned an error: " + " | ".join(errors))
    require(metrics.get("runtime_api") == "workspace_runtime_v1",
            f"Wrong runtime adapter: {metrics.get('runtime_api')!r}")
    normalized = re.sub(r"[\s.!]+", "", answer)
    require(normalized == "4",
            f"The model did not follow the simple arithmetic instruction. Expected '4', received {answer!r}")
    print("DETERMINISTIC WORKSPACE ANSWER: " + answer, flush=True)
    return answer, metrics


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the frozen Workspace product acceptance with a deterministic arithmetic instruction."
    )
    parser.add_argument("--workspace-helper", type=Path, required=True)
    args, forwarded = parser.parse_known_args()
    helper_path = args.workspace_helper.resolve(strict=True)
    spec = importlib.util.spec_from_file_location("frozen_workspace_acceptance", helper_path)
    require(spec is not None and spec.loader is not None, "Could not load the frozen Workspace acceptance helper.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    acceptance_args = module.build_parser().parse_args(forwarded)
    require(not acceptance_args.ui, "This deterministic backend check must not launch another desktop window.")
    module.stream_workspace_chat = deterministic_chat
    module.run_acceptance(acceptance_args)
    print("WORKSPACE INSTRUCTION FOLLOWING: PASSED", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"WORKSPACE INSTRUCTION FOLLOWING: FAILED: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
