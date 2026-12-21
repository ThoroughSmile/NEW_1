from __future__ import annotations

import argparse
import http.client
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def request(port: int, method: str, path: str, payload: dict[str, Any] | None, timeout: float):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if body is not None else {}
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        raw, status = response.read(), response.status
    finally:
        connection.close()
    try:
        return status, json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise RuntimeError(f"Invalid JSON from {method} {path}.") from error


def stop_tree(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=12)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def run() -> int:
    parser = argparse.ArgumentParser(description="Load the selected Qwen3.5 GGUF and generate a real response.")
    parser.add_argument("--server-executable", required=True, type=pathlib.Path)
    parser.add_argument("--daemon-executable", required=True, type=pathlib.Path)
    parser.add_argument("--model-path", required=True, type=pathlib.Path)
    parser.add_argument("--context-length", type=int, default=10240)
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument("--generation-timeout", type=float, default=300.0)
    args = parser.parse_args()

    server = args.server_executable.resolve(strict=True)
    daemon = args.daemon_executable.resolve(strict=True)
    model = args.model_path.resolve(strict=True)
    if not server.is_file() or not daemon.is_file() or not model.is_file():
        raise SystemExit("Select existing server, daemon, and GGUF files.")
    if model.suffix.casefold() != ".gguf" or model.stat().st_size < 50 * 1024 * 1024:
        raise SystemExit("Select the complete Qwen3.5 0.8B GGUF file, not a folder or partial download.")
    with model.open("rb") as source:
        if source.read(4) != b"GGUF":
            raise SystemExit("The selected file does not have a GGUF signature.")
    if not 256 <= args.context_length <= 32768:
        raise SystemExit("Context length must be between 256 and 32768.")
    if not 30 <= args.startup_timeout <= 1800:
        raise SystemExit("Startup timeout must be between 30 and 1800 seconds.")
    if not 15 <= args.generation_timeout <= 900:
        raise SystemExit("Generation timeout must be between 15 and 900 seconds.")

    port = free_port()
    with tempfile.TemporaryDirectory(prefix="qwen35-model-acceptance-") as temporary:
        log_path = pathlib.Path(temporary) / "runtime.log"
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            command = [
                str(server), "--daemon", str(daemon), "--model", str(model),
                "--model-id", "qwen3.5-0.8b-acceptance", "--host", "127.0.0.1",
                "--port", str(port), "--max-context", str(args.context_length),
            ]
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            process = subprocess.Popen(
                command, cwd=str(server.parent), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, shell=False,
                creationflags=flags, start_new_session=(os.name != "nt"),
            )
            try:
                print(f"Loading selected model with {args.context_length:,}-token context...")
                started = time.monotonic()
                deadline = started + args.startup_timeout
                healthy = False
                while time.monotonic() < deadline and process.poll() is None:
                    try:
                        status, body = request(port, "GET", "/health", None, timeout=5)
                        if status == 200 and body.get("status") == "ok":
                            healthy = True
                            break
                    except (OSError, http.client.HTTPException, RuntimeError):
                        pass
                    time.sleep(0.5)
                load_seconds = time.monotonic() - started
                if not healthy:
                    log.flush()
                    details = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
                    raise RuntimeError(
                        f"Real model did not become ready (exit={process.poll()}).\nRecent runtime log:\n{details}"
                    )

                status, inventory = request(port, "GET", "/v1/models", None, timeout=10)
                if status != 200 or not any(
                    item.get("id") == "qwen3.5-0.8b-acceptance"
                    for item in inventory.get("data", [])
                ):
                    raise RuntimeError(f"Loaded model was not in the runtime inventory: {inventory}")

                print("Model loaded. Sending one real generation request...")
                generation_started = time.monotonic()
                status, result = request(port, "POST", "/v1/chat/completions", {
                    "model": "qwen3.5-0.8b-acceptance",
                    "messages": [{"role": "user", "content": "Reply with exactly the single word HELLO."}],
                    "max_tokens": 8, "temperature": 0.0, "top_p": 1.0, "top_k": 10, "seed": 123,
                }, timeout=args.generation_timeout)
                generation_seconds = time.monotonic() - generation_started
                if status != 200:
                    raise RuntimeError(f"Real generation returned HTTP {status}: {result}")
                choices = result.get("choices")
                content = choices[0].get("message", {}).get("content") if choices else None
                usage = result.get("usage", {})
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError(f"Real model returned empty text: {result}")
                if "hello" not in content.casefold():
                    raise RuntimeError(
                        "Real model loaded but failed the basic response-quality check. "
                        f"Expected HELLO in the response, received: {content!r}"
                    )
                if not isinstance(usage.get("prompt_tokens"), int) or usage["prompt_tokens"] < 1:
                    raise RuntimeError(f"Missing valid prompt-token usage: {usage}")
                if not isinstance(usage.get("completion_tokens"), int) or usage["completion_tokens"] < 1:
                    raise RuntimeError(f"Missing valid generated-token usage: {usage}")

                print("REAL QWEN MODEL LOAD + GENERATION: PASSED")
                print(f"Model: {model.name}")
                print(f"Load: {load_seconds:.1f}s; generation: {generation_seconds:.1f}s")
                print(f"Tokens: {usage['prompt_tokens']} prompt, {usage['completion_tokens']} generated")
                print(f"Response: {content.strip()}")
                return 0
            finally:
                stop_tree(process)


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except Exception as error:
        print(f"Real-model acceptance failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
