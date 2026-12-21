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

def stream_request(
    port: int, payload: dict[str, Any], timeout: float
) -> tuple[int, dict[str, Any], float | None, float]:
    """Read an OpenAI-compatible SSE response and measure TTFT and total time."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = json.dumps({**payload, "stream": True}).encode("utf-8")
    started = time.monotonic()
    try:
        connection.request(
            "POST", "/v1/chat/completions", body=body,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        status = response.status
        if status != 200:
            raw = response.read()
            try:
                result = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                result = {"error": raw.decode("utf-8", errors="replace")}
            return status, result, None, time.monotonic() - started

        content_parts: list[str] = []
        usage: dict[str, Any] = {}
        finish_reason: str | None = None
        first_token_seconds: float | None = None
        while True:
            line = response.readline()
            if not line:
                break
            if not line.startswith(b"data:"):
                continue
            record = line[5:].strip()
            if not record:
                continue
            if record == b"[DONE]":
                break
            try:
                event = json.loads(record.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as error:
                raise RuntimeError("The streaming endpoint emitted invalid SSE JSON.") from error
            if "error" in event:
                raise RuntimeError(f"The streaming endpoint returned an error: {event['error']}")
            choices = event.get("choices", [])
            if choices:
                choice = choices[0]
                delta = choice.get("delta", {})
                piece = delta.get("content")
                if isinstance(piece, str) and piece:
                    if first_token_seconds is None:
                        first_token_seconds = time.monotonic() - started
                    content_parts.append(piece)
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]

        elapsed = time.monotonic() - started
        return status, {
            "content": "".join(content_parts),
            "usage": usage,
            "finish_reason": finish_reason,
        }, first_token_seconds, elapsed
    finally:
        connection.close()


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
    server_group = parser.add_mutually_exclusive_group(required=True)
    server_group.add_argument("--server-executable", type=pathlib.Path)
    server_group.add_argument("--server-script", type=pathlib.Path)
    parser.add_argument("--python-executable", type=pathlib.Path, default=pathlib.Path(sys.executable))
    parser.add_argument("--daemon-executable", required=True, type=pathlib.Path)
    parser.add_argument("--model-path", required=True, type=pathlib.Path)
    parser.add_argument("--context-length", type=int, default=10240)
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument("--generation-timeout", type=float, default=300.0)
    args = parser.parse_args()

    if args.server_executable is not None:
        server = args.server_executable.resolve(strict=True)
        if not server.is_file():
            raise SystemExit("Select an existing server executable.")
        server_command = [str(server)]
        server_working_directory = server.parent
    else:
        server_script = args.server_script.resolve(strict=True)
        python_executable = args.python_executable.resolve(strict=True)
        if not server_script.is_file() or not python_executable.is_file():
            raise SystemExit("Select an existing server script and Python executable.")
        server_command = [str(python_executable), str(server_script)]
        server_working_directory = server_script.parent

    daemon = args.daemon_executable.resolve(strict=True)
    model = args.model_path.resolve(strict=True)
    if not daemon.is_file() or not model.is_file():
        raise SystemExit("Select an existing daemon and GGUF model file.")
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
            command = server_command + [
                "--daemon", str(daemon), "--model", str(model),
                "--model-id", "qwen3.5-0.8b-acceptance", "--host", "127.0.0.1",
                "--port", str(port), "--max-context", str(args.context_length),
            ]
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            process = subprocess.Popen(
                command, cwd=str(server_working_directory), stdin=subprocess.DEVNULL,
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

                print("Model loaded. Exercising greedy and top-k/top-p sampled HTTP generation...")
                cases = (
                    ("greedy", {
                        "model": "qwen3.5-0.8b-acceptance",
                        "messages": [{"role": "user", "content": "Reply with exactly the single word HELLO."}],
                        "max_tokens": 8, "temperature": 0.0, "top_p": 1.0, "top_k": 10, "seed": 123,
                    }, True),
                    ("top_k_40", {
                        "model": "qwen3.5-0.8b-acceptance",
                        "messages": [{"role": "user", "content": "Reply with a short greeting."}],
                        "max_tokens": 8, "temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": 456,
                    }, False),
                )
                for label, payload, require_hello in cases:
                    generation_started = time.monotonic()
                    status, result = request(
                        port, "POST", "/v1/chat/completions", payload,
                        timeout=args.generation_timeout,
                    )
                    generation_seconds = time.monotonic() - generation_started
                    if status != 200:
                        raise RuntimeError(f"{label} HTTP generation returned {status}: {result}")
                    choices = result.get("choices")
                    content = choices[0].get("message", {}).get("content") if choices else None
                    usage = result.get("usage", {})
                    if not isinstance(content, str) or not content.strip():
                        raise RuntimeError(f"{label} generation returned empty text: {result}")
                    if require_hello and "hello" not in content.casefold():
                        raise RuntimeError(
                            "Greedy model response failed the basic quality check. "
                            f"Expected HELLO, received: {content!r}"
                        )
                    if not isinstance(usage.get("prompt_tokens"), int) or usage["prompt_tokens"] < 1:
                        raise RuntimeError(f"{label} response has invalid prompt-token usage: {usage}")
                    if not isinstance(usage.get("completion_tokens"), int) or usage["completion_tokens"] < 1:
                        raise RuntimeError(f"{label} response has invalid completion-token usage: {usage}")
                    tokens_per_second = usage["completion_tokens"] / generation_seconds if generation_seconds > 0 else 0.0
                    print(
                        f"HTTP_{label.upper()}_SECONDS={generation_seconds:.3f}; "
                        f"END_TO_END_TOKENS_PER_SECOND={tokens_per_second:.3f}; "
                        f"PROMPT_TOKENS={usage['prompt_tokens']}; "
                        f"COMPLETION_TOKENS={usage['completion_tokens']}; "
                        f"RESPONSE={content.strip()}"
                    )

                print("Non-streaming greedy and sampled HTTP generation passed.")
                print("Exercising the real sampled SSE streaming path...")
                stream_payload = {
                    "model": "qwen3.5-0.8b-acceptance",
                    "messages": [{"role": "user", "content": "Reply with a short greeting."}],
                    "max_tokens": 8, "temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": 789,
                }
                status, streamed, ttft_seconds, stream_total_seconds = stream_request(
                    port, stream_payload, timeout=args.generation_timeout
                )
                if status != 200:
                    raise RuntimeError(f"Sampled SSE generation returned HTTP {status}: {streamed}")
                streamed_content = streamed.get("content")
                stream_usage = streamed.get("usage", {})
                if not isinstance(streamed_content, str) or not streamed_content.strip():
                    raise RuntimeError(f"Sampled SSE generation returned empty text: {streamed}")
                if ttft_seconds is None:
                    raise RuntimeError("Sampled SSE generation produced no content chunk.")
                if not isinstance(stream_usage.get("prompt_tokens"), int) or stream_usage["prompt_tokens"] < 1:
                    raise RuntimeError(f"Sampled SSE response has invalid prompt-token usage: {stream_usage}")
                if not isinstance(stream_usage.get("completion_tokens"), int) or stream_usage["completion_tokens"] < 1:
                    raise RuntimeError(f"Sampled SSE response has invalid completion-token usage: {stream_usage}")
                stream_rate = (
                    stream_usage["completion_tokens"] / stream_total_seconds
                    if stream_total_seconds > 0 else 0.0
                )
                print(
                    f"HTTP_STREAM_TTFT_SECONDS={ttft_seconds:.3f}; "
                    f"HTTP_STREAM_TOTAL_SECONDS={stream_total_seconds:.3f}; "
                    f"END_TO_END_TOKENS_PER_SECOND={stream_rate:.3f}; "
                    f"PROMPT_TOKENS={stream_usage['prompt_tokens']}; "
                    f"COMPLETION_TOKENS={stream_usage['completion_tokens']}; "
                    f"RESPONSE={streamed_content.strip()}"
                )

                print("REAL QWEN MODEL LOAD + GREEDY/SAMPLED HTTP + SAMPLED SSE: PASSED")
                print(f"Model: {model.name}")
                print(f"Load: {load_seconds:.1f}s")
                return 0
            finally:
                stop_tree(process)


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except Exception as error:
        print(f"Real-model acceptance failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
