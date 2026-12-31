from __future__ import annotations

import argparse
import http.client
import hashlib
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


def workspace_stream_request(
    port: int, payload: dict[str, Any], timeout: float
) -> tuple[int, dict[str, Any], float | None, float]:
    """Read Workspace Runtime SSE events and measure first visible text."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = json.dumps({**payload, "stream": True}).encode("utf-8")
    started = time.monotonic()
    try:
        connection.request(
            "POST", "/workspace/v1/infer", body=body,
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
        first_text_seconds: float | None = None
        while True:
            line = response.readline()
            if not line:
                break
            if not line.startswith(b"data:"):
                continue
            record = line[5:].strip()
            if not record:
                continue
            try:
                event = json.loads(record.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as error:
                raise RuntimeError("The Workspace stream emitted invalid SSE JSON.") from error
            event_type = event.get("type")
            if event_type == "error":
                raise RuntimeError(f"The Workspace stream returned an error: {event.get('message')}")
            if event_type == "text_delta":
                piece = event.get("content")
                if isinstance(piece, str) and piece:
                    if first_text_seconds is None:
                        first_text_seconds = time.monotonic() - started
                    content_parts.append(piece)
            elif event_type == "usage":
                usage = event
            elif event_type == "finished":
                finish_reason = event.get("finish_reason")
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
        elapsed = time.monotonic() - started
        return status, {
            "content": "".join(content_parts),
            "usage": usage,
            "finish_reason": finish_reason,
        }, first_text_seconds, elapsed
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
    # Windows PowerShell runners can inherit a legacy code page such as cp1252.
    # Model output is UTF-8 and may contain emoji or other non-ASCII text.
    # Keep the acceptance harness from failing while merely printing a response.
    for output_stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(output_stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="backslashreplace")
            except (OSError, ValueError):
                pass

    parser = argparse.ArgumentParser(description="Validate real Qwen3.5 sampled chat through OpenAI and Workspace APIs.")
    server_group = parser.add_mutually_exclusive_group(required=True)
    server_group.add_argument("--server-executable", type=pathlib.Path)
    server_group.add_argument("--server-script", type=pathlib.Path)
    parser.add_argument("--python-executable", type=pathlib.Path, default=pathlib.Path(sys.executable))
    parser.add_argument("--daemon-executable", required=True, type=pathlib.Path)
    parser.add_argument("--model-path", required=True, type=pathlib.Path)
    parser.add_argument("--native-q4-model-dir", type=pathlib.Path)
    parser.add_argument("--native-q4-weights", type=pathlib.Path)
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
    native_model_dir = (
        args.native_q4_model_dir.resolve(strict=True)
        if args.native_q4_model_dir is not None else None
    )
    native_weights = (
        args.native_q4_weights.resolve(strict=True)
        if args.native_q4_weights is not None
        else (native_model_dir / "model.q35h" if native_model_dir is not None else None)
    )
    if not daemon.is_file() or not model.is_file():
        raise SystemExit("Select an existing daemon and GGUF model file.")
    if (native_model_dir is None) != (native_weights is None):
        raise SystemExit("--native-q4-model-dir and --native-q4-weights must be supplied together.")
    if native_model_dir is not None:
        if not native_model_dir.is_dir() or not native_weights.is_file():
            raise SystemExit("Select a complete native-Q4 model folder and model.q35h file.")
        digest = hashlib.sha256()
        with native_weights.open("rb") as source:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        expected_native = "6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a"
        if digest.hexdigest() != expected_native:
            raise SystemExit(f"Native Q4 model checksum mismatch: {digest.hexdigest()}")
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
            if native_model_dir is not None:
                command.extend([
                    "--native-q4-model-dir", str(native_model_dir),
                    "--native-q4-weights", str(native_weights),
                    "--threads", "4",
                ])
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

                mode = "native_q4" if native_model_dir is not None else "llama_cpp"
                expected_backend = "new1-native-q4-cpu" if native_model_dir is not None else "new1-llama.cpp-cpu"
                status, workspace_health = request(port, "GET", "/workspace/v1/health", None, timeout=10)
                if status != 200 or workspace_health.get("runtime_mode") != expected_backend:
                    raise RuntimeError(f"{mode} backend selection was not confirmed: {status} {workspace_health}")
                if workspace_health.get("max_context_tokens") != args.context_length:
                    raise RuntimeError(f"Workspace health reported the wrong context size: {workspace_health}")
                status, capabilities = request(port, "GET", "/workspace/v1/capabilities", None, timeout=10)
                if status != 200 or "chat" not in capabilities.get("tasks", []):
                    raise RuntimeError(f"Workspace chat capability discovery failed: {capabilities}")
                if "max_output_tokens" not in capabilities.get("chat_options", []):
                    raise RuntimeError(f"Workspace did not advertise max_output_tokens: {capabilities}")
                if native_model_dir is not None and "presence_penalty" not in capabilities.get("chat_options", []):
                    raise RuntimeError(f"Native Q4 did not advertise presence_penalty: {capabilities}")
                status, inventory = request(port, "GET", "/workspace/v1/models", None, timeout=10)
                listed = inventory.get("models", [])
                if status != 200 or not listed or listed[0].get("max_context_length") != args.context_length:
                    raise RuntimeError(f"Workspace model inventory/context is incorrect: {inventory}")

                print(f"Loaded real Qwen3.5 model via {mode}. Testing sampled OpenAI and Workspace chat...")
                openai_cases = (
                    ("OPENAI_DEFAULT_SAMPLED", {
                        "model": "qwen3.5-0.8b-acceptance",
                        "messages": [{"role": "user", "content": "Reply with a short friendly greeting."}],
                        "max_tokens": 512, "seed": 456,
                    }),
                    ("OPENAI_QWEN_RECOMMENDED_SAMPLED", {
                        "model": "qwen3.5-0.8b-acceptance",
                        "messages": [{"role": "user", "content": "Explain in a few sentences why a computer needs memory."}],
                        "max_tokens": 512, "temperature": 1.0, "top_p": 1.0,
                        "top_k": 20, "repeat_penalty": 1.0, "seed": 789,
                    }),
                    ("OPENAI_CONTEXT_CLAMP", {
                        "model": "qwen3.5-0.8b-acceptance",
                        "messages": [{"role": "user", "content": "Say hello in one sentence."}],
                        "max_tokens": 32768, "seed": 987,
                    }),
                )
                for label, payload in openai_cases:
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
                        raise RuntimeError(f"{label} returned empty assistant text: {result}")
                    if not isinstance(usage.get("prompt_tokens"), int) or usage["prompt_tokens"] < 1:
                        raise RuntimeError(f"{label} has invalid prompt usage: {usage}")
                    if not isinstance(usage.get("completion_tokens"), int) or usage["completion_tokens"] < 1:
                        raise RuntimeError(f"{label} has invalid completion usage: {usage}")
                    rate = usage["completion_tokens"] / generation_seconds if generation_seconds > 0 else 0.0
                    print(f"{label}_SECONDS={generation_seconds:.3f}; TOKENS_PER_SECOND={rate:.3f}; "
                          f"PROMPT_TOKENS={usage['prompt_tokens']}; COMPLETION_TOKENS={usage['completion_tokens']}; "
                          f"RESPONSE={content.strip()}")

                workspace_default = {
                    "task": "chat",
                    "model": "qwen3.5-0.8b-acceptance",
                    "input": {"messages": [{"role": "user", "content": "Explain RAM in one short sentence."}]},
                    "parameters": {"seed": 111},
                    "stream": False,
                }
                started = time.monotonic()
                status, result = request(port, "POST", "/workspace/v1/infer", workspace_default,
                                         timeout=args.generation_timeout)
                elapsed = time.monotonic() - started
                content = result.get("output", {}).get("text") if isinstance(result, dict) else None
                usage = result.get("usage", {}) if isinstance(result, dict) else {}
                if status != 200 or not isinstance(content, str) or not content.strip():
                    raise RuntimeError(f"Workspace non-streaming sampled chat failed: {status} {result}")
                if not isinstance(usage.get("completion_tokens"), int) or usage["completion_tokens"] < 1:
                    raise RuntimeError(f"Workspace non-streaming usage is invalid: {usage}")
                print(f"WORKSPACE_DEFAULT_SECONDS={elapsed:.3f}; PROMPT_TOKENS={usage.get('prompt_tokens')}; "
                      f"COMPLETION_TOKENS={usage['completion_tokens']}; RESPONSE={content.strip()}")

                stream_payload = {
                    "task": "chat", "model": "qwen3.5-0.8b-acceptance",
                    "input": {"messages": [{"role": "user", "content": "Explain how a computer executes a program in clear, practical terms."}]},
                    "parameters": {"max_output_tokens": 1024, "temperature": 1.0, "top_p": 1.0,
                                   "top_k": 20, "repeat_penalty": 1.0, "seed": 222},
                }
                status, streamed, ttft, total = workspace_stream_request(
                    port, stream_payload, timeout=args.generation_timeout
                )
                streamed_content = streamed.get("content")
                stream_usage = streamed.get("usage", {})
                if status != 200 or not isinstance(streamed_content, str) or not streamed_content.strip():
                    raise RuntimeError(f"Workspace sampled SSE returned empty text: {status} {streamed}")
                if ttft is None:
                    raise RuntimeError("Workspace sampled SSE produced no text_delta event.")
                if not isinstance(stream_usage.get("completion_tokens"), int) or stream_usage["completion_tokens"] < 1:
                    raise RuntimeError(f"Workspace sampled SSE usage is invalid: {stream_usage}")
                print(f"WORKSPACE_STREAM_TTFT_SECONDS={ttft:.3f}; TOTAL_SECONDS={total:.3f}; "
                      f"PROMPT_TOKENS={stream_usage.get('prompt_tokens')}; "
                      f"COMPLETION_TOKENS={stream_usage['completion_tokens']}; RESPONSE={streamed_content.strip()}")

                followup = {
                    "task": "chat", "model": "qwen3.5-0.8b-acceptance",
                    "input": {"messages": [
                        {"role": "user", "content": "Explain RAM in one short sentence."},
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": "Now explain how RAM differs from storage."},
                    ]},
                    "parameters": {"max_output_tokens": 512, "seed": 333}, "stream": False,
                }
                status, followup_result = request(port, "POST", "/workspace/v1/infer", followup,
                                                  timeout=args.generation_timeout)
                followup_text = followup_result.get("output", {}).get("text") if isinstance(followup_result, dict) else None
                if status != 200 or not isinstance(followup_text, str) or not followup_text.strip():
                    raise RuntimeError(f"Sequential multi-turn Workspace chat failed: {status} {followup_result}")
                # A long-running chat must discard old, complete turns rather
                # than fail when its history exceeds the active model context.
                oversized_history = "archived-reference " * 12000
                trim_payload = {
                    "task": "chat",
                    "model": "qwen3.5-0.8b-acceptance",
                    "input": {"messages": [
                        {"role": "system", "content": "For arithmetic, answer only with the final digit."},
                        {"role": "user", "content": oversized_history},
                        {"role": "assistant", "content": "The older discussion has ended."},
                        {"role": "user", "content": "What is 2 plus 2? Answer with one digit."},
                    ]},
                    "parameters": {
                        "max_output_tokens": 64,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": 20,
                        "seed": 444,
                    },
                    "stream": False,
                }
                status, trim_result = request(
                    port, "POST", "/workspace/v1/infer", trim_payload,
                    timeout=args.generation_timeout,
                )
                trim_text = (
                    trim_result.get("output", {}).get("text")
                    if isinstance(trim_result, dict) else None
                )
                if status != 200 or not isinstance(trim_text, str) or not trim_text.strip():
                    raise RuntimeError(
                        f"Context-overflow history trimming failed: {status} {trim_result}"
                    )
                trim_usage = (
                    trim_result.get("usage", {})
                    if isinstance(trim_result, dict) else {}
                )
                trimmed_prompt_tokens = trim_usage.get("prompt_tokens")
                if (
                    isinstance(trimmed_prompt_tokens, bool)
                    or not isinstance(trimmed_prompt_tokens, int)
                    or not 1 <= trimmed_prompt_tokens < 256
                ):
                    raise RuntimeError(
                        "Old conversation turns were not removed from the actual model prompt: "
                        f"usage={trim_usage!r}; output={trim_text!r}"
                    )
                print(
                    f"CONTEXT_HISTORY_TRIM_PROMPT_TOKENS={trimmed_prompt_tokens}; "
                    f"RESPONSE={trim_text.strip()}"
                )

                status, health_after = request(port, "GET", "/workspace/v1/health", None, timeout=10)
                if status != 200 or health_after.get("status") != "ok":
                    raise RuntimeError(f"Runtime was not healthy after sequential chat requests: {health_after}")
                print(f"REAL QWEN3.5 {mode.upper()} OPENAI + WORKSPACE SAMPLED CHAT: PASSED")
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
