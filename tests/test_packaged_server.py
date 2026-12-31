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


def request(port: int, method: str, path: str, payload: dict[str, Any] | None = None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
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
        process.wait(timeout=8)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def run() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the packaged server and its child daemon.")
    parser.add_argument("--server-executable", required=True, type=pathlib.Path)
    parser.add_argument("--daemon-executable", required=True, type=pathlib.Path)
    parser.add_argument("--startup-timeout", type=float, default=30.0)
    parser.add_argument("--python-server", action="store_true")
    args = parser.parse_args()

    server = args.server_executable.resolve(strict=True)
    daemon = args.daemon_executable.resolve(strict=True)
    if not server.is_file() or not daemon.is_file():
        raise SystemExit("Packaged server and fake daemon must be files.")
    if not 5 <= args.startup_timeout <= 120:
        raise SystemExit("startup-timeout must be between 5 and 120 seconds.")

    port = free_port()
    with tempfile.TemporaryDirectory(prefix="inference-package-smoke-") as temporary:
        root = pathlib.Path(temporary)
        model = root / "placeholder.gguf"
        model.write_bytes(b"GGUF process smoke fixture")
        native_assets = root / "native-q4-assets"
        native_assets.mkdir()
        native_weights = native_assets / "model.q35h"
        native_weights.write_bytes(b"Native Q4 smoke fixture")
        log_path = root / "server.log"
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            command = ([sys.executable, str(server)] if args.python_server else [str(server)]) + [
                "--daemon", str(daemon), "--model", str(model),
                "--model-id", "qwen3.5-0.8b-smoke-test",
                "--host", "127.0.0.1", "--port", str(port), "--max-context", "4096",
                "--native-q4-model-dir", str(native_assets),
                "--native-q4-weights", str(native_weights),
            ]
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            process = subprocess.Popen(
                command, cwd=str(server.parent), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, shell=False,
                creationflags=flags, start_new_session=(os.name != "nt"),
            )
            try:
                ready = False
                deadline = time.monotonic() + args.startup_timeout
                while time.monotonic() < deadline and process.poll() is None:
                    try:
                        status, health = request(port, "GET", "/health")
                        if status == 200 and health.get("status") == "ok":
                            ready = True
                            break
                    except (OSError, http.client.HTTPException, RuntimeError):
                        pass
                    time.sleep(0.25)
                if not ready:
                    log.flush()
                    details = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                    raise RuntimeError(
                        f"Packaged server did not become healthy (exit={process.poll()}).\n{details}"
                    )

                status, inventory = request(port, "GET", "/v1/models")
                if status != 200 or not any(
                    item.get("id") == "qwen3.5-0.8b-smoke-test"
                    for item in inventory.get("data", [])
                ):
                    raise RuntimeError(f"Unexpected packaged model inventory: {inventory}")

                status, result = request(port, "POST", "/v1/chat/completions", {
                    "model": "qwen3.5-0.8b-smoke-test",
                    "messages": [{"role": "user", "content": "Run the packaged process smoke test."}],
                    "max_tokens": 8, "temperature": 0.0, "top_p": 1.0, "top_k": 1, "seed": 123,
                })
                if status != 200:
                    raise RuntimeError(f"Packaged chat endpoint returned HTTP {status}: {result}")
                choices = result.get("choices")
                content = choices[0].get("message", {}).get("content") if choices else None
                usage = result.get("usage", {})
                if content != "Packaged runtime smoke test":
                    raise RuntimeError(f"Unexpected fake-daemon completion: {content!r}")
                if usage.get("prompt_tokens") != 7 or usage.get("completion_tokens") != 5:
                    raise RuntimeError(f"Invalid fake-daemon token usage: {usage}")
                print("Packaged server + child process handshake + health + inventory + chat: PASSED")
                return 0
            finally:
                stop_tree(process)


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except Exception as error:
        print(f"Packaged server smoke test failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
