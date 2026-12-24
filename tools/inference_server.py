#!/usr/bin/env python3
"""Loopback-only OpenAI-compatible server for the NEW_1 CPU or upstream D3D11 runtime."""

from __future__ import annotations

import argparse
import base64
import codecs
import json
import math
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


MODEL_ID = "qwen3.5-0.8b"
MAX_BODY_BYTES = 1_048_576
MAX_CONTEXT_TOKENS = 32_768


class DaemonBridge:
    def __init__(self, command: list[str]) -> None:
        self._lock = threading.Lock()
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
        )
        assert self._process.stdout is not None
        ready = self._process.stdout.readline()
        # Windows text-mode child processes emit CRLF; Linux commonly emits LF.
        # Treat either line ending as the same protocol READY record.
        if ready.rstrip(b"\r\n") != b"READY":
            detail = ready.decode("utf-8", errors="replace").strip()
            self.close()
            raise RuntimeError(
                "Inference daemon did not become ready"
                + (f": {detail}" if detail else ".")
            )

    @staticmethod
    def _b64(value: str) -> str:
        return base64.b64encode(value.encode("utf-8")).decode("ascii")

    def request(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        on_chunk=None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._process.poll() is not None:
                raise RuntimeError("Inference daemon exited unexpectedly.")
            assert self._process.stdin is not None
            assert self._process.stdout is not None

            header = f"BEGIN\t{max_tokens}\t{temperature:.8g}\t{top_p:.8g}\t{top_k}\t{seed}\n"
            self._process.stdin.write(header.encode("ascii"))
            for message in messages:
                role = message["role"]
                content = self._b64(message["content"])
                self._process.stdin.write(f"MSG\t{role}\t{content}\n".encode("ascii"))
            self._process.stdin.write(b"END\n")
            self._process.stdin.flush()

            content_parts: list[str] = []
            utf8_decoder = codecs.getincrementaldecoder("utf-8")()
            callback_error: Exception | None = None
            decode_error: UnicodeDecodeError | None = None

            def deliver(piece: str) -> None:
                nonlocal callback_error
                if not piece:
                    return
                content_parts.append(piece)
                if on_chunk is not None and callback_error is None:
                    try:
                        on_chunk(piece)
                    except Exception as exc:
                        # Drain through DONE to keep the next request synchronized.
                        callback_error = exc

            while True:
                line = self._process.stdout.readline()
                if not line:
                    raise RuntimeError("Inference daemon closed its output unexpectedly.")
                try:
                    record = line.decode("ascii").rstrip("\r\n").split("\t")
                except UnicodeDecodeError as exc:
                    raise RuntimeError("Inference daemon emitted a non-ASCII protocol record.") from exc

                if record[0] == "CHUNK" and len(record) == 2:
                    try:
                        raw = base64.b64decode(record[1], validate=True)
                    except (ValueError, base64.binascii.Error) as exc:
                        raise RuntimeError("Inference daemon emitted invalid base64 content.") from exc
                    if decode_error is None:
                        try:
                            deliver(utf8_decoder.decode(raw, final=False))
                        except UnicodeDecodeError as exc:
                            # Drain the response before reporting invalid model output.
                            decode_error = exc
                    continue
                if record[0] == "DONE" and len(record) == 4:
                    if decode_error is None:
                        try:
                            deliver(utf8_decoder.decode(b"", final=True))
                        except UnicodeDecodeError as exc:
                            decode_error = exc
                    if decode_error is not None:
                        raise RuntimeError("Inference daemon emitted invalid UTF-8 output.") from decode_error
                    if callback_error is not None:
                        raise RuntimeError("Streaming callback failed after the daemon response was drained.") from callback_error
                    return {
                        "content": "".join(content_parts),
                        "finish_reason": record[1],
                        "completion_tokens": int(record[2]),
                        "prompt_tokens": int(record[3]),
                    }
                if record[0] == "ERROR" and len(record) == 2:
                    message = base64.b64decode(record[1], validate=True).decode("utf-8")
                    raise ValueError(message)
                raise RuntimeError("Inference daemon returned an invalid protocol record.")


    @property
    def is_alive(self) -> bool:
        return self._process.poll() is None

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        for stream in (self._process.stdin, self._process.stdout):
            if stream is not None:
                stream.close()


class LlamaServerBridge:
    """OpenAI-compatible adapter for the complete upstream llama.cpp server."""

    def __init__(
        self,
        server_executable: str,
        model_path: str,
        max_context: int,
        gpu_device: str = "Radeon",
        gpu_layers: str = "auto",
        threads: int = 4,
        startup_timeout: float = 600.0,
    ) -> None:
        executable = os.path.abspath(server_executable)
        model = os.path.abspath(model_path)
        if not os.path.isfile(executable):
            raise FileNotFoundError(f"llama-server executable was not found: {executable}")
        if not os.path.isfile(model):
            raise FileNotFoundError(f"GGUF model was not found: {model}")
        if not 1 <= max_context <= MAX_CONTEXT_TOKENS:
            raise ValueError(f"Context must be between 1 and {MAX_CONTEXT_TOKENS} tokens.")
        gpu_layers = str(gpu_layers).strip().lower()
        if gpu_layers not in ("auto", "all") and (
            not gpu_layers.isdigit() or not 0 <= int(gpu_layers) <= 512
        ):
            raise ValueError("GPU layers must be auto, all, or an integer between 0 and 512.")
        if not 1 <= threads <= 64:
            raise ValueError("CPU thread count must be between 1 and 64.")
        if not 5.0 <= startup_timeout <= 900.0:
            raise ValueError("Startup timeout must be between 5 and 900 seconds.")

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            self._port = int(listener.getsockname()[1])
        self._base_url = f"http://127.0.0.1:{self._port}"
        log_descriptor, self._log_path = tempfile.mkstemp(
            prefix="new1-llama-server-", suffix=".log"
        )
        os.close(log_descriptor)
        self._log_stream = open(self._log_path, "ab", buffering=0)
        self._process: subprocess.Popen[bytes] | None = None
        environment = os.environ.copy()
        environment["GGML_D3D11_STATS"] = environment.get("GGML_D3D11_STATS", "1")
        if gpu_device.strip():
            environment["GGML_D3D11_ONLY"] = gpu_device.strip()
        else:
            environment.pop("GGML_D3D11_ONLY", None)

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        if gpu_layers == "0":
            environment["GGML_D3D11_DISABLE"] = "1"
            environment.pop("GGML_D3D11_ONLY", None)
            attempts: list[tuple[str, dict[str, str], str]] = [
                ("cpu", environment, "0")
            ]
        else:
            attempts = [("d3d11", environment, gpu_layers)]
            cpu_environment = environment.copy()
            cpu_environment["GGML_D3D11_DISABLE"] = "1"
            cpu_environment.pop("GGML_D3D11_ONLY", None)
            attempts.append(("cpu-fallback", cpu_environment, "0"))

        try:
            for mode, attempt_environment, attempt_gpu_layers in attempts:
                command = [
                    executable,
                    "--model", model,
                    "--ctx-size", str(max_context),
                    "--n-gpu-layers", attempt_gpu_layers,
                    "--fit", "on",
                    "--fit-target", "1024",
                    "--alias", "local-model",
                    "--threads", str(threads),
                    "--host", "127.0.0.1",
                    "--port", str(self._port),
                    "--no-webui",
                ]
                self._process = subprocess.Popen(
                    command,
                    cwd=os.path.dirname(executable),
                    stdin=subprocess.DEVNULL,
                    stdout=self._log_stream,
                    stderr=subprocess.STDOUT,
                    env=attempt_environment,
                    shell=False,
                    creationflags=creation_flags,
                )
                deadline = time.monotonic() + startup_timeout
                ready = False
                while time.monotonic() < deadline:
                    if self._process.poll() is not None:
                        break
                    try:
                        request = urllib.request.Request(self._base_url + "/health", method="GET")
                        with urllib.request.urlopen(request, timeout=1.0) as response:
                            if response.status == 200:
                                ready = True
                                break
                    except (OSError, urllib.error.URLError, TimeoutError):
                        pass
                    time.sleep(0.25)

                if ready:
                    self.active_backend = mode
                    return

                if self._process.poll() is None:
                    self._log_stream.write(
                        f"\\n[NEW_1] {mode} startup exceeded {startup_timeout:.0f} seconds.\\n".encode("utf-8")
                    )
                    self._process.terminate()
                    try:
                        self._process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        self._process.wait(timeout=5)
                    self._process = None
                    if mode == "cpu" or mode == "cpu-fallback":
                        raise TimeoutError(
                            f"llama-server did not become ready within {startup_timeout:.0f} seconds. "
                            + self._startup_log_excerpt()
                        )
                    continue

                exit_code = self._process.returncode
                self._log_stream.write(
                    f"\\n[NEW_1] {mode} startup exited with code {exit_code}.\\n".encode("utf-8")
                )
                self._process = None

            raise RuntimeError(
                "D3D11 startup failed and the CPU-only fallback also exited. "
                + self._startup_log_excerpt()
            )
        except BaseException:
            self.close()
            raise

    def _startup_log_excerpt(self) -> str:
        try:
            self._log_stream.flush()
            with open(self._log_path, "rb") as source:
                source.seek(0, os.SEEK_END)
                size = source.tell()
                source.seek(max(0, size - 12000), os.SEEK_SET)
                excerpt = source.read().decode("utf-8", errors="replace").strip()
            return f"Backend log ({self._log_path}):\n{excerpt or '[empty]'}"
        except OSError:
            return f"Backend log: {self._log_path}"

    @property
    def is_alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def request(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        on_chunk=None,
    ) -> dict[str, Any]:
        if not self.is_alive:
            raise RuntimeError("llama-server is not running.")

        streaming = on_chunk is not None
        payload: dict[str, Any] = {
            "model": "local-model",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "stream": streaming,
        }
        if streaming:
            payload["stream_options"] = {"include_usage": True}
        request = urllib.request.Request(
            self._base_url + "/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            response = urllib.request.urlopen(request, timeout=3600)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server returned HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Could not reach llama-server: {error.reason}") from error

        with response:
            if not streaming:
                result = json.loads(response.read().decode("utf-8"))
                if isinstance(result.get("error"), dict):
                    raise RuntimeError(result["error"].get("message", "llama-server request failed."))
                choices = result.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise RuntimeError("llama-server returned no completion choices.")
                choice = choices[0]
                message = choice.get("message", {})
                content = message.get("content", "") if isinstance(message, dict) else ""
                if not isinstance(content, str):
                    raise RuntimeError("llama-server returned a non-text completion.")
                usage = result.get("usage") or {}
                return {
                    "content": content,
                    "finish_reason": choice.get("finish_reason") or "length",
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                }

            content_parts: list[str] = []
            callback_error: Exception | None = None
            finish_reason = "length"
            prompt_tokens = 0
            completion_tokens = 0
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError as error:
                    raise RuntimeError("llama-server emitted malformed streaming JSON.") from error
                if isinstance(event.get("error"), dict):
                    raise RuntimeError(event["error"].get("message", "llama-server streaming failed."))
                usage = event.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                    completion_tokens = int(usage.get("completion_tokens", completion_tokens))
                choices = event.get("choices", [])
                if not isinstance(choices, list):
                    continue
                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    reason = choice.get("finish_reason")
                    if reason:
                        finish_reason = str(reason)
                    delta = choice.get("delta", {})
                    piece = delta.get("content") if isinstance(delta, dict) else None
                    if not isinstance(piece, str) or not piece:
                        continue
                    content_parts.append(piece)
                    if callback_error is None:
                        try:
                            on_chunk(piece)
                        except Exception as error:
                            # Drain the response so the backend finishes this request cleanly.
                            callback_error = error
            if callback_error is not None:
                raise RuntimeError("Streaming callback failed after the backend response was drained.") from callback_error
            return {
                "content": "".join(content_parts),
                "finish_reason": finish_reason,
                "completion_tokens": completion_tokens,
                "prompt_tokens": prompt_tokens,
            }

    def close(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        self._process = None
        stream = getattr(self, "_log_stream", None)
        if stream is not None and not stream.closed:
            stream.close()


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalInference/0.1"
    protocol_version = "HTTP/1.1"

    @property
    def bridge(self) -> Any:
        return self.server.bridge  # type: ignore[attr-defined]

    @property
    def model_id(self) -> str:
        return getattr(self.server, "model_id", MODEL_ID)

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def do_GET(self) -> None:
        if self.path in ("/health", "/v1/health"):
            if not self.bridge.is_alive:
                self._send_json(503, {
                    "status": "error",
                    "model": self.model_id,
                    "error": "Inference daemon is not running",
                })
                return
            health = {"status": "ok", "model": self.model_id}
            runtime_mode = getattr(self.bridge, "active_backend", None)
            if runtime_mode:
                health["runtime_mode"] = runtime_mode
            self._send_json(200, health)
            return
        if self.path == "/v1/models":
            if not self.bridge.is_alive:
                self._send_json(503, {
                    "error": {
                        "message": "Inference daemon is not running",
                        "type": "server_error",
                    }
                })
                return
            self._send_json(200, {
                "object": "list",
                "data": [{"id": self.model_id, "object": "model", "owned_by": "local"}],
            })
            return
        self._send_json(404, {"error": {"message": "Not found", "type": "invalid_request_error"}})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": "Not found", "type": "invalid_request_error"}})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("Request body must be between 1 byte and 1 MiB.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object.")
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a non-empty array.")
            normalized: list[dict[str, str]] = []
            for item in messages:
                if not isinstance(item, dict):
                    raise ValueError("Each message must be an object.")
                role = item.get("role")
                content = item.get("content")
                if role not in ("system", "user", "assistant") or not isinstance(content, str):
                    raise ValueError("Only system/user/assistant messages with string content are supported.")
                normalized.append({"role": role, "content": content})
            if not any(message["role"] == "user" for message in normalized):
                raise ValueError("At least one user message is required.")

            requested_model = body.get("model", MODEL_ID)
            if requested_model not in (self.model_id, MODEL_ID, "default"):
                raise ValueError(f"Unknown model: {requested_model}")

            max_tokens = body.get(
                "max_tokens",
                body.get("max_completion_tokens", body.get("max_output_tokens", 128)),
            )
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not (1 <= max_tokens <= 4096):
                raise ValueError("max_tokens must be an integer between 1 and 4096.")
            temperature = body.get("temperature", 0.7)
            top_p = body.get("top_p", 0.9)
            top_k = body.get("top_k", 40)
            if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0:
                raise ValueError("temperature must be a finite non-negative number.")
            if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not math.isfinite(top_p) or not (0 < top_p <= 1):
                raise ValueError("top_p must be in (0, 1].")
            if isinstance(top_k, bool) or not isinstance(top_k, int) or not (0 <= top_k <= 10000):
                raise ValueError("top_k must be an integer between 0 and 10000.")
            seed = body.get("seed")
            if seed is None:
                seed = secrets.randbits(64)
            if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed < (1 << 64)):
                raise ValueError("seed must be an unsigned 64-bit integer.")
            stream = body.get("stream", False)
            if not isinstance(stream, bool):
                raise ValueError("stream must be a boolean.")
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return

        request_id = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())

        if not stream:
            try:
                result = self.bridge.request(
                    normalized, max_tokens, float(temperature), float(top_p), top_k, seed
                )
                self._send_json(200, {
                    "id": request_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": self.model_id,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": result["content"]},
                        "finish_reason": result["finish_reason"],
                    }],
                    "usage": {
                        "prompt_tokens": result["prompt_tokens"],
                        "completion_tokens": result["completion_tokens"],
                        "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
                    },
                })
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        client_disconnected = False

        def emit(payload: dict[str, Any]) -> None:
            nonlocal client_disconnected
            if client_disconnected:
                return
            encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            try:
                self.wfile.write(("data: " + encoded + "\n\n").encode("utf-8"))
                self.wfile.flush()
            except OSError:
                # Keep consuming the daemon's response even if the HTTP client
                # has gone away, so the next request starts on a clean boundary.
                client_disconnected = True

        try:
            def on_chunk(piece: str) -> None:
                emit({
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self.model_id,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                })

            result = self.bridge.request(
                normalized, max_tokens, float(temperature), float(top_p), top_k, seed, on_chunk
            )
            emit({
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": result["finish_reason"]}],
                "usage": {
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["completion_tokens"],
                    "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
                },
            })
            if not client_disconnected:
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    client_disconnected = True
        except Exception as exc:
            emit({"error": {"message": str(exc), "type": "server_error"}})


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenAI-compatible local inference runtime.")
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--daemon", help="Path to the NEW_1 inference_daemon executable.")
    backend.add_argument("--llama-server", help="Path to the complete upstream llama-server executable.")
    parser.add_argument("--model", required=True, help="Path to a GGUF model.")
    parser.add_argument("--model-id", default=None, help="Model ID advertised to OpenAI-compatible clients.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--gpu-device", default="Radeon",
                        help="D3D11 adapter-name filter; default selects the Radeon adapter.")
    parser.add_argument("--gpu-layers", default="auto",
                        help="GPU layer placement: auto (fit VRAM), all, or a fixed layer count.")
    parser.add_argument("--threads", type=int, default=4,
                        help="CPU threads used by the upstream runtime.")
    parser.add_argument("--startup-timeout", type=float, default=600.0,
                        help="Maximum seconds to wait for model loading.")
    args = parser.parse_args()

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        parser.error("The first-release server is restricted to loopback addresses.")
    if not (1 <= args.port <= 65535):
        parser.error("Port must be between 1 and 65535.")
    if not (1 <= args.max_context <= MAX_CONTEXT_TOKENS):
        parser.error(f"max-context must be between 1 and {MAX_CONTEXT_TOKENS} tokens in this runtime build.")
    model_id = args.model_id
    if model_id is None:
        model_id = (
            MODEL_ID if args.daemon
            else os.path.splitext(os.path.basename(args.model))[0]
        )
    if not isinstance(model_id, str) or not model_id.strip() or len(model_id) > 4096:
        parser.error("model-id must be a non-empty string of at most 4096 characters.")

    if not os.path.isfile(args.model):
        parser.error(f"Model file was not found: {args.model}")
    if args.daemon:
        bridge = DaemonBridge([
            os.path.abspath(args.daemon), os.path.abspath(args.model), str(args.max_context)
        ])
    else:
        try:
            bridge = LlamaServerBridge(
                args.llama_server,
                args.model,
                args.max_context,
                gpu_device=args.gpu_device,
                gpu_layers=args.gpu_layers,
                threads=args.threads,
                startup_timeout=args.startup_timeout,
            )
        except (OSError, RuntimeError, TimeoutError, ValueError) as error:
            parser.error(str(error))
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except BaseException:
        # Do not orphan the already-started model process if the port is busy
        # or HTTP server construction fails for another reason.
        bridge.close()
        raise
    server.bridge = bridge  # type: ignore[attr-defined]
    server.model_id = model_id
    print(f"Local inference runtime ready at http://{args.host}:{args.port}/v1", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
