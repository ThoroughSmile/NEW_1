#!/usr/bin/env python3
"""Loopback-only OpenAI-compatible HTTP bridge for inference_daemon."""

from __future__ import annotations

import argparse
import base64
import codecs
import json
import math
import os
import secrets
import subprocess
import sys
import threading
import time
import uuid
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


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalInference/0.1"
    protocol_version = "HTTP/1.1"

    @property
    def bridge(self) -> DaemonBridge:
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
            self._send_json(200, {"status": "ok", "model": self.model_id})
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
    parser = argparse.ArgumentParser(description="OpenAI-compatible local Qwen3.5 runtime.")
    parser.add_argument("--daemon", required=True, help="Path to inference_daemon executable.")
    parser.add_argument("--model", required=True, help="Path to Qwen3.5-0.8B GGUF.")
    parser.add_argument("--model-id", default=MODEL_ID, help="Model ID advertised to OpenAI-compatible clients.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-context", type=int, default=4096)
    args = parser.parse_args()

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        parser.error("The first-release server is restricted to loopback addresses.")
    if not (1 <= args.port <= 65535):
        parser.error("Port must be between 1 and 65535.")
    if not (1 <= args.max_context <= MAX_CONTEXT_TOKENS):
        parser.error(f"max-context must be between 1 and {MAX_CONTEXT_TOKENS} tokens in this runtime build.")
    if not args.model_id.strip() or len(args.model_id) > 4096:
        parser.error("model-id must be a non-empty string of at most 4096 characters.")

    bridge = DaemonBridge([os.path.abspath(args.daemon), os.path.abspath(args.model), str(args.max_context)])
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except BaseException:
        # Do not orphan the already-started model process if the port is busy
        # or HTTP server construction fails for another reason.
        bridge.close()
        raise
    server.bridge = bridge  # type: ignore[attr-defined]
    server.model_id = args.model_id
    print(f"Qwen3.5 runtime ready at http://{args.host}:{args.port}/v1", flush=True)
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
