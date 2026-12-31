#!/usr/bin/env python3
"""Loopback-only OpenAI-compatible server for the NEW_1 Native Q4 CPU runtime."""

from __future__ import annotations

import argparse
import base64
import codecs
import json
import math
import os
import queue
import secrets
import socket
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
    supports_native_timing = True

    def __init__(
        self,
        command: list[str],
        *,
        idle_timeout_seconds: float = 90.0,
        startup_timeout_seconds: float = 30.0,
    ) -> None:
        required_flags = {"--native-q4-model-dir", "--native-q4-weights"}
        if not required_flags.issubset(set(command)):
            raise ValueError("NEW_1 requires Native Q4 model directory and weight arguments. No alternate execution backend is available.")
        self.active_backend = "new1-native-q4-cpu"
        self.supports_sampling_options = True
        self._lock = threading.Lock()
        self._idle_timeout_seconds = max(0.05, float(idle_timeout_seconds))
        self._startup_timeout_seconds = max(0.05, float(startup_timeout_seconds))
        self._stdout_queue: queue.Queue[bytes | None | BaseException] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
        )
        assert self._process.stdout is not None
        self._reader_thread = threading.Thread(
            target=self._pump_stdout,
            name="new1-daemon-stdout",
            daemon=True,
        )
        self._reader_thread.start()
        try:
            ready = self._read_protocol_line(self._startup_timeout_seconds)
            # Windows text-mode child processes emit CRLF; Linux commonly emits LF.
            # Treat either line ending as the same protocol READY record.
            if ready.rstrip(b"\r\n") != b"READY":
                detail = ready.decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    "Inference daemon did not become ready"
                    + (f": {detail}" if detail else ".")
                )
        except Exception:
            self.close()
            raise

    def _pump_stdout(self) -> None:
        """Read the child pipe independently so inference waits have a deadline."""
        assert self._process.stdout is not None
        try:
            while True:
                line = self._process.stdout.readline()
                if not line:
                    self._stdout_queue.put(None)
                    return
                self._stdout_queue.put(line)
        except BaseException as error:
            self._stdout_queue.put(error)

    def _read_protocol_line(self, timeout_seconds: float | None = None) -> bytes:
        timeout = self._idle_timeout_seconds if timeout_seconds is None else max(0.05, timeout_seconds)
        try:
            item = self._stdout_queue.get(timeout=timeout)
        except queue.Empty as error:
            self.close()
            raise RuntimeError(
                f"Inference daemon made no protocol progress for {timeout:.1f} seconds. "
                "The stalled daemon was stopped; reload the model before retrying."
            ) from error
        if isinstance(item, BaseException):
            raise RuntimeError(f"Inference daemon output reader failed: {item}") from item
        if item is None:
            raise RuntimeError("Inference daemon closed its output unexpectedly.")
        return item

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
        *,
        presence_penalty: float = 0.0,
        repeat_penalty: float = 1.0,
        on_prefill=None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._process.poll() is not None:
                raise RuntimeError("Inference daemon exited unexpectedly.")
            assert self._process.stdin is not None
            assert self._process.stdout is not None

            header = (
                f"BEGIN\t{max_tokens}\t{temperature:.8g}\t{top_p:.8g}\t{top_k}\t{seed}"
                f"\t{presence_penalty:.8g}\t{repeat_penalty:.8g}\n"
            )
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
            prefill_seen = False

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
                line = self._read_protocol_line()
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
                if record[0] == "PREFILL_DONE" and len(record) == 1:
                    prefill_seen = True
                    if on_prefill is not None and callback_error is None:
                        try:
                            on_prefill()
                        except Exception as exc:
                            callback_error = exc
                    continue
                if record[0] == "DONE" and len(record) == 6:
                    if decode_error is None:
                        try:
                            deliver(utf8_decoder.decode(b"", final=True))
                        except UnicodeDecodeError as exc:
                            decode_error = exc
                    if decode_error is not None:
                        raise RuntimeError("Inference daemon emitted invalid UTF-8 output.") from decode_error
                    if callback_error is not None:
                        raise RuntimeError("Streaming callback failed after the daemon response was drained.") from callback_error
                    content = "".join(content_parts)
                    completion_tokens = int(record[2])
                    prompt_tokens = int(record[3])
                    prefill_ms = float(record[4])
                    decode_ms = float(record[5])
                    if not math.isfinite(prefill_ms) or not math.isfinite(decode_ms) or prefill_ms < 0 or decode_ms < 0:
                        raise RuntimeError("Inference daemon returned invalid phase timings.")
                    if on_prefill is not None and not prefill_seen:
                        raise RuntimeError("Inference daemon omitted the measured prompt-processing boundary.")
                    if not content.strip():
                        raise RuntimeError(f"Inference daemon reported {completion_tokens} generated tokens but returned no visible text.")
                    return {
                        "content": content,
                        "finish_reason": record[1],
                        "completion_tokens": completion_tokens,
                        "prompt_tokens": prompt_tokens,
                        "prefill_ms": prefill_ms,
                        "decode_ms": decode_ms,
                    }
                if record[0] == "ERROR" and len(record) == 2:
                    message = base64.b64decode(record[1], validate=True).decode("utf-8")
                    raise ValueError(message)
                raise RuntimeError("Inference daemon returned an invalid protocol record.")


    @property
    def is_alive(self) -> bool:
        return self._process.poll() is None

    def close(self) -> None:
        process = getattr(self, "_process", None)
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        reader = getattr(self, "_reader_thread", None)
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=1.0)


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
        if self.path in ("/health", "/v1/health", "/workspace/v1/health"):
            if not self.bridge.is_alive:
                self._send_json(503, {
                    "status": "error",
                    "model": self.model_id,
                    "error": "Inference daemon is not running",
                })
                return
            health = {
                "status": "ok",
                "model": self.model_id,
                "max_context_tokens": getattr(
                    self.server, "max_context_tokens", MAX_CONTEXT_TOKENS
                ),
            }
            runtime_mode = getattr(self.bridge, "active_backend", None)
            if runtime_mode:
                health["runtime_mode"] = runtime_mode
            if self.path == "/workspace/v1/health":
                health["protocol"] = "workspace_runtime_v1"
                health["protocol_version"] = 1
            self._send_json(200, health)
            return
        if self.path == "/workspace/v1/capabilities":
            self._send_json(200, {
                "protocol": "workspace_runtime_v1",
                "protocol_version": 1,
                "tasks": ["chat"],
                "input_modalities": ["text"],
                "output_modalities": ["text"],
                "streaming": True,
                "tool_calling": False,
                "native_timing": bool(getattr(self.bridge, "supports_native_timing", False)),
                "timing_precision": "engine_measured" if getattr(self.bridge, "supports_native_timing", False) else "first_token_estimate",
                "chat_options": [
                    "temperature", "top_p", "top_k", "max_output_tokens", "seed",
                ] + (
                    ["repeat_penalty", "presence_penalty"]
                    if getattr(self.bridge, "supports_sampling_options", False) else []
                ) + (
                    ["thinking_mode"]
                    if getattr(self.bridge, "supports_template_options", False) else []
                ),
                "model_load_options": ["context_length"],
            })
            return
        if self.path == "/workspace/v1/models":
            if not self.bridge.is_alive:
                self._send_json(503, {"error": "Inference daemon is not running"})
                return
            self._send_json(200, {
                "models": [{
                    "id": self.model_id,
                    "name": self.model_id,
                    "type": "llm",
                    "loaded": True,
                    "format": "gguf",
                    "max_context_length": getattr(
                        self.server, "max_context_tokens", MAX_CONTEXT_TOKENS
                    ),
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                    "capabilities": ["chat"],
                }],
            })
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
        workspace_native = self.path == "/workspace/v1/infer"
        if not workspace_native and self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": "Not found", "type": "invalid_request_error"}})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("Request body must be between 1 byte and 1 MiB.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object.")
            if workspace_native:
                if body.get("task") != "chat":
                    raise ValueError("This model currently advertises the chat task only.")
                model_input = body.get("input")
                parameters = body.get("parameters", {})
                if not isinstance(model_input, dict) or not isinstance(parameters, dict):
                    raise ValueError("input and parameters must be JSON objects.")
                body = {
                    "model": body.get("model", self.model_id),
                    "messages": model_input.get("messages"),
                    "max_tokens": parameters.get("max_output_tokens", 2048),
                    "temperature": parameters.get("temperature", 0.7),
                    "top_p": parameters.get("top_p", 0.9),
                    "top_k": parameters.get("top_k", 40),
                    "seed": parameters.get("seed"),
                    "presence_penalty": parameters.get("presence_penalty"),
                    "repeat_penalty": parameters.get("repeat_penalty", 1.0),
                    "chat_template_kwargs": parameters.get("template_options"),
                    "stream": body.get("stream", True),
                }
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

            chat_template_kwargs = body.get("chat_template_kwargs")
            if chat_template_kwargs is not None and not isinstance(chat_template_kwargs, dict):
                raise ValueError("chat_template_kwargs must be a JSON object.")
            if chat_template_kwargs is not None and (
                len(chat_template_kwargs) > 32
                or any(not isinstance(key, str) or len(key) > 128 for key in chat_template_kwargs)
            ):
                raise ValueError("chat_template_kwargs must be a bounded JSON object with string keys.")

            requested_model = body.get("model", MODEL_ID)
            if requested_model not in (self.model_id, MODEL_ID, "default"):
                raise ValueError(f"Unknown model: {requested_model}")

            max_tokens = body.get(
                "max_tokens",
                body.get("max_completion_tokens", body.get("max_output_tokens", 2048)),
            )
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not (1 <= max_tokens <= MAX_CONTEXT_TOKENS):
                raise ValueError(
                    f"max_tokens must be an integer between 1 and {MAX_CONTEXT_TOKENS}."
                )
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
                # Native Q4 currently passes the seed through a signed int64 sampler.
                # Use the shared API's non-negative signed 64-bit range for every backend.
                seed = secrets.randbits(63)
            if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed < (1 << 63)):
                raise ValueError("seed must be a non-negative signed 64-bit integer.")
            presence_penalty = body.get("presence_penalty")
            if presence_penalty is None:
                presence_penalty = 2.0
            repeat_penalty = body.get("repeat_penalty", 1.0)
            if isinstance(presence_penalty, bool) or not isinstance(presence_penalty, (int, float)) or not math.isfinite(presence_penalty) or not 0.0 <= presence_penalty <= 2.0:
                raise ValueError("presence_penalty must be finite and between 0 and 2.")
            if isinstance(repeat_penalty, bool) or not isinstance(repeat_penalty, (int, float)) or not math.isfinite(repeat_penalty) or not 1.0 <= repeat_penalty <= 2.0:
                raise ValueError("repeat_penalty must be finite and between 1 and 2.")
            stream = body.get("stream", False)
            if not isinstance(stream, bool):
                raise ValueError("stream must be a boolean.")
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return

        request_id = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())

        bridge_template_kwargs = (
            chat_template_kwargs
            if getattr(self.bridge, "supports_template_options", False)
            else None
        )
        bridge_sampling_kwargs = (
            {"presence_penalty": float(presence_penalty), "repeat_penalty": float(repeat_penalty)}
            if getattr(self.bridge, "supports_sampling_options", False) else {}
        )

        if not stream:
            try:
                if bridge_template_kwargs is not None:
                    result = self.bridge.request(
                        normalized, max_tokens, float(temperature), float(top_p), top_k, seed,
                        chat_template_kwargs=bridge_template_kwargs, **bridge_sampling_kwargs,
                    )
                else:
                    result = self.bridge.request(
                        normalized, max_tokens, float(temperature), float(top_p), top_k, seed,
                        **bridge_sampling_kwargs,
                    )
                if not isinstance(result.get("content"), str) or not result["content"].strip():
                    raise RuntimeError("The inference backend completed without a visible text response.")
                usage = {
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["completion_tokens"],
                    "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
                }
                if isinstance(result.get("prefill_ms"), (int, float)) and isinstance(result.get("decode_ms"), (int, float)):
                    prompt_ms = float(result["prefill_ms"])
                    predicted_ms = float(result["decode_ms"])
                    usage["timings"] = {
                        "prompt_ms": prompt_ms,
                        "predicted_ms": predicted_ms,
                        "prompt_per_second": round(result["prompt_tokens"] / (prompt_ms / 1000.0), 3) if prompt_ms > 0 else None,
                        "predicted_per_second": round(result["completion_tokens"] / (predicted_ms / 1000.0), 3) if predicted_ms > 0 else None,
                    }
                    usage["timing_precision"] = "engine_measured"
                if workspace_native:
                    self._send_json(200, {
                        "model": self.model_id,
                        "output": {"text": result["content"]},
                        "finish_reason": result["finish_reason"],
                        "usage": usage,
                    })
                    return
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
                    "usage": usage,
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
        request_started = time.perf_counter()
        first_output_at: float | None = None
        prefill_completed_at: float | None = None
        native_timing_supported = bool(getattr(self.bridge, "supports_native_timing", False))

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
            if workspace_native:
                emit({
                    "type": "progress",
                    "stage": "prompt_processing",
                    "progress": 0,
                    "estimated": not native_timing_supported,
                })

            def on_prefill() -> None:
                nonlocal prefill_completed_at
                if prefill_completed_at is not None:
                    return
                prefill_completed_at = time.perf_counter()
                if workspace_native:
                    emit({
                        "type": "progress",
                        "stage": "prompt_processing",
                        "progress": 1,
                        "estimated": not native_timing_supported,
                    })

            def on_chunk(piece: str) -> None:
                nonlocal first_output_at
                if first_output_at is None:
                    first_output_at = time.perf_counter()
                if prefill_completed_at is None and not native_timing_supported:
                    on_prefill()
                if workspace_native:
                    emit({"type": "text_delta", "content": piece})
                    return
                emit({
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self.model_id,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                })

            request_kwargs = dict(bridge_sampling_kwargs)
            if native_timing_supported:
                request_kwargs["on_prefill"] = on_prefill
            if bridge_template_kwargs is not None:
                result = self.bridge.request(
                    normalized, max_tokens, float(temperature), float(top_p), top_k, seed,
                    on_chunk, chat_template_kwargs=bridge_template_kwargs, **request_kwargs,
                )
            else:
                result = self.bridge.request(
                    normalized, max_tokens, float(temperature), float(top_p), top_k, seed,
                    on_chunk, **request_kwargs,
                )
            if not isinstance(result.get("content"), str) or not result["content"].strip():
                raise RuntimeError(
                    f"The inference backend reported {result.get('completion_tokens', 0)} generated tokens but returned no visible text."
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
            if workspace_native:
                finished_at = time.perf_counter()
                if prefill_completed_at is None:
                    if native_timing_supported:
                        raise RuntimeError("The inference daemon omitted its measured prompt-processing boundary.")
                    on_prefill()
                if first_output_at is None:
                    first_output_at = finished_at
                if isinstance(result.get("prefill_ms"), (int, float)) and isinstance(result.get("decode_ms"), (int, float)):
                    prompt_ms = float(result["prefill_ms"])
                    predicted_ms = float(result["decode_ms"])
                    timing_precision = "engine_measured"
                else:
                    prompt_ms = max(0.0, (prefill_completed_at - request_started) * 1000.0)
                    predicted_ms = max(0.0, (finished_at - prefill_completed_at) * 1000.0)
                    timing_precision = "first_token_estimate"
                prompt_tokens = int(result["prompt_tokens"])
                completion_tokens = int(result["completion_tokens"])
                usage = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "timings": {
                        "prompt_ms": round(prompt_ms, 3),
                        "predicted_ms": round(predicted_ms, 3),
                        "prompt_per_second": round(prompt_tokens / (prompt_ms / 1000.0), 3) if prompt_ms > 0 else None,
                        "predicted_per_second": round(completion_tokens / (predicted_ms / 1000.0), 3) if predicted_ms > 0 else None,
                    },
                    "timing_precision": timing_precision,
                }
                emit({"type": "usage", **usage})
                emit({
                    "type": "finished",
                    "message": result["content"],
                    "finish_reason": result["finish_reason"],
                    "usage": usage,
                })
                emit({"type": "done"})
            elif not client_disconnected:
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    client_disconnected = True
        except Exception as exc:
            emit(
                {"type": "error", "message": str(exc)}
                if workspace_native
                else {"error": {"message": str(exc), "type": "server_error"}}
            )



def main() -> int:
    parser = argparse.ArgumentParser(description="NEW_1 Native Q4 CPU inference server.")
    parser.add_argument("--daemon", required=True, help="Path to the NEW_1 Native Q4 inference_daemon executable.")
    parser.add_argument("--model", required=True, help="Path to the supported Qwen3.5 0.8B GGUF model.")
    parser.add_argument("--model-id", default=MODEL_ID, help="Model ID advertised to OpenAI-compatible clients.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--native-q4-model-dir", required=True, help="Pinned Qwen3.5 native H128/Q4-G32-DOT4 model directory.")
    parser.add_argument("--native-q4-weights", required=True, help="Pinned Native Q4 model.q35h weight file.")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads used by NEW_1 Native Q4.")
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        parser.error("The server is restricted to loopback addresses.")
    if not (1 <= args.port <= 65535):
        parser.error("Port must be between 1 and 65535.")
    if not (1 <= args.max_context <= MAX_CONTEXT_TOKENS):
        parser.error(f"max-context must be between 1 and {MAX_CONTEXT_TOKENS} tokens.")
    if not (1 <= args.threads <= 64):
        parser.error("threads must be between 1 and 64.")
    if not isinstance(args.model_id, str) or not args.model_id.strip() or len(args.model_id) > 4096:
        parser.error("model-id must be a non-empty string of at most 4096 characters.")
    for path, description in (
        (args.daemon, "Native Q4 inference daemon"),
        (args.model, "GGUF model"),
        (args.native_q4_model_dir, "Native Q4 model directory"),
        (args.native_q4_weights, "Native Q4 weights"),
    ):
        if not os.path.exists(path):
            parser.error(f"{description} was not found: {path}")
    if not os.path.isfile(args.daemon) or not os.path.isfile(args.model) or not os.path.isfile(args.native_q4_weights):
        parser.error("The daemon, GGUF model, and Native Q4 weights must be files.")
    if not os.path.isdir(args.native_q4_model_dir):
        parser.error("Native Q4 model directory must be a directory.")
    if os.path.commonpath((os.path.abspath(args.native_q4_model_dir), os.path.abspath(args.native_q4_weights))) != os.path.abspath(args.native_q4_model_dir):
        parser.error("Native Q4 weights must be inside the pinned Native Q4 model directory.")
    command = [
        os.path.abspath(args.daemon), os.path.abspath(args.model), str(args.max_context),
        "--native-q4-model-dir", os.path.abspath(args.native_q4_model_dir),
        "--native-q4-weights", os.path.abspath(args.native_q4_weights),
        "--threads", str(args.threads),
    ]
    try:
        bridge = DaemonBridge(command)
    except (OSError, RuntimeError, TimeoutError, ValueError) as error:
        parser.error(str(error))
    print("Inference backend: new1-native-q4-cpu", flush=True)
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except BaseException:
        bridge.close()
        raise
    server.bridge = bridge  # type: ignore[attr-defined]
    server.model_id = args.model_id
    server.max_context_tokens = args.max_context
    print(f"NEW_1 Native Q4 ready at http://{args.host}:{args.port}/v1", flush=True)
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
