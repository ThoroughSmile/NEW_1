#!/usr/bin/env python3
"""Loopback-only OpenAI-compatible server for the NEW_1 CPU or upstream D3D11 runtime."""

from __future__ import annotations

import argparse
import base64
import codecs
import json
import math
import os
import queue
import re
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
    supports_native_timing = True

    def __init__(
        self,
        command: list[str],
        *,
        idle_timeout_seconds: float = 90.0,
        startup_timeout_seconds: float = 30.0,
    ) -> None:
        self.active_backend = "new1-native-q4-cpu" if "--native-q4-model-dir" in command else "new1-llama.cpp-cpu"
        self.supports_sampling_options = "--native-q4-model-dir" in command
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


class LlamaServerBridge:
    """OpenAI-compatible adapter for the complete upstream llama.cpp server."""

    supports_template_options = True
    supports_sampling_options = True
    supports_native_timing = False

    def __init__(
        self,
        server_executable: str,
        model_path: str,
        max_context: int,
        gpu_device: str = "Radeon",
        gpu_layers: str = "auto",
        threads: int = 4,
        startup_timeout: float = 600.0,
        require_gpu: bool = False,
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
        if require_gpu:
            device_filter = gpu_device.strip()
            if gpu_layers == "0":
                raise ValueError("GPU is required, but GPU layer placement is set to CPU-only.")
            if not device_filter:
                raise ValueError("GPU is required; provide a physical adapter-name filter such as Radeon.")
            if any(term in device_filter.casefold() for term in ("warp", "software", "microsoft basic render")):
                raise ValueError("GPU is required; software WARP adapters are not accepted.")
        if not 1 <= threads <= 64:
            raise ValueError("CPU thread count must be between 1 and 64.")
        if not 5.0 <= startup_timeout <= 900.0:
            raise ValueError("Startup timeout must be between 5 and 900 seconds.")

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            self._port = int(listener.getsockname()[1])
        self._base_url = f"http://127.0.0.1:{self._port}"
        self._request_idle_timeout_seconds = 90.0
        log_descriptor, self._log_path = tempfile.mkstemp(
            prefix="new1-llama-server-", suffix=".log"
        )
        os.close(log_descriptor)
        self._log_stream = open(self._log_path, "ab", buffering=0)
        self._process: subprocess.Popen[bytes] | None = None
        self.gpu_layers_offloaded: int | None = None
        self.gpu_layers_total: int | None = None
        self.gpu_adapter_backend: str | None = None
        self.gpu_adapter_name: str | None = None
        self.gpu_driver_version: str | None = None
        self.gpu_feature_level: int | None = None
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
            if not require_gpu:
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
                    "--verbosity", "3",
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
                    if mode == "d3d11":
                        adapter = self._read_gpu_adapter_info()
                        if adapter is not None:
                            self.gpu_adapter_backend = str(adapter["backend"])
                            self.gpu_adapter_name = str(adapter["name"])
                            self.gpu_driver_version = str(adapter["driver_version"])
                            self.gpu_feature_level = int(adapter["feature_level"])
                        offload = self._read_gpu_layer_offload()
                        if offload is not None:
                            self.gpu_layers_offloaded, self.gpu_layers_total = offload
                        if require_gpu:
                            if adapter is None:
                                raise RuntimeError(
                                    "D3D11 server became healthy but the startup log did not identify "
                                    "the selected physical adapter, driver, and feature level. "
                                    + self._startup_log_excerpt()
                                )
                            adapter_name = str(adapter["name"])
                            if any(term in adapter_name.casefold() for term in (
                                "warp", "software", "microsoft basic render"
                            )):
                                raise RuntimeError(
                                    f"D3D11 selected software adapter {adapter_name!r}; "
                                    "strict GPU mode requires a physical adapter."
                                )
                            requested_filter = gpu_device.strip().casefold()
                            if requested_filter not in adapter_name.casefold():
                                raise RuntimeError(
                                    f"D3D11 selected adapter {adapter_name!r} does not match "
                                    f"the required adapter filter {gpu_device!r}. "
                                    + self._startup_log_excerpt()
                                )
                            if int(adapter["feature_level"]) < 0xB000:
                                raise RuntimeError(
                                    f"D3D11 adapter {adapter_name!r} reports feature level "
                                    f"0x{int(adapter['feature_level']):04x}; feature level 11_0 is required."
                                )
                            if (
                                offload is None
                                or offload[0] <= 0
                                or offload[1] <= 0
                                or offload[0] > offload[1]
                            ):
                                raise RuntimeError(
                                    "D3D11 server became healthy but the startup log did not confirm "
                                    "any model layers offloaded as a valid positive count. "
                                    + self._startup_log_excerpt()
                                )
                    else:
                        self.gpu_layers_offloaded = 0
                        self.gpu_layers_total = 0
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
                    if mode == "cpu" or mode == "cpu-fallback" or require_gpu:
                        message = (
                            "D3D11 did not become ready and --require-gpu prevents CPU fallback. "
                            if require_gpu else
                            f"llama-server did not become ready within {startup_timeout:.0f} seconds. "
                        )
                        raise TimeoutError(message + self._startup_log_excerpt())
                    continue

                exit_code = self._process.returncode
                self._log_stream.write(
                    f"\\n[NEW_1] {mode} startup exited with code {exit_code}.\\n".encode("utf-8")
                )
                self._process = None

            message = (
                "D3D11 startup failed; --require-gpu is active, so CPU fallback was not started. "
                if require_gpu else
                "D3D11 startup failed and the CPU-only fallback also exited. "
            )
            raise RuntimeError(message + self._startup_log_excerpt())
        except BaseException:
            self.close()
            raise

    def _read_gpu_adapter_info(self) -> dict[str, str | int] | None:
        """Read the pinned D3D11 backend's adapter, driver and feature-level banner."""
        try:
            self._log_stream.flush()
            with open(self._log_path, "rb") as source:
                source.seek(0, os.SEEK_END)
                size = source.tell()
                source.seek(max(0, size - 65536), os.SEEK_SET)
                log_text = source.read().decode("utf-8", errors="replace")
            matches = re.findall(
                r"\b(D3D11\d+)\s*=\s*([^|\r\n]+?)\s*\|\s*Direct3D\s+11"
                r"\s*\|\s*driver\s+([^|\r\n]+?)\s*\|\s*feature level\s+([0-9a-f]+)\b",
                log_text,
                flags=re.IGNORECASE,
            )
            if not matches:
                return None
            backend, name, driver, feature_level = matches[-1]
            return {
                "backend": backend.strip(),
                "name": name.strip(),
                "driver_version": driver.strip(),
                "feature_level": int(feature_level, 16),
            }
        except OSError:
            return None

    def _read_gpu_layer_offload(self) -> tuple[int, int] | None:
        """Read the pinned llama.cpp model-loader offload summary from its log."""
        try:
            self._log_stream.flush()
            with open(self._log_path, "rb") as source:
                source.seek(0, os.SEEK_END)
                size = source.tell()
                source.seek(max(0, size - 65536), os.SEEK_SET)
                log_text = source.read().decode("utf-8", errors="replace")
            matches = re.findall(
                r"\boffloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU\b",
                log_text,
                flags=re.IGNORECASE,
            )
            if not matches:
                return None
            return int(matches[-1][0]), int(matches[-1][1])
        except OSError:
            return None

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
        *,
        presence_penalty: float = 0.0,
        repeat_penalty: float = 1.0,
        chat_template_kwargs: dict[str, Any] | None = None,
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
            "presence_penalty": presence_penalty,
            "repeat_penalty": repeat_penalty,
            "stream": streaming,
        }
        if chat_template_kwargs is not None:
            if (
                not isinstance(chat_template_kwargs, dict)
                or len(chat_template_kwargs) > 32
                or any(not isinstance(key, str) or len(key) > 128 for key in chat_template_kwargs)
            ):
                raise ValueError("chat_template_kwargs must be a bounded JSON object with string keys.")
            payload["chat_template_kwargs"] = chat_template_kwargs
        if streaming:
            payload["stream_options"] = {"include_usage": True}
        request = urllib.request.Request(
            self._base_url + "/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            request_timeout = getattr(self, "_request_idle_timeout_seconds", 90.0)
            response = urllib.request.urlopen(request, timeout=request_timeout)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server returned HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                self.close()
                raise RuntimeError(
                    "llama-server made no streaming progress for "
                    f"{getattr(self, '_request_idle_timeout_seconds', 90.0):.0f} seconds. "
                    "The stalled server was stopped; reload the model before retrying."
                ) from error
            raise RuntimeError(f"Could not reach llama-server: {error.reason}") from error
        except TimeoutError as error:
            self.close()
            raise RuntimeError(
                "llama-server made no streaming progress for "
                f"{getattr(self, '_request_idle_timeout_seconds', 90.0):.0f} seconds. "
                "The stalled server was stopped; reload the model before retrying."
            ) from error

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
            offloaded = getattr(self.bridge, "gpu_layers_offloaded", None)
            total = getattr(self.bridge, "gpu_layers_total", None)
            if offloaded is not None:
                health["gpu_layers_offloaded"] = offloaded
            if total is not None:
                health["gpu_layers_total"] = total
            adapter_backend = getattr(self.bridge, "gpu_adapter_backend", None)
            adapter_name = getattr(self.bridge, "gpu_adapter_name", None)
            driver_version = getattr(self.bridge, "gpu_driver_version", None)
            feature_level = getattr(self.bridge, "gpu_feature_level", None)
            if adapter_backend is not None:
                health["gpu_adapter_backend"] = adapter_backend
            if adapter_name is not None:
                health["gpu_adapter_name"] = adapter_name
            if driver_version is not None:
                health["gpu_driver_version"] = driver_version
            if feature_level is not None:
                health["gpu_feature_level"] = f"0x{feature_level:04x}"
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
                presence_penalty = 2.0 if getattr(self.bridge, "active_backend", "") == "new1-native-q4-cpu" else 0.0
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
    parser = argparse.ArgumentParser(description="OpenAI-compatible local inference runtime.")
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--daemon", help="Path to the NEW_1 inference_daemon executable.")
    backend.add_argument("--llama-server", help="Path to the complete upstream llama-server executable.")
    parser.add_argument("--model", required=True, help="Path to a GGUF model.")
    parser.add_argument("--model-id", default=None, help="Model ID advertised to OpenAI-compatible clients.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--native-q4-model-dir", default=None,
                        help="Optional pinned Qwen3.5 native H128/Q4-G32-DOT4 model directory.")
    parser.add_argument("--native-q4-weights", default=None,
                        help="Native Q4 model.q35h path; defaults to <model-dir>/model.q35h.")
    parser.add_argument("--gpu-device", default="Radeon",
                        help="D3D11 adapter-name filter; default selects the Radeon adapter.")
    parser.add_argument("--gpu-layers", default="auto",
                        help="GPU layer placement: auto (fit VRAM), all, or a fixed layer count.")
    parser.add_argument("--require-gpu", action="store_true",
                        help="Fail startup if D3D11 cannot start; never silently fall back to CPU.")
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
    if (args.native_q4_model_dir or args.native_q4_weights) and not args.daemon:
        parser.error("The native Q4 backend requires --daemon.")
    if args.native_q4_model_dir:
        if not os.path.isdir(args.native_q4_model_dir):
            parser.error(f"Native Q4 model directory was not found: {args.native_q4_model_dir}")
        if not args.native_q4_weights:
            args.native_q4_weights = os.path.join(args.native_q4_model_dir, "model.q35h")
        if not os.path.isfile(args.native_q4_weights):
            parser.error(f"Native Q4 weights were not found: {args.native_q4_weights}")
    elif args.native_q4_weights:
        parser.error("--native-q4-weights requires --native-q4-model-dir.")

    if args.daemon:
        if args.require_gpu:
            parser.error("--require-gpu is available only with --llama-server.")
        daemon_command = [
            os.path.abspath(args.daemon), os.path.abspath(args.model), str(args.max_context)
        ]
        if args.native_q4_model_dir:
            daemon_command.extend([
                "--native-q4-model-dir", os.path.abspath(args.native_q4_model_dir),
                "--native-q4-weights", os.path.abspath(args.native_q4_weights),
                "--threads", str(args.threads),
            ])
        bridge = DaemonBridge(daemon_command)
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
                require_gpu=args.require_gpu,
            )
        except (OSError, RuntimeError, TimeoutError, ValueError) as error:
            parser.error(str(error))
    runtime_mode = getattr(bridge, "active_backend", "new1-llama.cpp-cpu")
    print(f"Inference backend: {runtime_mode}", flush=True)
    gpu_offloaded = getattr(bridge, "gpu_layers_offloaded", None)
    gpu_total = getattr(bridge, "gpu_layers_total", None)
    if gpu_offloaded is not None and gpu_total is not None:
        print(f"GPU model layers offloaded: {gpu_offloaded}/{gpu_total}", flush=True)
    gpu_adapter = getattr(bridge, "gpu_adapter_name", None)
    gpu_driver = getattr(bridge, "gpu_driver_version", None)
    gpu_feature = getattr(bridge, "gpu_feature_level", None)
    if gpu_adapter is not None:
        feature_text = f"0x{gpu_feature:04x}" if gpu_feature is not None else "unknown"
        print(
            f"GPU adapter: {gpu_adapter}; driver: {gpu_driver or 'unknown'}; "
            f"D3D11 feature level: {feature_text}",
            flush=True,
        )
    if args.require_gpu:
        print("Strict GPU qualification: CPU fallback disabled.", flush=True)
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except BaseException:
        # Do not orphan the already-started model process if the port is busy
        # or HTTP server construction fails for another reason.
        bridge.close()
        raise
    server.bridge = bridge  # type: ignore[attr-defined]
    server.model_id = model_id
    server.max_context_tokens = args.max_context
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
