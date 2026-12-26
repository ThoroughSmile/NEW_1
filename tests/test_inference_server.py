from __future__ import annotations

import http.client
import importlib.util
import json
import pathlib
import threading
import tempfile
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODULE_PATH = pathlib.Path(__file__).resolve().parents[1] / "tools" / "inference_server.py"
SPEC = importlib.util.spec_from_file_location("inference_server_under_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
server_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server_module)


class FakeLlamaProcess:
    def poll(self):
        return None



class FakeStartupProcess:
    def __init__(self, returncode: int | None = None) -> None:
        self.returncode = returncode

    def poll(self):
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -15

    def wait(self, timeout: float | None = None):
        return self.returncode

    def kill(self) -> None:
        self.returncode = -9


class FakeHealthResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class FakeLlamaApiHandler(BaseHTTPRequestHandler):
    last_payload: dict[str, Any] = {}

    def log_message(self, _fmt: str, *_args: Any) -> None:
        pass

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        type(self).last_payload = payload
        if payload.get("stream"):
            events = [
                {"choices": [{"delta": {"content": "Hello"}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": " world"}, "finish_reason": None}]},
                {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 2},
                },
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for event in events:
                record = "data: " + json.dumps(event, separators=(",", ":")) + "\n\n"
                self.wfile.write(record.encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True
            return

        body = json.dumps({
            "choices": [{
                "message": {"role": "assistant", "content": "Hello world"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2},
        }, separators=(",", ":")).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True


class FakeBridge:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.is_alive = True
        self.active_backend = "cpu"

    def request(self, messages, max_tokens, temperature, top_p, top_k, seed, on_chunk=None):
        self.calls.append({
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "stream": on_chunk is not None,
        })
        if on_chunk is not None:
            on_chunk("Hello")
            on_chunk(" world")
        return {
            "content": "Hello world",
            "finish_reason": "stop",
            "completion_tokens": 2,
            "prompt_tokens": 7,
        }


class InferenceServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = FakeBridge()
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server_module.Handler)
        cls.httpd.bridge = cls.bridge
        cls.httpd.model_id = "models/Qwen35-Q4_K_M.gguf"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)

    def request(self, method: str, path: str, payload: Any = None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        result = response.read()
        status = response.status
        content_type = response.getheader("Content-Type", "")
        connection.close()
        return status, content_type, result

    def test_runtime_context_ceiling_is_32k(self) -> None:
        self.assertEqual(server_module.MAX_CONTEXT_TOKENS, 32768)
        self.assertLessEqual(32768, server_module.MAX_CONTEXT_TOKENS)
        self.assertGreater(32769, server_module.MAX_CONTEXT_TOKENS)

    def test_health_and_models_endpoints(self) -> None:
        status, _, body = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ok")
        self.assertEqual(json.loads(body)["runtime_mode"], "cpu")

        self.bridge.active_backend = "cpu-fallback"
        status, _, body = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["runtime_mode"], "cpu-fallback")
        self.bridge.active_backend = "cpu"

        status, _, body = self.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["data"][0]["id"], "models/Qwen35-Q4_K_M.gguf")

    def test_health_reports_an_exited_daemon(self) -> None:
        self.bridge.is_alive = False
        try:
            status, _, body = self.request("GET", "/health")
            self.assertEqual(status, 503)
            self.assertEqual(json.loads(body)["status"], "error")
            status, _, body = self.request("GET", "/v1/models")
            self.assertEqual(status, 503)
            self.assertEqual(json.loads(body)["error"]["type"], "server_error")
        finally:
            self.bridge.is_alive = True

    def test_non_stream_chat_completion_and_usage(self) -> None:
        payload = {
            "model": "models/Qwen35-Q4_K_M.gguf",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Say hello."},
            ],
            "max_tokens": 12,
            "temperature": 0.2,
            "top_p": 0.8,
            "top_k": 10,
            "seed": 123,
        }
        status, content_type, body = self.request("POST", "/v1/chat/completions", payload)
        self.assertEqual(status, 200)
        self.assertIn("application/json", content_type)
        result = json.loads(body)
        self.assertEqual(result["choices"][0]["message"]["content"], "Hello world")
        self.assertEqual(result["model"], "models/Qwen35-Q4_K_M.gguf")
        self.assertEqual(result["usage"]["total_tokens"], 9)
        self.assertEqual(self.bridge.calls[-1]["messages"][1]["content"], "Say hello.")
        self.assertEqual(self.bridge.calls[-1]["seed"], 123)

    def test_workspace_max_output_tokens_alias(self) -> None:
        payload = {
            "messages": [{"role": "user", "content": "Respect the output limit."}],
            "max_output_tokens": 73,
        }
        status, _, body = self.request("POST", "/v1/chat/completions", payload)
        self.assertEqual(status, 200, body.decode("utf-8"))
        self.assertEqual(self.bridge.calls[-1]["max_tokens"], 73)

    def test_sse_streaming(self) -> None:
        payload = {
            "messages": [{"role": "user", "content": "Stream please."}],
            "stream": True,
            "max_tokens": 8,
        }
        status, content_type, body = self.request("POST", "/v1/chat/completions", payload)
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", content_type)
        text = body.decode("utf-8")
        self.assertIn('"content":"Hello"', text)
        self.assertIn('"content":" world"', text)
        self.assertIn('"finish_reason":"stop"', text)
        self.assertIn('"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9}', text)
        self.assertIn("data: [DONE]", text)

    def test_rejects_invalid_json_shapes_and_parameters(self) -> None:
        for payload in (
            [],
            {},
            {"messages": []},
            {"messages": [{"role": "tool", "content": "bad"}]},
            {"messages": [{"role": "user", "content": 42}]},
            {"messages": [{"role": "user", "content": "x"}], "temperature": -1},
            {"messages": [{"role": "user", "content": "x"}], "top_p": 0},
            {"messages": [{"role": "user", "content": "x"}], "max_tokens": 0},
            {"messages": [{"role": "user", "content": "x"}], "model": "other"},
        ):
            status, _, body = self.request("POST", "/v1/chat/completions", payload)
            self.assertEqual(status, 400, body.decode("utf-8"))


    def test_llama_server_bridge_non_streaming_response(self) -> None:
        api = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlamaApiHandler)
        thread = threading.Thread(target=api.serve_forever, daemon=True)
        thread.start()
        bridge = object.__new__(server_module.LlamaServerBridge)
        bridge._base_url = f"http://127.0.0.1:{api.server_address[1]}"
        bridge._process = FakeLlamaProcess()
        try:
            result = bridge.request(
                [{"role": "user", "content": "Say hello."}],
                max_tokens=12,
                temperature=0.0,
                top_p=1.0,
                top_k=1,
                seed=123,
            )
            self.assertEqual(result["content"], "Hello world")
            self.assertEqual(result["finish_reason"], "stop")
            self.assertEqual(result["prompt_tokens"], 7)
            self.assertEqual(result["completion_tokens"], 2)
            self.assertEqual(FakeLlamaApiHandler.last_payload["model"], "local-model")
        finally:
            api.shutdown()
            api.server_close()
            thread.join(timeout=2)

    def test_llama_server_bridge_streaming_response(self) -> None:
        api = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlamaApiHandler)
        thread = threading.Thread(target=api.serve_forever, daemon=True)
        thread.start()
        bridge = object.__new__(server_module.LlamaServerBridge)
        bridge._base_url = f"http://127.0.0.1:{api.server_address[1]}"
        bridge._process = FakeLlamaProcess()
        chunks: list[str] = []
        try:
            result = bridge.request(
                [{"role": "user", "content": "Stream hello."}],
                max_tokens=12,
                temperature=0.0,
                top_p=1.0,
                top_k=1,
                seed=123,
                on_chunk=chunks.append,
            )
            self.assertEqual(chunks, ["Hello", " world"])
            self.assertEqual(result["content"], "Hello world")
            self.assertEqual(result["finish_reason"], "stop")
            self.assertEqual(result["prompt_tokens"], 7)
            self.assertEqual(result["completion_tokens"], 2)
            self.assertEqual(FakeLlamaApiHandler.last_payload["model"], "local-model")
            self.assertTrue(FakeLlamaApiHandler.last_payload["stream"])
        finally:
            api.shutdown()
            api.server_close()
            thread.join(timeout=2)


    def _create_fake_llama_runtime_files(self, root: pathlib.Path) -> tuple[str, str]:
        executable = root / "llama-server.exe"
        model = root / "qwen.gguf"
        executable.write_bytes(b"fake executable")
        model.write_bytes(b"fake model")
        return str(executable), str(model)

    def test_d3d11_startup_uses_radeon_and_reports_gpu_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable, model = self._create_fake_llama_runtime_files(pathlib.Path(temporary))
            process = FakeStartupProcess()
            with (
                patch.object(server_module.subprocess, "Popen", return_value=process) as popen,
                patch.object(
                    server_module.urllib.request,
                    "urlopen",
                    return_value=FakeHealthResponse(),
                ),
            ):
                bridge = server_module.LlamaServerBridge(
                    executable, model, max_context=4096,
                    gpu_device="Radeon", gpu_layers="auto",
                    startup_timeout=5.0,
                )
                try:
                    self.assertEqual(bridge.active_backend, "d3d11")
                    command = popen.call_args.args[0]
                    environment = popen.call_args.kwargs["env"]
                    self.assertEqual(command[command.index("--n-gpu-layers") + 1], "auto")
                    self.assertEqual(environment["GGML_D3D11_ONLY"], "Radeon")
                    self.assertNotIn("GGML_D3D11_DISABLE", environment)
                finally:
                    bridge.close()
                    pathlib.Path(bridge._log_path).unlink(missing_ok=True)

    def test_d3d11_startup_failure_retries_cpu_and_reports_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable, model = self._create_fake_llama_runtime_files(pathlib.Path(temporary))
            gpu_process = FakeStartupProcess(returncode=1)
            cpu_process = FakeStartupProcess()
            with (
                patch.object(
                    server_module.subprocess,
                    "Popen",
                    side_effect=[gpu_process, cpu_process],
                ) as popen,
                patch.object(
                    server_module.urllib.request,
                    "urlopen",
                    return_value=FakeHealthResponse(),
                ),
            ):
                bridge = server_module.LlamaServerBridge(
                    executable, model, max_context=4096,
                    gpu_device="Radeon", gpu_layers="auto",
                    startup_timeout=5.0,
                )
                try:
                    self.assertEqual(bridge.active_backend, "cpu-fallback")
                    self.assertEqual(popen.call_count, 2)
                    gpu_command = popen.call_args_list[0].args[0]
                    cpu_command = popen.call_args_list[1].args[0]
                    gpu_environment = popen.call_args_list[0].kwargs["env"]
                    cpu_environment = popen.call_args_list[1].kwargs["env"]
                    self.assertEqual(
                        gpu_command[gpu_command.index("--n-gpu-layers") + 1],
                        "auto",
                    )
                    self.assertEqual(
                        cpu_command[cpu_command.index("--n-gpu-layers") + 1],
                        "0",
                    )
                    self.assertEqual(gpu_environment["GGML_D3D11_ONLY"], "Radeon")
                    self.assertNotIn("GGML_D3D11_DISABLE", gpu_environment)
                    self.assertEqual(cpu_environment["GGML_D3D11_DISABLE"], "1")
                    self.assertNotIn("GGML_D3D11_ONLY", cpu_environment)
                finally:
                    bridge.close()
                    pathlib.Path(bridge._log_path).unlink(missing_ok=True)

    def test_explicit_zero_gpu_layers_starts_cpu_without_gpu_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable, model = self._create_fake_llama_runtime_files(pathlib.Path(temporary))
            process = FakeStartupProcess()
            with (
                patch.object(server_module.subprocess, "Popen", return_value=process) as popen,
                patch.object(
                    server_module.urllib.request,
                    "urlopen",
                    return_value=FakeHealthResponse(),
                ),
            ):
                bridge = server_module.LlamaServerBridge(
                    executable, model, max_context=4096,
                    gpu_device="Radeon", gpu_layers="0",
                    startup_timeout=5.0,
                )
                try:
                    self.assertEqual(bridge.active_backend, "cpu")
                    self.assertEqual(popen.call_count, 1)
                    command = popen.call_args.args[0]
                    environment = popen.call_args.kwargs["env"]
                    self.assertEqual(command[command.index("--n-gpu-layers") + 1], "0")
                    self.assertEqual(environment["GGML_D3D11_DISABLE"], "1")
                    self.assertNotIn("GGML_D3D11_ONLY", environment)
                finally:
                    bridge.close()
                    pathlib.Path(bridge._log_path).unlink(missing_ok=True)

    def test_daemon_bridge_subprocess_protocol(self) -> None:
        import sys

        fake_daemon = pathlib.Path(__file__).with_name("fake_inference_daemon.py")
        bridge = server_module.DaemonBridge([sys.executable, str(fake_daemon)])
        try:
            chunks: list[str] = []
            result = bridge.request(
                [{"role": "user", "content": "protocol test"}],
                max_tokens=6,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                seed=77,
                on_chunk=chunks.append,
            )
            self.assertEqual(result["content"], "fake responseé")
            self.assertEqual(chunks, ["fake response", "é"])
            self.assertEqual(result["finish_reason"], "stop")
            self.assertEqual(result["completion_tokens"], 3)
            self.assertEqual(result["prompt_tokens"], 5)
            second = bridge.request(
                [{"role": "user", "content": "second request"}],
                max_tokens=3,
                temperature=0.5,
                top_p=0.9,
                top_k=10,
                seed=78,
            )
            self.assertEqual(second["content"], "fake responseé")

            with self.assertRaisesRegex(RuntimeError, "callback failed"):
                bridge.request(
                    [{"role": "user", "content": "callback failure"}],
                    max_tokens=3,
                    temperature=0.5,
                    top_p=0.9,
                    top_k=10,
                    seed=79,
                    on_chunk=lambda _piece: (_ for _ in ()).throw(RuntimeError("callback failed")),
                )
            third = bridge.request(
                [{"role": "user", "content": "after callback failure"}],
                max_tokens=3,
                temperature=0.5,
                top_p=0.9,
                top_k=10,
                seed=80,
            )
            self.assertEqual(third["content"], "fake responseé")
        finally:
            bridge.close()

    def test_unknown_paths(self) -> None:
        status, _, _ = self.request("GET", "/missing")
        self.assertEqual(status, 404)
        status, _, _ = self.request("POST", "/v1/completions", {})
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
