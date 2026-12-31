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
        self.response_content = "Hello world"
        self.is_alive = True
        self.supports_template_options = False
        self.supports_sampling_options = True
        self.supports_native_timing = False
        self.active_backend = "cpu"
        self.gpu_layers_offloaded = None
        self.gpu_layers_total = None
        self.gpu_adapter_backend = None
        self.gpu_adapter_name = None
        self.gpu_driver_version = None
        self.gpu_feature_level = None

    def request(
        self, messages, max_tokens, temperature, top_p, top_k, seed, on_chunk=None,
        *, chat_template_kwargs=None, presence_penalty=0.0, repeat_penalty=1.0,
    ):
        self.calls.append({
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "stream": on_chunk is not None,
            "chat_template_kwargs": chat_template_kwargs,
            "presence_penalty": presence_penalty,
            "repeat_penalty": repeat_penalty,
        })
        if on_chunk is not None and self.response_content:
            first, separator, remainder = self.response_content.partition(" ")
            on_chunk(first)
            if separator:
                on_chunk(separator + remainder)
        return {
            "content": self.response_content,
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
        self.assertEqual(json.loads(body)["max_context_tokens"], server_module.MAX_CONTEXT_TOKENS)

        self.bridge.active_backend = "cpu-fallback"
        status, _, body = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["runtime_mode"], "cpu-fallback")

        self.bridge.active_backend = "d3d11"
        self.bridge.gpu_layers_offloaded = 12
        self.bridge.gpu_layers_total = 27
        status, _, body = self.request("GET", "/health")
        self.assertEqual(status, 200)
        gpu_health = json.loads(body)
        self.assertEqual(gpu_health["runtime_mode"], "d3d11")
        self.assertEqual(gpu_health["gpu_layers_offloaded"], 12)
        self.assertEqual(gpu_health["gpu_layers_total"], 27)
        self.bridge.gpu_adapter_backend = "D3D110"
        self.bridge.gpu_adapter_name = "AMD Radeon R7 M460"
        self.bridge.gpu_driver_version = "31.0.12027.9001"
        self.bridge.gpu_feature_level = 0xB000
        status, _, body = self.request("GET", "/health")
        gpu_health = json.loads(body)
        self.assertEqual(gpu_health["gpu_adapter_backend"], "D3D110")
        self.assertEqual(gpu_health["gpu_adapter_name"], "AMD Radeon R7 M460")
        self.assertEqual(gpu_health["gpu_driver_version"], "31.0.12027.9001")
        self.assertEqual(gpu_health["gpu_feature_level"], "0xb000")

        self.bridge.active_backend = "cpu"
        self.bridge.gpu_layers_offloaded = None
        self.bridge.gpu_layers_total = None

        status, _, body = self.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["data"][0]["id"], "models/Qwen35-Q4_K_M.gguf")

    def test_workspace_runtime_discovery_and_capabilities(self) -> None:
        status, _, body = self.request("GET", "/workspace/v1/health")
        self.assertEqual(status, 200)
        health = json.loads(body)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["protocol"], "workspace_runtime_v1")
        self.assertEqual(health["protocol_version"], 1)

        status, _, body = self.request("GET", "/workspace/v1/capabilities")
        self.assertEqual(status, 200)
        capabilities = json.loads(body)
        self.assertIn("chat", capabilities["tasks"])
        self.assertIn("text", capabilities["input_modalities"])
        self.assertIn("max_output_tokens", capabilities["chat_options"])
        self.assertNotIn("thinking_mode", capabilities["chat_options"])
        self.assertIn("repeat_penalty", capabilities["chat_options"])
        self.assertIn("presence_penalty", capabilities["chat_options"])
        self.assertFalse(capabilities["tool_calling"])

        self.bridge.supports_template_options = True
        status, _, body = self.request("GET", "/workspace/v1/capabilities")
        self.assertIn("thinking_mode", json.loads(body)["chat_options"])
        self.bridge.supports_template_options = False

        status, _, body = self.request("GET", "/workspace/v1/models")
        self.assertEqual(status, 200)
        model = json.loads(body)["models"][0]
        self.assertEqual(model["id"], "models/Qwen35-Q4_K_M.gguf")
        self.assertTrue(model["loaded"])
        self.assertEqual(model["format"], "gguf")
        self.assertEqual(model["max_context_length"], server_module.MAX_CONTEXT_TOKENS)

    def test_workspace_native_chat_stream_uses_engine_neutral_events(self) -> None:
        status, content_type, body = self.request(
            "POST",
            "/workspace/v1/infer",
            {
                "task": "chat",
                "model": "models/Qwen35-Q4_K_M.gguf",
                "input": {"messages": [{"role": "user", "content": "Say hello."}]},
                "parameters": {
                    "max_output_tokens": 32,
                    "temperature": 0.2,
                    "top_p": 0.8,
                    "top_k": 10,
                    "repeat_penalty": 1.15,
                    "template_options": {"enable_thinking": False},
                },
                "stream": True,
            },
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", content_type)
        frames = [
            json.loads(line[6:])
            for line in body.decode("utf-8").splitlines()
            if line.startswith("data: {")
        ]
        event_types = [frame.get("type") for frame in frames]
        self.assertIn("progress", event_types)
        self.assertIn("text_delta", event_types)
        self.assertIn("usage", event_types)
        self.assertIn("finished", event_types)
        self.assertEqual("".join(
            frame["content"] for frame in frames if frame.get("type") == "text_delta"
        ), "Hello world")
        self.assertEqual(self.bridge.calls[-1]["max_tokens"], 32)
        self.assertEqual(self.bridge.calls[-1]["presence_penalty"], 0.0)
        self.assertEqual(self.bridge.calls[-1]["repeat_penalty"], 1.15)
        self.assertIsNone(self.bridge.calls[-1]["chat_template_kwargs"])

        self.bridge.supports_template_options = True
        status, _, body = self.request(
            "POST",
            "/workspace/v1/infer",
            {
                "task": "chat",
                "input": {"messages": [{"role": "user", "content": "Disable thinking."}]},
                "parameters": {"template_options": {"enable_thinking": False}},
                "stream": True,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.bridge.calls[-1]["chat_template_kwargs"], {"enable_thinking": False})
        self.bridge.supports_template_options = False

    def test_native_q4_default_chat_uses_normal_sampling_and_2048_token_budget(self) -> None:
        self.bridge.active_backend = "new1-native-q4-cpu"
        try:
            status, _, body = self.request(
                "POST", "/workspace/v1/infer",
                {
                    "task": "chat",
                    "input": {"messages": [{"role": "user", "content": "Reply with a greeting."}]},
                    "parameters": {}, "stream": False,
                },
            )
            self.assertEqual(status, 200, body.decode("utf-8"))
            self.assertTrue(json.loads(body)["output"]["text"].strip())
            call = self.bridge.calls[-1]
            self.assertEqual(call["max_tokens"], 2048)
            self.assertEqual(call["temperature"], 0.7)
            self.assertEqual(call["top_p"], 0.9)
            self.assertEqual(call["top_k"], 40)
            self.assertEqual(call["presence_penalty"], 2.0)
            self.assertEqual(call["repeat_penalty"], 1.0)
        finally:
            self.bridge.active_backend = "cpu"

    def test_output_budget_accepts_the_full_configured_context_ceiling(self) -> None:
        payload = {
            "messages": [{"role": "user", "content": "Check the configured response budget."}],
            "max_tokens": server_module.MAX_CONTEXT_TOKENS,
        }
        status, _, body = self.request("POST", "/v1/chat/completions", payload)
        self.assertEqual(status, 200, body.decode("utf-8"))
        self.assertEqual(self.bridge.calls[-1]["max_tokens"], server_module.MAX_CONTEXT_TOKENS)

        payload["max_tokens"] = server_module.MAX_CONTEXT_TOKENS + 1
        status, _, body = self.request("POST", "/v1/chat/completions", payload)
        self.assertEqual(status, 400)
        self.assertIn("between 1 and", json.loads(body)["error"]["message"])

    def test_workspace_model_reports_the_actual_started_context(self) -> None:
        self.httpd.max_context_tokens = 4096
        try:
            status, _, body = self.request("GET", "/workspace/v1/models")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["models"][0]["max_context_length"], 4096)
            status, _, body = self.request("GET", "/workspace/v1/health")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["max_context_tokens"], 4096)
        finally:
            del self.httpd.max_context_tokens

    def test_native_q4_uses_qwen_presence_penalty_default(self) -> None:
        self.bridge.active_backend = "new1-native-q4-cpu"
        try:
            status, _, _ = self.request(
                "POST",
                "/workspace/v1/infer",
                {
                    "task": "chat",
                    "model": "models/Qwen35-Q4_K_M.gguf",
                    "input": {"messages": [{"role": "user", "content": "Say hello."}]},
                    "parameters": {
                        "max_output_tokens": 2048,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": 20,
                        "repeat_penalty": 1.0,
                    },
                    "stream": True,
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(self.bridge.calls[-1]["presence_penalty"], 2.0)
            self.assertEqual(self.bridge.calls[-1]["repeat_penalty"], 1.0)
            self.assertEqual(self.bridge.calls[-1]["temperature"], 1.0)
            self.assertEqual(self.bridge.calls[-1]["top_p"], 1.0)
            self.assertEqual(self.bridge.calls[-1]["top_k"], 20)
        finally:
            self.bridge.active_backend = "cpu"

    def test_workspace_native_chat_reports_empty_completion_as_error(self) -> None:
        self.bridge.response_content = ""
        try:
            status, _, body = self.request(
                "POST",
                "/workspace/v1/infer",
                {
                    "task": "chat",
                    "model": "models/Qwen35-Q4_K_M.gguf",
                    "input": {"messages": [{"role": "user", "content": "Say hello."}]},
                    "parameters": {"max_output_tokens": 2048, "temperature": 0.1},
                    "stream": True,
                },
            )
            self.assertEqual(status, 200)
            frames = [
                json.loads(line[6:])
                for line in body.decode("utf-8").splitlines()
                if line.startswith("data: {")
            ]
            self.assertTrue(any(frame.get("type") == "error" for frame in frames))
            self.assertFalse(any(frame.get("type") == "finished" for frame in frames))
        finally:
            self.bridge.response_content = "Hello world"

    def test_workspace_native_chat_rejects_unsupported_inference_tasks(self) -> None:
        status, _, body = self.request(
            "POST",
            "/workspace/v1/infer",
            {"task": "image_generation", "input": {}, "parameters": {}, "stream": True},
        )
        self.assertEqual(status, 400)
        self.assertIn("chat task only", json.loads(body)["error"]["message"])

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

    def test_default_seed_uses_native_q4_compatible_signed_64_bit_range(self) -> None:
        expected_seed = (1 << 63) - 1
        with patch.object(server_module.secrets, "randbits", return_value=expected_seed) as random_bits:
            status, _, body = self.request(
                "POST",
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Use the default seed."}],
                    "max_tokens": 4,
                },
            )
        self.assertEqual(status, 200, body.decode("utf-8"))
        random_bits.assert_called_once_with(63)
        self.assertEqual(self.bridge.calls[-1]["seed"], expected_seed)

    def test_seed_rejects_values_outside_signed_64_bit_range(self) -> None:
        previous_call_count = len(self.bridge.calls)
        for seed in (-1, 1 << 63):
            with self.subTest(seed=seed):
                status, _, body = self.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "Invalid seed."}],
                        "seed": seed,
                    },
                )
                self.assertEqual(status, 400)
                self.assertIn(
                    "non-negative signed 64-bit integer",
                    json.loads(body)["error"]["message"],
                )
        self.assertEqual(len(self.bridge.calls), previous_call_count)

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

    def test_llama_server_bridge_forwards_chat_template_kwargs(self) -> None:
        api = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlamaApiHandler)
        thread = threading.Thread(target=api.serve_forever, daemon=True)
        thread.start()
        bridge = object.__new__(server_module.LlamaServerBridge)
        bridge._base_url = f"http://127.0.0.1:{api.server_address[1]}"
        bridge._process = FakeLlamaProcess()
        try:
            result = bridge.request(
                [{"role": "user", "content": "Reply without reasoning."}],
                max_tokens=32,
                temperature=0.0,
                top_p=1.0,
                top_k=1,
                seed=123,
                chat_template_kwargs={"enable_thinking": False},
            )
            self.assertEqual(result["content"], "Hello world")
            self.assertEqual(
                FakeLlamaApiHandler.last_payload["chat_template_kwargs"],
                {"enable_thinking": False},
            )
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
                patch.object(
                    server_module.LlamaServerBridge,
                    "_read_gpu_layer_offload",
                    return_value=(26, 27),
                ),
                patch.object(
                    server_module.LlamaServerBridge,
                    "_read_gpu_adapter_info",
                    return_value={
                    "backend": "D3D110",
                    "name": "AMD Radeon R7 M460",
                    "driver_version": "31.0.12027.9001",
                    "feature_level": 0xB000,
                },
                ),
            ):
                bridge = server_module.LlamaServerBridge(
                    executable, model, max_context=4096,
                    gpu_device="Radeon", gpu_layers="auto",
                    startup_timeout=5.0, require_gpu=True,
                )
                try:
                    self.assertEqual(bridge.active_backend, "d3d11")
                    self.assertEqual(bridge.gpu_layers_offloaded, 26)
                    self.assertEqual(bridge.gpu_layers_total, 27)
                    self.assertEqual(bridge.gpu_adapter_backend, "D3D110")
                    self.assertEqual(bridge.gpu_adapter_name, "AMD Radeon R7 M460")
                    self.assertEqual(bridge.gpu_driver_version, "31.0.12027.9001")
                    self.assertEqual(bridge.gpu_feature_level, 0xB000)
                    command = popen.call_args.args[0]
                    environment = popen.call_args.kwargs["env"]
                    self.assertEqual(command[command.index("--n-gpu-layers") + 1], "auto")
                    self.assertEqual(environment["GGML_D3D11_ONLY"], "Radeon")
                    self.assertNotIn("GGML_D3D11_DISABLE", environment)
                    self.assertEqual(command[command.index("--verbosity") + 1], "3")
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

    def test_daemon_bridge_idle_timeout_stops_a_stalled_child(self) -> None:
        import sys

        bridge = server_module.DaemonBridge(
            [
                sys.executable,
                "-c",
                "import time; print('READY', flush=True); time.sleep(5)",
            ],
            idle_timeout_seconds=0.05,
        )
        with self.assertRaisesRegex(RuntimeError, "no protocol progress"):
            bridge.request(
                [{"role": "user", "content": "stall test"}],
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                seed=7,
            )
        self.assertFalse(bridge.is_alive)

    def test_daemon_bridge_subprocess_protocol(self) -> None:
        import sys

        fake_daemon = pathlib.Path(__file__).with_name("fake_inference_daemon.py")
        bridge = server_module.DaemonBridge([sys.executable, str(fake_daemon)])
        try:
            self.assertEqual(bridge.active_backend, "new1-llama.cpp-cpu")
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


    def test_required_d3d11_failure_never_starts_cpu_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable, model = self._create_fake_llama_runtime_files(pathlib.Path(temporary))
            gpu_process = FakeStartupProcess(returncode=1)
            with patch.object(
                server_module.subprocess, "Popen", return_value=gpu_process
            ) as popen:
                with self.assertRaisesRegex(
                    RuntimeError, "--require-gpu is active, so CPU fallback was not started"
                ):
                    server_module.LlamaServerBridge(
                        executable, model, max_context=4096,
                        gpu_device="Radeon", gpu_layers="auto",
                        startup_timeout=5.0, require_gpu=True,
                    )
                self.assertEqual(popen.call_count, 1)
                environment = popen.call_args.kwargs["env"]
                self.assertEqual(environment["GGML_D3D11_ONLY"], "Radeon")
                self.assertNotIn("GGML_D3D11_DISABLE", environment)

    def test_required_d3d11_rejects_cpu_only_and_software_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable, model = self._create_fake_llama_runtime_files(pathlib.Path(temporary))
            for kwargs, message in (
                ({"gpu_layers": "0"}, "CPU-only"),
                ({"gpu_device": "Microsoft Basic Render Driver"}, "software WARP"),
                ({"gpu_device": ""}, "physical adapter-name filter"),
            ):
                options = {
                    "gpu_device": "Radeon",
                    "gpu_layers": "auto",
                    "startup_timeout": 5.0,
                    "require_gpu": True,
                }
                options.update(kwargs)
                with self.subTest(options=options):
                    with self.assertRaisesRegex(ValueError, message):
                        server_module.LlamaServerBridge(
                            executable, model, max_context=4096, **options
                        )

    def test_required_d3d11_rejects_ready_server_without_offloaded_layers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable, model = self._create_fake_llama_runtime_files(pathlib.Path(temporary))
            gpu_process = FakeStartupProcess()
            with (
                patch.object(server_module.subprocess, "Popen", return_value=gpu_process) as popen,
                patch.object(
                    server_module.urllib.request,
                    "urlopen",
                    return_value=FakeHealthResponse(),
                ),
                patch.object(
                    server_module.LlamaServerBridge,
                    "_read_gpu_layer_offload",
                    return_value=None,
                ),
                patch.object(
                    server_module.LlamaServerBridge,
                    "_read_gpu_adapter_info",
                    return_value={
                    "backend": "D3D110",
                    "name": "AMD Radeon R7 M460",
                    "driver_version": "31.0.12027.9001",
                    "feature_level": 0xB000,
                },
                ),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "did not confirm any model layers offloaded"
                ):
                    server_module.LlamaServerBridge(
                        executable, model, max_context=4096,
                        gpu_device="Radeon", gpu_layers="auto",
                        startup_timeout=5.0, require_gpu=True,
                    )
                self.assertEqual(popen.call_count, 1)

    def test_d3d11_adapter_log_parser_reads_identity_driver_and_feature_level(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log_path = pathlib.Path(temporary) / "llama-server.log"
            log_path.write_text(
                "ggml_d3d11: D3D110 = AMD Radeon R7 M460 | Direct3D 11 | "
                "driver 31.0.12027.9001 | feature level b000, cs_5_0 | 8 UAVs | "
                "discrete | 1024 MiB | build Jan 01 2026 00:00:00\n",
                encoding="utf-8",
            )
            bridge = object.__new__(server_module.LlamaServerBridge)
            bridge._log_path = str(log_path)
            bridge._log_stream = open(log_path, "ab")
            try:
                self.assertEqual(
                    bridge._read_gpu_adapter_info(),
                    {
                        "backend": "D3D110",
                        "name": "AMD Radeon R7 M460",
                        "driver_version": "31.0.12027.9001",
                        "feature_level": 0xB000,
                    },
                )
            finally:
                bridge._log_stream.close()

    def test_d3d11_adapter_log_parser_returns_none_when_banner_is_absent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log_path = pathlib.Path(temporary) / "llama-server.log"
            log_path.write_text("llama_model_loader: offloaded 26/27 layers to GPU\n", encoding="utf-8")
            bridge = object.__new__(server_module.LlamaServerBridge)
            bridge._log_path = str(log_path)
            bridge._log_stream = open(log_path, "ab")
            try:
                self.assertIsNone(bridge._read_gpu_adapter_info())
            finally:
                bridge._log_stream.close()

    def test_offload_log_parser_reads_pinned_llama_cpp_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log_path = pathlib.Path(temporary) / "llama-server.log"
            log_path.write_text(
                "llama_model_loader: offloaded 26/27 layers to GPU\n",
                encoding="utf-8",
            )
            bridge = object.__new__(server_module.LlamaServerBridge)
            bridge._log_path = str(log_path)
            bridge._log_stream = open(log_path, "ab")
            try:
                self.assertEqual(bridge._read_gpu_layer_offload(), (26, 27))
            finally:
                bridge._log_stream.close()

    def test_required_d3d11_rejects_adapter_mismatch_software_and_old_feature_level(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable, model = self._create_fake_llama_runtime_files(pathlib.Path(temporary))
            invalid_adapters = [
                (
                    {"backend":"D3D110","name":"AMD Radeon RX 7600","driver_version":"x","feature_level":0xB000},
                    "does not match the required adapter filter",
                ),
                (
                    {"backend":"D3D110","name":"Microsoft Basic Render Driver","driver_version":"x","feature_level":0xB000},
                    "selected software adapter",
                ),
                (
                    {"backend":"D3D110","name":"AMD Radeon R7 M460","driver_version":"x","feature_level":0xA000},
                    "feature level 11_0 is required",
                ),
            ]
            for adapter, message in invalid_adapters:
                with self.subTest(adapter=adapter):
                    with (
                        patch.object(server_module.subprocess, "Popen", return_value=FakeStartupProcess()) as popen,
                        patch.object(
                            server_module.urllib.request,
                            "urlopen",
                            return_value=FakeHealthResponse(),
                        ),
                        patch.object(
                            server_module.LlamaServerBridge,
                            "_read_gpu_adapter_info",
                            return_value=adapter,
                        ),
                        patch.object(
                            server_module.LlamaServerBridge,
                            "_read_gpu_layer_offload",
                            return_value=(26, 27),
                        ),
                    ):
                        with self.assertRaisesRegex(RuntimeError, message):
                            server_module.LlamaServerBridge(
                                executable, model, max_context=4096,
                                gpu_device="Radeon R7 M460", gpu_layers="auto",
                                startup_timeout=5.0, require_gpu=True,
                            )
                        self.assertEqual(popen.call_count, 1)

if __name__ == "__main__":
    unittest.main()
