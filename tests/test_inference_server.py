from __future__ import annotations
import io,sys,unittest
from pathlib import Path
from unittest.mock import patch
TOOLS=Path(__file__).resolve().parents[1]/"tools"
sys.path.insert(0,str(TOOLS))
import inference_server

class FakeProcess:
    def __init__(self,*args,**kwargs):
        self.stdin=io.BytesIO();self.stdout=io.BytesIO(b"READY\n");self.returncode=None
    def poll(self): return self.returncode
    def terminate(self): self.returncode=0
    def wait(self,timeout=None): self.returncode=0;return 0
    def kill(self): self.returncode=-9

class DirectGgufTests(unittest.TestCase):
    def test_bridge_accepts_selected_gguf_without_external_checkpoint_arguments(self):
        command=["fake-daemon","C:/models/my-qwen.gguf","4096"]
        with patch.object(inference_server.subprocess,"Popen",side_effect=FakeProcess):
            bridge=inference_server.DaemonBridge(command)
            try:
                self.assertEqual(bridge.active_backend,"new1-gguf-cpu")
                self.assertTrue(bridge.supports_sampling_options)
            finally: bridge.close()
    def test_bridge_does_not_inject_an_alternate_backend(self):
        with patch.object(inference_server.subprocess,"Popen",side_effect=FakeProcess) as popen:
            bridge=inference_server.DaemonBridge(["fake-daemon","model.gguf","4096"])
            try:
                actual=popen.call_args.args[0]
                self.assertNotIn("--llama-server",actual)
                self.assertNotIn("--native-q4-model-dir",actual)
                self.assertNotIn("--native-q4-weights",actual)
            finally: bridge.close()
    def test_missing_presence_penalty_uses_neutral_default(self):
        self.assertEqual(inference_server.resolve_presence_penalty(None), 0.0)
    def test_explicit_presence_penalty_is_preserved(self):
        self.assertEqual(inference_server.resolve_presence_penalty(0.75), 0.75)
    def test_presence_penalty_rejects_values_outside_api_range(self):
        for value in (-0.01, 2.01, True, "1"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    inference_server.resolve_presence_penalty(value)
    def test_server_has_no_fixed_checkpoint_cli_or_fallback(self):
        source=(TOOLS/"inference_server.py").read_text(encoding="utf-8")
        self.assertNotIn("--native-q4-model-dir",source)
        self.assertNotIn("--native-q4-weights",source)
        self.assertNotIn("class LlamaServerBridge",source)
        self.assertNotIn("--llama-server",source)
        self.assertNotIn("cpu-fallback",source)
        self.assertIn('parser.add_argument("--model", required=True',source)

if __name__=="__main__": unittest.main()
