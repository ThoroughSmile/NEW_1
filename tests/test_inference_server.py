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

class NativeOnlyTests(unittest.TestCase):
    def test_bridge_rejects_missing_native_arguments_before_spawning(self):
        with patch.object(inference_server.subprocess,"Popen") as popen:
            with self.assertRaisesRegex(ValueError,"No alternate execution backend"):
                inference_server.DaemonBridge(["fake-daemon"])
            popen.assert_not_called()
    def test_bridge_identity_is_always_native_q4(self):
        command=["fake-daemon","--native-q4-model-dir","assets","--native-q4-weights","assets/model.q35h"]
        with patch.object(inference_server.subprocess,"Popen",side_effect=FakeProcess):
            bridge=inference_server.DaemonBridge(command)
            try:
                self.assertEqual(bridge.active_backend,"new1-native-q4-cpu")
                self.assertTrue(bridge.supports_sampling_options)
            finally: bridge.close()
    def test_no_llama_server_or_retry_code_remains(self):
        source=(TOOLS/"inference_server.py").read_text(encoding="utf-8")
        self.assertNotIn("class LlamaServerBridge",source)
        self.assertNotIn("--llama-server",source)
        self.assertNotIn("cpu-fallback",source)
        self.assertIn('parser.add_argument("--native-q4-model-dir", required=True',source)
        self.assertIn('parser.add_argument("--native-q4-weights", required=True',source)

if __name__=="__main__": unittest.main()
