from __future__ import annotations
import hashlib,importlib.util,json,sys,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
SCRIPT=Path(__file__).resolve().parents[1]/"tools"/"package_runtime.py"
SPEC=importlib.util.spec_from_file_location("new1_package_runtime_test",SCRIPT)
assert SPEC and SPEC.loader
module=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(module)

class DirectGgufPackageTests(unittest.TestCase):
    def make_package(self,root:Path):
        build,output,deps=root/"build",root/"output",root/"deps"
        build.mkdir();output.mkdir();deps.mkdir()
        (build/"licenses").mkdir()
        (build/"licenses"/"utf8proc.txt").write_text("utf8proc license fixture")
        (build/"inference_daemon.exe").write_bytes(b"MZ direct GGUF daemon")
        (build/"CMakeCache.txt").write_text(
            "INFERENCE_ENABLE_NATIVE_Q4_BACKEND:BOOL=OFF\n"
            "INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS:BOOL=OFF\n")
        for name in ("vcruntime140.dll","msvcp140.dll"):
            (deps/name).write_bytes(b"MZ"+name.encode())
        def fake_pyinstaller(command,check):
            self.assertTrue(check)
            dest=Path(command[command.index("--distpath")+1]);dest.mkdir(parents=True,exist_ok=True)
            (dest/"inference_server.exe").write_bytes(b"MZ direct GGUF server")
        argv=["package_runtime.py","--build-dir",str(build),"--output-dir",str(output),
              "--runtime-dll-dir",str(deps),"--version","test.1"]
        with patch.object(sys,"argv",argv),patch.object(module.platform,"system",return_value="Windows"), \
             patch.object(module.platform,"machine",return_value="AMD64"), \
             patch.object(module.subprocess,"run",side_effect=fake_pyinstaller):
            module.main()
        return output/"package-windows-x64-test.1",output/"inference-runtime-windows-x64-test.1.zip"

    def test_package_uses_selected_gguf_without_checkpoint_or_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            package,archive=self.make_package(Path(temp))
            ws=json.loads((package/"workspace-runtime.json").read_text())
            manifest=json.loads((package/"runtime-manifest.json").read_text())
            self.assertEqual(ws["execution_engine"],"new1-gguf-cpu")
            self.assertEqual(ws["assets"],[])
            self.assertNotIn("model_sha256",ws["model_profile"])
            self.assertNotIn("fallback_engine",ws)
            self.assertNotIn("fallback_arguments",ws)
            self.assertEqual(manifest["cpu_engine"],"new1-gguf-cpu")
            self.assertTrue(manifest["gguf_cpu_engine"]["built"])
            self.assertEqual(manifest["gguf_cpu_engine"]["model_weights"],"selected_gguf")
            files={p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file()}
            self.assertFalse(any("llama" in p.casefold() for p in files))
            self.assertIn("bin/inference_server.exe",files)
            self.assertIn("bin/inference_daemon.exe",files)
            self.assertIn("bin/licenses/utf8proc.txt",files)
            with zipfile.ZipFile(archive) as zipped:
                self.assertEqual(set(zipped.namelist()),files)
            for name,entry in manifest["files"].items():
                data=(package/"bin"/name).read_bytes()
                self.assertEqual(len(data),entry["size"])
                self.assertEqual(hashlib.sha256(data).hexdigest(),entry["sha256"])

    def test_optional_external_checkpoint_build_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);build=root/"build";out=root/"out";deps=root/"deps"
            build.mkdir();out.mkdir();deps.mkdir()
            (build/"CMakeCache.txt").write_text(
                "INFERENCE_ENABLE_NATIVE_Q4_BACKEND:BOOL=ON\n"
                "INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS:BOOL=OFF\n")
            argv=["package_runtime.py","--build-dir",str(build),"--output-dir",str(out),"--runtime-dll-dir",str(deps)]
            with patch.object(sys,"argv",argv):
                with self.assertRaisesRegex(SystemExit,"direct GGUF CPU executor"):
                    module.main()

    def test_build_without_an_explicit_direct_gguf_setting_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);build=root/"build";out=root/"out";deps=root/"deps"
            build.mkdir();out.mkdir();deps.mkdir()
            (build/"CMakeCache.txt").write_text("INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS:BOOL=OFF\n")
            argv=["package_runtime.py","--build-dir",str(build),"--output-dir",str(out),"--runtime-dll-dir",str(deps)]
            with patch.object(sys,"argv",argv):
                with self.assertRaisesRegex(SystemExit,"direct GGUF CPU executor"):
                    module.main()

if __name__=="__main__":unittest.main()
