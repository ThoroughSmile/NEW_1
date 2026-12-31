from __future__ import annotations
import hashlib,importlib.util,json,sys,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
SCRIPT=Path(__file__).resolve().parents[1]/"tools"/"package_runtime.py"
SPEC=importlib.util.spec_from_file_location("new1_package_runtime_test",SCRIPT)
assert SPEC and SPEC.loader
module=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(module)

class NativeOnlyPackageTests(unittest.TestCase):
    def make_package(self,root:Path,reference=False):
        build,output,deps=root/"build",root/"output",root/"deps"
        build.mkdir();output.mkdir();deps.mkdir()
        (build/"inference_daemon.exe").write_bytes(b"MZ Native Q4 daemon")
        (build/"CMakeCache.txt").write_text(
            "INFERENCE_ENABLE_NATIVE_Q4_BACKEND:BOOL=ON\n"
            +"INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS:BOOL="+("ON" if reference else "OFF")+"\n")
        for name in ("vcomp140.dll","vcruntime140.dll","msvcp140.dll"):
            (deps/name).write_bytes(b"MZ"+name.encode())
        def fake_pyinstaller(command,check):
            self.assertTrue(check)
            dest=Path(command[command.index("--distpath")+1]);dest.mkdir(parents=True,exist_ok=True)
            (dest/"inference_server.exe").write_bytes(b"MZ Native Q4 server")
        argv=["package_runtime.py","--build-dir",str(build),"--output-dir",str(output),
              "--runtime-dll-dir",str(deps),"--version","test.1"]
        with patch.object(sys,"argv",argv),patch.object(module.platform,"system",return_value="Windows"), \
             patch.object(module.platform,"machine",return_value="AMD64"), \
             patch.object(module.subprocess,"run",side_effect=fake_pyinstaller):
            module.main()
        return output/"package-windows-x64-test.1",output/"inference-runtime-windows-x64-test.1.zip"

    def test_native_package_contains_no_fallback_or_llama_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            package,archive=self.make_package(Path(temp))
            ws=json.loads((package/"workspace-runtime.json").read_text())
            manifest=json.loads((package/"runtime-manifest.json").read_text())
            self.assertEqual(ws["execution_engine"],"new1-native-q4-cpu")
            self.assertNotIn("fallback_engine",ws);self.assertNotIn("fallback_arguments",ws)
            self.assertEqual(manifest["cpu_engine"],"new1-native-q4-cpu")
            files={p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file()}
            self.assertFalse(any("llama" in p.casefold() for p in files))
            self.assertIn("bin/inference_server.exe",files);self.assertIn("bin/inference_daemon.exe",files)
            with zipfile.ZipFile(archive) as zipped:self.assertEqual(set(zipped.namelist()),files)
            for name,entry in manifest["files"].items():
                data=(package/"bin"/name).read_bytes()
                self.assertEqual(len(data),entry["size"])
                self.assertEqual(hashlib.sha256(data).hexdigest(),entry["sha256"])

    def test_reference_build_is_rejected_by_runtime_packager(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);build=root/"build";out=root/"out";deps=root/"deps"
            build.mkdir();out.mkdir();deps.mkdir()
            (build/"CMakeCache.txt").write_text("INFERENCE_ENABLE_NATIVE_Q4_BACKEND:BOOL=ON\nINFERENCE_BUILD_LLAMA_CPP_BENCHMARKS:BOOL=ON\n")
            argv=["package_runtime.py","--build-dir",str(build),"--output-dir",str(out),"--runtime-dll-dir",str(deps)]
            with patch.object(sys,"argv",argv):
                with self.assertRaisesRegex(SystemExit,"configured with llama.cpp reference benchmarks"):module.main()

    def test_runtime_packager_requires_native_q4(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);build=root/"build";out=root/"out";deps=root/"deps"
            build.mkdir();out.mkdir();deps.mkdir()
            (build/"CMakeCache.txt").write_text("INFERENCE_ENABLE_NATIVE_Q4_BACKEND:BOOL=OFF\n")
            argv=["package_runtime.py","--build-dir",str(build),"--output-dir",str(out),"--runtime-dll-dir",str(deps)]
            with patch.object(sys,"argv",argv):
                with self.assertRaisesRegex(SystemExit,"mandatory Native Q4 enabled"):module.main()

if __name__=="__main__":unittest.main()
