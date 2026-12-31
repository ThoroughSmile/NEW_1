from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "tools" / "package_runtime.py"
SPEC = importlib.util.spec_from_file_location("package_runtime_under_test", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
package_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(package_module)


class RuntimePackageBuilderTests(unittest.TestCase):
    def test_build_creates_clean_extracted_folder_and_zip_with_verified_manifest(self):
        with tempfile.TemporaryDirectory(prefix="runtime-package-test-") as temporary:
            root = Path(temporary)
            build = root / "build"
            output = root / "dist"
            build.mkdir()
            output.mkdir()
            extension = ".exe" if os.name == "nt" else ""
            magic = b"MZ" if os.name == "nt" else bytes((0x7F, 0x45, 0x4C, 0x46))
            daemon = build / f"inference_daemon{extension}"
            daemon.write_bytes(magic + b"native daemon fixture")

            def fake_pyinstaller(command, check):
                self.assertTrue(check)
                dist_dir = Path(command[command.index("--distpath") + 1])
                dist_dir.mkdir(parents=True, exist_ok=True)
                server = dist_dir / f"inference_server{extension}"
                server.write_bytes(magic + b"packaged server fixture")

            version = "test.7"
            argv = [
                "package_runtime.py",
                "--build-dir", str(build),
                "--output-dir", str(output),
                "--version", version,
            ]
            host_system = platform.system()
            host_machine = platform.machine()
            with (
                patch.object(sys, "argv", argv),
                patch.object(package_module.platform, "system", return_value=host_system),
                patch.object(package_module.platform, "machine", return_value=host_machine),
                patch.object(package_module.subprocess, "run", side_effect=fake_pyinstaller),
            ):
                self.assertEqual(package_module.main(), 0)

            platform_id = f"{platform.system().casefold()}-x64"
            package = output / f"package-{platform_id}-{version}"
            self.assertTrue(package.is_dir())
            manifest = json.loads((package / "runtime-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["format_version"], 1)
            self.assertEqual(manifest["engine"], "custom-inference-engine")
            workspace_manifest = json.loads(
                (package / "workspace-runtime.json").read_text(encoding="utf-8")
            )
            self.assertEqual(workspace_manifest["engine_id"], "new1")
            self.assertEqual(workspace_manifest["protocol"], "workspace_runtime_v1")
            self.assertEqual(workspace_manifest["executable"], "bin/inference_server" + extension)
            self.assertIn("{model_path}", workspace_manifest["arguments"])
            self.assertIn("--model-id", workspace_manifest["arguments"])
            self.assertIn("{model_id}", workspace_manifest["arguments"])
            self.assertEqual(workspace_manifest["capabilities"]["tasks"], ["chat"])
            self.assertNotIn("repeat_penalty", workspace_manifest["capabilities"]["chat_options"])
            self.assertFalse(workspace_manifest["capabilities"]["native_timing"])
            self.assertNotIn("model_profile", workspace_manifest)
            self.assertEqual(set(workspace_manifest["files"]), {
                "bin/inference_daemon" + extension,
                "bin/inference_server" + extension,
            })
            self.assertEqual(manifest["platform"], platform_id)
            self.assertEqual(manifest["max_context"], 32768)
            self.assertEqual(manifest["cpu_engine"], "llama.cpp")
            self.assertEqual(
                manifest["cpu_engine_revision"],
                "d0a75b311e636c2aee571ba7ef0b555a60370523",
            )
            self.assertEqual(set(manifest["files"]), {
                f"inference_daemon{extension}",
                f"inference_server{extension}",
            })
            for name, entry in manifest["files"].items():
                binary = package / "bin" / name
                self.assertEqual(binary.stat().st_size, entry["size"])
                self.assertEqual(
                    hashlib.sha256(binary.read_bytes()).hexdigest(),
                    entry["sha256"],
                )

            relative_files = {
                path.relative_to(package).as_posix()
                for path in package.rglob("*")
                if path.is_file()
            }
            self.assertEqual(relative_files, {
                "PACKAGE_README.txt",
                "runtime-manifest.json",
                "workspace-runtime.json",
                "bin/inference_daemon" + extension,
                "bin/inference_server" + extension,
            })

            archive_path = output / f"inference-runtime-{platform_id.replace('-x64','')}-x64-{version}.zip"
            self.assertTrue(archive_path.is_file())
            with zipfile.ZipFile(archive_path) as archive:
                names = set(archive.namelist())
            self.assertEqual(names, relative_files)


    def test_native_q4_manifest_declares_the_supported_qwen35_08b_model_profile(self):
        with tempfile.TemporaryDirectory(prefix="runtime-native-q4-profile-package-") as temporary:
            root = Path(temporary)
            build = root / "build"
            output = root / "dist"
            build.mkdir()
            output.mkdir()
            extension = ".exe" if os.name == "nt" else ""
            magic = b"MZ" if os.name == "nt" else bytes((0x7F, 0x45, 0x4C, 0x46))
            (build / f"inference_daemon{extension}").write_bytes(magic + b"native daemon fixture")
            llama_bin = build / "llama_cpp_bin"
            llama_bin.mkdir()
            (llama_bin / f"llama-server{extension}").write_bytes(magic + b"generic llama server fixture")
            (build / "CMakeCache.txt").write_text(
                "INFERENCE_ENABLE_NATIVE_Q4_BACKEND:BOOL=ON\n",
                encoding="utf-8",
            )

            def fake_pyinstaller(command, check):
                self.assertTrue(check)
                dist_dir = Path(command[command.index("--distpath") + 1])
                dist_dir.mkdir(parents=True, exist_ok=True)
                (dist_dir / f"inference_server{extension}").write_bytes(
                    magic + b"packaged server fixture"
                )

            version = "native-q4-profile.test.1"
            argv = [
                "package_runtime.py",
                "--build-dir", str(build),
                "--output-dir", str(output),
                "--version", version,
                "--llama-server", str(llama_bin / f"llama-server{extension}"),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(package_module.platform, "system", return_value=platform.system()),
                patch.object(package_module.platform, "machine", return_value=platform.machine()),
                patch.object(package_module.subprocess, "run", side_effect=fake_pyinstaller),
            ):
                self.assertEqual(package_module.main(), 0)

            package = output / f"package-{platform.system().casefold()}-x64-{version}"
            workspace_manifest = json.loads(
                (package / "workspace-runtime.json").read_text(encoding="utf-8")
            )
            self.assertEqual(workspace_manifest["engine_id"], "new1")
            self.assertEqual(workspace_manifest["model_profile"], {
                "format": "gguf",
                "name": "Qwen3.5 0.8B",
                "architecture": "qwen35",
                "model_sha256": "fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526",
                "embedding_length": 1024,
                "decoder_blocks": 24,
                "feed_forward_length": 3584,
                "max_optional_nextn_layers": 1,
            })
            self.assertEqual(workspace_manifest["assets"][0]["id"], "native_q4")
            self.assertIn("repeat_penalty", workspace_manifest["capabilities"]["chat_options"])
            self.assertIn("presence_penalty", workspace_manifest["capabilities"]["chat_options"])
            self.assertTrue(workspace_manifest["capabilities"]["native_timing"])
            self.assertEqual(workspace_manifest["capabilities"]["timing_precision"], "engine_measured")
            self.assertEqual(workspace_manifest["fallback_engine"], "llama.cpp")
            self.assertIn("--llama-server", workspace_manifest["fallback_arguments"])
            self.assertIn("{package}/bin/llama-server" + extension, workspace_manifest["fallback_arguments"])
            self.assertIn("bin/llama-server" + extension, workspace_manifest["files"])

    def test_text_license_copy_normalizes_windows_crlf_to_lf(self):
        with tempfile.TemporaryDirectory(prefix="runtime-license-line-endings-") as temporary:
            root = Path(temporary)
            source = root / "source-license.txt"
            destination = root / "package" / "license.txt"
            source.write_bytes(b"MIT License\r\nLine two\r\n")
            destination.parent.mkdir()

            package_module.copy_text_file_lf(source, destination)

            self.assertEqual(destination.read_bytes(), b"MIT License\nLine two\n")
            self.assertNotIn(b"\r", destination.read_bytes())

    def test_cpu_package_bundles_native_dependency_without_separate_server(self):
        with tempfile.TemporaryDirectory(prefix="runtime-native-dependency-package-") as temporary:
            root = Path(temporary)
            build = root / "build"
            output = root / "dist"
            dependency_dir = root / "native-dependencies"
            build.mkdir()
            output.mkdir()
            dependency_dir.mkdir()
            (build / "inference_daemon.exe").write_bytes(b"MZ" + b"NEW_1 daemon")
            (dependency_dir / "vcomp140.dll").write_bytes(b"MZ" + b"OpenMP runtime")
            (dependency_dir / "vcruntime140.dll").write_bytes(b"MZ" + b"VC runtime")
            (dependency_dir / "msvcp140.dll").write_bytes(b"MZ" + b"C++ runtime")

            def fake_pyinstaller(command, check):
                self.assertTrue(check)
                dist_dir = Path(command[command.index("--distpath") + 1])
                dist_dir.mkdir(parents=True, exist_ok=True)
                (dist_dir / "inference_server.exe").write_bytes(b"MZ" + b"packaged server")

            argv = [
                "package_runtime.py",
                "--build-dir", str(build),
                "--output-dir", str(output),
                "--version", "native-dependency.test.1",
                "--runtime-dll-dir", str(dependency_dir),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(package_module.platform, "system", return_value="Windows"),
                patch.object(package_module.platform, "machine", return_value="AMD64"),
                patch.object(package_module.subprocess, "run", side_effect=fake_pyinstaller),
            ):
                self.assertEqual(package_module.main(), 0)

            package = output / "package-windows-x64-native-dependency.test.1"
            manifest = json.loads((package / "workspace-runtime.json").read_text(encoding="utf-8"))
            for filename in ("vcomp140.dll", "vcruntime140.dll", "msvcp140.dll"):
                binary = package / "bin" / filename
                self.assertTrue(binary.is_file())
                entry = manifest["files"][f"bin/{filename}"]
                self.assertEqual(entry["size"], binary.stat().st_size)
                self.assertEqual(entry["sha256"], hashlib.sha256(binary.read_bytes()).hexdigest())

    def test_cpu_package_can_bundle_explicit_upstream_cpu_fallback(self):
        with tempfile.TemporaryDirectory(prefix="runtime-cpu-fallback-package-") as temporary:
            root = Path(temporary)
            build = root / "build"
            output = root / "dist"
            dll_dir = root / "llama-bin"
            build.mkdir()
            output.mkdir()
            dll_dir.mkdir()
            daemon = build / "inference_daemon.exe"
            daemon.write_bytes(b"MZ" + b"NEW_1 native daemon fixture")
            llama_server = dll_dir / "llama-server.exe"
            llama_server.write_bytes(b"MZ" + b"upstream CPU server fixture")
            companion = dll_dir / "ggml-cpu.dll"
            companion.write_bytes(b"MZ" + b"upstream CPU runtime DLL fixture")

            def fake_pyinstaller(command, check):
                self.assertTrue(check)
                dist_dir = Path(command[command.index("--distpath") + 1])
                dist_dir.mkdir(parents=True, exist_ok=True)
                (dist_dir / "inference_server.exe").write_bytes(
                    b"MZ" + b"packaged HTTP bridge fixture"
                )

            version = "cpu-fallback.test.1"
            argv = [
                "package_runtime.py",
                "--build-dir", str(build),
                "--output-dir", str(output),
                "--version", version,
                "--backend", "cpu",
                "--llama-server", str(llama_server),
                "--runtime-dll-dir", str(dll_dir),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(package_module.platform, "system", return_value="Windows"),
                patch.object(package_module.platform, "machine", return_value="AMD64"),
                patch.object(package_module.subprocess, "run", side_effect=fake_pyinstaller),
            ):
                self.assertEqual(package_module.main(), 0)

            package = output / f"package-windows-x64-{version}"
            manifest = json.loads((package / "runtime-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["engine"], "custom-inference-engine")
            self.assertEqual(manifest["backend"], "cpu")
            self.assertEqual(manifest["cpu_engine"], "llama.cpp")
            self.assertEqual(set(manifest["files"]), {
                "inference_daemon.exe",
                "inference_server.exe",
                "llama-server.exe",
                "ggml-cpu.dll",
                "START-LLAMA-CPU.cmd",
            })
            readme = (package / "PACKAGE_README.txt").read_text(encoding="utf-8")
            self.assertIn("Primary engine: pinned llama.cpp CPU runtime, integrated behind the NEW_1 daemon/API.", readme)
            self.assertIn("separately bundled upstream llama-server instead of the NEW_1 daemon", readme)
            launcher = (package / "bin" / "START-LLAMA-CPU.cmd").read_text(encoding="utf-8")
            self.assertIn("--llama-server", launcher)
            self.assertIn("--gpu-layers 0", launcher)
            self.assertIn("--threads 4", launcher)

            archive_path = output / f"inference-runtime-windows-x64-{version}.zip"
            with zipfile.ZipFile(archive_path) as archive:
                self.assertIn("bin/llama-server.exe", archive.namelist())
                self.assertIn("bin/ggml-cpu.dll", archive.namelist())
                self.assertIn("bin/START-LLAMA-CPU.cmd", archive.namelist())

    def test_d3d11_package_contains_full_upstream_server_without_custom_daemon(self):
        with tempfile.TemporaryDirectory(prefix="runtime-d3d11-package-") as temporary:
            root = Path(temporary)
            build = root / "build"
            output = root / "dist"
            build.mkdir()
            output.mkdir()
            binary_dir = build / "llama_cpp_bin"
            binary_dir.mkdir()
            llama_server = binary_dir / "llama-server.exe"
            llama_server.write_bytes(b"MZ" + b"upstream D3D11 server fixture")
            (binary_dir / "libllama-server-impl.dll").write_bytes(b"MZ" + b"server implementation fixture")
            (binary_dir / "ggml-d3d11.dll").write_bytes(b"MZ" + b"D3D11 backend fixture")
            shader_cache = root / "d3d11-shader-cache"
            shader_cache.mkdir()
            (shader_cache / "matmul-q4.bin").write_bytes(b"precompiled shader fixture")

            def fake_pyinstaller(command, check):
                self.assertTrue(check)
                dist_dir = Path(command[command.index("--distpath") + 1])
                dist_dir.mkdir(parents=True, exist_ok=True)
                (dist_dir / "inference_server.exe").write_bytes(
                    b"MZ" + b"packaged OpenAI bridge fixture"
                )

            version = "d3d11.test.1"
            argv = [
                "package_runtime.py",
                "--build-dir", str(build),
                "--output-dir", str(output),
                "--version", version,
                "--backend", "d3d11",
                "--llama-server", str(llama_server),
                "--shader-cache", str(shader_cache),
                "--runtime-dll-dir", str(binary_dir),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(package_module.platform, "system", return_value="Windows"),
                patch.object(package_module.platform, "machine", return_value="AMD64"),
                patch.object(package_module.subprocess, "run", side_effect=fake_pyinstaller),
            ):
                self.assertEqual(package_module.main(), 0)

            package = output / f"package-windows-x64-{version}"
            manifest = json.loads((package / "runtime-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["backend"], "d3d11")
            self.assertEqual(manifest["engine"], "llama.cpp-d3d11")
            self.assertEqual(set(manifest["files"]), {
                "inference_server.exe",
                "llama-server.exe",
                "START-RADEON-D3D11.cmd",
                "libllama-server-impl.dll",
                "ggml-d3d11.dll",
                "d3d11-shader-cache/matmul-q4.bin",
            })
            self.assertFalse((package / "bin" / "inference_daemon.exe").exists())
            readme = (package / "PACKAGE_README.txt").read_text(encoding="utf-8")
            self.assertIn('--gpu-device "Radeon R7 M460"', readme)
            self.assertIn("--require-gpu", readme)
            self.assertIn("START-RADEON-D3D11.cmd", readme)
            self.assertIn("companion runtime DLLs", readme)
            launcher = (package / "bin" / "START-RADEON-D3D11.cmd").read_text(encoding="utf-8")
            self.assertIn("--require-gpu", launcher)
            self.assertIn('--gpu-device "Radeon R7 M460"', launcher)
            self.assertIn("set /p", launcher)
            archive_path = output / f"inference-runtime-windows-x64-{version}.zip"
            self.assertTrue(archive_path.is_file())
            with zipfile.ZipFile(archive_path) as archive:
                self.assertIn("bin/llama-server.exe", archive.namelist())
                self.assertIn("bin/inference_server.exe", archive.namelist())
                self.assertIn("bin/START-RADEON-D3D11.cmd", archive.namelist())
                self.assertIn("bin/libllama-server-impl.dll", archive.namelist())
                self.assertIn("bin/ggml-d3d11.dll", archive.namelist())
                self.assertIn("bin/d3d11-shader-cache/matmul-q4.bin", archive.namelist())

    def test_failed_pyinstaller_does_not_leave_a_partial_package(self):
        with tempfile.TemporaryDirectory(prefix="runtime-package-failure-") as temporary:
            root = Path(temporary)
            build = root / "build"
            output = root / "dist"
            build.mkdir()
            output.mkdir()
            extension = ".exe" if os.name == "nt" else ""
            magic = b"MZ" if os.name == "nt" else bytes((0x7F, 0x45, 0x4C, 0x46))
            (build / f"inference_daemon{extension}").write_bytes(magic + b"native daemon fixture")

            version = "failure.1"
            argv = [
                "package_runtime.py",
                "--build-dir", str(build),
                "--output-dir", str(output),
                "--version", version,
            ]
            host_system = platform.system()
            host_machine = platform.machine()
            with (
                patch.object(sys, "argv", argv),
                patch.object(package_module.platform, "system", return_value=host_system),
                patch.object(package_module.platform, "machine", return_value=host_machine),
                patch.object(
                    package_module.subprocess,
                    "run",
                    side_effect=package_module.subprocess.CalledProcessError(1, ["pyinstaller"]),
                ),
            ):
                with self.assertRaisesRegex(SystemExit, "Install PyInstaller"):
                    package_module.main()

            platform_id = f"{platform.system().casefold()}-x64"
            self.assertFalse((output / f"package-{platform_id}-{version}").exists())

    def test_rejects_a_version_that_could_escape_the_output_directory(self):
        with tempfile.TemporaryDirectory(prefix="runtime-package-version-") as temporary:
            root = Path(temporary)
            build = root / "build"
            output = root / "dist"
            build.mkdir()
            output.mkdir()
            extension = ".exe" if os.name == "nt" else ""
            magic = b"MZ" if os.name == "nt" else bytes((0x7F, 0x45, 0x4C, 0x46))
            (build / f"inference_daemon{extension}").write_bytes(magic + b"fixture")
            argv = [
                "package_runtime.py",
                "--build-dir", str(build),
                "--output-dir", str(output),
                "--version", "../outside",
            ]
            with patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    package_module.main()


if __name__ == "__main__":
    unittest.main()
