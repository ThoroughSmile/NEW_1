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
            self.assertEqual(manifest["platform"], platform_id)
            self.assertEqual(manifest["max_context"], 32768)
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
                "bin/inference_daemon" + extension,
                "bin/inference_server" + extension,
            })

            archive_path = output / f"inference-runtime-{platform_id.replace('-x64','')}-x64-{version}.zip"
            self.assertTrue(archive_path.is_file())
            with zipfile.ZipFile(archive_path) as archive:
                names = set(archive.namelist())
            self.assertEqual(names, relative_files)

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
                "d3d11-shader-cache/matmul-q4.bin",
            })
            self.assertFalse((package / "bin" / "inference_daemon.exe").exists())
            readme = (package / "PACKAGE_README.txt").read_text(encoding="utf-8")
            self.assertIn("--gpu-device Radeon", readme)
            archive_path = output / f"inference-runtime-windows-x64-{version}.zip"
            self.assertTrue(archive_path.is_file())
            with zipfile.ZipFile(archive_path) as archive:
                self.assertIn("bin/llama-server.exe", archive.namelist())
                self.assertIn("bin/inference_server.exe", archive.namelist())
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
