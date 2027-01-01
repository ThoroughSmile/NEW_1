#!/usr/bin/env python3
"""Assemble a portable NEW_1 direct-GGUF CPU runtime package (no fallback engines)."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_text_file_lf(source: Path, destination: Path) -> None:
    payload = source.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    destination.write_bytes(payload)
    shutil.copystat(source, destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--version", default="0.1.0-preview.20")
    parser.add_argument("--runtime-dll-dir", type=Path, required=True,
                        help="Directory containing the x64 MSVC runtime DLLs required by the native daemon.")
    args = parser.parse_args()
    if not isinstance(args.version, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", args.version):
        raise SystemExit("Version must contain only letters, numbers, dot, underscore, or hyphen (max 80 characters).")
    build_dir = args.build_dir.resolve()
    output_dir = args.output_dir.resolve()
    cache = build_dir / "CMakeCache.txt"
    cache_text = cache.read_text(encoding="utf-8", errors="replace") if cache.is_file() else ""
    if "INFERENCE_ENABLE_NATIVE_Q4_BACKEND:BOOL=OFF" not in cache_text:
        raise SystemExit("Refusing to package NEW_1: production packages must explicitly disable the optional external-checkpoint backend and use the direct GGUF CPU executor.")
    if "INFERENCE_BUILD_LLAMA_CPP_BENCHMARKS:BOOL=ON" in cache.read_text(encoding="utf-8", errors="replace"):
        raise SystemExit("Refusing to package a build configured with llama.cpp reference benchmarks; runtime builds must be isolated from the baseline.")
    system = platform.system().casefold()
    machine = platform.machine().casefold().replace("-", "_")
    if machine not in {"amd64", "x86_64", "x64"}:
        raise SystemExit(f"Unsupported package architecture: {platform.machine()}")
    if system not in {"windows", "linux"}:
        raise SystemExit(f"Unsupported package operating system: {platform.system()}")
    extension = ".exe" if system == "windows" else ""
    daemon_name = "inference_daemon" + extension
    server_name = "inference_server" + extension
    daemon_candidates = [build_dir / daemon_name, build_dir / "Release" / daemon_name]
    daemon_source = next((path for path in daemon_candidates if path.is_file()), None)
    if daemon_source is None:
        raise SystemExit("Direct-GGUF inference_daemon was not built.")
    dll_dir = args.runtime_dll_dir.resolve()
    if not dll_dir.is_dir():
        raise SystemExit(f"Runtime dependency directory was not found: {dll_dir}")
    runtime_dll_sources = sorted(dll_dir.glob("*.dll")) if system == "windows" else []
    if system == "windows":
        for required in ("vcruntime140.dll", "msvcp140.dll"):
            if not any(path.name.casefold() == required for path in runtime_dll_sources):
                raise SystemExit(f"NEW_1 GGUF CPU package is missing required MSVC dependency {required}.")
    repository = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="new1-native-package-") as temporary:
        scratch = Path(temporary)
        try:
            subprocess.run([
                sys.executable, "-m", "PyInstaller", "--onefile", "--clean", "--noconfirm", "--console",
                "--name", "inference_server", "--distpath", str(scratch / "dist"),
                "--workpath", str(scratch / "work"), "--specpath", str(scratch / "spec"),
                str(repository / "tools" / "inference_server.py"),
            ], check=True)
        except subprocess.CalledProcessError as error:
            raise SystemExit("Could not freeze the NEW_1 HTTP server; install the pinned PyInstaller build dependency and retry.") from error
        server_source = scratch / "dist" / server_name
        if not server_source.is_file():
            raise SystemExit("The packaged NEW_1 HTTP server executable was not produced.")
        server_binary = server_source.read_bytes()

    package_root = output_dir / f"package-{system}-x64-{args.version}"
    if package_root.exists():
        shutil.rmtree(package_root)
    binary_dir = package_root / "bin"
    binary_dir.mkdir(parents=True)
    target = binary_dir / daemon_name
    shutil.copy2(daemon_source, target)
    if system != "windows":
        target.chmod(target.stat().st_mode | 0o111)
    for source in runtime_dll_sources:
        shutil.copy2(source, binary_dir / source.name)
    utf8proc_license = build_dir / "licenses" / "utf8proc.txt"
    if not utf8proc_license.is_file():
        raise SystemExit(f"Required utf8proc license file was not generated by CMake: {utf8proc_license}")
    utf8proc_license_target = package_root / "bin" / "licenses" / "utf8proc.txt"
    utf8proc_license_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(utf8proc_license, utf8proc_license_target)

    server_target = binary_dir / server_name
    server_target.write_bytes(server_binary)
    if system != "windows":
        server_target.chmod(server_target.stat().st_mode | 0o111)

    files = {}
    for path in sorted(binary_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(binary_dir).as_posix()
            files[rel] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
    workspace_files = {f"bin/{name}": entry for name, entry in files.items()}
    workspace_manifest = {
        "format_version": 1,
        "engine_id": "new1",
        "execution_engine": "new1-gguf-cpu",
        "name": "NEW_1 GGUF CPU",
        "version": args.version,
        "platform": f"{system}-x64",
        "protocol": "workspace_runtime_v1",
        "executable": f"bin/{server_name}",
        "arguments": [
            "--daemon", "{package}/bin/" + daemon_name,
            "--model", "{model_path}", "--model-id", "{model_id}",
            "--host", "{host}", "--port", "{port}",
            "--max-context", "{context_length}",
        ],
        "model_formats": ["gguf"],
        "max_context": 32768,
        "backend": "cpu",
        "capabilities": {
            "tasks": ["chat"], "input_modalities": ["text"], "output_modalities": ["text"],
            "chat_options": ["temperature", "top_p", "top_k", "max_output_tokens", "seed", "repeat_penalty", "presence_penalty"],
            "model_load_options": ["context_length"],
            "tool_calling": False, "streaming": True, "native_timing": True,
            "timing_precision": "engine_measured",
        },
        "assets": [],
        "model_profile": {
            "format": "gguf", "name": "Qwen3.5 0.8B", "architecture": "qwen35",
            "embedding_length": 1024, "decoder_blocks": 24,
            "feed_forward_length": 3584, "max_optional_nextn_layers": 1,
        },
        "files": workspace_files,
    }
    runtime_manifest = {
        "format_version": 1, "engine": "new1-gguf-cpu", "cpu_engine": "new1-gguf-cpu",
        "gguf_cpu_engine": {
            "name": "qwen35-direct-gguf-cpu", "built": True,
            "model_weights": "selected_gguf",
            "tensor_validation": "names_shapes_and_supported_ggml_types",
        },
        "version": args.version, "platform": f"{system}-x64", "backend": "cpu",
        "model": "gguf", "max_context": 32768, "files": files,
    }
    (package_root / "runtime-manifest.json").write_text(json.dumps(runtime_manifest, indent=2) + "\n", encoding="utf-8")
    (package_root / "workspace-runtime.json").write_text(json.dumps(workspace_manifest, indent=2) + "\n", encoding="utf-8")
    (package_root / "PACKAGE_README.txt").write_text(
        f"NEW_1 direct-GGUF CPU runtime\nVersion: {args.version}\nPlatform: {system}-x64\n"
        "The engine loads and runs the selected GGUF's own tensor payload.\n"
        "Supported model family: structurally compatible Qwen3.5 0.8B GGUF files.\n"
        "Tensor names, shapes, encoded ranges, and supported GGML quantization types are validated at load time.\n"
        "Supported quantizations include F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, and Q6_K.\n"
        "No exact whole-file model hash or separately downloaded checkpoint is required.\n"
        "No llama.cpp runtime or automatic fallback backend is included.\n"
        "The utf8proc license is included under bin/licenses/utf8proc.txt.\n",
        encoding="utf-8",
    )
    archive_path = output_dir / f"inference-runtime-{system}-x64-{args.version}.zip"
    temp_archive = archive_path.with_suffix(".zip.pending")
    with zipfile.ZipFile(temp_archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(package_root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(package_root).as_posix())
    os.replace(temp_archive, archive_path)
    print(f"Created extracted NEW_1 direct-GGUF CPU package: {package_root}")
    print(f"Created portable archive: {archive_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
