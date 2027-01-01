#!/usr/bin/env python3
"""Assemble a portable NEW_1 Native Q4 runtime package (no fallback engines)."""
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

NATIVE_SOURCE_REVISION = "940cb16c11ac15ccf7eda855ae82a24d7cdacf67"
NATIVE_MODEL_REPOSITORY = "danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4"
NATIVE_MODEL_REVISION = "cf942cf357deac8ae012b5936edf9c25e007c0ee"
NATIVE_MODEL_SHA256 = "6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a"
GGUF_MODEL_SHA256 = "fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526"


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
    parser.add_argument("--version", default="0.1.0-preview.17")
    parser.add_argument("--runtime-dll-dir", type=Path, required=True,
                        help="Directory containing the x64 MSVC runtime DLLs required by the native daemon.")
    args = parser.parse_args()
    if not isinstance(args.version, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", args.version):
        raise SystemExit("Version must contain only letters, numbers, dot, underscore, or hyphen (max 80 characters).")
    build_dir = args.build_dir.resolve()
    output_dir = args.output_dir.resolve()
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file() or "INFERENCE_ENABLE_NATIVE_Q4_BACKEND:BOOL=ON" not in cache.read_text(encoding="utf-8", errors="replace"):
        raise SystemExit("Refusing to package NEW_1: the CMake build does not have mandatory Native Q4 enabled.")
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
        raise SystemExit("Native Q4 inference_daemon was not built.")
    dll_dir = args.runtime_dll_dir.resolve()
    if not dll_dir.is_dir():
        raise SystemExit(f"Native runtime dependency directory was not found: {dll_dir}")
    runtime_dll_sources = sorted(dll_dir.glob("*.dll")) if system == "windows" else []
    if system == "windows":
        for required in ("vcomp140.dll", "vcruntime140.dll", "msvcp140.dll"):
            if not any(path.name.casefold() == required for path in runtime_dll_sources):
                raise SystemExit(f"Native Q4 package is missing required MSVC dependency {required}.")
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
    license_source = repository / "licenses" / "qwen35-cpu-MIT.txt"
    if not license_source.is_file():
        raise SystemExit("The pinned Native Q4 license file is missing.")
    license_dir = binary_dir / "licenses"
    license_dir.mkdir(parents=True)
    copy_text_file_lf(license_source, license_dir / license_source.name)
    downloader = repository / "tools" / "download_native_q4_model.ps1"
    if not downloader.is_file():
        raise SystemExit("The pinned Native Q4 model downloader is missing.")
    shutil.copy2(downloader, package_root / downloader.name)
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
    asset_files = [
        "model.q35h", "config.json", "tokenizer.json", "tokenizer_config.json",
        "vocab.json", "merges.txt", "chat_template.jinja", "LICENSE", "NOTICE",
        "README.md", "quantization.json",
    ]
    workspace_manifest = {
        "format_version": 1,
        "engine_id": "new1",
        "execution_engine": "new1-native-q4-cpu",
        "name": "NEW_1 Native Q4",
        "version": args.version,
        "platform": f"{system}-x64",
        "protocol": "workspace_runtime_v1",
        "executable": f"bin/{server_name}",
        "arguments": [
            "--daemon", "{package}/bin/" + daemon_name,
            "--model", "{model_path}", "--model-id", "{model_id}",
            "--host", "{host}", "--port", "{port}",
            "--max-context", "{context_length}",
            "--native-q4-model-dir", "{asset:native_q4}",
            "--native-q4-weights", "{asset:native_q4}/model.q35h",
            "--threads", "{threads}",
        ],
        "model_formats": ["gguf"],
        "max_context": 32768,
        "backend": "cpu",
        "capabilities": {
            "tasks": ["chat"], "input_modalities": ["text"], "output_modalities": ["text"],
            "chat_options": ["temperature", "top_p", "top_k", "max_output_tokens", "seed", "repeat_penalty", "presence_penalty"],
            "model_load_options": ["context_length", "threads"],
            "tool_calling": False, "streaming": True, "native_timing": True,
            "timing_precision": "engine_measured",
        },
        "assets": [{
            "id": "native_q4", "kind": "huggingface_snapshot",
            "repository": NATIVE_MODEL_REPOSITORY, "revision": NATIVE_MODEL_REVISION,
            "checksum_file": "SHA256SUMS", "files": asset_files,
            "required_file_sha256": {"model.q35h": NATIVE_MODEL_SHA256},
            "max_file_bytes": 2147483648, "max_total_bytes": 4294967296,
        }],
        "model_profile": {
            "format": "gguf", "name": "Qwen3.5 0.8B", "architecture": "qwen35",
            "model_sha256": GGUF_MODEL_SHA256, "embedding_length": 1024,
            "decoder_blocks": 24, "feed_forward_length": 3584,
            "max_optional_nextn_layers": 1,
        },
        "files": workspace_files,
    }
    runtime_manifest = {
        "format_version": 1, "engine": "new1-native-q4-cpu", "cpu_engine": "new1-native-q4-cpu",
        "native_cpu_engine": {
            "name": "qwen35-native-q4", "built": True,
            "source_revision": NATIVE_SOURCE_REVISION,
            "model_repository": NATIVE_MODEL_REPOSITORY,
            "model_revision": NATIVE_MODEL_REVISION,
            "model_sha256": NATIVE_MODEL_SHA256,
            "gguf_model_sha256": GGUF_MODEL_SHA256,
        },
        "version": args.version, "platform": f"{system}-x64", "backend": "cpu",
        "model": "gguf", "max_context": 32768, "files": files,
    }
    (package_root / "runtime-manifest.json").write_text(json.dumps(runtime_manifest, indent=2) + "\n", encoding="utf-8")
    (package_root / "workspace-runtime.json").write_text(json.dumps(workspace_manifest, indent=2) + "\n", encoding="utf-8")
    (package_root / "PACKAGE_README.txt").write_text(
        f"NEW_1 Native Q4 CPU runtime\nVersion: {args.version}\nPlatform: {system}-x64\n"
        "Execution engine: NEW_1 Native Q4 only. There is no fallback engine.\n"
        "The package contains no llama.cpp runtime, llama-server, or alternate launcher.\n"
        "The pinned llama.cpp source is retained only as a separately built CPU benchmark reference.\n"
        "Supported GGUF: Qwen3.5 0.8B with the exact validated model SHA-256 in workspace-runtime.json.\n",
        encoding="utf-8",
    )
    archive_path = output_dir / f"inference-runtime-{system}-x64-{args.version}.zip"
    temp_archive = archive_path.with_suffix(".zip.pending")
    with zipfile.ZipFile(temp_archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(package_root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(package_root).as_posix())
    os.replace(temp_archive, archive_path)
    print(f"Created extracted NEW_1 Native Q4 package: {package_root}")
    print(f"Created portable archive: {archive_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
