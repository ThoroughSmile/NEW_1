#!/usr/bin/env python3
"""Assemble a portable CPU or D3D11 inference runtime package from a completed CMake build."""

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


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def copy_text_file_lf(source: Path, destination: Path) -> None:
    """Copy a text dependency with stable LF bytes across Windows and Unix builders."""
    payload = source.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    destination.write_bytes(payload)
    shutil.copystat(source, destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--version", default="0.1.0-preview.1")
    parser.add_argument("--backend", choices=("cpu", "d3d11"), default="cpu")
    parser.add_argument(
        "--llama-server", type=Path,
        help="Path to bundle an explicit upstream llama.cpp fallback (required for --backend d3d11).",
    )
    parser.add_argument(
        "--shader-cache", type=Path,
        help="Optional path to the upstream D3D11 precompiled shader-cache directory.",
    )
    parser.add_argument(
        "--runtime-dll-dir", type=Path,
        help="Directory containing upstream llama-server companion DLLs (required for D3D11; optional for CPU fallback).",
    )
    args = parser.parse_args()

    if not isinstance(args.version, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", args.version):
        raise SystemExit("Version must contain only letters, numbers, dot, underscore, or hyphen (max 80 characters).")

    repository = Path(__file__).resolve().parents[1]
    build_dir = args.build_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cmake_cache = build_dir / "CMakeCache.txt"
    native_q4_enabled = (
        args.backend == "cpu"
        and cmake_cache.is_file()
        and "INFERENCE_ENABLE_NATIVE_Q4_BACKEND:BOOL=ON"
            in cmake_cache.read_text(encoding="utf-8", errors="replace")
    )

    system = platform.system().casefold()
    machine = platform.machine().casefold().replace("-", "_")
    if machine in {"amd64", "x86_64", "x64"}:
        architecture = "x64"
    else:
        raise SystemExit(f"Unsupported package architecture: {platform.machine()}")
    if system not in {"windows", "linux"}:
        raise SystemExit(f"Unsupported package operating system: {platform.system()}")

    extension = ".exe" if system == "windows" else ""
    daemon_name = "inference_daemon" + extension
    daemon_source: Path | None = None
    llama_server_source: Path | None = None
    runtime_dll_sources: list[Path] = []

    if args.backend == "d3d11":
        if system != "windows":
            raise SystemExit("The D3D11 backend can only be packaged for Windows.")
        if args.shader_cache is not None and not args.shader_cache.resolve().is_dir():
            raise SystemExit(f"D3D11 shader cache directory was not found: {args.shader_cache}")
        if args.runtime_dll_dir is None or not args.runtime_dll_dir.resolve().is_dir():
            raise SystemExit("The D3D11 runtime DLL directory is required; pass --runtime-dll-dir.")
        runtime_dll_sources = sorted(args.runtime_dll_dir.resolve().glob("*.dll"))
        if not runtime_dll_sources:
            raise SystemExit(f"No companion runtime DLLs were found in: {args.runtime_dll_dir}")
        if not any(path.name.casefold() == "libllama-server-impl.dll" for path in runtime_dll_sources):
            raise SystemExit("The D3D11 runtime DLL set is missing required libllama-server-impl.dll.")
        if args.llama_server is not None:
            candidates = [args.llama_server.resolve()]
        else:
            candidates = [
                build_dir / "llama_cpp_bin" / "llama-server.exe",
                build_dir / "llama_cpp_bin" / "Release" / "llama-server.exe",
            ]
        llama_server_source = next((path for path in candidates if path.is_file()), None)
        if llama_server_source is None:
            raise SystemExit(
                "llama-server.exe was not found. Build the D3D11 runtime or pass --llama-server."
            )
    else:
        daemon_candidates = [
            build_dir / daemon_name,
            build_dir / "Release" / daemon_name,
        ]
        daemon_source = next((path for path in daemon_candidates if path.is_file()), None)
        if daemon_source is None:
            raise SystemExit(
                "inference_daemon was not found. Build with INFERENCE_BUILD_RUNTIME=ON first."
            )

        # Optionally bundle the standalone upstream server as an alternative
        # frontend. The standard NEW_1 daemon itself already uses libllama.
        if args.llama_server is not None:
            llama_server_source = args.llama_server.resolve()
            if not llama_server_source.is_file():
                raise SystemExit(f"Upstream llama-server executable was not found: {args.llama_server}")
            if args.runtime_dll_dir is not None:
                dll_dir = args.runtime_dll_dir.resolve()
                if not dll_dir.is_dir():
                    raise SystemExit(f"Upstream runtime DLL directory was not found: {args.runtime_dll_dir}")
                runtime_dll_sources = sorted(dll_dir.glob("*.dll"))
        elif args.runtime_dll_dir is not None:
            dll_dir = args.runtime_dll_dir.resolve()
            if not dll_dir.is_dir():
                raise SystemExit(f"CPU runtime dependency directory was not found: {args.runtime_dll_dir}")
            runtime_dll_sources = sorted(dll_dir.glob("*.dll"))
            if not runtime_dll_sources:
                raise SystemExit(f"No companion runtime DLLs were found in: {dll_dir}")

    # Build and verify the server executable before touching the destination package.
    # A missing PyInstaller install or failed freezer run must not leave a partial
    # folder that could be mistaken for an importable runtime package.
    with tempfile.TemporaryDirectory(prefix="inference-server-build-") as temporary:
        scratch = Path(temporary)
        pyinstaller_work = scratch / "work"
        pyinstaller_dist = scratch / "dist"
        pyinstaller_spec = scratch / "spec"
        try:
            run([
                sys.executable, "-m", "PyInstaller",
                "--onefile", "--clean", "--noconfirm", "--console",
                "--name", "inference_server",
                "--distpath", str(pyinstaller_dist),
                "--workpath", str(pyinstaller_work),
                "--specpath", str(pyinstaller_spec),
                str(repository / "tools" / "inference_server.py"),
            ])
        except subprocess.CalledProcessError as error:
            raise SystemExit(
                "Could not freeze the HTTP server executable. Install PyInstaller "
                "in this Python environment with 'python -m pip install PyInstaller', "
                "then retry the package command."
            ) from error
        server_name = "inference_server" + extension
        server_source = pyinstaller_dist / server_name
        if not server_source.is_file():
            raise SystemExit(f"Packaged HTTP server was not produced: {server_source}")
        server_binary = server_source.read_bytes()

    package_root = output_dir / f"package-{system}-{architecture}-{args.version}"
    if package_root.exists():
        shutil.rmtree(package_root)
    binary_dir = package_root / "bin"
    binary_dir.mkdir(parents=True)

    if daemon_source is not None:
        daemon_target = binary_dir / daemon_name
        shutil.copy2(daemon_source, daemon_target)
        if system != "windows":
            daemon_target.chmod(daemon_target.stat().st_mode | 0o111)

    if llama_server_source is not None:
        shutil.copy2(llama_server_source, binary_dir / llama_server_source.name)

    for dll_source in runtime_dll_sources:
        shutil.copy2(dll_source, binary_dir / dll_source.name)

    if args.backend == "d3d11" and args.shader_cache is not None:
        shutil.copytree(
            args.shader_cache.resolve(),
            binary_dir / "d3d11-shader-cache",
        )

    # Include native Q4 licensing and its pinned model downloader only when
    # this build actually contains the optional backend.
    if native_q4_enabled:
        native_license = repository / "licenses" / "qwen35-cpu-MIT.txt"
        if native_license.is_file():
            license_dir = binary_dir / "licenses"
            license_dir.mkdir(parents=True, exist_ok=True)
            copy_text_file_lf(native_license, license_dir / native_license.name)
        native_downloader = repository / "tools" / "download_native_q4_model.ps1"
        if native_downloader.is_file():
            shutil.copy2(native_downloader, package_root / native_downloader.name)

    server_target = binary_dir / server_name
    server_target.write_bytes(server_binary)
    if system != "windows":
        server_target.chmod(server_target.stat().st_mode | 0o111)

    if args.backend == "cpu" and llama_server_source is not None and system == "windows":
        launcher_target = binary_dir / "START-LLAMA-CPU.cmd"
        launcher_target.write_text(
            f"""@echo off
setlocal
title NEW_1 upstream llama.cpp CPU fallback

set "MODEL=%~1"
if "%MODEL%"=="" (
    set /p "MODEL=Enter the full path to your GGUF model: "
)
if not defined MODEL (
    echo No model path was provided.
    pause
    exit /b 2
)
if not exist "%MODEL%" (
    echo Model file was not found: "%MODEL%"
    pause
    exit /b 2
)

echo Starting the explicit upstream llama.cpp CPU fallback.
echo This is separate from NEW_1 native CPU engine development.
echo Health endpoint: http://127.0.0.1:8000/health
echo Press Ctrl+C to stop the server.

"%~dp0inference_server.exe" --llama-server "%~dp0{llama_server_source.name}" --model "%MODEL%" --gpu-layers 0 --threads 4 --max-context 4096 --port 8000
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo Upstream CPU fallback exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
""",
            encoding="utf-8",
            newline="\n",
        )

    if args.backend == "d3d11":
        launcher_target = binary_dir / "START-RADEON-D3D11.cmd"
        launcher_target.write_text("@echo off\nsetlocal\ntitle NEW_1 Radeon D3D11 runtime\n\nset \"MODEL=%~1\"\nif \"%MODEL%\"==\"\" (\n    set /p \"MODEL=Enter the full path to your GGUF model: \"\n)\nif not defined MODEL (\n    echo No model path was provided.\n    pause\n    exit /b 2\n)\nif not exist \"%MODEL%\" (\n    echo Model file was not found: \"%MODEL%\"\n    pause\n    exit /b 2\n)\n\necho.\necho Starting the full-graph D3D11 runtime with strict Radeon selection.\necho CPU fallback is disabled. A successful start requires confirmed GPU layer offload.\necho Health endpoint: http://127.0.0.1:8000/health\necho Press Ctrl+C to stop the server.\necho.\n\n\"%~dp0inference_server.exe\" --llama-server \"%~dp0llama-server.exe\" --model \"%MODEL%\" --gpu-device \"Radeon R7 M460\" --gpu-layers auto --require-gpu --max-context 4096 --threads 4 --port 8000\nset \"EXIT_CODE=%ERRORLEVEL%\"\nif not \"%EXIT_CODE%\"==\"0\" (\n    echo.\n    echo Radeon D3D11 qualification failed. No CPU fallback was started.\n    pause\n)\nexit /b %EXIT_CODE%\n", encoding="utf-8")
        package_readme = (
            "NEW_1 local runtime package (upstream llama.cpp + Direct3D 11)\n"
            f"Version: {args.version}\n"
            f"Platform: {system}-{architecture}\n"
            "Full-graph D3D11 inference with ggml CPU fallback for unsupported operations.\n"
            "The package includes the pinned server implementation DLL and its companion runtime DLLs.\n"
            "Quick launch: double-click bin\\START-RADEON-D3D11.cmd and enter the GGUF path.\n"
            "Or pass the GGUF path as its first argument. This launcher uses strict Radeon mode; "
            "it will fail rather than retry as CPU.\n"
            "Manual command:\n"
            "  bin\\inference_server.exe --llama-server bin\\llama-server.exe "
            "--model <path-to-model.gguf> --gpu-device \"Radeon R7 M460\" --gpu-layers auto --require-gpu --max-context 4096\n"
            "Check http://127.0.0.1:8000/health and require runtime_mode=d3d11 plus gpu_layers_offloaded > 0.\n"
            "The Radeon adapter is selected by its Windows display name. GPU layers are fitted "
            "automatically to available VRAM with a 1 GiB safety margin. The D3D11 runtime "
            "uses the Windows graphics driver and does not require the Vulkan SDK.\n"
            "The d3d11-shader-cache folder contains the release's precompiled GPU shaders.\n"
        )
    else:
        package_readme = (
            "NEW_1 llama.cpp CPU inference runtime package\n"
            f"Version: {args.version}\n"
            f"Platform: {system}-{architecture}\n"
            "Primary engine: pinned llama.cpp CPU runtime, integrated behind the NEW_1 daemon/API.\n"
            "Maximum configured context: 32768 tokens (default: 4096).\n"
            + (
                "Optional native Q4 backend is built into inference_daemon. Download its pinned model with "
                "download_native_q4_model.ps1, then pass --native-q4-model-dir and --native-q4-weights.\n"
                if native_q4_enabled else
                "Optional native Q4 backend was not included in this build. Rebuild with -DINFERENCE_ENABLE_NATIVE_Q4_BACKEND=ON.\n"
            )
            + "General GGUF model compatibility is provided by the bundled pinned llama.cpp server.\n"
            + "The optional native Qwen3.5 0.8B path is selected only when its complete model profile matches.\n"
            + (
                "Required native companion DLLs are bundled beside the daemon.\n"
                if runtime_dll_sources else
                "No additional native companion DLLs were requested for this build.\n"
            )
            + "In Workspace, import the repository Code ZIP; it contains the root Workspace manifest and hashed bin files.\n"
        )
        if llama_server_source is not None:
            package_readme += (
                "\nOptional upstream CPU fallback: bin/llama-server and companion DLLs (when supplied).\n"
                "On Windows, launch bin\\START-LLAMA-CPU.cmd and enter a GGUF path.\n"
                "It starts the separately bundled upstream llama-server instead of the NEW_1 daemon.\n"
                "Stop the native server before launching this fallback if both use port 8000.\n"
                "The standalone server reports its own llama.cpp runtime mode; the daemon path reports new1-llama.cpp-cpu.\n"
            )
    (package_root / "PACKAGE_README.txt").write_text(package_readme, encoding="utf-8")

    files = {}
    for path in sorted(binary_dir.rglob("*")):
        if not path.is_file():
            continue
        relative_path = path.relative_to(binary_dir).as_posix()
        files[relative_path] = {
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    manifest = {
        "format_version": 1,
        "engine": "llama.cpp-d3d11" if args.backend == "d3d11" else "custom-inference-engine",
        "cpu_engine": "llama.cpp" if args.backend == "cpu" else "llama.cpp-d3d11",
        "cpu_engine_revision": (
            "d0a75b311e636c2aee571ba7ef0b555a60370523"
            if args.backend == "cpu" else "5c7087e4484287aa795db6ad51e0ce90eb59331a"
        ),
        "version": args.version,
        "platform": f"{system}-{architecture}",
        "backend": args.backend,
        "model": "gguf",
        "max_context": 32768,
        "optional_cpu_engines": (
            [{
                "name": "qwen35-native-q4",
                "built": True,
                "source_revision": "940cb16c11ac15ccf7eda855ae82a24d7cdacf67",
                "model_repository": "danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4",
                "model_revision": "cf942cf357deac8ae012b5936edf9c25e007c0ee",
                "model_sha256": "6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a",
                "activation": "explicit --native-q4-model-dir and --native-q4-weights",
            }] if native_q4_enabled else []
        ),
        "files": files,
    }
    (package_root / "runtime-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    # Workspace consumes this engine-neutral descriptor. The app does not
    # know the daemon/server filenames, native-Q4 options, or API transport.
    workspace_files = {
        f"bin/{relative_path}": entry
        for relative_path, entry in files.items()
    }
    launch_arguments = [
        "--daemon", "{package}/bin/" + daemon_name,
        "--model", "{model_path}",
        "--model-id", "{model_id}",
        "--host", "{host}",
        "--port", "{port}",
        "--max-context", "{context_length}",
    ]
    workspace_assets = []
    if native_q4_enabled:
        launch_arguments.extend([
            "--native-q4-model-dir", "{asset:native_q4}",
            "--native-q4-weights", "{asset:native_q4}/model.q35h",
            "--threads", "{threads}",
        ])
        workspace_assets.append({
            "id": "native_q4",
            "kind": "huggingface_snapshot",
            "repository": "danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4",
            "revision": "cf942cf357deac8ae012b5936edf9c25e007c0ee",
            "checksum_file": "SHA256SUMS",
            "files": [
                "model.q35h", "config.json", "tokenizer.json",
                "tokenizer_config.json", "vocab.json", "merges.txt",
                "chat_template.jinja", "LICENSE", "NOTICE", "README.md",
                "quantization.json",
            ],
            "required_file_sha256": {
                "model.q35h": "6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a",
            },
            "max_file_bytes": 2147483648,
            "max_total_bytes": 4294967296,
        })

    workspace_manifest = {
        "format_version": 1,
        "engine_id": "new1",
        "name": "NEW_1 Native Q4" if native_q4_enabled else "NEW_1 CPU",
        "version": args.version,
        "platform": f"{system}-{architecture}",
        "protocol": "workspace_runtime_v1",
        "executable": f"bin/{server_name}",
        "arguments": launch_arguments,
        "model_formats": ["gguf"],
        "max_context": 32768,
        "backend": "cpu",
        "capabilities": {
            "tasks": ["chat"],
            "input_modalities": ["text"],
            "output_modalities": ["text"],
            "chat_options": [
                "temperature", "top_p", "top_k", "max_output_tokens", "seed",
            ] + (
                ["repeat_penalty", "presence_penalty"] if native_q4_enabled else []
            ),
            "model_load_options": ["context_length", "threads"],
            "tool_calling": False,
            "streaming": True,
            "native_timing": bool(native_q4_enabled),
            "timing_precision": "engine_measured" if native_q4_enabled else "first_token_estimate",
        },
        "assets": workspace_assets,
        "files": workspace_files,
    }
    if native_q4_enabled:
        workspace_manifest["model_profile"] = {
            "format": "gguf",
            "name": "Qwen3.5 0.8B",
            "architecture": "qwen35",
            "model_sha256": "fb044e93939a70469c905781334f5de1e6c8b608ced6cbc8c9249bd4127d9526",
            "embedding_length": 1024,
            "decoder_blocks": 24,
            "feed_forward_length": 3584,
            "max_optional_nextn_layers": 1,
        }

    if args.backend == "cpu" and llama_server_source is not None:
        workspace_manifest["fallback_engine"] = "llama.cpp"
        workspace_manifest["fallback_arguments"] = [
            "--llama-server", f"{{package}}/bin/{llama_server_source.name}",
            "--model", "{model_path}",
            "--model-id", "{model_id}",
            "--host", "{host}",
            "--port", "{port}",
            "--max-context", "{context_length}",
            "--gpu-layers", "0",
            "--threads", "{threads}",
        ]

    (package_root / "workspace-runtime.json").write_text(
        json.dumps(workspace_manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    archive_name = f"inference-runtime-{system}-{architecture}-{args.version}.zip"
    archive_path = output_dir / archive_name
    temporary_archive = archive_path.with_suffix(".zip.pending")
    with zipfile.ZipFile(
        temporary_archive,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        for path in sorted(package_root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(package_root).as_posix())
    os.replace(temporary_archive, archive_path)

    print(f"Created extracted runtime package: {package_root}")
    print(f"Created portable archive: {archive_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
