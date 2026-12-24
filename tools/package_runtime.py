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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--version", default="0.1.0-preview.1")
    parser.add_argument("--backend", choices=("cpu", "d3d11"), default="cpu")
    parser.add_argument(
        "--llama-server", type=Path,
        help="Path to the upstream llama-server executable (required for --backend d3d11).",
    )
    parser.add_argument(
        "--shader-cache", type=Path,
        help="Optional path to the upstream D3D11 precompiled shader-cache directory.",
    )
    args = parser.parse_args()

    if not isinstance(args.version, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", args.version):
        raise SystemExit("Version must contain only letters, numbers, dot, underscore, or hyphen (max 80 characters).")

    repository = Path(__file__).resolve().parents[1]
    build_dir = args.build_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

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

    if args.backend == "d3d11":
        if system != "windows":
            raise SystemExit("The D3D11 backend can only be packaged for Windows.")
        if args.shader_cache is not None and not args.shader_cache.resolve().is_dir():
            raise SystemExit(f"D3D11 shader cache directory was not found: {args.shader_cache}")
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

    if args.backend == "d3d11" and args.shader_cache is not None:
        shutil.copytree(
            args.shader_cache.resolve(),
            binary_dir / "d3d11-shader-cache",
        )

    server_target = binary_dir / server_name
    server_target.write_bytes(server_binary)
    if system != "windows":
        server_target.chmod(server_target.stat().st_mode | 0o111)

    if args.backend == "d3d11":
        package_readme = (
            "NEW_1 local runtime package (upstream llama.cpp + Direct3D 11)\n"
            f"Version: {args.version}\n"
            f"Platform: {system}-{architecture}\n"
            "Full-graph D3D11 inference with ggml CPU fallback for unsupported operations.\n"
            "Start the local API with:\n"
            "  bin\\inference_server.exe --llama-server bin\\llama-server.exe "
            "--model <path-to-model.gguf> --gpu-device Radeon --max-context 4096\n"
            "The Radeon adapter is selected by its Windows display name. GPU layers are fitted "
            "automatically to available VRAM with a 1 GiB safety margin. The D3D11 runtime "
            "uses the Windows graphics driver and does not require the Vulkan SDK.\n"
            "The d3d11-shader-cache folder contains the release's precompiled GPU shaders.\n"
        )
    else:
        package_readme = (
            "Custom Inference Engine runtime package\n"
            f"Version: {args.version}\n"
            f"Platform: {system}-{architecture}\n"
            "CPU-only Qwen3.5 0.8B GGUF runtime.\n"
            "Maximum configured context: 32768 tokens (default: 4096).\n"
            "In Workspace, open Settings > Manage Inference and import this extracted folder.\n"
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
        "version": args.version,
        "platform": f"{system}-{architecture}",
        "backend": args.backend,
        "model": "gguf" if args.backend == "d3d11" else "qwen3.5-0.8b",
        "max_context": 32768,
        "files": files,
    }
    (package_root / "runtime-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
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
