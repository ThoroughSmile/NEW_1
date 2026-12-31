# Local build and test workflow

GitHub is used to store and organize source files. Builds and automated tests are run on a local development machine; GitHub Actions is not part of the test or release process.

## Requirements

- CMake 3.24 or newer
- A C++20 compiler (Visual Studio 2022 on Windows, or GCC/Clang on Linux)
- Python 3.10 or newer for the HTTP server and Python regression tests
- Git, to initialize the pinned llama.cpp submodule
- Ninja is optional; CMake can use the platform's default generator

## Run the complete test suite

From the repository root:

```sh
python tools/run_local_tests.py
```

The script first initializes and verifies the pinned llama.cpp submodule at `d0a75b311e636c2aee571ba7ef0b555a60370523`. It then configures a Release build in `build-local`, compiles the pinned CPU runtime, NEW_1 daemon/CLI, diagnostic tools and tests, then runs every registered CTest test. It defaults to the CPU-only path so it does not require the Vulkan SDK. To attempt Vulkan compilation when the SDK is installed:

```sh
python tools/run_local_tests.py --enable-vulkan
```

To choose a different build directory or parallelism:

```sh
python tools/run_local_tests.py --build-dir build-release --jobs 2
```

On Windows, use a Developer PowerShell/Command Prompt with Visual Studio C++ build tools available to CMake. The same script uses the active Visual Studio generator and passes the Release configuration to both build and test commands.

## Assemble a runtime package

Build and test on the target operating system first. Windows packages must be produced on Windows; Linux packages must be produced on Linux. Install PyInstaller into the Python environment used for packaging:

```sh
python -m pip install PyInstaller
```

Then create the package:

```sh
python tools/package_runtime.py --build-dir build-local --output-dir dist --version 0.1.0-preview.1
```

The package builder creates an extracted runtime folder and a ZIP archive. The CPU daemon is linked to the pinned llama.cpp CPU runtime. The builder verifies the daemon and frozen HTTP server are present and writes a SHA-256 manifest. A failed freezer step must not leave an incomplete package folder.

For a repeatable Windows x64 Release build, test and package in one step, run:

```powershell
.\tools\build_windows_runtime.ps1 -Version 0.1.0-preview.3
```

The script creates an isolated `.package-venv`, installs PyInstaller if needed, configures the Visual Studio x64 generator with Vulkan disabled, runs the full CTest suite, then verifies the extracted package and ZIP. It requires Windows x64, Visual Studio C++ x64 build tools, CMake 3.24+, and Python 3.10+. The output is written to `dist-windows\` by default. The package advertises a 32,768-token configurable context ceiling (4,096-token default); the GGUF model metadata advertises 262,144 tokens, but the first CPU release bounds full-attention cache allocation.

## Release validation still required

Passing the unit and integration tests does not establish real-model correctness or performance. Before calling a Windows package ready for use, validate it with the target Qwen3.5-0.8B GGUF model, compare generated output against a trusted reference, measure prompt prefill and decode speed, and complete an import-and-chat smoke test through AI Workspace. Vulkan model execution is a separate milestone; the current Vulkan code is a diagnostic F32 matrix path, not the Qwen model execution backend.
