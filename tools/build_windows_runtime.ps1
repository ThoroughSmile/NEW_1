[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9._-]{1,80}$')]
    [string]$Version = "0.1.0-preview.12",
    [string]$OutputDirectory = "",
    [ValidateRange(1, 64)]
    [int]$Jobs = [Math]::Min(4, [Math]::Max(1, [Environment]::ProcessorCount))
)

$ErrorActionPreference = "Stop"
$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$WorkingDirectory
    )
    Write-Host ""
    Write-Host ("> " + $Executable + " " + ($Arguments -join " ")) -ForegroundColor Cyan
    Push-Location $WorkingDirectory
    try {
        & $Executable @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "$Executable failed with exit code $LASTEXITCODE."
        }
    }
    finally {
        Pop-Location
    }
}

if ($env:OS -ne "Windows_NT") {
    throw "This script must run on 64-bit Windows. It creates a native Windows runtime package."
}
if (-not [Environment]::Is64BitOperatingSystem) {
    throw "A 64-bit Windows operating system is required."
}

$cmakeCommand = Get-Command cmake -ErrorAction SilentlyContinue
$pythonCommand = Get-Command python -ErrorAction SilentlyContinue
if (-not $cmakeCommand) { throw "CMake 3.24+ was not found. Install CMake and reopen this window." }
if (-not $pythonCommand) { throw "Python 3.10+ was not found. Install Python and ensure it is on PATH." }

$cmakeVersionText = (& cmake --version | Select-Object -First 1)
if ($cmakeVersionText -notmatch 'cmake version ([0-9]+\.[0-9]+\.[0-9]+)') {
    throw "Could not determine the installed CMake version."
}
if ([version]$Matches[1] -lt [version]"3.24.0") {
    throw "CMake 3.24 or newer is required; found $($Matches[1])."
}
& python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) { throw "Python 3.10 or newer is required." }

$gitCommand = Get-Command git -ErrorAction SilentlyContinue
if (-not $gitCommand) {
    throw "Git was not found. Install Git for Windows so the pinned llama.cpp submodule can be initialized."
}
Invoke-Checked "git" @("submodule", "update", "--init", "--recursive") $RepositoryRoot
$ExpectedLlamaRevision = "d0a75b311e636c2aee571ba7ef0b555a60370523"
$ActualLlamaRevision = (& git -C (Join-Path $RepositoryRoot "third_party/llama.cpp") rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $ActualLlamaRevision -ne $ExpectedLlamaRevision) {
    throw "Pinned llama.cpp revision mismatch. Expected $ExpectedLlamaRevision; found $ActualLlamaRevision."
}
$ExpectedNativeQ4Revision = "940cb16c11ac15ccf7eda855ae82a24d7cdacf67"
$ActualNativeQ4Revision = (& git -C (Join-Path $RepositoryRoot "third_party/qwen35-cpu") rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $ActualNativeQ4Revision -ne $ExpectedNativeQ4Revision) {
    throw "Pinned native Q4 source mismatch. Expected $ExpectedNativeQ4Revision; found $ActualNativeQ4Revision."
}

if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path $RepositoryRoot "dist-windows"
}
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
$BuildDirectory = Join-Path $RepositoryRoot "build-windows"
$PythonEnvironment = Join-Path $RepositoryRoot ".package-venv"
$Python = Join-Path $PythonEnvironment "Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Invoke-Checked "python" @("-m", "venv", $PythonEnvironment) $RepositoryRoot
}
if (-not (Test-Path $Python)) { throw "The package Python environment could not be created." }

$PyInstallerCheck = & $Python -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('PyInstaller') else 1)" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing the pinned PyInstaller package into the isolated build environment..." -ForegroundColor Yellow
    Invoke-Checked $Python @("-m", "pip", "install", "--disable-pip-version-check", "PyInstaller==6.22.3") $RepositoryRoot
}
& $Python -c "import PyInstaller; print('PyInstaller', PyInstaller.__version__)"
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller is still unavailable after dependency installation."
}

# Catch Python bridge and acceptance-harness regressions before native packaging.
Invoke-Checked $Python @(
    (Join-Path $RepositoryRoot "tests\test_inference_server.py")
) $RepositoryRoot
Invoke-Checked $Python @(
    "-m", "py_compile",
    (Join-Path $RepositoryRoot "tools\inference_server.py"),
    (Join-Path $RepositoryRoot "tools\validate_real_model.py")
) $RepositoryRoot


Invoke-Checked "cmake" @(
    "-S", $RepositoryRoot,
    "-B", $BuildDirectory,
    "-A", "x64",
    "-DINFERENCE_ENABLE_VULKAN=OFF",
    "-DINFERENCE_BUILD_TESTS=ON",
    "-DINFERENCE_BUILD_RUNTIME=ON",
    "-DINFERENCE_BUILD_BENCHMARKS=OFF",
    "-DINFERENCE_ENABLE_NATIVE_Q4_BACKEND=ON",
    "-DINFERENCE_BUILD_LLAMA_CPP_SERVER=ON",
    # The package is executed on machines other than the Windows builder.
    # Never compile the general GGUF fallback for the runner's native ISA.
    # Use a portable AVX2 baseline supported by the intended x64 deployment CPUs.
    "-DINFERENCE_LLAMA_CPP_NATIVE=OFF",
    "-DGGML_NATIVE=OFF",
    "-DGGML_AVX2=ON",
    "-DGGML_FMA=ON",
    "-DGGML_F16C=ON",
    "-DGGML_AVX_VNNI=OFF",
    "-DGGML_AVX512=OFF",
    "-DGGML_AVX512_VBMI=OFF",
    "-DGGML_AVX512_VNNI=OFF",
    "-DGGML_AVX512_BF16=OFF"
) $RepositoryRoot

Invoke-Checked "cmake" @(
    "--build", $BuildDirectory,
    "--config", "Release",
    "--parallel", "$Jobs"
) $RepositoryRoot

Invoke-Checked "cmake" @(
    "--build", $BuildDirectory,
    "--config", "Release",
    "--parallel", "$Jobs",
    "--target", "inference_llama_cpp_server_runtime"
) $RepositoryRoot

$LlamaServer = Join-Path $BuildDirectory "llama_cpp_bin\llama-server.exe"
if (-not (Test-Path -LiteralPath $LlamaServer -PathType Leaf)) {
    throw "The general GGUF-compatible llama-server executable was not built."
}

# The optional upstream CPU engine is an EXCLUDE_FROM_ALL subproject. Build
# only the six focused top-level wrapper tests before running the NEW_1 suite.
Invoke-Checked "cmake" @(
    "--build", $BuildDirectory,
    "--config", "Release",
    "--parallel", "$Jobs",
    "--target",
    "inference_native_q4_test_q4_dot4",
    "inference_native_q4_test_q4_h128_artifact",
    "inference_native_q4_test_full_attention_tiled",
    "inference_native_q4_test_delta_net",
    "inference_native_q4_test_prefill_chunk",
    "inference_native_q4_test_tokenizer_cache"
) $RepositoryRoot

Invoke-Checked "ctest" @(
    "--test-dir", $BuildDirectory,
    "-C", "Release",
    "--output-on-failure",
    "-R", "^(inference_.*|native_q4_.*)$"
) $RepositoryRoot

# The native daemon imports the MSVC OpenMP runtime. Bundle the official
# x64 redistributable DLL beside it so the target machine does not need a
# separately installed Visual C++ runtime to satisfy this dependency.
$VsWhere = Join-Path "${env:ProgramFiles(x86)}" "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path -LiteralPath $VsWhere)) {
    throw "Visual Studio vswhere.exe was not found; cannot locate the required MSVC OpenMP runtime."
}
$VsInstall = (& $VsWhere -latest -products "*" -property installationPath | Select-Object -First 1)
if (-not $VsInstall) { throw "A Visual Studio C++ installation was not found." }
$RedistRoot = Join-Path $VsInstall "VC\Redist\MSVC"
$VcompCandidates = @(
    Get-ChildItem -LiteralPath $RedistRoot -Filter "vcomp140.dll" -File -Recurse -ErrorAction Stop |
        Where-Object { $_.FullName -match "\\x64\\Microsoft\.VC[0-9]+\.OpenMP\\" } |
        Sort-Object LastWriteTime -Descending
)
if ($VcompCandidates.Count -lt 1) {
    throw "The x64 Microsoft OpenMP redistributable vcomp140.dll was not found."
}
$OpenMpDirectory = $VcompCandidates[0].Directory
$ArchitectureDirectory = $OpenMpDirectory.Parent
$CrtCandidates = @(
    Get-ChildItem -LiteralPath $ArchitectureDirectory.FullName -Directory |
        Where-Object { $_.Name -match "^Microsoft\.VC[0-9]+\.CRT$" } |
        Sort-Object LastWriteTime -Descending
)
if ($CrtCandidates.Count -lt 1) {
    throw "The x64 Microsoft Visual C++ CRT redistributable directory matching OpenMP was not found."
}

$NativeDependencyDirectory = Join-Path $OutputDirectory "native-dependencies"
New-Item -ItemType Directory -Path $NativeDependencyDirectory -Force | Out-Null
foreach ($RuntimeDirectory in @($OpenMpDirectory, $CrtCandidates[0])) {
    $RuntimeDlls = @(Get-ChildItem -LiteralPath $RuntimeDirectory.FullName -Filter "*.dll" -File)
    if ($RuntimeDlls.Count -lt 1) {
        throw "No x64 redistributable DLLs were found in $($RuntimeDirectory.FullName)."
    }
    foreach ($RuntimeDll in $RuntimeDlls) {
        Copy-Item -LiteralPath $RuntimeDll.FullName -Destination (Join-Path $NativeDependencyDirectory $RuntimeDll.Name) -Force
    }
}
foreach ($RequiredDll in @("vcomp140.dll", "vcruntime140.dll", "msvcp140.dll")) {
    if (-not (Test-Path -LiteralPath (Join-Path $NativeDependencyDirectory $RequiredDll) -PathType Leaf)) {
        throw "The portable NEW_1 engine is missing required dependency $RequiredDll."
    }
}

Invoke-Checked $Python @(
    (Join-Path $RepositoryRoot "tools\package_runtime.py"),
    "--build-dir", $BuildDirectory,
    "--output-dir", $OutputDirectory,
    "--version", $Version,
    "--runtime-dll-dir", $NativeDependencyDirectory,
    "--llama-server", $LlamaServer
) $RepositoryRoot

$PackageDirectory = Join-Path $OutputDirectory "package-windows-x64-$Version"
$ArchivePath = Join-Path $OutputDirectory "inference-runtime-windows-x64-$Version.zip"
$ManifestPath = Join-Path $PackageDirectory "runtime-manifest.json"
if (-not (Test-Path $ManifestPath)) { throw "Runtime manifest was not produced: $ManifestPath" }
if (-not (Test-Path $ArchivePath)) { throw "Runtime ZIP was not produced: $ArchivePath" }

$Manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json
if ($Manifest.platform -ne "windows-x64" -or $Manifest.backend -ne "cpu") {
    throw "The produced runtime manifest does not describe the expected Windows x64 CPU package."
}
foreach ($Name in @("inference_daemon.exe", "inference_server.exe")) {
    $BinaryPath = Join-Path $PackageDirectory "bin\$Name"
    if (-not (Test-Path $BinaryPath)) { throw "Required runtime executable is missing: $BinaryPath" }
    $Entry = $Manifest.files.PSObject.Properties[$Name].Value
    $ActualHash = (Get-FileHash -LiteralPath $BinaryPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $ActualSize = (Get-Item -LiteralPath $BinaryPath).Length
    if ($ActualHash -ne $Entry.sha256 -or $ActualSize -ne $Entry.size) {
        throw "Runtime package manifest verification failed for $Name."
    }
}

Invoke-Checked (Join-Path $PackageDirectory "bin\inference_server.exe") @("--help") $PackageDirectory

$FakeDaemon = @(
    (Join-Path $BuildDirectory "Release\inference_fake_daemon.exe"),
    (Join-Path $BuildDirectory "inference_fake_daemon.exe")
) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $FakeDaemon) {
    throw "The compiled fake daemon for the packaged-server acceptance test was not found."
}
Invoke-Checked $Python @(
    (Join-Path $RepositoryRoot "tests\test_packaged_server.py"),
    "--server-executable", (Join-Path $PackageDirectory "bin\inference_server.exe"),
    "--daemon-executable", $FakeDaemon
) $RepositoryRoot

Write-Host ""
Write-Host "Windows inference runtime package created and verified:" -ForegroundColor Green
Write-Host "  Package folder: $PackageDirectory"
Write-Host "  ZIP archive:    $ArchivePath"
Write-Host "  Build tests:    passed"
Write-Host "  Backend:        CPU (Vulkan model execution is not part of this package)"
