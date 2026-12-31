[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9._-]{1,80}$')]
    [string]$Version = "0.1.0-preview.17",
    [string]$OutputDirectory = "",
    [ValidateRange(1, 64)]
    [int]$Jobs = [Math]::Min(4, [Math]::Max(1, [Environment]::ProcessorCount))
)
$ErrorActionPreference = "Stop"
$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
function Invoke-Checked {
    param([Parameter(Mandatory=$true)][string]$Executable,[Parameter(Mandatory=$true)][string[]]$Arguments,[Parameter(Mandatory=$true)][string]$WorkingDirectory)
    Push-Location $WorkingDirectory
    try { & $Executable @Arguments; if ($LASTEXITCODE -ne 0) { throw "$Executable failed with exit code $LASTEXITCODE." } }
    finally { Pop-Location }
}
if ($env:OS -ne "Windows_NT" -or -not [Environment]::Is64BitOperatingSystem) { throw "NEW_1 Native Q4 packages require 64-bit Windows." }
$cmakeCommand = Get-Command cmake -ErrorAction SilentlyContinue
$pythonCommand = Get-Command python -ErrorAction SilentlyContinue
$gitCommand = Get-Command git -ErrorAction SilentlyContinue
if (-not $cmakeCommand) { throw "CMake 3.24+ was not found." }
if (-not $pythonCommand) { throw "Python 3.10+ was not found." }
if (-not $gitCommand) { throw "Git for Windows was not found; it is required only to initialize the pinned Native Q4 source." }
$cmakeVersionText = (& cmake --version | Select-Object -First 1)
if ($cmakeVersionText -notmatch 'cmake version ([0-9]+\.[0-9]+\.[0-9]+)' -or [version]$Matches[1] -lt [version]"3.24.0") { throw "CMake 3.24 or newer is required." }
& python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) { throw "Python 3.10 or newer is required." }
Invoke-Checked "git" @("submodule", "update", "--init", "--recursive", "--", "third_party/qwen35-cpu") $RepositoryRoot
$ExpectedNativeQ4Revision = "940cb16c11ac15ccf7eda855ae82a24d7cdacf67"
$ActualNativeQ4Revision = (& git -C (Join-Path $RepositoryRoot "third_party/qwen35-cpu") rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $ActualNativeQ4Revision -ne $ExpectedNativeQ4Revision) { throw "Pinned Native Q4 source mismatch. Expected $ExpectedNativeQ4Revision; found $ActualNativeQ4Revision." }
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) { $OutputDirectory = Join-Path $RepositoryRoot "dist-windows" }
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
$BuildDirectory = Join-Path $RepositoryRoot "build-windows"
$PythonEnvironment = Join-Path $RepositoryRoot ".package-venv"
$Python = Join-Path $PythonEnvironment "Scripts\python.exe"
if (-not (Test-Path $Python)) { Invoke-Checked "python" @("-m", "venv", $PythonEnvironment) $RepositoryRoot }
if (-not (Test-Path $Python)) { throw "The isolated packaging Python environment could not be created." }
$PyInstallerCheck = & $Python -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('PyInstaller') else 1)" 2>$null
if ($LASTEXITCODE -ne 0) { Invoke-Checked $Python @("-m", "pip", "install", "--disable-pip-version-check", "PyInstaller==6.22.3") $RepositoryRoot }
Invoke-Checked $Python @((Join-Path $RepositoryRoot "tests\test_inference_server.py")) $RepositoryRoot
Invoke-Checked $Python @((Join-Path $RepositoryRoot "tests\test_package_runtime.py")) $RepositoryRoot
Invoke-Checked $Python @("-m", "py_compile", (Join-Path $RepositoryRoot "tools\inference_server.py"), (Join-Path $RepositoryRoot "tools\package_runtime.py"), (Join-Path $RepositoryRoot "tests\test_inference_server.py"), (Join-Path $RepositoryRoot "tests\test_package_runtime.py")) $RepositoryRoot
Invoke-Checked "cmake" @(
    "-S", $RepositoryRoot, "-B", $BuildDirectory, "-A", "x64",
    "-DINFERENCE_ENABLE_VULKAN=OFF", "-DINFERENCE_BUILD_TESTS=ON",
    "-DINFERENCE_BUILD_RUNTIME=ON", "-DINFERENCE_BUILD_BENCHMARKS=OFF",
    "-DINFERENCE_ENABLE_NATIVE_Q4_BACKEND=ON", "-DINFERENCE_BUILD_LLAMA_CPP_BENCHMARKS=OFF",
    "-DINFERENCE_ENABLE_WEIGHT_PROFILING=OFF"
) $RepositoryRoot
Invoke-Checked "cmake" @("--build", $BuildDirectory, "--config", "Release", "--parallel", "$Jobs") $RepositoryRoot
Invoke-Checked "cmake" @(
    "--build", $BuildDirectory, "--config", "Release", "--parallel", "$Jobs", "--target",
    "inference_native_q4_test_q4_dot4", "inference_native_q4_test_q4_h128_artifact",
    "inference_native_q4_test_full_attention_tiled", "inference_native_q4_test_delta_net",
    "inference_native_q4_test_prefill_chunk", "inference_native_q4_test_tokenizer_cache"
) $RepositoryRoot
Invoke-Checked "ctest" @("--test-dir", $BuildDirectory, "-C", "Release", "--output-on-failure", "-R", "^(inference_.*|native_q4_.*)$") $RepositoryRoot
$VsWhere = Join-Path "${env:ProgramFiles(x86)}" "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path -LiteralPath $VsWhere)) { throw "Visual Studio vswhere.exe was not found; cannot locate the MSVC OpenMP runtime required by Native Q4." }
$VsInstall = (& $VsWhere -latest -products "*" -property installationPath | Select-Object -First 1)
if (-not $VsInstall) { throw "A Visual Studio C++ installation was not found." }
$RedistRoot = Join-Path $VsInstall "VC\Redist\MSVC"
$VcompCandidates = @(Get-ChildItem -LiteralPath $RedistRoot -Filter "vcomp140.dll" -File -Recurse | Where-Object { $_.FullName -match "\\x64\\Microsoft\.VC[0-9]+\.OpenMP\\" } | Sort-Object LastWriteTime -Descending)
if ($VcompCandidates.Count -lt 1) { throw "The x64 MSVC OpenMP redistributable vcomp140.dll was not found." }
$OpenMpDirectory = $VcompCandidates[0].Directory
$ArchitectureDirectory = $OpenMpDirectory.Parent
$CrtCandidates = @(Get-ChildItem -LiteralPath $ArchitectureDirectory.FullName -Directory | Where-Object { $_.Name -match "^Microsoft\.VC[0-9]+\.CRT$" } | Sort-Object LastWriteTime -Descending)
if ($CrtCandidates.Count -lt 1) { throw "The x64 MSVC CRT redistributable directory was not found." }
$NativeDependencyDirectory = Join-Path $OutputDirectory "native-dependencies"
New-Item -ItemType Directory -Path $NativeDependencyDirectory -Force | Out-Null
foreach ($RuntimeDirectory in @($OpenMpDirectory, $CrtCandidates[0])) {
    $RuntimeDlls = @(Get-ChildItem -LiteralPath $RuntimeDirectory.FullName -Filter "*.dll" -File)
    if ($RuntimeDlls.Count -lt 1) { throw "No runtime DLLs were found in $($RuntimeDirectory.FullName)." }
    foreach ($RuntimeDll in $RuntimeDlls) { Copy-Item -LiteralPath $RuntimeDll.FullName -Destination (Join-Path $NativeDependencyDirectory $RuntimeDll.Name) -Force }
}
foreach ($RequiredDll in @("vcomp140.dll", "vcruntime140.dll", "msvcp140.dll")) {
    if (-not (Test-Path -LiteralPath (Join-Path $NativeDependencyDirectory $RequiredDll) -PathType Leaf)) { throw "The Native Q4 package is missing required dependency $RequiredDll." }
}
Invoke-Checked $Python @(
    (Join-Path $RepositoryRoot "tools\package_runtime.py"), "--build-dir", $BuildDirectory,
    "--output-dir", $OutputDirectory, "--version", $Version, "--runtime-dll-dir", $NativeDependencyDirectory
) $RepositoryRoot
$PackageDirectory = Join-Path $OutputDirectory "package-windows-x64-$Version"
$ArchivePath = Join-Path $OutputDirectory "inference-runtime-windows-x64-$Version.zip"
$ManifestPath = Join-Path $PackageDirectory "runtime-manifest.json"
if (-not (Test-Path $ManifestPath) -or -not (Test-Path $ArchivePath)) { throw "The Native Q4 package files were not produced." }
$Manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json
if ($Manifest.platform -ne "windows-x64" -or $Manifest.backend -ne "cpu" -or $Manifest.cpu_engine -ne "new1-native-q4-cpu") { throw "The generated package is not identified as NEW_1 Native Q4 CPU." }
if ($Manifest.files.PSObject.Properties.Name -match "llama") { throw "A llama.cpp runtime file was found in the NEW_1 package manifest." }
$WorkspaceManifest = Get-Content -LiteralPath (Join-Path $PackageDirectory "workspace-runtime.json") -Raw | ConvertFrom-Json
if ($WorkspaceManifest.execution_engine -ne "new1-native-q4-cpu" -or $WorkspaceManifest.fallback_arguments -or $WorkspaceManifest.fallback_engine) { throw "The Workspace package identity or no-fallback requirement failed." }
foreach ($Name in @("inference_daemon.exe", "inference_server.exe")) {
    $BinaryPath = Join-Path $PackageDirectory "bin\$Name"
    if (-not (Test-Path $BinaryPath)) { throw "Required Native Q4 runtime executable is missing: $Name" }
    $Entry = $Manifest.files.PSObject.Properties[$Name].Value
    $ActualHash = (Get-FileHash -LiteralPath $BinaryPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualHash -ne $Entry.sha256 -or (Get-Item -LiteralPath $BinaryPath).Length -ne $Entry.size) { throw "Runtime package manifest verification failed for $Name." }
}
if (Test-Path (Join-Path $PackageDirectory "bin\llama-server.exe")) { throw "Forbidden llama-server binary was packaged." }
$FakeDaemon = @(
    (Join-Path $BuildDirectory "Release\inference_fake_daemon.exe"),
    (Join-Path $BuildDirectory "inference_fake_daemon.exe")
) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $FakeDaemon) { throw "The fake daemon for packaged-server acceptance was not built." }
Invoke-Checked $Python @(
    (Join-Path $RepositoryRoot "tests\test_packaged_server.py"),
    "--server-executable", (Join-Path $PackageDirectory "bin\inference_server.exe"),
    "--daemon-executable", $FakeDaemon
) $RepositoryRoot
Write-Host "NEW_1 Native Q4 CPU package created and SHA-256 verified:"
Write-Host "  Package folder: $PackageDirectory"
Write-Host "  ZIP archive:    $ArchivePath"
Write-Host "  Execution:      new1-native-q4-cpu only (no fallback)"
