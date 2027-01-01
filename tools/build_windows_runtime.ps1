[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9._-]{1,80}$')]
    [string]$Version = "0.1.0-preview.20",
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
if ($env:OS -ne "Windows_NT" -or -not [Environment]::Is64BitOperatingSystem) { throw "NEW_1 GGUF CPU packages require 64-bit Windows." }
$cmakeCommand = Get-Command cmake -ErrorAction SilentlyContinue
$pythonCommand = Get-Command python -ErrorAction SilentlyContinue
if (-not $cmakeCommand) { throw "CMake 3.24+ was not found." }
if (-not $pythonCommand) { throw "Python 3.10+ was not found." }
$cmakeVersionText = (& cmake --version | Select-Object -First 1)
if ($cmakeVersionText -notmatch 'cmake version ([0-9]+\.[0-9]+\.[0-9]+)' -or [version]$Matches[1] -lt [version]"3.24.0") { throw "CMake 3.24 or newer is required." }
& python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) { throw "Python 3.10 or newer is required." }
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
    "-DINFERENCE_ENABLE_NATIVE_Q4_BACKEND=OFF", "-DINFERENCE_BUILD_LLAMA_CPP_BENCHMARKS=OFF",
    "-DINFERENCE_ENABLE_WEIGHT_PROFILING=OFF"
) $RepositoryRoot
Invoke-Checked "cmake" @("--build", $BuildDirectory, "--config", "Release", "--parallel", "$Jobs") $RepositoryRoot
Invoke-Checked "ctest" @("--test-dir", $BuildDirectory, "-C", "Release", "--output-on-failure", "-R", "^inference_.*$") $RepositoryRoot
$VsWhere = Join-Path "${env:ProgramFiles(x86)}" "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path -LiteralPath $VsWhere)) { throw "Visual Studio vswhere.exe was not found." }
$VsInstall = (& $VsWhere -latest -products "*" -property installationPath | Select-Object -First 1)
if (-not $VsInstall) { throw "A Visual Studio C++ installation was not found." }
$RedistRoot = Join-Path $VsInstall "VC\Redist\MSVC"
$CrtCandidates = @(Get-ChildItem -LiteralPath $RedistRoot -Directory -Recurse | Where-Object { $_.FullName -match "\\x64\\Microsoft\.VC[0-9]+\.CRT$" } | Sort-Object LastWriteTime -Descending)
if ($CrtCandidates.Count -lt 1) { throw "The x64 MSVC CRT redistributable directory was not found." }
$NativeDependencyDirectory = Join-Path $OutputDirectory "native-dependencies"
New-Item -ItemType Directory -Path $NativeDependencyDirectory -Force | Out-Null
$RuntimeDlls = @(Get-ChildItem -LiteralPath $CrtCandidates[0].FullName -Filter "*.dll" -File)
if ($RuntimeDlls.Count -lt 1) { throw "No MSVC CRT runtime DLLs were found." }
foreach ($RuntimeDll in $RuntimeDlls) {
    Copy-Item -LiteralPath $RuntimeDll.FullName -Destination (Join-Path $NativeDependencyDirectory $RuntimeDll.Name) -Force
}
foreach ($RequiredDll in @("vcruntime140.dll", "msvcp140.dll")) {
    if (-not (Test-Path -LiteralPath (Join-Path $NativeDependencyDirectory $RequiredDll) -PathType Leaf)) {
        throw "The NEW_1 GGUF CPU package is missing required dependency $RequiredDll."
    }
}
Invoke-Checked $Python @(
    (Join-Path $RepositoryRoot "tools\package_runtime.py"), "--build-dir", $BuildDirectory,
    "--output-dir", $OutputDirectory, "--version", $Version, "--runtime-dll-dir", $NativeDependencyDirectory
) $RepositoryRoot
$PackageDirectory = Join-Path $OutputDirectory "package-windows-x64-$Version"
$ArchivePath = Join-Path $OutputDirectory "inference-runtime-windows-x64-$Version.zip"
$ManifestPath = Join-Path $PackageDirectory "runtime-manifest.json"
if (-not (Test-Path $ManifestPath) -or -not (Test-Path $ArchivePath)) { throw "The direct-GGUF CPU package files were not produced." }
$Manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json
if ($Manifest.platform -ne "windows-x64" -or $Manifest.backend -ne "cpu" -or $Manifest.cpu_engine -ne "new1-gguf-cpu" -or $Manifest.gguf_cpu_engine.built -ne $true) { throw "The generated package is not identified as NEW_1 direct-GGUF CPU." }
if ($Manifest.files.PSObject.Properties.Name -match "llama") { throw "A llama.cpp runtime file was found in the NEW_1 package manifest." }
$WorkspaceManifest = Get-Content -LiteralPath (Join-Path $PackageDirectory "workspace-runtime.json") -Raw | ConvertFrom-Json
if ($WorkspaceManifest.execution_engine -ne "new1-gguf-cpu" -or $WorkspaceManifest.fallback_arguments -or $WorkspaceManifest.fallback_engine -or $WorkspaceManifest.assets.Count -ne 0 -or $WorkspaceManifest.model_profile.model_sha256) { throw "The direct-GGUF package identity, no-substitute-model, or no-fallback requirement failed." }
foreach ($Name in @("inference_daemon.exe", "inference_server.exe")) {
    $BinaryPath = Join-Path $PackageDirectory "bin\$Name"
    if (-not (Test-Path $BinaryPath)) { throw "Required direct-GGUF runtime executable is missing: $Name" }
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
Write-Host "NEW_1 direct-GGUF CPU package created and SHA-256 verified:"
Write-Host "  Package folder: $PackageDirectory"
Write-Host "  ZIP archive:    $ArchivePath"
Write-Host "  Execution:      new1-gguf-cpu only; selected GGUF provides weights (no fallback)"
