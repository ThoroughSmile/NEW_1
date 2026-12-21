[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9._-]{1,80}$')]
    [string]$Version = "0.1.0-preview.8",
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

Invoke-Checked "cmake" @(
    "-S", $RepositoryRoot,
    "-B", $BuildDirectory,
    "-A", "x64",
    "-DINFERENCE_ENABLE_VULKAN=OFF",
    "-DINFERENCE_BUILD_TESTS=ON",
    "-DINFERENCE_BUILD_RUNTIME=ON",
    "-DINFERENCE_BUILD_BENCHMARKS=OFF"
) $RepositoryRoot

Invoke-Checked "cmake" @(
    "--build", $BuildDirectory,
    "--config", "Release",
    "--parallel", "$Jobs"
) $RepositoryRoot

Invoke-Checked "ctest" @(
    "--test-dir", $BuildDirectory,
    "-C", "Release",
    "--output-on-failure"
) $RepositoryRoot

Invoke-Checked $Python @(
    (Join-Path $RepositoryRoot "tools\package_runtime.py"),
    "--build-dir", $BuildDirectory,
    "--output-dir", $OutputDirectory,
    "--version", $Version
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
