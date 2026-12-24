[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9._-]{1,80}$')]
    [string]$Version = "0.1.0-d3d11-preview.1",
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

if ($env:OS -ne "Windows_NT" -or -not [Environment]::Is64BitOperatingSystem) {
    throw "The D3D11 runtime must be built on 64-bit Windows."
}

$cmake = Get-Command cmake -ErrorAction SilentlyContinue
$python = Get-Command python -ErrorAction SilentlyContinue
$git = Get-Command git -ErrorAction SilentlyContinue
if (-not $cmake) { throw "CMake 3.24+ was not found." }
if (-not $python) { throw "Python 3.10+ was not found." }
if (-not $git) { throw "Git was not found; CMake FetchContent uses Git to retrieve the pinned D3D11 source." }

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
    $OutputDirectory = Join-Path $RepositoryRoot "dist-d3d11"
}
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
$BuildDirectory = Join-Path $RepositoryRoot "build-d3d11"
$PythonEnvironment = Join-Path $RepositoryRoot ".package-venv"
$PackagePython = Join-Path $PythonEnvironment "Scripts\python.exe"

if (-not (Test-Path -LiteralPath $PackagePython)) {
    Invoke-Checked "python" @("-m", "venv", $PythonEnvironment) $RepositoryRoot
}
$hasPyInstaller = & $PackagePython -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('PyInstaller') else 1)" 2>$null
if ($LASTEXITCODE -ne 0) {
    Invoke-Checked $PackagePython @(
        "-m", "pip", "install", "--disable-pip-version-check", "PyInstaller==6.22.3"
    ) $RepositoryRoot
}

# Build the complete upstream llama.cpp graph runtime, not NEW_1's experimental
# per-projection Vulkan adapter. D3D11 is the selected device backend; ggml keeps
# unsupported operators on the CPU. AVX2 is the portable CPU fallback for this x64 target.
Invoke-Checked "cmake" @(
    "-S", $RepositoryRoot,
    "-B", $BuildDirectory,
    "-A", "x64",
    "-DINFERENCE_ENABLE_VULKAN=OFF",
    "-DINFERENCE_BUILD_TESTS=OFF",
    "-DINFERENCE_BUILD_RUNTIME=OFF",
    "-DINFERENCE_BUILD_BENCHMARKS=OFF",
    "-DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON",
    "-DINFERENCE_LLAMA_CPP_D3D11=ON",
    "-DINFERENCE_ENABLE_LLAMA_CPP_VULKAN=OFF",
    "-DINFERENCE_LLAMA_CPP_NATIVE=OFF",
    "-DINFERENCE_LLAMA_CPP_CPU_REPACK=ON",
    "-DGGML_NATIVE=OFF",
    "-DGGML_AVX2=ON",
    "-DGGML_AVX512=OFF",
    "-DGGML_OPENMP=OFF",
    "-DGGML_D3D11=ON"
) $RepositoryRoot

Invoke-Checked "cmake" @(
    "--build", $BuildDirectory,
    "--config", "Release",
    "--parallel", "$Jobs",
    "--target", "llama-server"
) $RepositoryRoot

$LlamaServer = Join-Path $BuildDirectory "llama_cpp_bin\llama-server.exe"
if (-not (Test-Path -LiteralPath $LlamaServer -PathType Leaf)) {
    throw "The complete upstream llama-server was not produced: $LlamaServer"
}

Invoke-Checked $PackagePython @(
    (Join-Path $RepositoryRoot "tools\package_runtime.py"),
    "--build-dir", $BuildDirectory,
    "--output-dir", $OutputDirectory,
    "--version", $Version,
    "--backend", "d3d11",
    "--llama-server", $LlamaServer
) $RepositoryRoot

$PackageDirectory = Join-Path $OutputDirectory "package-windows-x64-$Version"
$ArchivePath = Join-Path $OutputDirectory "inference-runtime-windows-x64-$Version.zip"
$ManifestPath = Join-Path $PackageDirectory "runtime-manifest.json"
$Manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json
if ($Manifest.platform -ne "windows-x64" -or $Manifest.backend -ne "d3d11") {
    throw "The package manifest does not describe the expected Windows D3D11 runtime."
}
foreach ($Name in @("inference_server.exe", "llama-server.exe")) {
    if (-not (Test-Path -LiteralPath (Join-Path $PackageDirectory "bin\$Name") -PathType Leaf)) {
        throw "Required D3D11 runtime file is missing: $Name"
    }
    $Entry = $Manifest.files.PSObject.Properties[$Name].Value
    if (-not $Entry) { throw "The package manifest is missing $Name." }
    $ActualHash = (Get-FileHash -LiteralPath (Join-Path $PackageDirectory "bin\$Name") -Algorithm SHA256).Hash.ToLowerInvariant()
    $ActualSize = (Get-Item -LiteralPath (Join-Path $PackageDirectory "bin\$Name")).Length
    if ($ActualHash -ne $Entry.sha256 -or $ActualSize -ne $Entry.size) {
        throw "Runtime package manifest verification failed for $Name."
    }
}
if (-not (Test-Path -LiteralPath $ArchivePath -PathType Leaf)) {
    throw "The D3D11 runtime ZIP was not produced."
}

Write-Host ""
Write-Host "Full-graph D3D11 runtime package assembled:" -ForegroundColor Green
Write-Host "  Package folder: $PackageDirectory"
Write-Host "  ZIP archive:    $ArchivePath"
Write-Host "  Backend:        upstream llama.cpp / Direct3D 11 with CPU fallback"
Write-Host "  Target adapter: Radeon (selected at runtime by adapter-name filter)"
Write-Host "  Note: This build has not been validated on the target Radeon until a real model is loaded."
