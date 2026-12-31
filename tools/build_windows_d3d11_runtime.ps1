[CmdletBinding()]
param(
    [ValidatePattern('^v[0-9]+\.[0-9]+\.[0-9]+$')]
    [string]$Version = "v0.8.3",
    [string]$OutputDirectory = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if ($env:OS -ne "Windows_NT" -or -not [Environment]::Is64BitOperatingSystem) {
    throw "The D3D11 runtime package is for 64-bit Windows."
}

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    throw "Python 3.10+ was not found. It is used only to freeze the local API bridge."
}
& python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) {
    throw "Python 3.10 or newer is required."
}

if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path $RepositoryRoot "dist-d3d11"
}
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
$WorkDirectory = Join-Path $RepositoryRoot ("build-d3d11-release-" + $Version)
$DownloadDirectory = Join-Path $WorkDirectory "download"
$ExtractDirectory = Join-Path $WorkDirectory "extracted"
$PythonEnvironment = Join-Path $RepositoryRoot ".package-venv"
$PackagePython = Join-Path $PythonEnvironment "Scripts\python.exe"

if (Test-Path -LiteralPath $WorkDirectory) {
    Remove-Item -LiteralPath $WorkDirectory -Recurse -Force
}
New-Item -ItemType Directory -Path $DownloadDirectory -Force | Out-Null
New-Item -ItemType Directory -Path $ExtractDirectory -Force | Out-Null

# Use the backend maintainer's prebuilt Windows x64 release rather than compiling
# an unverified local MSVC build. The version is pinned and the archive digest is
# checked before any executable is extracted or included in the package.
$apiUrl = "https://api.github.com/repos/koza-coder/llama.cpp-directx11/releases/tags/$Version"
$headers = @{
    "User-Agent" = "NEW-1-D3D11-runtime-builder"
    "Accept" = "application/vnd.github+json"
}
$release = Invoke-RestMethod -Uri $apiUrl -Headers $headers -TimeoutSec 60
if ($release.tag_name -ne $Version) {
    throw "GitHub returned an unexpected D3D11 release tag: $($release.tag_name)"
}

$zipAssets = @($release.assets | Where-Object {
    $_.name -match '^llama-d3d11-.*-win-x64\.zip$'
})
if ($zipAssets.Count -ne 1) {
    throw "Expected exactly one Windows x64 D3D11 runtime ZIP in release $Version; found $($zipAssets.Count)."
}
$zipAsset = $zipAssets[0]
$zipPath = Join-Path $DownloadDirectory $zipAsset.name
Invoke-WebRequest -Uri $zipAsset.browser_download_url -Headers $headers -OutFile $zipPath -TimeoutSec 900

$expectedHash = $null
if ($zipAsset.digest -match '^sha256:([0-9a-fA-F]{64})$') {
    $expectedHash = $Matches[1].ToLowerInvariant()
}
if (-not $expectedHash) {
    $sumAssets = @($release.assets | Where-Object { $_.name -ieq "SHA256SUMS.txt" })
    if ($sumAssets.Count -ne 1) {
        throw "The release did not provide a SHA-256 asset digest or a unique SHA256SUMS.txt."
    }
    $sumPath = Join-Path $DownloadDirectory "SHA256SUMS.txt"
    Invoke-WebRequest -Uri $sumAssets[0].browser_download_url -Headers $headers -OutFile $sumPath -TimeoutSec 60
    $sumText = Get-Content -LiteralPath $sumPath -Raw
    $escapedName = [regex]::Escape($zipAsset.name)
    $sumLine = ($sumText -split "\r?\n") |
        Where-Object { $_ -match $escapedName } |
        Select-Object -First 1
    if ($sumLine -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
        $expectedHash = $Matches[1].ToLowerInvariant()
    }
}
if (-not $expectedHash) {
    throw "Could not obtain a SHA-256 checksum for $($zipAsset.name); refusing to package an unverified executable."
}

$actualHash = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualHash -ne $expectedHash) {
    Remove-Item -LiteralPath $zipPath -Force
    throw "D3D11 release ZIP SHA-256 mismatch. Expected $expectedHash; received $actualHash."
}

Expand-Archive -LiteralPath $zipPath -DestinationPath $ExtractDirectory -Force
$serverMatches = @(Get-ChildItem -LiteralPath $ExtractDirectory -Recurse -File -Filter "llama-server.exe")
$cacheMatches = @(Get-ChildItem -LiteralPath $ExtractDirectory -Recurse -Directory -Filter "d3d11-shader-cache")
if ($serverMatches.Count -ne 1) {
    throw "The verified release ZIP must contain exactly one llama-server.exe; found $($serverMatches.Count)."
}
if ($cacheMatches.Count -ne 1) {
    throw "The verified release ZIP must contain exactly one d3d11-shader-cache directory; found $($cacheMatches.Count)."
}
$runtimeDllDirectory = $serverMatches[0].Directory.FullName
$runtimeDllMatches = @(Get-ChildItem -LiteralPath $runtimeDllDirectory -File -Filter "*.dll")
if ($runtimeDllMatches.Count -eq 0) {
    throw "The release directory beside llama-server.exe contains no runtime DLLs."
}
if (-not ($runtimeDllMatches.Name -contains "libllama-server-impl.dll")) {
    throw "The release is missing required libllama-server-impl.dll beside llama-server.exe."
}

if (-not (Test-Path -LiteralPath $PackagePython)) {
    & python -m venv $PythonEnvironment
    if ($LASTEXITCODE -ne 0) { throw "Could not create the isolated packaging Python environment." }
}
& $PackagePython -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('PyInstaller') else 1)" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $PackagePython -m pip install --disable-pip-version-check "PyInstaller==6.22.3"
    if ($LASTEXITCODE -ne 0) { throw "Could not install PyInstaller into the isolated packaging environment." }
}

$packageScript = Join-Path $RepositoryRoot "tools\package_runtime.py"
$packageArguments = @(
    "--build-dir", $WorkDirectory,
    "--output-dir", $OutputDirectory,
    "--version", $Version,
    "--backend", "d3d11",
    "--llama-server", $serverMatches[0].FullName,
    "--shader-cache", $cacheMatches[0].FullName,
    "--runtime-dll-dir", $runtimeDllDirectory
)
& $PackagePython $packageScript @packageArguments
if ($LASTEXITCODE -ne 0) {
    throw "D3D11 runtime packaging failed with exit code $LASTEXITCODE."
}

$PackageDirectory = Join-Path $OutputDirectory "package-windows-x64-$Version"
$ArchivePath = Join-Path $OutputDirectory "inference-runtime-windows-x64-$Version.zip"
$ManifestPath = Join-Path $PackageDirectory "runtime-manifest.json"
$Manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json
if ($Manifest.platform -ne "windows-x64" -or $Manifest.backend -ne "d3d11") {
    throw "The package manifest does not describe the expected Windows D3D11 runtime."
}

foreach ($Name in @("inference_server.exe", "llama-server.exe")) {
    $Entry = $Manifest.files.PSObject.Properties[$Name].Value
    $FilePath = Join-Path $PackageDirectory ("bin\" + $Name)
    if (-not (Test-Path -LiteralPath $FilePath -PathType Leaf) -or -not $Entry) {
        throw "The packaged runtime or manifest is missing $Name."
    }
    $ActualHash = (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
    $ActualSize = (Get-Item -LiteralPath $FilePath).Length
    if ($ActualHash -ne $Entry.sha256 -or $ActualSize -ne $Entry.size) {
        throw "Runtime package manifest verification failed for $Name."
    }
}
$DllEntries = @($Manifest.files.PSObject.Properties | Where-Object {
    $_.Name -like "*.dll"
})
if ($DllEntries.Count -eq 0 -or -not ($Manifest.files.PSObject.Properties.Name -contains "libllama-server-impl.dll")) {
    throw "The package manifest does not contain the required llama-server implementation DLL and companion runtime DLLs."
}
foreach ($Entry in $DllEntries) {
    $DllPath = Join-Path $PackageDirectory ("bin\\" + $Entry.Name)
    $ActualHash = (Get-FileHash -LiteralPath $DllPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualHash -ne $Manifest.files.PSObject.Properties[$Entry.Name].Value.sha256) {
        throw "Runtime package manifest verification failed for $($Entry.Name)."
    }
}
$ShaderEntries = @($Manifest.files.PSObject.Properties | Where-Object {
    $_.Name -like "d3d11-shader-cache/*"
})
if ($ShaderEntries.Count -eq 0) {
    throw "The package manifest does not contain the precompiled D3D11 shader cache."
}
$ServerPath = Join-Path $PackageDirectory "bin\llama-server.exe"
$ServerVersionOutput = & $ServerPath --version 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "Packaged llama-server could not load its runtime DLL dependencies: $($ServerVersionOutput -join ' ')"
}
if (-not (Test-Path -LiteralPath $ArchivePath -PathType Leaf)) {
    throw "The D3D11 runtime ZIP was not produced."
}

Write-Host ""
Write-Host "D3D11 runtime package assembled and SHA-256 verified:" -ForegroundColor Green
Write-Host "  Release:        $Version"
Write-Host "  Package folder: $PackageDirectory"
Write-Host "  ZIP archive:    $ArchivePath"
Write-Host "  Backend:        full-graph llama.cpp / Direct3D 11 with CPU fallback"
Write-Host "  Adapter:        Radeon (selected at runtime by adapter-name filter)"
Write-Host "  GPU layers:     automatic VRAM fit; 1 GiB safety margin"
Write-Host "  Shader cache:   included"
Write-Host "  Target hardware validation: still required before claiming Radeon performance."
