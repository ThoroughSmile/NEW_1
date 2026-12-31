[CmdletBinding()]
param(
    [ValidateRange(3, 20)]
    [int]$Repetitions = 5,
    [ValidateRange(1, 64)]
    [int]$Jobs = 4
)

$ErrorActionPreference = "Stop"
$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$IkCommit = "0a394f92f9a8c0d73fad6e900faef6ead4791131"
$IkRepository = "https://github.com/ikawrakow/ik_llama.cpp.git"
$BuildRoot = Join-Path $RepositoryRoot "build-ik-target"
$IkSource = Join-Path $BuildRoot "ik_llama.cpp"
$UpstreamBuild = Join-Path $BuildRoot "upstream"
$IkBuild = Join-Path $BuildRoot "ik"
$ResultsRoot = Join-Path $BuildRoot "results"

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
    throw "This target benchmark requires 64-bit Windows."
}

$CMake = Get-Command cmake -ErrorAction SilentlyContinue
$Git = Get-Command git -ErrorAction SilentlyContinue
$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $CMake) { throw "CMake 3.24+ was not found on PATH." }
if (-not $Git) { throw "Git was not found on PATH." }
if (-not $Python) { throw "Python 3.10+ was not found on PATH." }

$CMakeVersionText = (& cmake --version | Select-Object -First 1)
if ($CMakeVersionText -notmatch 'cmake version ([0-9]+\.[0-9]+\.[0-9]+)' -or [version]$Matches[1] -lt [version]"3.24.0") {
    throw "CMake 3.24 or newer is required."
}
& python -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)"
if ($LASTEXITCODE -ne 0) { throw "Python 3.10 or newer is required." }

Add-Type -AssemblyName System.Windows.Forms
$Dialog = New-Object System.Windows.Forms.OpenFileDialog
$Dialog.Title = "Select the Qwen3.5 GGUF used for the matched CPU benchmark"
$Dialog.Filter = "GGUF model (*.gguf)|*.gguf|All files (*.*)|*.*"
$Dialog.CheckFileExists = $true
$Dialog.Multiselect = $false
if ($Dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
    Write-Host "Benchmark cancelled; no files were changed."
    exit 0
}
$ModelPath = $Dialog.FileName
if ((Get-Item -LiteralPath $ModelPath).Length -lt 100MB) {
    throw "The selected file is too small to be the intended GGUF model."
}

New-Item -ItemType Directory -Force -Path $BuildRoot, $ResultsRoot | Out-Null

# Initialize the exact upstream revision already pinned by this NEW_1 checkout.
$SubmodulePath = Join-Path $RepositoryRoot "third_party\llama.cpp"
if (-not (Test-Path (Join-Path $SubmodulePath "CMakeLists.txt"))) {
    Invoke-Checked "git" @("submodule", "update", "--init", "--recursive", "--", "third_party/llama.cpp") $RepositoryRoot
}

# Use the same exact IK commit as the hosted matched benchmark.
if (-not (Test-Path (Join-Path $IkSource ".git"))) {
    Invoke-Checked "git" @("clone", "--filter=blob:none", $IkRepository, $IkSource) $BuildRoot
}
Invoke-Checked "git" @("fetch", "--depth", "1", "origin", $IkCommit) $IkSource
Invoke-Checked "git" @("checkout", "--detach", "FETCH_HEAD") $IkSource
$ActualIkCommit = (& git -C $IkSource rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $ActualIkCommit -ne $IkCommit) {
    throw "IK source revision mismatch. Expected $IkCommit; found $ActualIkCommit."
}

# Both engines use the same AVX2/FMA profile; AVX-512 and native auto-detection are disabled.
Invoke-Checked "cmake" @(
    "-S", $RepositoryRoot,
    "-B", $UpstreamBuild,
    "-A", "x64",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DINFERENCE_BUILD_LLAMA_CPP_BENCHMARKS=ON",
    "-DINFERENCE_ENABLE_NATIVE_Q4_BACKEND=OFF",
    "-DINFERENCE_BUILD_RUNTIME=OFF",
    "-DINFERENCE_LLAMA_CPP_NATIVE=OFF",
    "-DINFERENCE_BUILD_TESTS=OFF",
    "-DINFERENCE_BUILD_RUNTIME=OFF",
    "-DINFERENCE_BUILD_BENCHMARKS=OFF",
    "-DINFERENCE_ENABLE_VULKAN=OFF"
) $RepositoryRoot
Invoke-Checked "cmake" @(
    "--build", $UpstreamBuild,
    "--config", "Release",
    "--parallel", "$Jobs",
    "--target", "inference_llama_cpp_matched_bench"
) $RepositoryRoot

Invoke-Checked "cmake" @(
    "-S", (Join-Path $RepositoryRoot "tools\ik_bench"),
    "-B", $IkBuild,
    "-A", "x64",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DIK_SOURCE_DIR=$IkSource",
    "-DGGML_NATIVE=OFF",
    "-DGGML_AVX2=ON",
    "-DGGML_FMA=ON",
    "-DGGML_AVX512=OFF",
    "-DGGML_AVX512_VNNI=OFF",
    "-DGGML_AVX512_VBMI=OFF",
    "-DGGML_AVXVNNI=OFF",
    "-DGGML_OPENMP=ON"
) $RepositoryRoot
Invoke-Checked "cmake" @(
    "--build", $IkBuild,
    "--config", "Release",
    "--parallel", "$Jobs",
    "--target", "inference_ik_matched_bench"
) $RepositoryRoot

$UpstreamExe = Get-ChildItem -LiteralPath $UpstreamBuild -Filter "inference_llama_cpp_matched_bench.exe" -File -Recurse |
    Select-Object -First 1
$IkExe = Get-ChildItem -LiteralPath $IkBuild -Filter "inference_ik_matched_bench.exe" -File -Recurse |
    Select-Object -First 1
if (-not $UpstreamExe) { throw "The upstream matched benchmark executable was not produced." }
if (-not $IkExe) { throw "The IK matched benchmark executable was not produced." }

$PythonScript = Join-Path $RepositoryRoot "tools\compare_ik_benchmark.py"
$Workloads = @(
    @{ Name = "short"; Prompt = 512; Decode = 128 },
    @{ Name = "long"; Prompt = 1036; Decode = 256 }
)

foreach ($Workload in $Workloads) {
    $ResultDirectory = Join-Path $ResultsRoot $Workload.Name
    New-Item -ItemType Directory -Force -Path $ResultDirectory | Out-Null
    $UpstreamOutput = Join-Path $ResultDirectory "upstream.txt"
    $IkOutput = Join-Path $ResultDirectory "ik.txt"

    Write-Host ""
    Write-Host "Running $($Workload.Name) workload: $($Workload.Prompt) prompt tokens, $($Workload.Decode) decode steps, 4 threads." -ForegroundColor Yellow

    Push-Location $ResultDirectory
    try {
        & $UpstreamExe.FullName $ModelPath 4 $Workload.Prompt $Workload.Decode $Repetitions |
            Tee-Object -FilePath $UpstreamOutput
        if ($LASTEXITCODE -ne 0) { throw "Upstream llama.cpp benchmark failed for $($Workload.Name)." }

        & $IkExe.FullName $ModelPath 4 $Workload.Prompt $Workload.Decode $Repetitions |
            Tee-Object -FilePath $IkOutput
        if ($LASTEXITCODE -ne 0) { throw "IK benchmark failed for $($Workload.Name)." }

        & python $PythonScript $UpstreamOutput $IkOutput
        if ($LASTEXITCODE -ne 0) { throw "Matched comparison failed for $($Workload.Name)." }
    }
    finally {
        Pop-Location
    }
}

Write-Host ""
Write-Host "Matched target-device comparison finished." -ForegroundColor Green
Write-Host "Results: $ResultsRoot"
Write-Host "The report compares IK against upstream llama.cpp on this PC. A hosted-runner result is not substituted for these measurements."
