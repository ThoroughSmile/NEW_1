[CmdletBinding()]
param(
    [ValidateRange(1, 4096)]
    [int]$DecodeSteps = 128
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Bin = Join-Path $Root "bin"
$CustomExe = Join-Path $Bin "inference_generate.exe"
$LlamaExe = Join-Path $Bin "inference_llama_cpp_vulkan_bench.exe"

foreach ($required in @($CustomExe, $LlamaExe)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Package file is missing: $required"
    }
}

$loader = Join-Path $Bin "vulkan-1.dll"
if (-not (Test-Path -LiteralPath $loader)) {
    Write-Host "Using the Vulkan loader installed with your graphics driver."
}

$env:PATH = $Bin + [IO.Path]::PathSeparator + $env:PATH

Write-Host ""
Write-Host "NEW_1 GPU benchmark" -ForegroundColor Cyan
Write-Host "This package already contains the compiled programs. No Vulkan SDK, CMake, or Git is required."
Write-Host ""
Write-Host "Re-enable the AMD Radeon adapter in Device Manager before continuing." -ForegroundColor Yellow
$ready = Read-Host "Type READY when the AMD adapter is enabled"
if ($ready -cne "READY") {
    Write-Host "Cancelled."
    exit 0
}

Add-Type -AssemblyName System.Windows.Forms
$modelDialog = New-Object System.Windows.Forms.OpenFileDialog
$modelDialog.Title = "Select the GGUF model"
$modelDialog.Filter = "GGUF models (*.gguf)|*.gguf|All files (*.*)|*.*"
$modelDialog.CheckFileExists = $true
if ($modelDialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
    Write-Host "No model selected. Cancelled."
    exit 0
}
$modelPath = $modelDialog.FileName

$prompt = Read-Host "Enter the benchmark prompt"
if ([string]::IsNullOrWhiteSpace($prompt)) {
    throw "A prompt is required."
}

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$results = Join-Path $Root "results-$stamp"
New-Item -ItemType Directory -Path $results -Force | Out-Null

Write-Host ""
Write-Host "Running NEW_1 custom inference..."
$customLog = Join-Path $results "new1-custom-vulkan.txt"
# Native Vulkan diagnostics are often written to stderr even when initialization succeeds.
# Keep capturing them in the log without letting PowerShell's Stop preference abort the run.
$previousErrorActionPreference = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    $customOutput = & $CustomExe $modelPath $prompt "$DecodeSteps" "1" "$DecodeSteps" 2>&1
    $customExit = $LASTEXITCODE
}
finally {
    $ErrorActionPreference = $previousErrorActionPreference
}
$customOutput | Set-Content -LiteralPath $customLog -Encoding UTF8
if ($customExit -ne 0) {
    throw "NEW_1 inference failed. Log: $customLog"
}

$tokenLine = $null
foreach ($line in $customOutput) {
    $lineText = [string]$line
    if ($lineText.StartsWith("PROMPT_TOKEN_IDS=")) {
        $tokenLine = $lineText
        break
    }
}
if (-not $tokenLine) {
    throw "NEW_1 did not emit prompt token IDs. Log: $customLog"
}

$tokenPath = Join-Path $results "prompt-token-ids.txt"
$tokenLine.Substring("PROMPT_TOKEN_IDS=".Length) |
    Set-Content -LiteralPath $tokenPath -Encoding ASCII

$profiles = @(
    @{ Name = "llama-cpu"; Mode = "0" },
    @{ Name = "llama-radeon"; Mode = "-2" },
    @{ Name = "llama-intel"; Mode = "-3" },
    @{ Name = "llama-dual-gpu"; Mode = "-1" }
)

foreach ($profile in $profiles) {
    Write-Host ""
    Write-Host "Running $($profile.Name)..." -ForegroundColor Cyan
    $log = Join-Path $results ($profile.Name + ".txt")
    # Vulkan loader/device messages on stderr are diagnostic output, not PowerShell failures.
    $previousErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        $output = & $LlamaExe $modelPath $tokenPath "4" "$DecodeSteps" "5" $profile.Mode 2>&1
        $exit = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    $output | Set-Content -LiteralPath $log -Encoding UTF8
    if ($exit -ne 0) {
        Add-Content -LiteralPath $log -Value "BENCHMARK_EXIT_CODE=$exit"
        Write-Warning "$($profile.Name) failed; the remaining profiles will still run."
    }
}

$summary = New-Object System.Collections.Generic.List[string]
$summary.Add("NEW_1 custom inference vs pinned upstream llama.cpp")
$summary.Add("Model: $([IO.Path]::GetFileName($modelPath))")
$summary.Add("Prompt tokens: $($tokenLine.Substring('PROMPT_TOKEN_IDS='.Length).Split(',').Count)")
$summary.Add("Threads: 4")
$summary.Add("Decode steps: $DecodeSteps")
$summary.Add("Measured repetitions: 5")
$summary.Add("")
$summary.Add("[NEW_1 custom engine]")
Get-Content -LiteralPath $customLog |
    Where-Object { $_ -match '^(PREFILL_MS|MODEL_DECODE_TOKENS_PER_SECOND|VULKAN_AVAILABLE|VULKAN_DEVICE=|VULKAN_DEVICE_CLASS=|VULKAN_MEASURED_GRAPH_SUBMISSIONS|VULKAN_MEASURED_MATRIX_CALLS|VULKAN_MEASURED_ACTIVATION_UPLOAD_MS|VULKAN_MEASURED_GRAPH_COMPUTE_MS|VULKAN_MEASURED_READBACK_MS|VULKAN_MEASURED_SKIPPED_CALLS|VULKAN_MEASURED_FAILED_CALLS)=' } |
    ForEach-Object { $summary.Add($_) }

foreach ($profile in $profiles) {
    $log = Join-Path $results ($profile.Name + ".txt")
    $summary.Add("")
    $summary.Add("[$($profile.Name)]")
    if (Test-Path -LiteralPath $log) {
        Get-Content -LiteralPath $log |
            Where-Object { $_ -match '^LLAMA_CPP_MATCHED_(DEVICE_POLICY|GPU_DEVICE_COUNT|GPU_DEVICE_[0-9]+|PREFILL_MS|PREFILL_TOKENS_PER_SECOND|DECODE_MS|DECODE_TOKENS_PER_SECOND)=' } |
            ForEach-Object { $summary.Add($_) }
        Get-Content -LiteralPath $log |
            Where-Object { $_ -match '^BENCHMARK_EXIT_CODE=' } |
            ForEach-Object { $summary.Add($_) }
    }
}

$summaryPath = Join-Path $results "summary.txt"
$summary | Set-Content -LiteralPath $summaryPath -Encoding UTF8
$archive = Join-Path $Root "hardware-gpu-results-$stamp.zip"
Compress-Archive -Path (Join-Path $results "*") -DestinationPath $archive -Force

Write-Host ""
Write-Host "Benchmark finished." -ForegroundColor Green
Write-Host "Summary: $summaryPath"
Write-Host "Results ZIP: $archive"
Write-Host "Compare Radeon/Intel/dual-GPU results against llama-cpu from the same run."
