[CmdletBinding()]
param(
    [ValidateRange(1, 4096)]
    [int]$DecodeSteps = 128,
    [ValidateRange(1, 64)]
    [int]$Jobs = 4
)

$ErrorActionPreference = "Stop"
$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BuildDirectory = Join-Path $RepositoryRoot "build-hardware-gpu"
$Repetitions = 5 # Keep matched with inference_generate's fixed five measured runs.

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

function Find-BuiltExecutable {
    param([Parameter(Mandatory = $true)][string]$Name)

    $match = Get-ChildItem -LiteralPath $BuildDirectory -Recurse -File -Filter $Name |
        Select-Object -First 1
    if (-not $match) {
        throw "Build output not found: $Name"
    }
    return $match.FullName
}

if ($env:OS -ne "Windows_NT" -or -not [Environment]::Is64BitOperatingSystem) {
    throw "This benchmark script requires 64-bit Windows."
}

$cmakeCommand = Get-Command cmake -ErrorAction SilentlyContinue
$gitCommand = Get-Command git -ErrorAction SilentlyContinue
if (-not $cmakeCommand) { throw "CMake 3.24+ was not found on PATH." }
if (-not $gitCommand) { throw "Git was not found on PATH." }
function Test-VulkanSdkRoot {
    param([Parameter(Mandatory = $true)][string]$Path)

    $root = $Path.Trim().TrimEnd([char[]]@(92, 47))
    return (
        (Test-Path -LiteralPath (Join-Path $root "Include/vulkan/vulkan.h")) -and
        (Test-Path -LiteralPath (Join-Path $root "Lib/vulkan-1.lib"))
    )
}

function Find-VulkanSdkRoot {
    $candidates = @(
        $env:VULKAN_SDK,
        $env:VK_SDK_PATH,
        [Environment]::GetEnvironmentVariable("VULKAN_SDK", "Machine"),
        [Environment]::GetEnvironmentVariable("VULKAN_SDK", "User"),
        [Environment]::GetEnvironmentVariable("VK_SDK_PATH", "Machine"),
        [Environment]::GetEnvironmentVariable("VK_SDK_PATH", "User")
    )

    $sdkParents = @(
        (Join-Path $env:SystemDrive "VulkanSDK"),
        (Join-Path $env:ProgramFiles "VulkanSDK")
    ) | Select-Object -Unique

    foreach ($parent in $sdkParents) {
        if (Test-Path -LiteralPath $parent -PathType Container) {
            $versionedDirectories = Get-ChildItem -LiteralPath $parent -Directory -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -match '^\d+\.\d+\.\d+(\.\d+)?$' } |
                Sort-Object { [version]$_.Name } -Descending
            foreach ($directory in $versionedDirectories) {
                $candidates += $directory.FullName
            }
        }
    }

    foreach ($candidate in ($candidates | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -Unique)) {
        if (Test-VulkanSdkRoot -Path $candidate) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }

    return $null
}

$vulkanSdkRoot = Find-VulkanSdkRoot
if (-not $vulkanSdkRoot) {
    throw "No usable Vulkan SDK installation was detected. The AMD driver/runtime alone is not enough to compile Vulkan support. Install the Windows x64 Vulkan SDK from https://vulkan.lunarg.com/sdk/home, then run this script again."
}

$env:VULKAN_SDK = $vulkanSdkRoot
$env:PATH = (Join-Path $vulkanSdkRoot "Bin") + [IO.Path]::PathSeparator + $env:PATH
Write-Host "Vulkan SDK detected: $vulkanSdkRoot" -ForegroundColor Green

$cmakeVersionText = (& cmake --version | Select-Object -First 1)
if ($cmakeVersionText -notmatch 'cmake version ([0-9]+\.[0-9]+\.[0-9]+)') {
    throw "Could not determine the installed CMake version."
}
if ([version]$Matches[1] -lt [version]"3.24.0") {
    throw "CMake 3.24 or newer is required; found $($Matches[1])."
}

Write-Host ""
Write-Host "IMPORTANT: Re-enable the AMD Radeon GPU in Device Manager before this benchmark." -ForegroundColor Yellow
Write-Host "The custom adapter prefers AMD; the matched reference also tests Radeon-only, Intel-only, and dual-GPU execution."
$ready = Read-Host "After re-enabling the AMD GPU, type READY to continue"
if ($ready -cne "READY") {
    Write-Host "Benchmark cancelled. Re-enable the AMD GPU before running this script again."
    return
}

Add-Type -AssemblyName System.Windows.Forms
$modelDialog = New-Object System.Windows.Forms.OpenFileDialog
$modelDialog.Title = "Select the GGUF model to benchmark"
$modelDialog.Filter = "GGUF models (*.gguf)|*.gguf|All files (*.*)|*.*"
$modelDialog.CheckFileExists = $true
if ($modelDialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
    Write-Host "No model selected. Benchmark cancelled."
    return
}
$modelPath = $modelDialog.FileName

$prompt = Read-Host "Enter the benchmark prompt"
if ([string]::IsNullOrWhiteSpace($prompt)) {
    throw "A non-empty prompt is required."
}

Write-Host ""
Write-Host "Updating the pinned llama.cpp submodule..."
Invoke-Checked $gitCommand.Source @("submodule", "update", "--init", "--recursive") $RepositoryRoot

Write-Host ""
Write-Host "Configuring the local Vulkan build..."
Invoke-Checked $cmakeCommand.Source @(
    "-S", $RepositoryRoot,
    "-B", $BuildDirectory,
    "-A", "x64",
    "-DINFERENCE_ENABLE_VULKAN=OFF",
    "-DINFERENCE_BUILD_TESTS=ON",
    "-DINFERENCE_BUILD_RUNTIME=ON",
    "-DINFERENCE_BUILD_BENCHMARKS=OFF",
    "-DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON",
    "-DINFERENCE_ENABLE_LLAMA_CPP_VULKAN=ON",
    "-DINFERENCE_LLAMA_CPP_NATIVE=ON"
) $RepositoryRoot

Write-Host ""
Write-Host "Building only the benchmark executables and directly relevant tests..."
Invoke-Checked $cmakeCommand.Source @(
    "--build", $BuildDirectory,
    "--config", "Release",
    "--parallel", "$Jobs",
    "--target",
    "inference_generate",
    "inference_llama_cpp_vulkan_bench",
    "inference_qwen35_weights_tests",
    "inference_qwen35_layer_tests",
    "inference_vulkan_device_policy_tests"
) $RepositoryRoot

Write-Host ""
Write-Host "Running the focused CPU-weight, recurrent-layer, and Vulkan-policy tests..."
Invoke-Checked $cmakeCommand.Source @(
    "--test-dir", $BuildDirectory,
    "-C", "Release",
    "-R", "inference_qwen35_weights_tests|inference_qwen35_layer_tests|inference_vulkan_device_policy_tests",
    "--output-on-failure"
) $RepositoryRoot

$customExecutable = Find-BuiltExecutable "inference_generate.exe"
$vulkanExecutable = Find-BuiltExecutable "inference_llama_cpp_vulkan_bench.exe"

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$resultsDirectory = Join-Path $BuildDirectory "results-$stamp"
New-Item -ItemType Directory -Path $resultsDirectory -Force | Out-Null

Write-Host ""
Write-Host "Running NEW_1 custom inference with its automatic Vulkan adapter..."
$customLog = Join-Path $resultsDirectory "new1-custom-vulkan.txt"
$customOutput = & $customExecutable $modelPath $prompt "$DecodeSteps" "1" "$DecodeSteps" 2>&1
$customExitCode = $LASTEXITCODE
$customOutput | Set-Content -LiteralPath $customLog -Encoding UTF8
if ($customExitCode -ne 0) {
    throw "NEW_1 custom benchmark failed. See $customLog"
}

$tokenIdLine = $null
foreach ($line in $customOutput) {
    $text = [string]$line
    if ($text.StartsWith("PROMPT_TOKEN_IDS=")) {
        $tokenIdLine = $text
        break
    }
}
if (-not $tokenIdLine) {
    throw "NEW_1 did not report PROMPT_TOKEN_IDS. See $customLog"
}

$tokenIdsPath = Join-Path $resultsDirectory "prompt-token-ids.txt"
$tokenIdLine.Substring("PROMPT_TOKEN_IDS=".Length) |
    Set-Content -LiteralPath $tokenIdsPath -Encoding ASCII

$profiles = @(
    @{ Name = "llama-cpu"; Mode = "0" },
    @{ Name = "llama-radeon"; Mode = "-2" },
    @{ Name = "llama-intel"; Mode = "-3" },
    @{ Name = "llama-dual-gpu"; Mode = "-1" }
)

foreach ($profile in $profiles) {
    Write-Host ""
    Write-Host "Running matched llama.cpp profile: $($profile.Name)" -ForegroundColor Cyan
    $logPath = Join-Path $resultsDirectory ($profile.Name + ".txt")
    $profileOutput = & $vulkanExecutable $modelPath $tokenIdsPath "4" "$DecodeSteps" "$Repetitions" $profile.Mode 2>&1
    $profileExitCode = $LASTEXITCODE
    $profileOutput | Set-Content -LiteralPath $logPath -Encoding UTF8
    if ($profileExitCode -ne 0) {
        Add-Content -LiteralPath $logPath -Value "BENCHMARK_EXIT_CODE=$profileExitCode"
        Write-Warning "$($profile.Name) did not complete. Its log was retained."
    }
}

$summaryPath = Join-Path $resultsDirectory "summary.txt"
$summary = New-Object System.Collections.Generic.List[string]
$summary.Add("NEW_1 custom engine and pinned llama.cpp CPU/Vulkan comparison")
$summary.Add("Model: $([IO.Path]::GetFileName($modelPath))")
$summary.Add("Prompt tokens: $($tokenIdLine.Substring('PROMPT_TOKEN_IDS='.Length).Split(',').Count)")
$summary.Add("Threads: 4")
$summary.Add("Decode steps: $DecodeSteps")
$summary.Add("Measured repetitions: $Repetitions")
$summary.Add("")
$summary.Add("[NEW_1 custom Vulkan adapter]")
Get-Content -LiteralPath $customLog |
    Where-Object { $_ -match '^(PREFILL_MS|MODEL_DECODE_TOKENS_PER_SECOND|VULKAN_AVAILABLE|VULKAN_DEVICE=|VULKAN_DEVICE_CLASS=|VULKAN_MEASURED_GRAPH_SUBMISSIONS|VULKAN_MEASURED_MATRIX_CALLS|VULKAN_MEASURED_ACTIVATION_UPLOAD_MS|VULKAN_MEASURED_GRAPH_COMPUTE_MS|VULKAN_MEASURED_READBACK_MS|VULKAN_MEASURED_SKIPPED_CALLS|VULKAN_MEASURED_FAILED_CALLS)=' } |
    ForEach-Object { $summary.Add($_) }

foreach ($profile in $profiles) {
    $logPath = Join-Path $resultsDirectory ($profile.Name + ".txt")
    $summary.Add("")
    $summary.Add("[$($profile.Name)]")
    if (Test-Path -LiteralPath $logPath) {
        Get-Content -LiteralPath $logPath |
            Where-Object { $_ -match '^LLAMA_CPP_MATCHED_(DEVICE_POLICY|GPU_DEVICE_COUNT|GPU_DEVICE_[0-9]+|PREFILL_MS|PREFILL_TOKENS_PER_SECOND|DECODE_MS|DECODE_TOKENS_PER_SECOND)=' } |
            ForEach-Object { $summary.Add($_) }
        Get-Content -LiteralPath $logPath |
            Where-Object { $_ -match '^BENCHMARK_EXIT_CODE=' } |
            ForEach-Object { $summary.Add($_) }
    }
}

$summary | Set-Content -LiteralPath $summaryPath -Encoding UTF8
$archivePath = Join-Path $BuildDirectory "hardware-gpu-results-$stamp.zip"
Compress-Archive -Path (Join-Path $resultsDirectory "*") -DestinationPath $archivePath -Force

Write-Host ""
Write-Host "Hardware benchmark completed." -ForegroundColor Green
Write-Host "Summary: $summaryPath"
Write-Host "Results ZIP: $archivePath"
Write-Host "The CPU-only llama.cpp result is the reference. Compare Radeon, Intel, and dual-GPU results against that exact run."
 } |
                Sort-Object { [version]$_.Name } -Descending
            foreach ($directory in $versionedDirectories) {
                $candidates += $directory.FullName
            }
        }
    }

    foreach ($candidate in ($candidates | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -Unique)) {
        if (Test-VulkanSdkRoot -Path $candidate) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }

    return $null
}

$vulkanSdkRoot = Find-VulkanSdkRoot
if (-not $vulkanSdkRoot) {
    throw "No usable Vulkan SDK installation was detected. The AMD driver/runtime alone is not enough to compile Vulkan support. Install the Windows x64 Vulkan SDK from https://vulkan.lunarg.com/sdk/home, then run this script again."
}

$env:VULKAN_SDK = $vulkanSdkRoot
$env:PATH = (Join-Path $vulkanSdkRoot "Bin") + [IO.Path]::PathSeparator + $env:PATH
Write-Host "Vulkan SDK detected: $vulkanSdkRoot" -ForegroundColor Green

$cmakeVersionText = (& cmake --version | Select-Object -First 1)
if ($cmakeVersionText -notmatch 'cmake version ([0-9]+\.[0-9]+\.[0-9]+)') {
    throw "Could not determine the installed CMake version."
}
if ([version]$Matches[1] -lt [version]"3.24.0") {
    throw "CMake 3.24 or newer is required; found $($Matches[1])."
}

Write-Host ""
Write-Host "IMPORTANT: Re-enable the AMD Radeon GPU in Device Manager before this benchmark." -ForegroundColor Yellow
Write-Host "The custom adapter prefers AMD; the matched reference also tests Radeon-only, Intel-only, and dual-GPU execution."
$ready = Read-Host "After re-enabling the AMD GPU, type READY to continue"
if ($ready -cne "READY") {
    Write-Host "Benchmark cancelled. Re-enable the AMD GPU before running this script again."
    return
}

Add-Type -AssemblyName System.Windows.Forms
$modelDialog = New-Object System.Windows.Forms.OpenFileDialog
$modelDialog.Title = "Select the GGUF model to benchmark"
$modelDialog.Filter = "GGUF models (*.gguf)|*.gguf|All files (*.*)|*.*"
$modelDialog.CheckFileExists = $true
if ($modelDialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
    Write-Host "No model selected. Benchmark cancelled."
    return
}
$modelPath = $modelDialog.FileName

$prompt = Read-Host "Enter the benchmark prompt"
if ([string]::IsNullOrWhiteSpace($prompt)) {
    throw "A non-empty prompt is required."
}

Write-Host ""
Write-Host "Updating the pinned llama.cpp submodule..."
Invoke-Checked $gitCommand.Source @("submodule", "update", "--init", "--recursive") $RepositoryRoot

Write-Host ""
Write-Host "Configuring the local Vulkan build..."
Invoke-Checked $cmakeCommand.Source @(
    "-S", $RepositoryRoot,
    "-B", $BuildDirectory,
    "-A", "x64",
    "-DINFERENCE_ENABLE_VULKAN=OFF",
    "-DINFERENCE_BUILD_TESTS=ON",
    "-DINFERENCE_BUILD_RUNTIME=ON",
    "-DINFERENCE_BUILD_BENCHMARKS=OFF",
    "-DINFERENCE_BUILD_LLAMA_CPP_BACKEND=ON",
    "-DINFERENCE_ENABLE_LLAMA_CPP_VULKAN=ON",
    "-DINFERENCE_LLAMA_CPP_NATIVE=ON"
) $RepositoryRoot

Write-Host ""
Write-Host "Building only the benchmark executables and directly relevant tests..."
Invoke-Checked $cmakeCommand.Source @(
    "--build", $BuildDirectory,
    "--config", "Release",
    "--parallel", "$Jobs",
    "--target",
    "inference_generate",
    "inference_llama_cpp_vulkan_bench",
    "inference_qwen35_weights_tests",
    "inference_qwen35_layer_tests",
    "inference_vulkan_device_policy_tests"
) $RepositoryRoot

Write-Host ""
Write-Host "Running the focused CPU-weight, recurrent-layer, and Vulkan-policy tests..."
Invoke-Checked $cmakeCommand.Source @(
    "--test-dir", $BuildDirectory,
    "-C", "Release",
    "-R", "inference_qwen35_weights_tests|inference_qwen35_layer_tests|inference_vulkan_device_policy_tests",
    "--output-on-failure"
) $RepositoryRoot

$customExecutable = Find-BuiltExecutable "inference_generate.exe"
$vulkanExecutable = Find-BuiltExecutable "inference_llama_cpp_vulkan_bench.exe"

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$resultsDirectory = Join-Path $BuildDirectory "results-$stamp"
New-Item -ItemType Directory -Path $resultsDirectory -Force | Out-Null

Write-Host ""
Write-Host "Running NEW_1 custom inference with its automatic Vulkan adapter..."
$customLog = Join-Path $resultsDirectory "new1-custom-vulkan.txt"
$customOutput = & $customExecutable $modelPath $prompt "$DecodeSteps" "1" "$DecodeSteps" 2>&1
$customExitCode = $LASTEXITCODE
$customOutput | Set-Content -LiteralPath $customLog -Encoding UTF8
if ($customExitCode -ne 0) {
    throw "NEW_1 custom benchmark failed. See $customLog"
}

$tokenIdLine = $null
foreach ($line in $customOutput) {
    $text = [string]$line
    if ($text.StartsWith("PROMPT_TOKEN_IDS=")) {
        $tokenIdLine = $text
        break
    }
}
if (-not $tokenIdLine) {
    throw "NEW_1 did not report PROMPT_TOKEN_IDS. See $customLog"
}

$tokenIdsPath = Join-Path $resultsDirectory "prompt-token-ids.txt"
$tokenIdLine.Substring("PROMPT_TOKEN_IDS=".Length) |
    Set-Content -LiteralPath $tokenIdsPath -Encoding ASCII

$profiles = @(
    @{ Name = "llama-cpu"; Mode = "0" },
    @{ Name = "llama-radeon"; Mode = "-2" },
    @{ Name = "llama-intel"; Mode = "-3" },
    @{ Name = "llama-dual-gpu"; Mode = "-1" }
)

foreach ($profile in $profiles) {
    Write-Host ""
    Write-Host "Running matched llama.cpp profile: $($profile.Name)" -ForegroundColor Cyan
    $logPath = Join-Path $resultsDirectory ($profile.Name + ".txt")
    $profileOutput = & $vulkanExecutable $modelPath $tokenIdsPath "4" "$DecodeSteps" "$Repetitions" $profile.Mode 2>&1
    $profileExitCode = $LASTEXITCODE
    $profileOutput | Set-Content -LiteralPath $logPath -Encoding UTF8
    if ($profileExitCode -ne 0) {
        Add-Content -LiteralPath $logPath -Value "BENCHMARK_EXIT_CODE=$profileExitCode"
        Write-Warning "$($profile.Name) did not complete. Its log was retained."
    }
}

$summaryPath = Join-Path $resultsDirectory "summary.txt"
$summary = New-Object System.Collections.Generic.List[string]
$summary.Add("NEW_1 custom engine and pinned llama.cpp CPU/Vulkan comparison")
$summary.Add("Model: $([IO.Path]::GetFileName($modelPath))")
$summary.Add("Prompt tokens: $($tokenIdLine.Substring('PROMPT_TOKEN_IDS='.Length).Split(',').Count)")
$summary.Add("Threads: 4")
$summary.Add("Decode steps: $DecodeSteps")
$summary.Add("Measured repetitions: $Repetitions")
$summary.Add("")
$summary.Add("[NEW_1 custom Vulkan adapter]")
Get-Content -LiteralPath $customLog |
    Where-Object { $_ -match '^(PREFILL_MS|MODEL_DECODE_TOKENS_PER_SECOND|VULKAN_AVAILABLE|VULKAN_DEVICE=|VULKAN_DEVICE_CLASS=|VULKAN_MEASURED_GRAPH_SUBMISSIONS|VULKAN_MEASURED_MATRIX_CALLS|VULKAN_MEASURED_ACTIVATION_UPLOAD_MS|VULKAN_MEASURED_GRAPH_COMPUTE_MS|VULKAN_MEASURED_READBACK_MS|VULKAN_MEASURED_SKIPPED_CALLS|VULKAN_MEASURED_FAILED_CALLS)=' } |
    ForEach-Object { $summary.Add($_) }

foreach ($profile in $profiles) {
    $logPath = Join-Path $resultsDirectory ($profile.Name + ".txt")
    $summary.Add("")
    $summary.Add("[$($profile.Name)]")
    if (Test-Path -LiteralPath $logPath) {
        Get-Content -LiteralPath $logPath |
            Where-Object { $_ -match '^LLAMA_CPP_MATCHED_(DEVICE_POLICY|GPU_DEVICE_COUNT|GPU_DEVICE_[0-9]+|PREFILL_MS|PREFILL_TOKENS_PER_SECOND|DECODE_MS|DECODE_TOKENS_PER_SECOND)=' } |
            ForEach-Object { $summary.Add($_) }
        Get-Content -LiteralPath $logPath |
            Where-Object { $_ -match '^BENCHMARK_EXIT_CODE=' } |
            ForEach-Object { $summary.Add($_) }
    }
}

$summary | Set-Content -LiteralPath $summaryPath -Encoding UTF8
$archivePath = Join-Path $BuildDirectory "hardware-gpu-results-$stamp.zip"
Compress-Archive -Path (Join-Path $resultsDirectory "*") -DestinationPath $archivePath -Force

Write-Host ""
Write-Host "Hardware benchmark completed." -ForegroundColor Green
Write-Host "Summary: $summaryPath"
Write-Host "Results ZIP: $archivePath"
Write-Host "The CPU-only llama.cpp result is the reference. Compare Radeon, Intel, and dual-GPU results against that exact run."
