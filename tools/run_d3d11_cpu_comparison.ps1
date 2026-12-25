[CmdletBinding()]
param(
    [string]$OutputDirectory = "",
    [ValidateRange(1, 10)]
    [int]$Repetitions = 3,
    [ValidateRange(32, 2048)]
    [int]$PromptTokens = 256,
    [ValidateRange(16, 512)]
    [int]$GenerationTokens = 64
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path $RepositoryRoot "test-results\d3d11-vs-cpu"
}
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null

$SummaryPath = Join-Path $OutputDirectory "summary.txt"
$TranscriptPath = Join-Path $OutputDirectory "run-transcript.txt"
Start-Transcript -Path $TranscriptPath -Force | Out-Null

function Write-Summary {
    param([string]$Text)
    Add-Content -LiteralPath $SummaryPath -Value $Text -Encoding UTF8
    Write-Host $Text
}

function Invoke-Benchmark {
    param(
        [string]$Name,
        [string[]]$Arguments,
        [string]$LogPath
    )
    Write-Host ""
    Write-Host "===== $Name =====" -ForegroundColor Cyan
    Push-Location (Split-Path -Parent $script:BenchmarkExecutable)
    try {
        $output = & $script:BenchmarkExecutable @Arguments 2>&1
        $exitCode = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    $output | Tee-Object -FilePath $LogPath
    if ($exitCode -ne 0) {
        throw "$Name failed with exit code $exitCode. See $LogPath"
    }
}

function Get-BenchmarkSpeed {
    param([string]$LogPath, [string]$TestName)
    $pattern = [regex]::Escape($TestName)
    $line = Get-Content -LiteralPath $LogPath |
        Where-Object { $_ -match "\|\s*$pattern\s*\|" } |
        Select-Object -First 1
    if (-not $line) { return $null }
    $cells = @($line.Split('|') | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    if ($cells.Count -eq 0) { return $null }
    $value = $cells[-1]
    if ($value -match '([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-)') {
        return [double]$Matches[1]
    }
    if ($value -match '^([0-9]+(?:\.[0-9]+)?)$') {
        return [double]$Matches[1]
    }
    return $null
}

try {
    Set-Content -LiteralPath $SummaryPath -Value "NEW_1 D3D11 vs llama.cpp CPU test" -Encoding UTF8
    Write-Summary "UTC started: $([DateTime]::UtcNow.ToString('o'))"
    Write-Summary "Runner: $env:RUNNER_OS / $env:RUNNER_ARCH"
    Write-Summary "Logical processors: $([Environment]::ProcessorCount)"
    $threadCount = [Math]::Max(1, [Math]::Min(4, [Environment]::ProcessorCount))
    Write-Summary "Benchmark threads: $threadCount"
    Write-Summary "Prompt tokens: $PromptTokens"
    Write-Summary "Generation tokens: $GenerationTokens"
    Write-Summary "Repetitions: $Repetitions"
    Write-Summary "Video controllers:"
    $videoControllers = @(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name)
    foreach ($controller in $videoControllers) {
        Write-Summary "  $controller"
    }

    $releaseVersion = "v0.8.3"
    $releaseZipName = "llama-d3d11-$releaseVersion-win-x64.zip"
    $releaseZipUrl = "https://github.com/koza-coder/llama.cpp-directx11/releases/download/$releaseVersion/$releaseZipName"
    $expectedReleaseSha256 = "798ee7a68e68489bcc95e26fcfb351e0e78e6318504e13d110f11381d0e28228"
    $workRoot = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { [IO.Path]::GetTempPath() }
    $work = Join-Path $workRoot ("NEW1-D3D11-vs-CPU-" + $PID)
    $download = Join-Path $work $releaseZipName
    $runtimeDirectory = Join-Path $work "runtime"
    New-Item -ItemType Directory -Force -Path $work, $runtimeDirectory | Out-Null

    Write-Host "Downloading pinned D3D11 runtime $releaseVersion..."
    & curl.exe -fL --retry 3 --retry-delay 2 --connect-timeout 30 -o $download $releaseZipUrl
    if ($LASTEXITCODE -ne 0) { throw "Could not download the pinned D3D11 release archive." }
    $actualReleaseSha256 = (Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Summary "D3D11 release: $releaseVersion"
    Write-Summary "D3D11 release archive SHA-256: $actualReleaseSha256"
    if ($actualReleaseSha256 -ne $expectedReleaseSha256) {
        throw "D3D11 release archive SHA-256 mismatch."
    }

    Expand-Archive -LiteralPath $download -DestinationPath $runtimeDirectory -Force
    $benchmark = Get-ChildItem -LiteralPath $runtimeDirectory -Recurse -File -Filter "llama-bench.exe" |
        Select-Object -First 1
    $backendTests = Get-ChildItem -LiteralPath $runtimeDirectory -Recurse -File -Filter "test-backend-ops.exe" |
        Select-Object -First 1
    if (-not $benchmark) { throw "The pinned runtime archive does not contain llama-bench.exe." }
    if (-not $backendTests) { throw "The pinned runtime archive does not contain test-backend-ops.exe." }
    $script:BenchmarkExecutable = $benchmark.FullName
    Write-Summary "llama-bench: $($benchmark.FullName)"
    Write-Summary "Backend ops tests: $($backendTests.FullName)"

    $modelDirectory = Join-Path $work "model"
    New-Item -ItemType Directory -Force -Path $modelDirectory | Out-Null
    $modelName = "Qwen3.5-0.8B.Q4_K_M.gguf"
    $modelPath = Join-Path $modelDirectory $modelName
    $modelUrl = "https://huggingface.co/mradermacher/Qwen3.5-0.8B-GGUF/resolve/main/$modelName"
    $expectedModelSha256 = "2c49cd8cb9c15a451dd6087b8ae9676f1fc2556501bb0717cc1ba3fcae413c27"
    Write-Host "Downloading the Qwen3.5 0.8B Q4_K_M test model..."
    & curl.exe -fL --retry 3 --retry-delay 2 --connect-timeout 30 -o $modelPath $modelUrl
    if ($LASTEXITCODE -ne 0) { throw "Could not download the Qwen3.5 GGUF test model." }
    $modelInfo = Get-Item -LiteralPath $modelPath
    if ($modelInfo.Length -lt 100MB) { throw "The downloaded GGUF is unexpectedly small ($($modelInfo.Length) bytes)." }
    $modelSha256 = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Summary "Model: $modelName"
    Write-Summary "Model bytes: $($modelInfo.Length)"
    Write-Summary "Model SHA-256: $modelSha256"
    if ($modelSha256 -ne $expectedModelSha256) {
        throw "Qwen3.5 test model SHA-256 mismatch. Expected $expectedModelSha256; received $modelSha256."
    }

    # Prefer physical D3D11 hardware when exposed by the runner; otherwise
    # explicitly test the WARP software adapter and label the result accordingly.
    $env:GGML_D3D11_WARP = "1"
    Remove-Item Env:GGML_D3D11_ONLY -ErrorAction SilentlyContinue
    Remove-Item Env:GGML_D3D11_DISABLE -ErrorAction SilentlyContinue
    $deviceLog = Join-Path $OutputDirectory "d3d11-devices.txt"
    Push-Location (Split-Path -Parent $script:BenchmarkExecutable)
    try {
        $deviceOutput = & $script:BenchmarkExecutable --list-devices 2>&1
        $deviceExit = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    $deviceOutput | Tee-Object -FilePath $deviceLog
    if ($deviceExit -ne 0) { throw "D3D11 device enumeration failed. See $deviceLog" }

    $deviceLines = @($deviceOutput | ForEach-Object { "$_" } |
        Where-Object { $_ -match 'D3D11\d+' })
    if ($deviceLines.Count -eq 0) {
        throw "The runner exposes no D3D11 adapter, including the WARP software adapter."
    }
    $physicalDeviceLines = @($deviceLines | Where-Object {
        $_ -notmatch 'Microsoft Basic Render Driver|WARP|Software'
    })
    $selectedLine = $null
    $deviceClass = "Software WARP (not a physical GPU)"
    $deviceFilter = "Microsoft Basic Render Driver"
    if ($physicalDeviceLines.Count -gt 0) {
        $selectedLine = $physicalDeviceLines |
            Where-Object { $_ -match 'Radeon|AMD' } |
            Select-Object -First 1
        if (-not $selectedLine) {
            $selectedLine = $physicalDeviceLines |
                Where-Object { $_ -match 'NVIDIA' } |
                Select-Object -First 1
        }
        if (-not $selectedLine) {
            $selectedLine = $physicalDeviceLines |
                Where-Object { $_ -match 'Intel' } |
                Select-Object -First 1
        }
        if (-not $selectedLine) { $selectedLine = $physicalDeviceLines[0] }

        if ($selectedLine -match 'Radeon|AMD') {
            $deviceFilter = "Radeon"
            $deviceClass = "Physical AMD GPU"
        } elseif ($selectedLine -match 'NVIDIA') {
            $deviceFilter = "NVIDIA"
            $deviceClass = "Physical NVIDIA GPU"
        } elseif ($selectedLine -match 'Intel') {
            $deviceFilter = "Intel"
            $deviceClass = "Physical Intel GPU"
        } else {
            $deviceFilter = ($selectedLine -replace '.*D3D11\d+\s*[:(]\s*', '') -replace '\).*$', ''
            $deviceClass = "Physical D3D11 GPU"
        }
    } else {
        $selectedLine = $deviceLines | Select-Object -First 1
    }
    $env:GGML_D3D11_ONLY = $deviceFilter
    Write-Summary "D3D11 device: $selectedLine"
    Write-Summary "D3D11 test class: $deviceClass"
    Write-Summary "D3D11 adapter filter: $deviceFilter"

    if ($deviceClass -eq "Software WARP (not a physical GPU)") {
        $PromptTokens = [Math]::Min($PromptTokens, 64)
        $GenerationTokens = [Math]::Min($GenerationTokens, 16)
        $Repetitions = 1
        Write-Summary "WARP sample reduced: prompt=$PromptTokens, decode=$GenerationTokens, repetitions=$Repetitions (software-only smoke comparison)."
    }

    $commonArgs = @(
        "-m", $modelPath,
        "-p", "$PromptTokens",
        "-n", "$GenerationTokens",
        "-b", "512",
        "-ub", "128",
        "-t", "$threadCount",
        "-r", "$Repetitions",
        "-fa", "on",
        "-o", "md"
    )

    $cpuLog = Join-Path $OutputDirectory "llama-cpp-cpu.txt"
    $d3d11Log = Join-Path $OutputDirectory "llama-cpp-d3d11.txt"
    $env:GGML_D3D11_DISABLE = "1"
    Remove-Item Env:GGML_D3D11_WARP -ErrorAction SilentlyContinue
    Remove-Item Env:GGML_D3D11_ONLY -ErrorAction SilentlyContinue
    $cpuArgs = $commonArgs + @("-ngl", "0")
    Invoke-Benchmark -Name "llama.cpp CPU baseline" -Arguments $cpuArgs -LogPath $cpuLog
    Remove-Item Env:GGML_D3D11_DISABLE -ErrorAction SilentlyContinue

    $env:GGML_D3D11_STATS = "1"
    $env:GGML_D3D11_WARP = "1"
    $env:GGML_D3D11_ONLY = $deviceFilter
    $gpuArgs = $commonArgs + @("-ngl", "99", "-dev", "D3D110")
    Invoke-Benchmark -Name "llama.cpp D3D11 ($deviceClass)" -Arguments $gpuArgs -LogPath $d3d11Log

    if ($deviceClass -eq "Software WARP (not a physical GPU)") {
        Write-Summary "D3D11 MUL_MAT correctness: NOT RUN (software WARP only; reserve exhaustive op tests for physical GPU hardware)."
    } else {
        $d3d11OpsLog = Join-Path $OutputDirectory "d3d11-mul-mat-correctness.txt"
        Write-Host ""
        Write-Host "===== D3D11 MUL_MAT backend correctness =====" -ForegroundColor Cyan
        Push-Location (Split-Path -Parent $backendTests.FullName)
        try {
            $opsOutput = & $backendTests.FullName test -b D3D110 -o MUL_MAT -j 4 2>&1
            $opsExitCode = $LASTEXITCODE
        }
        finally {
            Pop-Location
        }
        $opsOutput | Tee-Object -FilePath $d3d11OpsLog
        if ($opsExitCode -ne 0) {
            Write-Summary "D3D11 MUL_MAT correctness: FAILED (exit $opsExitCode)"
            throw "D3D11 MUL_MAT backend tests failed. See $d3d11OpsLog"
        }
        Write-Summary "D3D11 MUL_MAT correctness: PASSED"
    }

    $cpuPrefill = Get-BenchmarkSpeed -LogPath $cpuLog -TestName "pp$PromptTokens"
    $cpuDecode = Get-BenchmarkSpeed -LogPath $cpuLog -TestName "tg$GenerationTokens"
    $gpuPrefill = Get-BenchmarkSpeed -LogPath $d3d11Log -TestName "pp$PromptTokens"
    $gpuDecode = Get-BenchmarkSpeed -LogPath $d3d11Log -TestName "tg$GenerationTokens"
    Write-Summary ""
    Write-Summary "Throughput reported by llama-bench (tokens/second):"
    Write-Summary "CPU prefill: $cpuPrefill"
    Write-Summary "D3D11 prefill: $gpuPrefill"
    Write-Summary "CPU decode: $cpuDecode"
    Write-Summary "D3D11 decode: $gpuDecode"
    if ($null -ne $cpuPrefill -and $null -ne $gpuPrefill -and $cpuPrefill -gt 0) {
        Write-Summary ("Prefill D3D11 / CPU: {0:N2}x" -f ($gpuPrefill / $cpuPrefill))
    }
    if ($null -ne $cpuDecode -and $null -ne $gpuDecode -and $cpuDecode -gt 0) {
        Write-Summary ("Decode D3D11 / CPU: {0:N2}x" -f ($gpuDecode / $cpuDecode))
    }
    Write-Summary ""
    if ($deviceClass -eq "Software WARP (not a physical GPU)") {
        Write-Summary "RESULT CLASS: backend smoke/performance comparison on software WARP only."
        Write-Summary "This result does not predict performance on the Radeon R7 M460."
    } else {
        Write-Summary "RESULT CLASS: comparison on a physical D3D11 GPU exposed by the test runner."
        Write-Summary "This runner GPU is not assumed to match the Radeon R7 M460."
    }
    Write-Summary "UTC finished: $([DateTime]::UtcNow.ToString('o'))"
    Write-Host "Results saved to: $OutputDirectory" -ForegroundColor Green
}
catch {
    Write-Summary "TEST FAILED: $($_.Exception.Message)"
    Write-Summary "UTC stopped: $([DateTime]::UtcNow.ToString('o'))"
    throw
}
finally {
    Stop-Transcript | Out-Null
}
