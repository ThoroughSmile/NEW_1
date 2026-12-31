[CmdletBinding()]
param([string]$Destination = "models\qwen3.5-0.8b-native-q4")

$ErrorActionPreference = "Stop"
$Repo = "danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4"
$Revision = "cf942cf357deac8ae012b5936edf9c25e007c0ee"
$ExpectedModelSha256 = "6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a"
$Files = @("model.q35h", "config.json", "tokenizer.json", "tokenizer_config.json",
           "vocab.json", "merges.txt", "chat_template.jinja", "LICENSE", "NOTICE",
           "README.md", "quantization.json")

if (Test-Path -LiteralPath $Destination) {
    throw "Choose a new destination directory; existing files will not be overwritten: $Destination"
}
$Folder = (New-Item -ItemType Directory -Path $Destination).FullName
$Base = "https://huggingface.co/$Repo/resolve/$Revision"
$ProgressPreference = "SilentlyContinue"
Invoke-WebRequest -UseBasicParsing -Uri "$Base/SHA256SUMS" -OutFile (Join-Path $Folder "SHA256SUMS")

$Hashes = @{}
foreach ($Line in Get-Content -LiteralPath (Join-Path $Folder "SHA256SUMS")) {
    if ($Line -notmatch '^([0-9a-f]{64})  ([A-Za-z0-9_.-]+)$') {
        throw "Invalid checksum manifest entry: $Line"
    }
    if ($Hashes.ContainsKey($Matches[2])) {
        throw "Duplicate checksum entry: $($Matches[2])"
    }
    $Hashes[$Matches[2]] = $Matches[1]
}
if ($Hashes.Count -ne $Files.Count) {
    throw "Unexpected native Q4 checksum manifest."
}

foreach ($File in $Files) {
    if (-not $Hashes.ContainsKey($File)) {
        throw "Missing checksum for $File"
    }
    Write-Host "Downloading and verifying $File"
    $Partial = Join-Path $Folder "$File.part"
    Invoke-WebRequest -UseBasicParsing -Uri "$Base/$File" -OutFile $Partial
    $Actual = (Get-FileHash -LiteralPath $Partial -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Actual -ne $Hashes[$File]) {
        throw "SHA-256 mismatch for $File."
    }
    Move-Item -LiteralPath $Partial -Destination (Join-Path $Folder $File)
}

$ModelHash = (Get-FileHash -LiteralPath (Join-Path $Folder "model.q35h") -Algorithm SHA256).Hash.ToLowerInvariant()
if ($ModelHash -ne $ExpectedModelSha256) {
    throw "Native Q4 model checksum mismatch: $ModelHash"
}
Write-Host "Verified native Q4 model: $Folder"
Write-Host "MODEL_SHA256=$ModelHash"
