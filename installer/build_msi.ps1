param([switch]$Lite)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $PSScriptRoot "out"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$pubDir = Join-Path $root "publish\win-x64"
$msiName = if ($Lite) { "LocalAIUpscaler-1.2.0-win-x64-lite.msi" } else { "LocalAIUpscaler-1.2.0-win-x64.msi" }
$msiPath = Join-Path $outDir $msiName

$sourceDir = $pubDir
$liteStage = Join-Path $outDir "_lite_stage"
if ($Lite) {
    if (Test-Path $liteStage) { Remove-Item -Recurse -Force $liteStage }
    New-Item -ItemType Directory -Force -Path $liteStage | Out-Null
    Get-ChildItem $pubDir | Where-Object { $_.Name -ne "models-onnx" } | ForEach-Object {
        Copy-Item $_.FullName -Destination $liteStage -Recurse -Force
    }
    $sourceDir = $liteStage
}

Push-Location $PSScriptRoot
try {
    wix extension add -acceptEula wix7 WixToolset.UI.wixext 2>$null | Out-Null
    wix build -acceptEula wix7 -ext WixToolset.UI.wixext -d "PublishDir=$sourceDir" "LocalAIUpscaler.wxs" -arch x64 -o $msiPath
    $fi = Get-Item $msiPath
    Write-Output "MSI READY: $($fi.FullName) ($([math]::Round($fi.Length / 1MB, 2)) MB)"
}
finally {
    Pop-Location
    if ($Lite -and (Test-Path $liteStage)) { Remove-Item -Recurse -Force $liteStage }
}
