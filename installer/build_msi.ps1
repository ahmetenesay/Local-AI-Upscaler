$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $PSScriptRoot "out"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$msiPath = Join-Path $outDir "LocalAIUpscaler-1.2.0-win-x64.msi"
Push-Location $PSScriptRoot
try {
    wix extension add -acceptEula wix7 WixToolset.UI.wixext 2>$null | Out-Null
    wix build -acceptEula wix7 -ext WixToolset.UI.wixext "LocalAIUpscaler.wxs" -arch x64 -o $msiPath
    $fi = Get-Item $msiPath
    Write-Output "MSI READY: $($fi.FullName) ($([math]::Round($fi.Length / 1MB, 2)) MB)"
}
finally {
    Pop-Location
}
