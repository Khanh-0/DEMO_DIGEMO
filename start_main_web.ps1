$ErrorActionPreference = 'Stop'

$ProjectRoot = $PSScriptRoot
$AppDirectory = Join-Path $ProjectRoot 'main'
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Không tìm thấy Python virtual environment: $Python"
}

Set-Location -LiteralPath $AppDirectory
Write-Host 'Starting Emotion Studio...'
Write-Host 'Local:     http://127.0.0.1:8000/'
Write-Host 'Tailscale: https://leamon.taild5f14c.ts.net/'

& $Python app.py
