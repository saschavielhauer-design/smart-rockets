# Startet Projekte über uv (legt die Umgebung beim ersten Start automatisch an).
# Beispiele:  .\run.ps1 play   |   .\run.ps1 train-view   |   .\run.ps1 test
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv fehlt. Installation: https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
}
if ($args.Count -eq 0) { $args = @("play") }
uv run --python 3.13 projekte @args
exit $LASTEXITCODE
