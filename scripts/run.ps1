[CmdletBinding()]
param(
    [string]$EnvironmentName = "anomalib-trainer",
    # Run in this console and show the application's log output (for troubleshooting).
    [switch]$Console,
    # Start without looking for a newer version.
    [switch]$NoUpdate
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
Set-Location -LiteralPath $script:TrainerRoot

$python = Resolve-TrainerPython -EnvironmentName $EnvironmentName
if (-not $python) {
    Write-Host "AIGAIKAN Trainer is not installed in this folder yet. Starting the installer..."
    & (Join-Path $PSScriptRoot "setup.ps1") -EnvironmentName $EnvironmentName -StartAfter
    exit $LASTEXITCODE
}

$arguments = @("-m", "app.launcher")
if ($NoUpdate) {
    $arguments += "--no-update"
}
if ($Console) {
    & $python @arguments
    exit $LASTEXITCODE
}
Start-Process -FilePath (Get-WindowlessPython -Python $python) -ArgumentList $arguments -WorkingDirectory $script:TrainerRoot
