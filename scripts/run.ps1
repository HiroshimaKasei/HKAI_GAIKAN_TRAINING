[CmdletBinding()]
param(
    [string]$EnvironmentName = "anomalib-trainer",
    # Run in this console and show the application's log output (for troubleshooting).
    [switch]$Console,
    # Start without looking for a newer version.
    [switch]$NoUpdate,
    # Do not put the AIGAIKAN Trainer shortcut on the desktop and in the Start menu.
    [switch]$NoShortcut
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

if (-not $NoShortcut) {
    # An installation made before the shortcut existed, or one whose shortcut was lost, gets it here.
    # A shortcut that works is left untouched. Never a reason not to start.
    try {
        & (Join-Path $PSScriptRoot "create_shortcut.ps1") -PythonPath $python -EnvironmentName $EnvironmentName -IfMissing
    }
    catch {
        Write-Warning "The desktop shortcut could not be created: $($_.Exception.Message)"
    }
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
