[CmdletBinding()]
param(
    # Python interpreter of this installation. Found automatically when omitted.
    [string]$PythonPath = "",
    [string]$EnvironmentName = "anomalib-trainer",
    [string]$ShortcutName = "AIGAIKAN Trainer",
    # Where to put the shortcuts; the desktop and the Start menu when omitted. Used by tests.
    [string[]]$Destination = @(),
    # Leave a shortcut that already works alone: only add one where none exists, or where the
    # existing one starts a program that is gone. Used at every start by scripts\run.ps1.
    [switch]$IfMissing
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

$python = $PythonPath
if (-not $python -or -not (Test-Path -LiteralPath $python)) {
    $python = Resolve-TrainerPython -EnvironmentName $EnvironmentName
}
if (-not $python) {
    throw "AIGAIKAN Trainer is not installed in this folder yet. Run 'Install AIGAIKAN Trainer.bat' first."
}
$target = Get-WindowlessPython -Python $python
$icon = Join-Path $script:TrainerRoot "app\ui\assets\aigaikan_training.ico"
if (-not (Test-Path -LiteralPath $icon -PathType Leaf)) {
    throw "Shortcut icon not found: $icon"
}

if ($Destination.Count -eq 0) {
    $Destination = @(
        [Environment]::GetFolderPath("Desktop"),
        [Environment]::GetFolderPath("Programs")
    )
}

$shell = New-Object -ComObject WScript.Shell
foreach ($folder in $Destination) {
    if (-not $folder -or -not (Test-Path -LiteralPath $folder -PathType Container)) {
        Write-Warning "Shortcut folder not found: $folder"
        continue
    }
    $shortcutPath = Join-Path $folder "$ShortcutName.lnk"
    $existed = Test-Path -LiteralPath $shortcutPath
    $shortcut = $shell.CreateShortcut($shortcutPath)
    if ($IfMissing -and $existed -and $shortcut.TargetPath -and (Test-Path -LiteralPath $shortcut.TargetPath -PathType Leaf)) {
        continue
    }
    if ($existed -and $shortcut.TargetPath) {
        Write-Host "Replacing the shortcut that started: $($shortcut.TargetPath) $($shortcut.Arguments)"
    }
    # The launcher shows the loading page, installs a newer version when there is one, then opens the window.
    $shortcut.TargetPath = $target
    $shortcut.Arguments = "-m app.launcher"
    $shortcut.WorkingDirectory = $script:TrainerRoot
    $shortcut.Description = "AIGAIKAN Trainer - train anomaly-detection models (updates itself at start)"
    $shortcut.IconLocation = "$icon,0"
    $shortcut.Save()
    Write-Host "Shortcut ready: $shortcutPath"
}
