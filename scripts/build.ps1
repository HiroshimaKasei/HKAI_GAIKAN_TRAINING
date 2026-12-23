[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
Set-Location -LiteralPath $script:TrainerRoot
$python = Resolve-TrainerPython
if (-not $python) {
    throw "AIGAIKAN Trainer is not installed in this folder yet. Run 'Install AIGAIKAN Trainer.bat' first."
}

Remove-Item build, dist, release -Recurse -Force -ErrorAction SilentlyContinue
& $python -m pytest tests
if ($LASTEXITCODE -ne 0) {
    throw "Tests failed. Build cancelled."
}
& $python -m PyInstaller --noconfirm AnomalibTrainer.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed."
}

$exe = Join-Path $PWD "dist\\AnomalibTrainer\\AnomalibTrainer.exe"
if (Test-Path $exe) {
    $process = Start-Process -FilePath $exe -PassThru
    Start-Sleep -Seconds 3
    if (-not $process.HasExited) {
        Stop-Process -Id $process.Id -Force
    }
}

New-Item -ItemType Directory -Force -Path release | Out-Null
Copy-Item dist\AnomalibTrainer -Destination release -Recurse

$iscc = Get-Command iscc -ErrorAction SilentlyContinue
if ($iscc) {
    & $iscc installer\AnomalibTrainer.iss
}
