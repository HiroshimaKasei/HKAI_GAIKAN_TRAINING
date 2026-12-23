# Helpers shared by setup.ps1, run.ps1 and create_shortcut.ps1. Dot-source this file.

$script:TrainerRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$script:TrainerStateDirectory = Join-Path $script:TrainerRoot ".aigaikan"
$script:TrainerStateFile = Join-Path $script:TrainerStateDirectory "install_state.json"
$script:TrainerVenv = Join-Path $script:TrainerRoot ".venv"
$script:TrainerVenvPython = Join-Path $script:TrainerVenv "Scripts\python.exe"
# Present from the moment setup.ps1 creates .venv until its packages are installed and checked.
$script:TrainerVenvUnfinished = Join-Path $script:TrainerVenv "aigaikan_unfinished"
$script:TrainerRepositories = @(
    "github.com/hiroshimakasei/hkai_gaikan_training"
)

function Invoke-NativeQuiet {
    # Runs a program and returns its standard output; its error stream is hidden. The exit code is
    # left in $LASTEXITCODE. Windows PowerShell turns redirected error output into terminating errors
    # when $ErrorActionPreference is "Stop", so the preference is relaxed inside this function only.
    param([string]$FilePath, [string[]]$Arguments = @())

    $ErrorActionPreference = "Continue"
    & $FilePath @Arguments 2>$null
}

function Read-TrainerState {
    # Returns what setup.ps1 recorded for this folder, or $null.
    if (-not (Test-Path -LiteralPath $script:TrainerStateFile)) {
        return $null
    }
    try {
        return Get-Content -LiteralPath $script:TrainerStateFile -Raw -Encoding UTF8 | ConvertFrom-Json
    }
    catch {
        return $null
    }
}

function Test-VenvFinished {
    # True when the .venv folder holds a complete installation, not one that was interrupted.
    return (Test-Path -LiteralPath $script:TrainerVenvPython) -and -not (Test-Path -LiteralPath $script:TrainerVenvUnfinished)
}

function Resolve-TrainerPython {
    # Returns the Python interpreter this installation uses, or $null when it is not installed yet.
    if (Test-VenvFinished) {
        return $script:TrainerVenvPython
    }
    # Up to 0.7.2 the installer could use a Conda environment. Such an installation is recorded here
    # and keeps working until setup.ps1 has moved it to .venv.
    $state = Read-TrainerState
    if ($state -and $state.python -and ([string]$state.python -ne $script:TrainerVenvPython) -and (Test-Path -LiteralPath $state.python)) {
        return [string]$state.python
    }
    return $null
}

function Find-OldCondaEnvironment {
    # Returns the folder of the Conda environment that versions up to 0.7.2 used, or $null.
    $candidates = New-Object System.Collections.Generic.List[string]
    $state = Read-TrainerState
    if ($state -and "$($state.environment_type)" -eq "conda" -and $state.python) {
        $candidates.Add((Split-Path ([string]$state.python) -Parent))
    }
    foreach ($base in @("$env:USERPROFILE\.conda", "$env:USERPROFILE\miniconda3", "$env:USERPROFILE\anaconda3", "$env:USERPROFILE\miniforge3",
            "$env:LOCALAPPDATA\miniconda3", "$env:LOCALAPPDATA\miniforge3",
            "$env:ProgramData\miniconda3", "$env:ProgramData\anaconda3", "$env:ProgramData\miniforge3")) {
        $candidates.Add("$base\envs\anomalib-trainer")
    }
    return $candidates | Where-Object { Test-Path -LiteralPath (Join-Path $_ "conda-meta") } | Select-Object -First 1
}

function Get-WindowlessPython {
    # pythonw.exe starts the application without a console window.
    param([string]$Python)

    $windowless = Join-Path (Split-Path $Python -Parent) "pythonw.exe"
    if (Test-Path -LiteralPath $windowless) {
        return $windowless
    }
    return $Python
}

function Find-Git {
    $command = Get-Command git -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($command) {
        return $command.Source
    }
    $candidates = @(
        "$env:ProgramFiles\Git\cmd\git.exe",
        "${env:ProgramFiles(x86)}\Git\cmd\git.exe",
        "$env:LOCALAPPDATA\Programs\Git\cmd\git.exe"
    )
    return $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
}

function ConvertTo-RepositoryKey {
    # "https://github.com/Owner/Name.git" and "git@github.com:Owner/Name.git" both become "github.com/owner/name".
    param([string]$Url)

    $value = "$Url".Trim()
    if ($value -match '^(?:[^@/\s]+@)?([^:/\s]+):(?!//)(.+)$') {
        $value = "$($Matches[1])/$($Matches[2])"
    }
    else {
        $value = $value -replace '^[a-zA-Z][a-zA-Z0-9+.-]*://', ''
        $value = $value -replace '^[^@/]+@', ''
    }
    $value = $value.TrimEnd('/')
    if ($value.ToLowerInvariant().EndsWith(".git")) {
        $value = $value.Substring(0, $value.Length - 4)
    }
    return $value.ToLowerInvariant()
}
