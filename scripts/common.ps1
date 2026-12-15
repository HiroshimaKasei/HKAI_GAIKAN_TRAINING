# Helpers shared by setup.ps1, run.ps1 and create_shortcut.ps1. Dot-source this file.

$script:TrainerRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$script:TrainerStateDirectory = Join-Path $script:TrainerRoot ".aigaikan"
$script:TrainerStateFile = Join-Path $script:TrainerStateDirectory "install_state.json"
$script:TrainerVenvPython = Join-Path $script:TrainerRoot ".venv\Scripts\python.exe"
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

function Find-Conda {
    # Returns the path of conda.exe (or conda.bat), or $null. Miniconda is often not on PATH.
    $command = Get-Command conda -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($command) {
        return $command.Source
    }
    $candidates = @(
        "$env:ProgramData\miniconda3\Scripts\conda.exe",
        "$env:ProgramData\anaconda3\Scripts\conda.exe",
        "$env:ProgramData\miniforge3\Scripts\conda.exe",
        "$env:USERPROFILE\miniconda3\Scripts\conda.exe",
        "$env:USERPROFILE\anaconda3\Scripts\conda.exe",
        "$env:USERPROFILE\miniforge3\Scripts\conda.exe",
        "$env:LOCALAPPDATA\miniconda3\Scripts\conda.exe",
        "$env:LOCALAPPDATA\miniforge3\Scripts\conda.exe"
    )
    return $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
}

function Find-CondaEnvironmentPython {
    # Returns python.exe of the named conda environment, or $null when it does not exist.
    param([string]$Conda, [string]$EnvironmentName)

    if (-not $Conda) {
        return $null
    }
    $listing = Invoke-NativeQuiet $Conda @("env", "list", "--json") | Out-String
    if ($LASTEXITCODE -ne 0 -or -not $listing) {
        return $null
    }
    try {
        $environments = ($listing | ConvertFrom-Json).envs
    }
    catch {
        return $null
    }
    foreach ($environment in $environments) {
        if ((Split-Path $environment -Leaf) -ieq $EnvironmentName) {
            $python = Join-Path $environment "python.exe"
            if (Test-Path -LiteralPath $python) {
                return $python
            }
        }
    }
    return $null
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

function Resolve-TrainerPython {
    # Returns the Python interpreter this installation uses, or $null when it is not installed yet.
    param([string]$EnvironmentName = "anomalib-trainer")

    $state = Read-TrainerState
    if ($state -and $state.python -and (Test-Path -LiteralPath $state.python)) {
        return [string]$state.python
    }
    if (Test-Path -LiteralPath $script:TrainerVenvPython) {
        return $script:TrainerVenvPython
    }
    return Find-CondaEnvironmentPython -Conda (Find-Conda) -EnvironmentName $EnvironmentName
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
