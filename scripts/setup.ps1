[CmdletBinding()]
param(
    # auto: use the NVIDIA GPU when this PC has one, otherwise the CPU.
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Backend = "auto",
    # Delete the .venv folder and build it again.
    [switch]$Recreate,
    # Do not create the desktop and Start menu shortcuts.
    [switch]$NoShortcut,
    # Do not download pretrained model weights now (they are then downloaded at the first training).
    [switch]$NoWeights,
    # Also download the weights of the High accuracy and PatchCore models.
    [switch]$AllWeights,
    # Answer yes to every question (unattended installation).
    [switch]$AssumeYes,
    # Used by the application after an automatic update: only bring the packages of an existing
    # installation up to date, then start the application again.
    [switch]$UpdatePackages,
    # Python 3.11 to build .venv with (found automatically when omitted). With -UpdatePackages: the
    # interpreter of the installation to update.
    [string]$PythonPath = "",
    [int]$WaitForProcessId = 0,
    [switch]$StartAfter
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
Set-Location -LiteralPath $script:TrainerRoot

$script:StepNumber = 0
$script:Warnings = New-Object System.Collections.Generic.List[string]

function Write-Step {
    param([string]$Text)
    $script:StepNumber += 1
    Write-Host ""
    Write-Host "[$script:StepNumber] $Text" -ForegroundColor Cyan
}

function Add-SetupWarning {
    param([string]$Text)
    $script:Warnings.Add($Text)
    Write-Warning $Text
}

function Confirm-Step {
    param([string]$Question)
    if ($AssumeYes) {
        return $true
    }
    $answer = Read-Host "$Question [Y/N]"
    return $answer -match '^(y|yes)$'
}

function Find-Winget {
    $command = Get-Command winget -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($command) {
        return $command.Source
    }
    return $null
}

function Get-NvidiaGpuNames {
    try {
        return @(Get-CimInstance Win32_VideoController -ErrorAction Stop |
            Where-Object { $_.Name -match "NVIDIA" } |
            Select-Object -ExpandProperty Name)
    }
    catch {
        return @()
    }
}

function Test-NvidiaDriver {
    param([int]$MinimumBranch, [string]$CudaLabel)

    # The PyTorch CUDA build only works with a new enough NVIDIA driver; say so before a long download.
    $nvidiaSmi = Get-Command nvidia-smi -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $nvidiaSmi) {
        Add-SetupWarning "nvidia-smi was not found, so the NVIDIA driver version could not be checked."
        return
    }
    $driverVersion = (Invoke-NativeQuiet $nvidiaSmi.Source @("--query-gpu=driver_version", "--format=csv,noheader") | Select-Object -First 1)
    if (-not $driverVersion) {
        Add-SetupWarning "The NVIDIA driver version could not be read."
        return
    }
    $driverVersion = "$driverVersion".Trim()
    $branch = 0
    if (-not [int]::TryParse($driverVersion.Split(".")[0], [ref]$branch)) {
        return
    }
    if ($branch -lt $MinimumBranch) {
        Add-SetupWarning ("NVIDIA driver $driverVersion is too old for the $CudaLabel build of PyTorch. " +
            "Install NVIDIA driver $MinimumBranch or newer (https://www.nvidia.com/drivers), then run the installer again. " +
            "Until then the application trains on the CPU.")
    }
    else {
        Write-Host "NVIDIA driver $driverVersion is new enough for the $CudaLabel build."
    }
}

function Get-CudaRequirementsFile {
    param([string[]]$GpuNames)

    # GTX 900/1000-series and older are not included in the CUDA 13.0 build of PyTorch.
    if ($GpuNames | Where-Object { $_ -match "GTX\s+(9|10)\d{2}|GT\s+\d{3,4}|Quadro\s+[KMP]\d{3,4}" }) {
        Write-Host "Detected older NVIDIA GPU: $($GpuNames -join ', ')"
        Write-Host "Installing PyTorch 2.14.1 with CUDA 12.6 support (not verified on project hardware)."
        return "requirements/cuda-legacy.txt"
    }

    # RTX 20-, 30-, 40- and 50-series (and GTX 16-series) all use the CUDA 13.0 build.
    if ($GpuNames) {
        Write-Host "Detected NVIDIA GPU: $($GpuNames -join ', ')"
    }
    else {
        Write-Host "No NVIDIA GPU was detected, but the GPU build was requested."
    }
    Write-Host "Installing PyTorch 2.14.1 with CUDA 13.0 support."
    return "requirements/cuda.txt"
}

function Test-PythonIs311 {
    # True when $Python is a standard Python 3.11 that can create a working venv. A .venv made with
    # Conda's Python would stop working when Conda is removed, so those are not used.
    param([string]$Python)

    if (-not $Python -or -not (Test-Path -LiteralPath $Python)) {
        return $false
    }
    $code = "import os, sys; print(int(sys.version_info[:2] == (3, 11) and not os.path.exists(os.path.join(sys.base_prefix, 'conda-meta'))))"
    $probe = Invoke-NativeQuiet $Python @("-c", $code) | Select-Object -Last 1
    return "$probe".Trim() -eq "1"
}

function Find-Python311 {
    # Returns a standard Python 3.11, or $null. The Microsoft Store alias and Conda's Pythons are skipped.
    $candidates = New-Object System.Collections.Generic.List[string]
    $launcher = Get-Command py -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($launcher) {
        $fromLauncher = Invoke-NativeQuiet $launcher.Source @("-3.11", "-c", "import sys; print(sys.executable)") | Select-Object -Last 1
        if ($LASTEXITCODE -eq 0 -and $fromLauncher) {
            $candidates.Add("$fromLauncher".Trim())
        }
    }
    foreach ($key in @("HKCU:\Software\Python\PythonCore\3.11\InstallPath", "HKLM:\Software\Python\PythonCore\3.11\InstallPath")) {
        $folder = (Get-ItemProperty -LiteralPath $key -ErrorAction SilentlyContinue)."(default)"
        if ($folder) {
            $candidates.Add((Join-Path $folder "python.exe"))
        }
    }
    foreach ($path in @(
            "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
            "$env:ProgramFiles\Python311\python.exe",
            "C:\Python311\python.exe")) {
        $candidates.Add($path)
    }
    foreach ($command in @(Get-Command python -CommandType Application -All -ErrorAction SilentlyContinue)) {
        if ($command.Source -notmatch "WindowsApps") {
            $candidates.Add($command.Source)
        }
    }
    foreach ($candidate in $candidates) {
        if (Test-PythonIs311 -Python $candidate) {
            return $candidate
        }
    }
    return $null
}

function Test-VenvUsable {
    # False when .venv no longer runs, for example because the Python it was made with was removed.
    if (-not (Test-Path -LiteralPath $script:TrainerVenvPython)) {
        return $false
    }
    $answer = Invoke-NativeQuiet $script:TrainerVenvPython @("-c", "import sys, pip; print(sys.version_info[:2] == (3, 11))") | Select-Object -Last 1
    return $LASTEXITCODE -eq 0 -and "$answer".Trim() -eq "True"
}

function Remove-Venv {
    try {
        Remove-Item -LiteralPath $script:TrainerVenv -Recurse -Force
    }
    catch {
        Stop-WithFailure "The folder .venv could not be replaced. Close AIGAIKAN Trainer, then run the installer again. ($($_.Exception.Message))"
    }
}

function Test-CppRuntime {
    # PyTorch needs Microsoft's Visual C++ runtime. Conda's Python brings its own copy, the Python of
    # python.org does not. 14.40 changed how the runtime works; PyTorch does not start with 14.29.
    $library = Join-Path $env:SystemRoot "System32\msvcp140.dll"
    if (-not (Test-Path -LiteralPath $library)) {
        return $false
    }
    $version = (Get-Item -LiteralPath $library).VersionInfo
    return ($version.FileMajorPart -gt 14) -or ($version.FileMajorPart -eq 14 -and $version.FileMinorPart -ge 40)
}

function Invoke-Pip {
    param([string]$Python, [string[]]$Arguments)
    # Out-Host keeps pip's progress on screen and out of this function's return value.
    & $Python -m pip @Arguments | Out-Host
    return $LASTEXITCODE
}

function Save-TrainerState {
    param([string]$Python, [string]$Type, [string]$SelectedBackend, [string]$RequirementsFile)

    New-Item -ItemType Directory -Force -Path $script:TrainerStateDirectory | Out-Null
    $fingerprint = (Invoke-NativeQuiet $Python @("-m", "app.core.updater", "--fingerprint") | Select-Object -Last 1)
    $version = (Invoke-NativeQuiet $Python @("-c", "from app.version import APP_VERSION; print(APP_VERSION)") | Select-Object -Last 1)
    $state = [ordered]@{
        python              = $Python
        environment_type    = $Type
        backend             = $SelectedBackend
        requirements_file   = $RequirementsFile
        requirements_sha256 = "$fingerprint".Trim()
        app_version         = "$version".Trim()
        installed_at        = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ssK")
    }
    $json = $state | ConvertTo-Json
    # Written without a byte-order mark so every reader (Python, PowerShell) sees plain UTF-8.
    [System.IO.File]::WriteAllText($script:TrainerStateFile, $json, (New-Object System.Text.UTF8Encoding($false)))
}

function Start-Trainer {
    param([string]$Python)
    $windowless = Get-WindowlessPython -Python $Python
    Start-Process -FilePath $windowless -ArgumentList @("-m", "app.launcher", "--no-update") -WorkingDirectory $script:TrainerRoot
}

function Stop-WithFailure {
    param([string]$Message)
    Write-Host ""
    Write-Host "INSTALLATION FAILED" -ForegroundColor Red
    Write-Host $Message -ForegroundColor Red
    if ($StartAfter -and -not $AssumeYes) {
        # Started by the application in a window of its own, which would close before anybody has read this.
        $null = Read-Host "Press Enter to close this window"
    }
    exit 1
}

# ---------------------------------------------------------------- update of an existing installation

if ($UpdatePackages) {
    Write-Host "AIGAIKAN Trainer - updating program packages"
    if ($WaitForProcessId -gt 0) {
        # pip cannot replace files the running application still holds open.
        try {
            Wait-Process -Id $WaitForProcessId -Timeout 60 -ErrorAction SilentlyContinue
        }
        catch {
        }
    }
    $python = $PythonPath
    if (-not $python -or -not (Test-Path -LiteralPath $python)) {
        $python = Resolve-TrainerPython
    }
    if (-not $python) {
        Stop-WithFailure "The Python environment of this installation was not found. Run 'Install AIGAIKAN Trainer.bat'."
    }
    $state = Read-TrainerState
    $requirementsFile = if ($state -and $state.requirements_file) { [string]$state.requirements_file } else { "" }
    if (-not $requirementsFile -or -not (Test-Path -LiteralPath $requirementsFile)) {
        Stop-WithFailure "The installed PyTorch build is not recorded. Run 'Install AIGAIKAN Trainer.bat' once."
    }
    Write-Step "Updating packages from $requirementsFile (this can take several minutes)"
    $code = Invoke-Pip -Python $python -Arguments @("install", "-r", $requirementsFile)
    if ($code -ne 0) {
        Write-Host ""
        Write-Host "The packages could not be updated (no internet connection?)." -ForegroundColor Yellow
        if ($StartAfter -and (Confirm-Step "Start AIGAIKAN Trainer with the packages that are installed now?")) {
            Start-Process -FilePath (Get-WindowlessPython -Python $python) `
                -ArgumentList @("-m", "app.launcher", "--no-update", "--skip-package-check") -WorkingDirectory $script:TrainerRoot
        }
        exit 1
    }
    Save-TrainerState -Python $python -Type ([string]$state.environment_type) -SelectedBackend ([string]$state.backend) -RequirementsFile $requirementsFile
    Write-Host "Packages are up to date." -ForegroundColor Green
    if ($StartAfter) {
        Start-Trainer -Python $python
    }
    exit 0
}

# ------------------------------------------------------------------------------- full installation

Write-Host "AIGAIKAN Trainer - installation"
Write-Host "Folder: $script:TrainerRoot"

Write-Step "Checking this PC"
if (-not [Environment]::Is64BitOperatingSystem) {
    Stop-WithFailure "A 64-bit version of Windows is required."
}
try {
    $drive = Get-PSDrive -Name ((Get-Item -LiteralPath $script:TrainerRoot).PSDrive.Name) -ErrorAction Stop
    $freeGigabytes = [math]::Round($drive.Free / 1GB, 1)
    Write-Host "Free disk space: $freeGigabytes GB"
    if ($freeGigabytes -lt 15) {
        Add-SetupWarning "Less than 15 GB is free on this drive. The GPU packages alone need about 8 GB."
    }
}
catch {
    Write-Host "Free disk space could not be read."
}
if ($script:TrainerRoot.Length -gt 100) {
    Add-SetupWarning "The installation folder path is long. Prefer a short path such as C:\AIGAIKAN_Trainer."
}

Write-Step "Checking Git (needed for automatic updates)"
$git = Find-Git
if (-not $git) {
    $winget = Find-Winget
    if ($winget -and (Confirm-Step "Git is not installed. Install Git for Windows now with winget?")) {
        & $winget install --id Git.Git -e --source winget --accept-source-agreements --accept-package-agreements
        $git = Find-Git
    }
}
if (-not $git) {
    Add-SetupWarning "Git was not found. The application works, but it cannot update itself. Install Git from https://git-scm.com/download/win and run the installer again."
}
else {
    Write-Host "Git: $git"
    $topLevel = Invoke-NativeQuiet $git @("-C", $script:TrainerRoot, "rev-parse", "--show-toplevel") | Select-Object -First 1
    if ($LASTEXITCODE -ne 0 -or -not $topLevel) {
        Add-SetupWarning "This folder is not a Git checkout (it was probably copied or unzipped), so it cannot update itself. Use 'git clone' to get a self-updating copy."
    }
    else {
        $origin = Invoke-NativeQuiet $git @("-C", $script:TrainerRoot, "remote", "get-url", "origin") | Select-Object -First 1
        if ($script:TrainerRepositories -notcontains (ConvertTo-RepositoryKey $origin)) {
            Add-SetupWarning "The Git remote 'origin' is not the AIGAIKAN Trainer repository, so automatic updates stay off."
        }
        else {
            # Asks for the GitHub sign-in once, here, where a window can be shown; later checks are silent.
            Write-Host "Contacting the update server..."
            & $git -C $script:TrainerRoot fetch --quiet origin
            if ($LASTEXITCODE -ne 0) {
                Add-SetupWarning "The update server could not be reached (no internet, or not signed in to GitHub). Automatic updates start working once 'git fetch' succeeds in this folder."
            }
            else {
                Write-Host "Automatic updates are available."
            }
        }
    }
}

Write-Step "Checking the Visual C++ runtime (needed by PyTorch)"
if (-not (Test-CppRuntime)) {
    $winget = Find-Winget
    if ($winget -and (Confirm-Step "Microsoft's Visual C++ runtime is missing or too old. Install it now with winget? Windows asks for permission.")) {
        & $winget install --id Microsoft.VCRedist.2015+.x64 -e --source winget --accept-source-agreements --accept-package-agreements
    }
}
if (Test-CppRuntime) {
    Write-Host "The Visual C++ runtime is installed."
}
else {
    Add-SetupWarning "Microsoft's Visual C++ runtime is missing or too old. Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe; without it PyTorch cannot start."
}

Write-Step "Preparing the Python environment (folder .venv)"
$oldEnvironment = Find-OldCondaEnvironment
$venvExists = Test-Path -LiteralPath $script:TrainerVenv
if ($venvExists -and -not $Recreate -and -not (Test-VenvUsable)) {
    Write-Host "The folder .venv does not work any more (its Python was removed, or an installation was interrupted). It is built again."
    $Recreate = $true
}
if ($venvExists -and $Recreate) {
    Remove-Venv
}
if (-not (Test-Path -LiteralPath $script:TrainerVenvPython)) {
    if ($PythonPath) {
        if (-not (Test-PythonIs311 -Python $PythonPath)) {
            Stop-WithFailure "This is not a standard Python 3.11 (Conda's Python cannot be used): $PythonPath"
        }
        $basePython = $PythonPath
    }
    else {
        $basePython = Find-Python311
    }
    if (-not $basePython) {
        $winget = Find-Winget
        if ($winget -and (Confirm-Step "Python 3.11 is not installed (Conda's Python is not used). Install it now with winget?")) {
            & $winget install --id Python.Python.3.11 -e --source winget --accept-source-agreements --accept-package-agreements
            $basePython = Find-Python311
        }
    }
    if (-not $basePython) {
        Stop-WithFailure "Python 3.11 was not found. Install Python 3.11 (64-bit) from https://www.python.org/downloads/release/python-3119/, then run the installer again."
    }
    Write-Host "Creating .venv with $basePython ..."
    & $basePython -m venv $script:TrainerVenv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $script:TrainerVenvPython)) {
        Stop-WithFailure "The virtual environment could not be created."
    }
    # Until the packages are complete and checked, no start may use this folder.
    New-Item -ItemType File -Force -Path $script:TrainerVenvUnfinished | Out-Null
}
$python = $script:TrainerVenvPython
Write-Host "Python: $python"

Write-Step "Choosing the PyTorch build (CPU or GPU)"
$gpuNames = Get-NvidiaGpuNames
if ($Backend -eq "auto") {
    if ($gpuNames.Count -gt 0) {
        $Backend = "cuda"
    }
    else {
        Write-Host "No NVIDIA GPU was detected. Installing the CPU build of PyTorch."
        $Backend = "cpu"
    }
}
$requirementsFile = "requirements/$Backend.txt"
if ($Backend -eq "cuda") {
    $requirementsFile = Get-CudaRequirementsFile -GpuNames $gpuNames
    if ($requirementsFile -eq "requirements/cuda-legacy.txt") {
        Test-NvidiaDriver -MinimumBranch 525 -CudaLabel "CUDA 12.6"
    }
    else {
        Test-NvidiaDriver -MinimumBranch 580 -CudaLabel "CUDA 13.0"
    }
}

Write-Step "Installing packages from $requirementsFile (several GB the first time)"
$null = Invoke-Pip -Python $python -Arguments @("install", "--upgrade", "pip")
$code = Invoke-Pip -Python $python -Arguments @("install", "-r", $requirementsFile)
if ($code -ne 0) {
    Stop-WithFailure "Package installation failed for the $Backend backend. Check the internet connection and the messages above, then run the installer again."
}

Write-Step "Verifying the installation"
$verificationArguments = @("scripts/verify_installation.py")
if ($Backend -eq "cuda") {
    $verificationArguments += "--require-cuda"
}
& $python @verificationArguments
if ($LASTEXITCODE -ne 0) {
    Stop-WithFailure "Installation verification failed. See the message above."
}

if (-not $NoWeights) {
    Write-Step "Downloading pretrained model weights (so the first training does not wait for them)"
    $weightArguments = @("scripts/download_weights.py")
    if ($AllWeights) {
        $weightArguments += "--all"
    }
    & $python @weightArguments
    if ($LASTEXITCODE -ne 0) {
        Add-SetupWarning "Some pretrained weights could not be downloaded. They are downloaded at the first training instead, which then needs an internet connection."
    }
}

if (Test-Path -LiteralPath $script:TrainerVenvUnfinished) {
    Remove-Item -LiteralPath $script:TrainerVenvUnfinished -Force
}
Save-TrainerState -Python $python -Type "venv" -SelectedBackend $Backend -RequirementsFile $requirementsFile

$shortcutCreated = $false
if (-not $NoShortcut) {
    Write-Step "Creating the desktop and Start menu shortcuts"
    try {
        & (Join-Path $PSScriptRoot "create_shortcut.ps1") -PythonPath $python
        $desktopShortcut = Join-Path ([Environment]::GetFolderPath("Desktop")) "AIGAIKAN Trainer.lnk"
        if (-not (Test-Path -LiteralPath $desktopShortcut -PathType Leaf)) {
            throw "No shortcut was found at $desktopShortcut afterwards."
        }
        $shortcutCreated = $true
    }
    catch {
        # Everything else is installed; a missing shortcut must not look like a failed installation.
        Add-SetupWarning "The desktop shortcut could not be created ($($_.Exception.Message)). Start with 'Start AIGAIKAN Trainer.bat', which tries again."
    }
}

Write-Host ""
Write-Host "INSTALLATION COMPLETE" -ForegroundColor Green
if ($script:Warnings.Count -gt 0) {
    Write-Host ""
    Write-Host "Please note:" -ForegroundColor Yellow
    foreach ($warning in $script:Warnings) {
        Write-Host " - $warning" -ForegroundColor Yellow
    }
}
Write-Host ""
if ($NoShortcut -or -not $shortcutCreated) {
    Write-Host "Start the application with 'Start AIGAIKAN Trainer.bat'."
}
else {
    Write-Host "Start the application with the 'AIGAIKAN Trainer' shortcut on the desktop."
}
Write-Host "Every start checks for a newer version and installs it automatically."
if ($oldEnvironment) {
    # Never removed here: it is several GB, but it may be in use for something else.
    Write-Host ""
    Write-Host "AIGAIKAN Trainer does not use Conda any more. The old environment is still on this PC and can be deleted:"
    Write-Host "  $oldEnvironment"
    Write-Host "  conda env remove --prefix `"$oldEnvironment`""
}
if ($StartAfter) {
    Start-Trainer -Python $python
}
