[CmdletBinding()]
param(
    # auto: use the NVIDIA GPU when this PC has one, otherwise the CPU.
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Backend = "auto",
    [string]$EnvironmentName = "anomalib-trainer",
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"

$conda = Get-Command conda -ErrorAction SilentlyContinue
if (-not $conda) {
    # Miniconda is often installed without being added to PATH.
    $condaCandidates = @(
        "$env:ProgramData\miniconda3\Scripts\conda.exe",
        "$env:ProgramData\anaconda3\Scripts\conda.exe",
        "$env:USERPROFILE\miniconda3\Scripts\conda.exe",
        "$env:USERPROFILE\anaconda3\Scripts\conda.exe",
        "$env:LOCALAPPDATA\miniconda3\Scripts\conda.exe"
    )
    $condaPath = $condaCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($condaPath) {
        $conda = [pscustomobject]@{ Source = $condaPath }
    }
}
if (-not $conda) {
    throw "Conda was not found. Install Miniconda or Anaconda, then rerun setup."
}

function Test-CondaEnvironment {
    $environmentList = & $conda.Source env list --json | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) {
        throw "Conda could not list available environments."
    }

    return $null -ne ($environmentList.envs | Where-Object {
        (Split-Path $_ -Leaf) -ieq $EnvironmentName
    })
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
    $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $nvidiaSmi) {
        Write-Warning "nvidia-smi was not found, so the NVIDIA driver version could not be checked."
        return
    }
    $driverVersion = (& $nvidiaSmi.Source --query-gpu=driver_version --format=csv,noheader 2>$null | Select-Object -First 1)
    if (-not $driverVersion) {
        Write-Warning "The NVIDIA driver version could not be read."
        return
    }
    $driverVersion = "$driverVersion".Trim()
    $branch = 0
    if (-not [int]::TryParse($driverVersion.Split(".")[0], [ref]$branch)) {
        return
    }
    if ($branch -lt $MinimumBranch) {
        Write-Warning ("NVIDIA driver $driverVersion is too old for the $CudaLabel build of PyTorch. " +
            "Install NVIDIA driver $MinimumBranch or newer (https://www.nvidia.com/drivers), then rerun this script. " +
            "Until then the application trains on the CPU.")
    }
    else {
        Write-Host "NVIDIA driver $driverVersion is new enough for the $CudaLabel build."
    }
}

function Get-CudaRequirementsFile {
    try {
        $nvidiaNames = Get-CimInstance Win32_VideoController -ErrorAction Stop |
            Where-Object { $_.Name -match "NVIDIA" } |
            Select-Object -ExpandProperty Name
    }
    catch {
        Write-Warning "Could not detect the NVIDIA GPU. Installing the CUDA 13.0 build."
        return "requirements/cuda.txt"
    }

    # GTX 900/1000-series and older are not included in the CUDA 13.0 build of PyTorch.
    if ($nvidiaNames | Where-Object { $_ -match "GTX\s+(9|10)\d{2}|GT\s+\d{3,4}|Quadro\s+[KMP]\d{3,4}" }) {
        Write-Host "Detected older NVIDIA GPU: $($nvidiaNames -join ', ')"
        Write-Host "Installing PyTorch 2.14.1 with CUDA 12.6 support (not verified on project hardware)."
        return "requirements/cuda-legacy.txt"
    }

    # RTX 20-, 30-, 40- and 50-series (and GTX 16-series) all use the CUDA 13.0 build.
    Write-Host "Detected NVIDIA GPU: $($nvidiaNames -join ', ')"
    Write-Host "Installing PyTorch 2.14.1 with CUDA 13.0 support."
    return "requirements/cuda.txt"
}

$environmentExists = Test-CondaEnvironment
if ($Recreate -and $environmentExists) {
    & $conda.Source env remove --name $EnvironmentName --yes
    if ($LASTEXITCODE -ne 0) {
        throw "Conda could not remove environment '$EnvironmentName'."
    }
    $environmentExists = $false
}

if (-not $environmentExists) {
    & $conda.Source env create --file environment.yml --name $EnvironmentName
    if ($LASTEXITCODE -ne 0) {
        throw "Conda could not create environment '$EnvironmentName'."
    }
}

if ($Backend -eq "auto") {
    $detectedGpus = Get-NvidiaGpuNames
    if ($detectedGpus.Count -gt 0) {
        $Backend = "cuda"
    }
    else {
        Write-Host "No NVIDIA GPU was detected. Installing the CPU build of PyTorch."
        $Backend = "cpu"
    }
}

$requirementsFile = "requirements/$Backend.txt"
if ($Backend -eq "cuda") {
    $requirementsFile = Get-CudaRequirementsFile
    if ($requirementsFile -eq "requirements/cuda-legacy.txt") {
        Test-NvidiaDriver -MinimumBranch 525 -CudaLabel "CUDA 12.6"
    }
    else {
        Test-NvidiaDriver -MinimumBranch 580 -CudaLabel "CUDA 13.0"
    }
}

& $conda.Source run --name $EnvironmentName python -m pip install --upgrade pip
& $conda.Source run --name $EnvironmentName python -m pip install -r $requirementsFile
if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed for the $Backend backend."
}
$verificationArguments = @("scripts/verify_installation.py")
if ($Backend -eq "cuda") {
    $verificationArguments += "--require-cuda"
}
& $conda.Source run --name $EnvironmentName python @verificationArguments
if ($LASTEXITCODE -ne 0) {
    throw "Installation verification failed."
}
Write-Host ""
Write-Host "Setup complete. Start the application with:"
Write-Host "  powershell -ExecutionPolicy Bypass -File scripts/run.ps1 -EnvironmentName $EnvironmentName"
