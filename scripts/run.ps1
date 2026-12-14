[CmdletBinding()]
param(
	[string]$EnvironmentName = "anomalib-trainer"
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
	throw "Conda was not found. Run scripts/setup.ps1 after installing Miniconda or Anaconda."
}
& $conda.Source run --live-stream --name $EnvironmentName python -m app.main
