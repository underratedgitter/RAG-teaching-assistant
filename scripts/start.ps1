# One command from a fresh clone to a running dashboard on Windows: make the
# virtualenv, install what requirements.txt asks for, check ffmpeg and Ollama,
# then launch. It mirrors scripts/start.sh and is safe to run again: it only
# installs when requirements.txt has changed.
#
#   powershell -ExecutionPolicy Bypass -File scripts\start.ps1
#
#   $env:RAG_NO_GUI = '1'     set everything up and check that the dashboard
#                             imports, without opening the window (CI)
#   $env:RAG_AUTO_PULL = '1'  pull missing Ollama models without asking

Set-Location (Split-Path -Parent $PSScriptRoot)

$venv = '.venv'
$py = Join-Path $venv 'Scripts\python.exe'
$stamp = Join-Path $venv '.requirements.sha256'

function Say([string]$Message) { Write-Host "==> $Message" }
function Die([string]$Message) {
    [Console]::Error.WriteLine("error: $Message")
    exit 1
}

function Test-InRange([string]$Exe, [string[]]$Prefix = @()) {
    if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) { return $false }
    & $Exe @Prefix -c 'import sys; sys.exit(not ((3, 11) <= sys.version_info[:2] <= (3, 14)))' 2>$null
    return $LASTEXITCODE -eq 0
}

function New-Venv {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        Say "Creating $venv with uv"
        uv venv --quiet --python '>=3.11,<3.15' $venv
        if ($LASTEXITCODE -ne 0) { Die "uv could not create $venv (error above)." }
        return
    }
    # py is the launcher python.org installs; it picks a version by number.
    $candidates = @(
        @('py', '-3.13'), @('py', '-3.12'), @('py', '-3.14'), @('py', '-3.11'),
        @('python3'), @('python')
    )
    foreach ($candidate in $candidates) {
        $prefix = @($candidate | Select-Object -Skip 1)
        if (Test-InRange $candidate[0] $prefix) {
            Say "Creating $venv with $($candidate -join ' ')"
            & $candidate[0] @prefix -m venv $venv
            if ($LASTEXITCODE -ne 0) { Die "Creating $venv failed (error above)." }
            return
        }
    }
    Die 'Python 3.11 to 3.14 not found. Install it from https://www.python.org/downloads/ or install uv (https://docs.astral.sh/uv/) and run this again.'
}

function Get-RequirementsHash { (Get-FileHash -Algorithm SHA256 requirements.txt).Hash.ToLower() }

function Install-Requirements {
    Say 'Installing requirements'
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv pip install --quiet --python $py -r requirements.txt
    } else {
        & $py -m pip install --quiet --disable-pip-version-check -r requirements.txt
    }
    if ($LASTEXITCODE -ne 0) {
        Die "Installing requirements failed (error above). Check your internet connection first: the packages download once. If you are online, a Python with no prebuilt wheels for your machine is the usual cause: delete $venv and run this again with Python 3.11 to 3.13, or with uv installed, which fetches one."
    }
    Set-Content -Path $stamp -Value (Get-RequirementsHash) -Encoding ascii
}

if (-not (Test-Path $py)) { New-Venv }
if (-not (Test-InRange $py)) {
    Die "$venv uses a Python outside 3.11 to 3.14. Delete it (Remove-Item -Recurse -Force $venv) and run this again."
}

if (-not (Test-Path $stamp) -or (Get-Content $stamp -Raw).Trim() -ne (Get-RequirementsHash)) {
    Install-Requirements
}

Say 'Checking ffmpeg, Ollama and models'
& $py preflight.py
if ($LASTEXITCODE -ne 0) {
    Say 'Something above is missing. The dashboard still opens, but processing or answering needs it.'
}

$noGui = $env:RAG_NO_GUI -eq '1'

if (-not $noGui) {
    # Without Tk the window cannot open; say so here instead of ending in a traceback.
    & $py -c 'import tkinter' 2>$null
    if ($LASTEXITCODE -ne 0) {
        Die "This Python has no tkinter, which the dashboard window needs. Reinstall Python from python.org with 'tcl/tk and IDLE' ticked, and run this again. With uv installed, delete $venv first so it can fetch a Python that includes Tk."
    }
}

if ($noGui) {
    & $py -c 'import dashboard'
    if ($LASTEXITCODE -ne 0) {
        Die 'dashboard.py does not import. If the error mentions tkinter, reinstall Python from python.org with ''tcl/tk and IDLE'' ticked.'
    }
    Say 'RAG_NO_GUI=1: setup finished and the dashboard imports; not opening the window.'
    exit 0
}

Say 'Starting the dashboard'
& $py dashboard.py
exit $LASTEXITCODE
