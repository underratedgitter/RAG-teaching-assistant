"""The Windows launcher keeps the checks scripts/start.sh makes.

PowerShell is not available on every machine that runs this suite, so these
read the scripts. The Windows CI job runs start.ps1 for real.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
BASH = (ROOT / "scripts" / "start.sh").read_text(encoding="utf-8")
POWERSHELL = (ROOT / "scripts" / "start.ps1").read_text(encoding="utf-8")

# One entry per check or step start.sh makes, in the words both scripts share.
SHARED_STEPS = [
    "requirements.txt",
    ".requirements.sha256",
    "(3, 11) <= sys.version_info[:2] <= (3, 14)",
    "uv",
    "preflight.py",
    "import tkinter",
    "import dashboard",
    "RAG_NO_GUI",
    "Starting the dashboard",
]


@pytest.mark.parametrize("step", SHARED_STEPS)
def test_start_ps1_makes_the_check_start_sh_makes(step):
    assert step in BASH
    assert step in POWERSHELL


def test_start_ps1_keeps_the_failure_exit_status():
    """start.sh dies with exit 1; so does the Windows launcher."""
    assert "exit 1" in POWERSHELL


def test_double_click_wrapper_runs_start_ps1_past_the_execution_policy():
    wrapper = (ROOT / "start.bat").read_text(encoding="utf-8")
    assert "-ExecutionPolicy Bypass" in wrapper
    assert "scripts\\start.ps1" in wrapper
