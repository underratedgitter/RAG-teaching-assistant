"""scripts/start.sh against a throwaway checkout and a stand-in Python.

The stand-in forwards to the real interpreter, except that it can be told to
fail the way a Python without Tk or without network access fails, so the
launcher's messages are tested without breaking this machine's Python.
"""
import hashlib
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

START = Path(__file__).parents[1] / "scripts" / "start.sh"
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(BASH is None, reason="the launcher needs bash")


def _checkout(tmp_path, *, installed=True, no_tk=False, no_pip=False):
    """A minimal repo around a copy of start.sh, with a fake .venv/bin/python."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(START, tmp_path / "scripts" / "start.sh")
    requirements = b"requests\n"
    (tmp_path / "requirements.txt").write_bytes(requirements)
    (tmp_path / "preflight.py").write_text("print('ok       preflight stub')\n", encoding="utf-8")
    (tmp_path / "dashboard.py").write_text("print('DASHBOARD OPENED')\n", encoding="utf-8")
    venv = tmp_path / ".venv"
    (venv / "bin").mkdir(parents=True)
    python = venv / "bin" / "python"
    python.write_text(
        "#!/bin/sh\n"
        + ('case "$*" in *"import tkinter"*) echo "No module named _tkinter" >&2; exit 1;; esac\n' if no_tk else "")
        + ('case "$*" in *"-m pip"*) echo "Could not resolve host" >&2; exit 1;; esac\n' if no_pip else "")
        + f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    python.chmod(python.stat().st_mode | stat.S_IXUSR)
    if installed:
        (venv / ".requirements.sha256").write_text(hashlib.sha256(requirements).hexdigest() + "\n", encoding="utf-8")
    return tmp_path


def _launch(repo, **env):
    # A PATH of system directories only keeps a developer's uv out of the run.
    full_env = {"PATH": "/usr/bin:/bin", "HOME": str(repo), **env}
    return subprocess.run([BASH, str(repo / "scripts" / "start.sh")], cwd=repo, env=full_env,
                          capture_output=True, text=True, timeout=60)


def test_opens_the_dashboard_when_everything_is_in_place(tmp_path):
    pytest.importorskip("tkinter", exc_type=ImportError)    # the launcher stops without it, by design
    result = _launch(_checkout(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "DASHBOARD OPENED" in result.stdout


def test_missing_tk_stops_before_the_window_with_the_package_to_install(tmp_path):
    """Without this check the launcher ended in a bare ModuleNotFoundError traceback."""
    result = _launch(_checkout(tmp_path, no_tk=True))
    assert result.returncode == 1
    assert "DASHBOARD OPENED" not in result.stdout
    assert "tkinter" in result.stderr
    assert "brew install python-tk" in result.stderr
    assert "python3-tk" in result.stderr


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
@pytest.mark.parametrize("has_venv, expected", [(False, "python3 preflight.py"), (True, ".venv/bin/python preflight.py")])
def test_make_check_runs_before_the_venv_exists(tmp_path, has_venv, expected):
    """make check used to fail with 'No such file' on a fresh clone."""
    shutil.copy(START.parents[1] / "Makefile", tmp_path / "Makefile")
    if has_venv:
        python = tmp_path / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text("#!/bin/sh\n", encoding="utf-8")
        python.chmod(python.stat().st_mode | stat.S_IXUSR)
    result = subprocess.run(["make", "-n", "check"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


def test_failed_install_mentions_the_network(tmp_path):
    if shutil.which("uv", path="/usr/bin:/bin"):
        pytest.skip("uv in a system directory takes the uv install path")
    result = _launch(_checkout(tmp_path, installed=False, no_pip=True))
    assert result.returncode == 1
    assert "internet connection" in result.stderr
