"""`python dashboard.py` in a throwaway checkout, with a stand-in for Tk."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]

# Tk may be missing here, and the startup checks may start a real Ollama, so
# both are replaced before the script runs as __main__.
RUN = """
import runpy, sys
from unittest.mock import MagicMock
sys.modules["tkinter"] = MagicMock()
sys.path.insert(0, ".")
from rag_assistant.dashboard import RAGDashboard
RAGDashboard._startup = lambda self: None
runpy.run_path("dashboard.py", run_name="__main__")
sys.modules["tkinter"].Tk.return_value.mainloop.assert_called_once_with()
"""


def test_the_window_works_on_the_folder_that_holds_the_script(tmp_path):
    shutil.copy(ROOT / "dashboard.py", tmp_path)
    shutil.copytree(ROOT / "rag_assistant", tmp_path / "rag_assistant",
                    ignore=shutil.ignore_patterns("__pycache__"))
    result = subprocess.run([sys.executable, "-c", RUN], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "Error during initialization" not in result.stdout
    for name in ("videos", "audios", "jsons"):
        assert (tmp_path / name).is_dir()
        assert not (tmp_path / "rag_assistant" / name).exists()
