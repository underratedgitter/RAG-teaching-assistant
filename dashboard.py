"""The desktop window: `python dashboard.py`, or scripts/start.sh.

The code lives in rag_assistant.dashboard; this script is its command-line
entry point.
"""
import sys
from pathlib import Path

from rag_assistant.backup import BackupError, library_in_use
from rag_assistant.dashboard import main

if __name__ == "__main__":
    try:
        with library_in_use(Path(__file__).parent):
            main()
    except BackupError as e:
        sys.exit(f"[ERROR] {e}")
