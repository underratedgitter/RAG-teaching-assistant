"""The web app: `python webapp.py`, then open the address it prints.

The code lives in rag_assistant.web; this script is its command-line entry
point. It serves this folder's library on this computer only.
"""
import sys

from rag_assistant import preflight

preflight.require()    # settings are checked before the package reads them

try:
    from rag_assistant.web import main
except ImportError as e:
    sys.exit(f"[ERROR] The web app needs more packages ({e.name}): pip install -r requirements-web.txt")

main()
