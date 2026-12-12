"""Entry point for `python preflight.py` (the launchers, `make check`); the checks live in rag_assistant.preflight.

Imported as `preflight`, this file is that module, so existing imports and
patches keep working.
"""
import sys

from rag_assistant import preflight

if __name__ == "__main__":
    sys.exit(preflight.main())
else:
    sys.modules[__name__] = preflight
