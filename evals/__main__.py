"""`python -m evals` (or `make eval`): see evals/run.py."""
import sys

from rag_assistant import preflight

preflight.require()    # settings are checked before the package reads them

from .run import main  # noqa: E402

sys.exit(main())
