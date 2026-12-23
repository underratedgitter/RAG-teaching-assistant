"""Stage 3: chunk and embed the transcripts in jsons/ and save the index.

The code lives in rag_assistant.index; this script is the command-line entry
point the launchers and the dashboard run.
"""
from rag_assistant import preflight

preflight.require(embeddings=True)    # before the package reads its settings

from rag_assistant.index import main  # noqa: E402

main()
