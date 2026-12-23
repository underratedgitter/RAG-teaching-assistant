"""Stage 1: convert the videos in videos/ to audio in audios/.

The code lives in rag_assistant.ingest; this script is the command-line entry
point the launchers and the dashboard run.
"""
from rag_assistant import preflight

preflight.require(ffmpeg=True)    # before the package reads its settings

from rag_assistant.ingest import main  # noqa: E402

main()
