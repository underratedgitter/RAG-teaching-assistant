"""Stage 2: transcribe the audio in audios/ to jsons/ with faster-whisper.

The code lives in rag_assistant.transcribe; this script is the command-line entry
point the launchers and the dashboard run.
"""
from rag_assistant import preflight

preflight.require(whisper=True)    # before the package reads its settings

from rag_assistant.transcribe import main  # noqa: E402

main()
