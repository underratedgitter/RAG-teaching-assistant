"""Local lecture Q&A: videos to transcripts to an index to answers with timestamps.

The pipeline is four modules with no user interface in them, so a window, a
web server or a script can drive the same code:

    ingest      videos/ -> audios/   (ffmpeg)
    transcribe  audios/ -> jsons/    (faster-whisper)
    index       jsons/  -> chunks.json + embedding_matrix.npy   (Ollama embeddings)
    answer      load that index and answer a question from it   (Ollama)

The first three are stages that work on the library folder they run in (the
current directory) and return the exit code the old scripts used: 0 all ok,
2 partial failure, 1 nothing processed. Each prints `PROGRESS done/total` lines.
`answer` takes the library folder as an argument. Settings come from the
environment, read once when `rag_assistant.config` is imported.

Importing the package imports nothing heavy; import the module you need.
"""
