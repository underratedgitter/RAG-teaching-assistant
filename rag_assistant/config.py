"""Settings every part of the pipeline shares, read from the environment.

Read once, at import. Callers that want a bad value reported as a message
rather than a traceback run `preflight.check_config()` (or `require`) first,
as the launcher, the scripts and the dashboard do.
"""
import os

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
# Seconds to wait for Ollama to embed a request or write an answer. A cold
# model on a slow machine can need longer than the default.
OLLAMA_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "120"))
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
ANSWER_MODEL = os.environ.get("ANSWER_MODEL", "qwen2.5:1.5b")

# The cross-encoder that reorders the best chunks before they reach the answer
# model; empty for none. See rerank.py.
RERANK_MODEL = os.environ.get("RERANK_MODEL", "").strip()

# "1" has the index stage describe each section of a lecture and search the
# description with the chunk. See context.py.
CHUNK_CONTEXT = os.environ.get("CHUNK_CONTEXT", "").strip() == "1"

# nomic-embed-text and EmbeddingGemma (1 and 2) are trained with task
# prefixes, and rank badly without them; Ollama does not add them. Other
# embedding models take the raw text. DOCUMENT_PREFIX is what the index stage
# embeds chunks with, QUERY_PREFIX what a question is embedded with, and the
# loader refuses an index built with another document prefix.
DOCUMENT_PREFIX = (
    "search_document: " if EMBED_MODEL.startswith("nomic-embed-text")
    else "title: none | text: " if EMBED_MODEL.startswith("embeddinggemma")
    else ""
)
QUERY_PREFIX = (
    "search_query: " if EMBED_MODEL.startswith("nomic-embed-text")
    else "task: search result | query: " if EMBED_MODEL.startswith("embeddinggemma")
    else ""
)

# Where the index is kept for search: "files" (chunks.json and a matrix held in
# memory) or "sqlite" (also a vectors.db that is read a block at a time). See
# vectorstore.py. A library with no vectors.db uses the files either way.
VECTOR_STORE = os.environ.get("VECTOR_STORE", "files")

# Stage exit code when some inputs failed but the rest were processed: the run
# continues with what succeeded instead of stopping.
PARTIAL_FAILURE = 2
