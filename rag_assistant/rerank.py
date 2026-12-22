"""An optional second look at the best chunks, by a model that reads each with the question.

Search compares a question and a chunk that were embedded apart. A
cross-encoder reads the two together, which orders them better but is too slow
for a whole library, so it only sees the chunks search put first. It is off
unless RERANK_MODEL names a model, and needs requirements-rerank.txt. When the
package or the model is not there, answers use the search order.
"""
import sys
import threading

from .config import RERANK_MODEL

# How many of the best chunks the model reads.
RERANK_DEPTH = 24

_lock = threading.Lock()
_loaded = {}        # model name -> (the encoder, or None; why there is none)


def _load():
    """The encoder for RERANK_MODEL, loaded once: a failure is not tried again on every question."""
    with _lock:
        if RERANK_MODEL not in _loaded:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
                _loaded[RERANK_MODEL] = TextCrossEncoder(RERANK_MODEL), None
            except ImportError:
                _loaded[RERANK_MODEL] = None, "fastembed is not installed (pip install -r requirements-rerank.txt)"
            except Exception as e:      # an unknown name, no network, a damaged model file
                _loaded[RERANK_MODEL] = None, f"{RERANK_MODEL} could not be loaded: {e}"
            problem = _loaded[RERANK_MODEL][1]
            if problem:     # once, for the web app, which shows no progress log
                print(f"[WARNING] Not reranking: {problem}", file=sys.stderr)
        return _loaded[RERANK_MODEL]


def reorder(question, texts, log):
    """The positions of `texts`, best answer to `question` first; unchanged if the model cannot be used."""
    encoder, problem = _load()
    if encoder is not None:
        try:
            scores = [float(score) for score in encoder.rerank(question, texts)]
            return sorted(range(len(texts)), key=scores.__getitem__, reverse=True)
        except Exception as e:          # the runtime failed on this input; the search order still answers
            problem = f"{RERANK_MODEL} failed: {e}"
    log(f"Not reranked: {problem}")
    return list(range(len(texts)))
