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
from .keywords import context_of, searchable

# How many of the best chunks the model reads.
RERANK_DEPTH = 24

# What the model is assumed to read when its tokenizer cannot be asked: 512
# tokens, the usual size, less 8 for the special tokens and the line break
# after the context. A token is taken to be one byte. Most are longer, so this
# cuts more context than it has to, but not the chunk.
UNCOUNTED_BYTES = 512 - 8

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


def _passage(question, chunk, tokenizer):
    """The text the model reads for a chunk: its searchable text, with the context cut to fit.

    The model cuts what is over its limit from the end, where the chunk's own
    words are, so the context only gets the room the question and they leave.
    """
    context, text = context_of(chunk), searchable({**chunk, "context": ""})
    if not context:
        return text
    if tokenizer is None or not tokenizer.truncation:
        room = max(UNCOUNTED_BYTES - len(f"{question}{text}".encode()), 0)
        return searchable({**chunk, "context": context.encode()[:room].decode(errors="ignore")})

    limit = tokenizer.truncation["max_length"]

    def size(passage):
        return sum(tokenizer.encode(question, passage).attention_mask)

    ends = [end for _, end in tokenizer.encode(context, add_special_tokens=False).offsets if end]
    ends = ends[:max(limit - size(text), 0)]
    while ends:
        passage = searchable({**chunk, "context": context[:ends.pop()]})
        if size(passage) < limit:       # at the limit, it may have been cut to it
            return passage
    return text


def reorder(question, chunks, log):
    """The positions of `chunks`, best answer to `question` first; unchanged if the model cannot be used."""
    encoder, problem = _load()
    if encoder is not None:
        try:
            tokenizer = getattr(getattr(encoder, "model", None), "tokenizer", None)
            passages = [_passage(question, chunk, tokenizer) for chunk in chunks]
            scores = [float(score) for score in encoder.rerank(question, passages)]
            return sorted(range(len(chunks)), key=scores.__getitem__, reverse=True)
        except Exception as e:          # the runtime failed on this input; the search order still answers
            problem = f"{RERANK_MODEL} failed: {e}"
    log(f"Not reranked: {problem}")
    return list(range(len(chunks)))
