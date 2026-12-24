"""An optional second look at the best chunks, by a model that reads each with the question.

Search compares a question and a chunk that were embedded apart. A
cross-encoder reads the two together, which orders them better but is too slow
for a whole library, so it only sees the chunks search put first. It is off
unless RERANK_MODEL names a model, and needs requirements-rerank.txt. When the
package or the model is not there, answers use the search order.
"""
import sys
import threading
import unicodedata

from .config import RERANK_MODEL
from .keywords import context_of, searchable

# How many of the best chunks the model reads.
RERANK_DEPTH = 24

# What the model is assumed to read when its tokenizer cannot be asked: 512
# tokens, the usual size, less 8 for the special tokens and the line break
# after the context. A token is taken to be one byte. Most are longer, so this
# cuts more than it has to, but not the chunk.
UNCOUNTED_BYTES = 512 - 8

# What is over the model's limit is given up in this order: the context, then
# the question down to this many tokens (some 45 English words), then the end
# of the chunk. Without a tokenizer these are counted as four bytes each, the
# usual size in English: at one byte, ordinary questions would be cut.
MIN_QUESTION = 64
BYTES_PER_TOKEN = 4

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


def _joined(before, after):
    """Whether two neighbouring characters are drawn as one, such as a Hindi letter and its vowel sign."""
    return (unicodedata.category(after) in ("Mn", "Mc", "Me", "Cf")     # marks, and the joiners inside emoji
            or "\U0001f3fb" <= after <= "\U0001f3ff"                    # skin tones
            or before == "\u200d" or unicodedata.combining(before) == 9)     # after a joiner or a virama


def _cut(text, end):
    """`text` up to `end`, or up to the letter before if that would part a letter from its marks.

    That is nothing when not even the first letter fits with its marks.
    """
    while 0 < end < len(text) and _joined(text[end - 1], text[end]):
        end -= 1
    return text[:end]


def _end(text, room):
    """How many characters of `text` fit in `room` UTF-8 bytes."""
    return len(text.encode()[:max(room, 0)].decode(errors="ignore"))


def _own_text(chunk):
    """A chunk's searchable text without its context."""
    return searchable({**chunk, "context": ""})


def _question(question, chunks, tokenizer):
    """The question as the model reads it: whole, or cut so that the longest chunk keeps its end.

    Every chunk is read with the same words, so that their scores compare. The
    question is never cut below MIN_QUESTION tokens, less what it takes to end
    on a whole letter, and never dropped: if no whole letter fits, one is split.
    A chunk that is too long even beside that loses its own end, which the model
    cuts off.
    """
    if tokenizer is None:
        longest = max((len(_own_text(chunk).encode()) for chunk in chunks), default=0)
        end = _end(question, max(UNCOUNTED_BYTES - longest, MIN_QUESTION * BYTES_PER_TOKEN))
        return _cut(question, end) or question[:end]

    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def size(text):
        return sum(tokens(text).attention_mask)

    if size(question) <= MIN_QUESTION:
        return question
    # One token stays free: _passage takes a pair at the limit for one that was cut.
    window = tokenizer.truncation["max_length"] - tokenizer.num_special_tokens_to_add(True) - 1
    room = max(window - max((size(_own_text(chunk)) for chunk in chunks), default=0), MIN_QUESTION)
    if size(question) <= room:
        return question
    ends = [end for _, end in tokens(question).offsets if end][:room]
    # Cut text can split into more tokens than it had, so what is left is counted again.
    while ends:
        end = ends.pop()
        cut = _cut(question, end) or question[:end]
        if size(cut) <= room:
            return cut
    return question


def _passage(question, chunk, tokenizer):
    """The text the model reads for a chunk: its searchable text, with the context cut to fit.

    The model cuts what is over its limit from the end, where the chunk's own
    words are, so the context only gets the room the question and they leave.
    """
    context, text = context_of(chunk), _own_text(chunk)
    if not context:
        return text
    if tokenizer is None:
        room = UNCOUNTED_BYTES - len(f"{question}{text}".encode())
        return searchable({**chunk, "context": _cut(context, _end(context, room))})

    limit = tokenizer.truncation["max_length"]

    def size(passage):
        return sum(tokenizer.encode(question, passage).attention_mask)

    ends = [end for _, end in tokenizer.encode(context, add_special_tokens=False).offsets if end]
    ends = ends[:max(limit - size(text), 0)]
    while ends:
        passage = searchable({**chunk, "context": _cut(context, ends.pop())})
        if size(passage) < limit:       # at the limit, it may have been cut to it
            return passage
    return text


def reorder(question, chunks, log):
    """The positions of `chunks`, best answer to `question` first; unchanged if the model cannot be used."""
    encoder, problem = _load()
    if encoder is not None:
        try:
            tokenizer = getattr(getattr(encoder, "model", None), "tokenizer", None)
            if tokenizer is not None and not tokenizer.truncation:
                tokenizer = None        # it does not know the model's limit
            asked = _question(question, chunks, tokenizer)
            passages = [_passage(asked, chunk, tokenizer) for chunk in chunks]
            scores = [float(score) for score in encoder.rerank(asked, passages)]
            return sorted(range(len(chunks)), key=scores.__getitem__, reverse=True)
        except Exception as e:          # the runtime failed on this input; the search order still answers
            problem = f"{RERANK_MODEL} failed: {e}"
    log(f"Not reranked: {problem}")
    return list(range(len(chunks)))
