"""Keyword search over the chunks: BM25, the ranking full-text search engines use.

Embeddings place a question near passages that mean the same, but blur exact
terms: an acronym, a function name, a formula's name. BM25 ranks by the
question's own words, a rare word counting for more than a common one. It runs
in memory from the chunk text, so it needs no model, service or download.
"""
import re
from array import array
from collections import Counter

import numpy as np

# The usual BM25 constants: how soon repeating a word stops helping, and how
# much a long chunk is marked down.
K1 = 1.5
B = 0.75

# Runs of anything but spaces and punctuation, with "_" kept for identifiers.
# Not \w+: that breaks a Hindi word at every vowel sign.
_WORD = re.compile(r"[^\s!-/:-@\[-^`{-~\u00a0-\u00bf\u0964\u0965\u2000-\u206f\u3000-\u303f]+")


def words(text):
    """The words of a text as they are matched: case is ignored."""
    return _WORD.findall(text.casefold())


def context_of(chunk):
    """A chunk record's context, or "": a table with context in only some rows holds NaN in the others."""
    context = chunk.get("context")
    return context if isinstance(context, str) else ""


def searchable(chunk):
    """The text a chunk record is found by: its own, after its context if it has one (see context.py)."""
    text, context = str(chunk.get("text", "")), context_of(chunk)
    return f"{context}\n{text}" if context else text


class KeywordIndex:
    """The words of every text, ready to score a question against all of them."""

    def __init__(self, texts):
        self._ids = {}           # word -> its number
        lengths, ids, rows, times = array("I"), array("I"), array("I"), array("I")
        for i, text in enumerate(texts):
            counts = Counter(words(text))
            lengths.append(counts.total())
            for word, count in counts.items():
                ids.append(self._ids.setdefault(word, len(self._ids)))
                rows.append(i)
                times.append(count)
        # Flat arrays sorted by word, not a list per word: most words are in
        # one text, and a Python object for each would outweigh the text.
        order = np.argsort(np.asarray(ids), kind="stable")
        self._rows = np.asarray(rows)[order]
        self._times = np.asarray(times, dtype=np.float32)[order]
        self._ends = np.cumsum(np.bincount(np.asarray(ids, dtype=np.intp), minlength=len(self._ids)))
        self._size = len(lengths)
        average = max(sum(lengths) / max(self._size, 1), 1.0)
        self._length_penalty = K1 * (1 - B + B * np.asarray(lengths, dtype=np.float32) / average)

    def scores(self, question):
        """The BM25 score of each text for `question`, 0 where it shares no telling word.

        A word found in half of the texts or more, such as "the", tells them
        apart no better than chance and is ignored.
        """
        out = np.zeros(self._size, dtype=np.float32)
        for word in set(words(question)):
            if word not in self._ids:
                continue
            n = self._ids[word]
            found = slice(self._ends[n - 1] if n else 0, self._ends[n])
            rows, times = self._rows[found], self._times[found]
            if len(rows) >= self._size / 2:
                continue
            rarity = np.log(1 + (self._size - len(rows) + 0.5) / (len(rows) + 0.5))
            out[rows] += rarity * times * (K1 + 1) / (times + self._length_penalty[rows])
        return out
