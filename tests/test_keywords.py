"""Keyword search, and how its results join the embedding search's."""
import numpy as np
import pandas as pd
import pytest

from rag_assistant import answer
from rag_assistant.keywords import KeywordIndex, words

TEXTS = [
    "The page table maps a page to a frame.",
    "The TLB caches the page table, and a TLB miss is slow.",
    "The scheduler picks the next process.",
    "The disk stores the blocks of a file.",
    "The process asks the kernel for memory, and long after that it goes on about the TLB once more in passing.",
]


def test_only_texts_with_the_word_score_and_the_one_about_it_scores_most():
    scores = KeywordIndex(TEXTS).scores("What is a tlb?")

    assert np.flatnonzero(scores).tolist() == [1, 4]
    assert scores[1] > scores[4]


def test_a_rare_word_counts_for_more_than_a_common_one():
    texts = ["about paging", "about paging", "about kernels", "about files", "about disks"]

    scores = KeywordIndex(texts).scores("paging kernels")

    assert scores[2] > scores[0] > 0


@pytest.mark.parametrize("question", ["the", "zebra", "", "?!"])
def test_a_question_without_a_telling_word_matches_nothing(question):
    assert not KeywordIndex(TEXTS).scores(question).any()


def test_no_texts_is_not_an_error():
    assert KeywordIndex([]).scores("anything").shape == (0,)


def test_words_keep_identifiers_and_hindi_whole_and_drop_punctuation():
    assert words("Call page_fault(), \u201cO(n)\u201d again\u2026") == ["call", "page_fault", "o", "n", "again"]
    assert words("\u0939\u093f\u0928\u094d\u0926\u0940 \u092e\u0947\u0902\u0964") == [
        "\u0939\u093f\u0928\u094d\u0926\u0940", "\u092e\u0947\u0902"]


# -- joined with the embedding search -----------------------------------------

def _index(similarities, texts=TEXTS):
    """Chunks whose cosine similarity to the vector [1, 0] is given."""
    matrix = np.array([[s, (1 - s * s) ** 0.5] for s in similarities], dtype=np.float32)
    df = pd.DataFrame([{"number": "1", "title": "Memory", "start": 60 * i, "end": 60 * i + 30,
                        "text": text, "chunk_id": i} for i, text in enumerate(texts)])
    return answer.Index(df, matrix, KeywordIndex(texts))


class _Ollama:
    def __init__(self):
        self.prompt = None

    def post(self, url, json=None, timeout=None):
        self.prompt = json.get("prompt", self.prompt)
        return self

    def raise_for_status(self):
        pass

    def json(self):
        return {"embeddings": [[1.0, 0.0]], "response": "An answer.", "done_reason": "stop"}


def test_a_chunk_both_searches_find_comes_first():
    positions, similarities, by_word = answer.rank(
        _index([0.9, 0.8, 0.7, 0.6, 0.1]), "TLB", [1.0, 0.0], 3)

    assert positions == [1, 4, 0]
    np.testing.assert_allclose(similarities, [0.9, 0.8, 0.7, 0.6, 0.1], atol=1e-6)
    assert by_word == {1, 4}


def test_an_answer_uses_a_chunk_that_has_the_words_despite_a_low_similarity():
    result = answer.ask(_index([0.9, 0.1, 0.1, 0.1, 0.1]), "TLB", _Ollama())

    assert result.low_relevance is False
    assert {row["chunk_id"] for row in result.rows} == {0, 1, 4}


def test_shared_words_alone_do_not_make_the_lectures_cover_a_question():
    result = answer.ask(_index([0.1, 0.1, 0.1, 0.1, 0.1]), "TLB", _Ollama())

    assert result.low_relevance is True
