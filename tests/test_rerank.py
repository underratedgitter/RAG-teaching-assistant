"""The optional reranker, with a stand-in for the fastembed package."""
import sys
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from evals import run
from rag_assistant import answer, preflight, rerank
from rag_assistant.keywords import KeywordIndex

TEXTS = [f"filler {i}" for i in range(29)] + ["the answer"]


class _Ollama:
    def post(self, url, json=None, timeout=None):
        return self

    def raise_for_status(self):
        pass

    def json(self):
        return {"embeddings": [[1.0, 0.0]], "response": "An answer.", "done_reason": "stop"}


class _Encoder:
    """Prefers texts with the word "answer", then the order it was given."""
    made = []
    seen = []

    def __init__(self, name):
        if name == "missing-model":
            raise ValueError("not supported")
        self.made.append(name)

    def rerank(self, question, texts):
        self.seen.append(texts)
        if question == "breaks":
            raise RuntimeError("bad input")
        return (float("answer" in text) for text in texts)


@pytest.fixture
def fastembed(monkeypatch):
    module = ModuleType("fastembed.rerank.cross_encoder")
    module.TextCrossEncoder = _Encoder
    for name in ("fastembed", "fastembed.rerank"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(_Encoder, "made", [])
    monkeypatch.setattr(_Encoder, "seen", [])


@pytest.fixture
def use(monkeypatch):
    def use(model):
        monkeypatch.setattr(rerank, "_loaded", {})
        for module in (rerank, answer, run):
            monkeypatch.setattr(module, "RERANK_MODEL", model)
    return use


def _index(answer_at):
    """30 chunks, ever less similar to the question; the answering one at `answer_at`."""
    texts = TEXTS[:-1]
    texts.insert(answer_at, TEXTS[-1])
    similarity = np.linspace(0.9, 0.4, len(texts))
    matrix = np.stack([similarity, np.sqrt(1 - similarity ** 2)], axis=1).astype(np.float32)
    # A minute apart, so no two are merged into one excerpt.
    df = pd.DataFrame([{"number": "1", "title": "T", "start": 90 * i, "end": 90 * i + 30, "text": text,
                        "chunk_id": i} for i, text in enumerate(texts)])
    return answer.Index(df, matrix, KeywordIndex(texts))


def _used(index, question="q"):
    steps = []
    result = answer.ask(index, question, _Ollama(), log=steps.append)
    return [row["text"] for row in result.rows], steps


def test_a_chunk_beyond_the_top_is_brought_forward(fastembed, use):
    use("small-model")

    texts, _ = _used(_index(answer_at=20))

    assert texts[0] == "the answer"
    assert len(texts) == answer.TOP_K


def test_only_the_best_chunks_are_read(fastembed, use):
    use("small-model")

    texts, _ = _used(_index(answer_at=rerank.RERANK_DEPTH))

    assert "the answer" not in texts


def test_the_model_reads_the_context_with_the_text(fastembed, use):
    use("small-model")
    index = _index(answer_at=0)
    index.df["context"] = [f"about {i}" for i in range(len(index.df))]
    index.df.loc[20, "context"] = "names the answer"

    texts, _ = _used(index)

    assert texts[:2] == ["the answer", index.df["text"][20]]     # the context is read, never quoted
    [read] = _Encoder.seen
    assert "names the answer\n" + index.df["text"][20] in read


def test_the_evaluation_gives_the_reranker_the_same_text(fastembed, use, monkeypatch):
    use("small-model")
    chunks = [{**chunk, "context": "section on paging"} for chunk in run.load_chunks()]
    monkeypatch.setattr(run, "load_chunks", lambda: chunks)

    assert run.main(["--stand-in"]) == 0

    assert _Encoder.seen
    assert all(text.startswith("section on paging\n") for texts in _Encoder.seen for text in texts)


def test_the_model_is_loaded_once(fastembed, use):
    use("small-model")
    index = _index(0)

    _used(index)
    _used(index)

    assert _Encoder.made == ["small-model"]


def test_it_is_off_by_default(fastembed, use):
    use("")

    texts, steps = _used(_index(answer_at=20))

    assert "the answer" not in texts
    assert _Encoder.made == []
    assert not any("rerank" in step.lower() for step in steps)


@pytest.mark.parametrize("model, question, reason", [
    ("missing-model", "q", "could not be loaded: not supported"),
    ("small-model", "breaks", "failed: bad input"),
])
def test_a_model_that_cannot_be_used_leaves_the_search_order(fastembed, use, model, question, reason):
    use("")
    expected, _ = _used(_index(20), question)
    use(model)

    texts, steps = _used(_index(20), question)

    assert texts == expected
    assert any(reason in step for step in steps)


def test_a_missing_package_leaves_the_search_order_and_names_the_fix(use, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    use("small-model")

    texts, steps = _used(_index(20))
    _used(_index(20))

    assert len(texts) == answer.TOP_K
    assert any("requirements-rerank.txt" in step for step in steps)
    assert capsys.readouterr().err.count("Not reranking") == 1


def test_the_evaluation_adds_a_row_for_the_reranker(fastembed, use, capsys):
    use("small-model")
    assert run.main(["--stand-in"]) == 0
    assert "reranked by small-model" in capsys.readouterr().out

    use("missing-model")
    assert run.main(["--stand-in"]) == 0
    out = capsys.readouterr().out
    assert "reranked by" not in out and "could not be loaded" in out


def test_an_empty_setting_means_off():
    assert preflight.check_config({"RERANK_MODEL": ""}) == []
