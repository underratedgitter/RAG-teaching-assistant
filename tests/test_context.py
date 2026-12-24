"""Chunk context: what the index stage writes about a section, and how it is searched."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from evals import run as evaluation
from rag_assistant import answer, context, index, preflight, vectorstore

WORDS = "so this one is faster but it can be stale and that is the price"


class _Reply:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class _Ollama:
    """Describes every section as "About caches."; `fail` is raised instead when set."""

    def __init__(self, reply="About\n caches.", fail=None):
        self.reply, self.fail, self.prompts = reply, fail, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def post(self, url, json=None, timeout=None):
        assert url.endswith("/api/generate")
        self.prompts.append(json["prompt"])
        if self.fail:
            raise self.fail
        return _Reply({"response": self.reply})


def _chunks(n=1, title="Memory"):
    return [{"title": title, "text": f"part {i}"} for i in range(n)]


# -- one lecture --------------------------------------------------------------

def test_every_chunk_gets_the_title_and_its_sections_sentence():
    chunks, ollama = _chunks(context.SECTION_CHUNKS + 1), _Ollama()

    assert context.add_context(chunks, ollama) is True

    assert {chunk["context"] for chunk in chunks} == {"Memory. About caches."}
    assert [chunk["text"] for chunk in chunks] == [f"part {i}" for i in range(len(chunks))]
    assert len(ollama.prompts) == 2
    assert "part 0" in ollama.prompts[0] and f"part {context.SECTION_CHUNKS}" in ollama.prompts[1]


def test_a_section_is_described_once(tmp_path):
    path = str(tmp_path / "cache" / "a.context.json")
    context.add_context(_chunks(), _Ollama(), path)
    again, chunks = _Ollama(), _chunks()

    assert context.add_context(chunks, again, path) is True
    assert again.prompts == []
    assert context.add_context(chunks, None, path) is True      # nor is Ollama needed
    assert chunks[0]["context"] == "Memory. About caches."


def test_without_ollama_an_undescribed_lecture_is_reported_as_such(tmp_path):
    assert context.add_context(_chunks(), None, str(tmp_path / "none.json")) is False


@pytest.mark.parametrize("ollama", [_Ollama(fail=requests.Timeout("slow")), _Ollama(reply=" "), _Ollama(reply=None)])
def test_a_model_that_fails_leaves_the_title_and_is_not_asked_again(tmp_path, ollama, capsys):
    path = tmp_path / "a.context.json"
    chunks = _chunks(context.SECTION_CHUNKS * 3)

    assert context.add_context(chunks, ollama, str(path)) is True

    assert {chunk["context"] for chunk in chunks} == {"Memory"}
    assert len(ollama.prompts) == 1
    assert not path.exists()
    assert "title alone" in capsys.readouterr().out


def test_a_lost_connection_is_not_hidden():
    with pytest.raises(requests.ConnectionError):
        context.add_context(_chunks(), _Ollama(fail=requests.ConnectionError("refused")))


@pytest.mark.parametrize("damaged", ["{", "[]", '{"k": 1}'])
def test_a_damaged_cache_is_written_again(tmp_path, damaged):
    path = tmp_path / "a.context.json"
    path.write_text(damaged, encoding="utf-8")
    chunks = _chunks()

    context.add_context(chunks, _Ollama(), str(path))

    assert chunks[0]["context"] == "Memory. About caches."


def test_a_rambling_description_is_cut():
    chunks = _chunks(title="")

    context.add_context(chunks, _Ollama(reply="x" * 5000))

    assert len(chunks[0]["context"]) == context.MAX_SUMMARY_CHARS


# -- the index stage and search ----------------------------------------------

@pytest.fixture
def library(tmp_path, monkeypatch):
    """A library of two lectures in the current directory; returns the texts sent to be embedded."""
    monkeypatch.chdir(tmp_path)
    Path("jsons").mkdir()
    for number, title in ((1, "Caches"), (2, "Files")):
        segments = [{"number": str(number), "title": title, "start": 0, "end": 30, "text": f"{WORDS} {number}"}]
        Path(f"jsons/{number}.json").write_text(json.dumps({"chunks": segments}), encoding="utf-8")
    embedded = []

    def embed(texts, batch_size=128):
        embedded.extend(texts)
        return np.eye(2, 4)[[len(embedded) % 2] * len(texts)].tolist()

    monkeypatch.setattr(index, "create_embedding", embed)
    monkeypatch.setattr(index, "CHUNK_CONTEXT", True)
    return embedded


def test_the_context_is_embedded_and_searched_but_the_text_is_unchanged(library, monkeypatch):
    monkeypatch.setattr(index, "_make_session", lambda: _Ollama(reply="Translation lookaside buffers."))
    monkeypatch.setattr(index, "VECTOR_STORE", "sqlite")

    assert index.run() == 0

    assert "Caches. Translation lookaside buffers.\n" + WORDS in library[0]
    files = answer.load_index(".")
    stored = vectorstore.read(Path(vectorstore.STORE_NAME), index.EMBED_MODEL, index.DOCUMENT_PREFIX)
    for loaded in (files, stored):
        assert loaded.df["text"].tolist() == [f"{WORDS} 1", f"{WORDS} 2"]
        assert loaded.df["context"].tolist() == [
            "Caches. Translation lookaside buffers.", "Files. Translation lookaside buffers."]


def test_a_rerun_reuses_descriptions_and_embeddings_and_forgets_deleted_lectures(library, monkeypatch):
    first, second = _Ollama(), _Ollama()
    monkeypatch.setattr(index, "_make_session", lambda: first)
    index.run()
    embedded = len(library)
    monkeypatch.setattr(index, "_make_session", lambda: second)
    Path("jsons/2.json").unlink()

    assert index.run() == 0

    assert second.prompts == [] and len(library) == embedded
    assert sorted(p.name for p in Path(".embed_cache").iterdir()) == ["1.json.context.json", "1.json.npz"]


def test_ollama_going_away_keeps_the_index_and_is_asked_once(library, monkeypatch):
    monkeypatch.setattr(index, "_make_session", lambda: _Ollama())
    index.run()
    before = Path("chunks.json").read_bytes()
    for number in (1, 2):
        path = Path(f"jsons/{number}.json")
        path.write_text(path.read_text(encoding="utf-8").replace("faster", "quicker"), encoding="utf-8")
    gone = _Ollama(fail=requests.ConnectionError("refused"))
    monkeypatch.setattr(index, "_make_session", lambda: gone)

    assert index.run() == 1

    assert len(gone.prompts) == 1
    assert Path("chunks.json").read_bytes() == before


def test_off_the_texts_are_embedded_as_before(library, monkeypatch):
    monkeypatch.setattr(index, "CHUNK_CONTEXT", False)

    assert index.run() == 0

    assert library[0] == f"{index.DOCUMENT_PREFIX}{WORDS} 1"
    assert "context" not in answer.load_index(".").df.columns


def test_a_keyword_in_the_context_finds_the_chunk():
    from rag_assistant.keywords import KeywordIndex, searchable
    chunks = [{"text": WORDS, "context": "TLB"}, {"text": WORDS}, {"text": WORDS, "context": None}]

    assert np.flatnonzero(KeywordIndex(searchable(c) for c in chunks).scores("tlb")).tolist() == [0]


def test_a_missing_context_adds_no_word():
    """Records from a table with context in only some rows hold NaN in the others."""
    from rag_assistant.keywords import searchable
    records = pd.DataFrame.from_records([{"text": WORDS, "context": "TLB"}, {"text": WORDS}]).to_dict("records")

    assert [searchable(record) for record in records] == [f"TLB\n{WORDS}", WORDS]


# -- the setting --------------------------------------------------------------

def test_only_0_1_and_empty_are_accepted():
    assert [bool(preflight.check_config({"CHUNK_CONTEXT": value})) for value in ("", "0", "1", "yes")] == [
        False, False, False, True]


def test_the_evaluation_uses_it_and_says_when_it_cannot(monkeypatch, capsys):
    monkeypatch.setattr(evaluation, "CHUNK_CONTEXT", True)
    monkeypatch.setattr(evaluation, "create_embedding", evaluation.stand_in_embedding)

    assert evaluation.main([], session_factory=_Ollama) == 0
    assert "Chunk context: described by" in capsys.readouterr().out

    gone = _Ollama(fail=requests.ConnectionError("refused"))
    assert evaluation.main([], session_factory=lambda: gone) == 0
    assert "Chunk context: none" in capsys.readouterr().out
