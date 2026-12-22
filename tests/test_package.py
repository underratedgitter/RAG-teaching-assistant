"""The rag_assistant package: its API without a window, and the old entry points.

Settings are read when a module is imported, so the answer stage is exercised
here by pointing the module's own settings at a fake Ollama (a recording
session) rather than by re-importing it.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import requests

import media
import preflight
from rag_assistant import answer, index, ingest, transcribe

ROOT = Path(__file__).parent.parent


# ── the old import names still work ─────────────────────────────────────────

def test_the_root_modules_are_the_package_modules():
    from rag_assistant import media as packaged_media, preflight as packaged_preflight

    assert media is packaged_media
    assert preflight is packaged_preflight


def _imported(statement):
    """The modules loaded after running one statement in a fresh interpreter."""
    done = subprocess.run(
        [sys.executable, "-c", f"{statement}\nimport sys\nprint(' '.join(sys.modules))"],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return set(done.stdout.split())


def test_the_preflight_check_needs_nothing_beyond_the_standard_library_and_requests():
    loaded = _imported("import rag_assistant.preflight")
    assert not {"numpy", "pandas", "tkinter"} & loaded


def test_the_answer_stage_does_not_need_a_window():
    assert "tkinter" not in _imported("import rag_assistant.answer")


# ── answer.load_index ───────────────────────────────────────────────────────

def _write_index(root, model, prefix, vectors=((3.0, 4.0), (0.0, 2.0)), corpus_id="corpus"):
    chunks = [
        {"number": "1", "title": "Intro", "start": 0, "end": 30, "text": "first", "chunk_id": 0},
        {"number": "1", "title": "Intro", "start": 60, "end": 90, "text": "second", "chunk_id": 1},
    ]
    (root / "chunks.json").write_text(json.dumps({
        "corpus_id": corpus_id, "model": model, "document_prefix": prefix, "chunks": chunks,
    }), encoding="utf-8")
    np.save(root / "embedding_matrix.npy", np.array(vectors, dtype=np.float32))
    (root / "embedding_matrix.meta.json").write_text(json.dumps(
        {"corpus_id": corpus_id, "rows": len(chunks), "model": model}), encoding="utf-8")


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setattr(answer, "EMBED_MODEL", "embed-model")
    monkeypatch.setattr(answer, "DOCUMENT_PREFIX", "")
    monkeypatch.setattr(answer, "QUERY_PREFIX", "")
    monkeypatch.setattr(answer, "OLLAMA_URL", "http://ollama.test")


def test_load_index_returns_none_before_anything_was_indexed(tmp_path, settings):
    assert answer.load_index(tmp_path) is None


def test_load_index_gives_chunks_and_a_unit_length_matrix(tmp_path, settings):
    _write_index(tmp_path, "embed-model", "")

    loaded = answer.load_index(tmp_path)

    assert list(loaded.df["text"]) == ["first", "second"]
    np.testing.assert_allclose(loaded.matrix, [[0.6, 0.8], [0.0, 1.0]], atol=1e-6)


def test_load_index_refuses_vectors_from_another_model(tmp_path, settings):
    _write_index(tmp_path, "some-other-model", "")

    with pytest.raises(answer.IndexRejected, match="some-other-model"):
        answer.load_index(tmp_path)


def test_load_index_refuses_a_matrix_with_the_wrong_row_count(tmp_path, settings):
    _write_index(tmp_path, "embed-model", "", vectors=((1.0, 0.0),))

    with pytest.raises(answer.IndexRejected, match="chunk count"):
        answer.load_index(tmp_path)


def test_load_index_refuses_a_missing_matrix(tmp_path, settings):
    _write_index(tmp_path, "embed-model", "")
    (tmp_path / "embedding_matrix.npy").unlink()

    with pytest.raises(answer.IndexRejected, match="missing"):
        answer.load_index(tmp_path)


def test_load_index_refuses_a_pickled_matrix(tmp_path, settings):
    _write_index(tmp_path, "embed-model", "")
    np.save(tmp_path / "embedding_matrix.npy", np.array([{"a": 1}, {"b": 2}], dtype=object),
            allow_pickle=True)

    with pytest.raises(answer.IndexRejected):
        answer.load_index(tmp_path)


# ── answer.ask ──────────────────────────────────────────────────────────────

class _Reply:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status_code = status

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class _FakeOllama:
    """Stands in for requests.Session: every question embeds to the first axis."""

    def __init__(self, reply=None, fail_on=None, error=None):
        self.reply = reply or {"response": "It is covered in the intro.", "done_reason": "stop"}
        self.fail_on = fail_on
        self.error = error or requests.ConnectionError("refused")
        self.calls = []

    def post(self, url, json=None, timeout=None):
        self.calls.append((url, json))
        if self.fail_on and url.endswith(self.fail_on):
            raise self.error
        if url.endswith("/api/embed"):
            return _Reply({"embeddings": [[1.0, 0.0]]})
        return _Reply(self.reply)


def _index():
    import pandas as pd

    df = pd.DataFrame([
        {"number": "1", "title": "Intro", "start": 0, "end": 30, "text": "first", "chunk_id": 0},
        {"number": "2", "title": "Next", "start": 60, "end": 90, "text": "second", "chunk_id": 1},
    ])
    return answer.Index(df, answer.normalise_matrix(np.array([[1.0, 0.0], [0.0, 1.0]])))


def test_ask_answers_from_the_closest_chunk_and_reports_progress(settings):
    session = _FakeOllama()
    steps = []

    result = answer.ask(_index(), "what is first?", session, log=steps.append)

    assert result.text == "It is covered in the intro."
    assert [row["text"] for row in result.rows] == ["first"]
    assert result.low_relevance is False
    assert "Video 1" in result.sources_line
    assert steps[0] == "Creating embedding..."
    assert steps[-1] == "Generating response..."
    assert [url for url, _ in session.calls] == [
        "http://ollama.test/api/embed", "http://ollama.test/api/generate"]
    assert "first" in session.calls[1][1]["prompt"]


def test_ask_says_when_the_answer_was_cut_off(settings):
    session = _FakeOllama({"response": "Half a sent", "done_reason": "length"})

    result = answer.ask(_index(), "q", session)

    assert result.text == "Half a sent\n\n[answer truncated]"


def test_ask_turns_a_failure_into_a_sentence_the_asker_can_act_on(settings):
    with pytest.raises(answer.AnswerError, match="ollama serve"):
        answer.ask(_index(), "q", _FakeOllama(fail_on="/api/embed"))


def test_ask_names_the_answer_model_when_generation_fails(settings, monkeypatch):
    monkeypatch.setattr(answer, "ANSWER_MODEL", "writer-model")
    session = _FakeOllama(fail_on="/api/generate", error=requests.Timeout("slow"))

    with pytest.raises(answer.AnswerError, match="writer-model"):
        answer.ask(_index(), "q", session)


def test_rank_gives_the_closest_chunks_best_first_and_every_similarity():
    positions, similarities, by_word = answer.rank(_index(), "q", [3.0, 4.0], 10)

    assert positions == [1, 0]
    np.testing.assert_allclose(similarities, [0.6, 0.8], atol=1e-6)
    assert by_word == set()
    assert answer.rank(_index(), "q", [3.0, 4.0], 1)[0] == [1]


# ── the pipeline stages return their exit codes ─────────────────────────────

def test_converting_an_empty_library_succeeds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert ingest.run() == 0


def test_transcribing_without_faster_whisper_says_so_instead_of_blaming_the_network(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(transcribe, "WhisperModel", None)

    assert transcribe.run() == 1
    assert "faster-whisper is not installed" in capsys.readouterr().out


def test_a_script_exits_with_its_stage_code_only_when_it_is_not_zero(monkeypatch):
    monkeypatch.setattr(index, "run", lambda: 2)
    with pytest.raises(SystemExit) as stopped:
        index.main()
    assert stopped.value.code == 2

    monkeypatch.setattr(index, "run", lambda: 0)
    index.main()


def test_indexing_nothing_reports_failure_without_exiting(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    assert index.run() == 1
    assert "No chunks to process" in capsys.readouterr().out
