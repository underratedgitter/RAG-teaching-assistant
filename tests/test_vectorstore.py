"""The SQLite vector store: the same answers as the files, without the matrix in memory.

Everything is local: a temporary library, a fake Ollama and small matrices.
"""
import json
import sqlite3
import tracemalloc
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from rag_assistant import answer, index, vectorstore

pytest.importorskip("fastapi")    # the command tests go through web.main

from rag_assistant import web  # noqa: E402

MODEL = "embed-model"
CHUNKS = [
    {"number": "1", "title": "Intro", "start": 0, "end": 30, "text": "first", "chunk_id": 0},
    {"number": "1", "title": "Intro", "start": 30, "end": 60, "text": "second", "chunk_id": 1},
    {"number": "2", "title": "Next", "start": 0, "end": 30, "text": "third", "chunk_id": 2},
    {"number": "2", "title": "Next", "start": 30, "end": 60, "text": "fourth", "chunk_id": 3},
]
MATRIX = np.array([[3, 0, 0], [0, 2, 0], [1, 1, 0], [0, 0, 5]], dtype=np.float32)
QUERY = np.array([1, 0, 0], dtype=np.float32)


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setattr(answer, "EMBED_MODEL", MODEL)
    monkeypatch.setattr(answer, "DOCUMENT_PREFIX", "")
    monkeypatch.setattr(answer, "VECTOR_STORE", "sqlite")


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "lib"
    folder.mkdir()
    return folder


def write_files(root, chunks=CHUNKS, matrix=MATRIX):
    (root / "chunks.json").write_text(json.dumps({
        "corpus_id": "c", "model": MODEL, "document_prefix": "", "chunks": chunks,
    }), encoding="utf-8")
    np.save(root / "embedding_matrix.npy", matrix)
    (root / "embedding_matrix.meta.json").write_text(
        json.dumps({"corpus_id": "c", "rows": len(chunks), "model": MODEL}), encoding="utf-8")


def write_store(root, matrix=None, chunks=CHUNKS, **overrides):
    meta = {"corpus_id": "c", "model": MODEL, "document_prefix": ""} | overrides
    unit = answer.normalise_matrix(MATRIX if matrix is None else matrix)
    vectorstore.write(root / vectorstore.STORE_NAME, chunks, unit, **meta)


def edit_store(root, sql, *args):
    with closing(sqlite3.connect(root / vectorstore.STORE_NAME)) as db, db:
        db.execute(sql, args)


# -- the same answers as the files --------------------------------------------

def test_a_store_scores_like_the_matrix(root):
    write_store(root)

    stored = vectorstore.read(root / vectorstore.STORE_NAME, MODEL, "")

    expected = answer.normalise_matrix(MATRIX) @ QUERY
    assert np.allclose(stored.scores(QUERY), expected)
    assert stored.df["text"].tolist() == ["first", "second", "third", "fourth"]
    assert stored.df.attrs["corpus_id"] == "c"


def test_scores_are_the_same_in_blocks_smaller_than_the_corpus(root, monkeypatch):
    monkeypatch.setattr(vectorstore, "BLOCK_ROWS", 3)
    write_store(root)

    stored = vectorstore.read(root / vectorstore.STORE_NAME, MODEL, "")

    assert np.allclose(stored.scores(QUERY), answer.normalise_matrix(MATRIX) @ QUERY)
    assert np.allclose(stored.matrix, answer.normalise_matrix(MATRIX))


def test_the_store_holds_unit_rows_whatever_the_model_returned(root):
    write_store(root)

    stored = vectorstore.read(root / vectorstore.STORE_NAME, MODEL, "")

    assert np.allclose(np.linalg.norm(stored.matrix, axis=1), 1.0)


def test_a_question_of_the_wrong_size_is_refused(root):
    write_store(root)
    stored = vectorstore.read(root / vectorstore.STORE_NAME, MODEL, "")

    with pytest.raises(ValueError, match="3"):
        stored.scores(np.ones(5, dtype=np.float32))


def test_scoring_does_not_hold_the_corpus_in_memory(root, monkeypatch):
    monkeypatch.setattr(vectorstore, "BLOCK_ROWS", 500)
    rows, dim = 20_000, 64
    rng = np.random.default_rng(1)
    matrix = answer.normalise_matrix(rng.standard_normal((rows, dim), dtype=np.float32))
    chunks = [{"text": f"c{i}", "chunk_id": i} for i in range(rows)]
    vectorstore.write(root / vectorstore.STORE_NAME, chunks, matrix,
                      corpus_id="c", model=MODEL, document_prefix="")
    stored = vectorstore.read(root / vectorstore.STORE_NAME, MODEL, "")
    query = matrix[777].copy()

    tracemalloc.start()
    scores = stored.scores(query)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert int(np.argmax(scores)) == 777
    assert peak < matrix.nbytes / 4


# -- choosing the store -------------------------------------------------------

def test_migrating_the_files_makes_a_store_that_answers_the_same(root):
    write_files(root)
    legacy = answer.load_index(root)

    assert answer.migrate_index(root) == 4
    stored = answer.load_index(root)

    assert isinstance(stored, vectorstore.StoredIndex)
    assert np.allclose(stored.scores(QUERY), legacy.scores(QUERY))
    assert stored.df.to_dict("records") == legacy.df.to_dict("records")
    assert (root / "embedding_matrix.npy").exists()      # the files stay


def test_migrating_a_library_with_no_index_does_nothing(root):
    assert answer.migrate_index(root) == 0
    assert not (root / vectorstore.STORE_NAME).exists()


def test_the_files_are_used_when_the_store_is_not_asked_for(root, monkeypatch):
    write_files(root)
    answer.migrate_index(root)
    monkeypatch.setattr(answer, "VECTOR_STORE", "files")

    assert isinstance(answer.load_index(root), answer.Index)


def test_the_files_are_used_until_a_store_exists(root):
    write_files(root)

    assert isinstance(answer.load_index(root), answer.Index)


def test_no_index_at_all_is_none_for_both_stores(root):
    assert answer.load_index(root) is None


def test_migrating_does_not_trust_files_that_do_not_match(root):
    write_files(root)
    (root / "embedding_matrix.meta.json").write_text(
        json.dumps({"corpus_id": "other", "rows": 4, "model": MODEL}), encoding="utf-8")

    with pytest.raises(answer.IndexRejected):
        answer.migrate_index(root)
    assert not (root / vectorstore.STORE_NAME).exists()


def test_a_store_is_rewritten_whole_and_never_half_written(root):
    write_store(root)
    before = (root / vectorstore.STORE_NAME).read_bytes()

    with pytest.raises(ValueError):
        vectorstore.write(root / vectorstore.STORE_NAME, CHUNKS, MATRIX[:2],
                          corpus_id="c", model=MODEL, document_prefix="")

    assert (root / vectorstore.STORE_NAME).read_bytes() == before
    assert not (root / (vectorstore.STORE_NAME + ".partial")).exists()


# -- a store that cannot be trusted -------------------------------------------

def test_a_store_from_another_model_is_refused(root):
    write_store(root, model="other-model")

    with pytest.raises(answer.IndexRejected, match="other-model"):
        answer.load_index(root)


def test_a_store_with_another_prefix_is_refused(root):
    write_store(root, document_prefix="search_document: ")

    with pytest.raises(answer.IndexRejected, match="prefix"):
        answer.load_index(root)


def test_a_file_that_is_not_a_database_is_refused(root):
    (root / vectorstore.STORE_NAME).write_bytes(b"not a database" * 100)

    with pytest.raises(answer.IndexRejected):
        answer.load_index(root)


def test_a_store_with_a_missing_vector_is_refused(root):
    write_store(root)
    edit_store(root, "DELETE FROM chunks WHERE id = ?", 2)

    with pytest.raises(answer.IndexRejected):
        answer.load_index(root)


def test_a_store_with_a_short_vector_is_refused(root):
    write_store(root)
    edit_store(root, "UPDATE chunks SET vector = ? WHERE id = ?", b"\x00\x00", 1)

    with pytest.raises(answer.IndexRejected):
        answer.load_index(root)


def test_a_store_without_its_description_is_refused(root):
    write_store(root)
    edit_store(root, "DELETE FROM meta WHERE key = ?", "corpus_id")

    with pytest.raises(answer.IndexRejected):
        answer.load_index(root)


def test_a_chunk_record_that_is_not_json_is_refused(root):
    write_store(root)
    edit_store(root, "UPDATE chunks SET record = ? WHERE id = ?", "{broken", 0)

    with pytest.raises(answer.IndexRejected):
        answer.load_index(root)


def test_a_store_changed_under_a_loaded_index_is_an_answer_error_not_a_crash(root):
    write_store(root)
    stored = answer.load_index(root)
    edit_store(root, "DELETE FROM chunks WHERE id = ?", 3)

    class Session:
        def post(self, url, json=None, timeout=None):
            class Reply:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {"embeddings": [[1.0, 0.0, 0.0]], "response": "x"}
            return Reply()

    with pytest.raises(answer.AnswerError):
        answer.ask(stored, "q", Session())


# -- asking through a store ---------------------------------------------------

class _Reply:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class _Ollama:
    def post(self, url, json=None, timeout=None):
        if url.endswith("/api/embed"):
            return _Reply({"embeddings": [QUERY.tolist()]})
        return _Reply({"response": "In Intro.", "done_reason": "stop"})


def test_asking_through_a_store_picks_the_same_passages_as_the_files(root):
    write_files(root)
    legacy = answer.ask(answer.load_index(root), "where?", _Ollama())
    answer.migrate_index(root)

    stored = answer.ask(answer.load_index(root), "where?", _Ollama())

    assert stored.rows == legacy.rows
    assert stored.text == legacy.text


# -- writing the store from the index stage -----------------------------------

def _frame():
    df = pd.DataFrame(CHUNKS)
    df["embedding"] = list(MATRIX)
    return df


def test_the_index_stage_writes_the_store_when_asked(root, monkeypatch):
    monkeypatch.chdir(root)
    monkeypatch.setattr(index, "EMBED_MODEL", MODEL)
    monkeypatch.setattr(index, "DOCUMENT_PREFIX", "")
    monkeypatch.setattr(index, "VECTOR_STORE", "sqlite")

    index.save_artifacts(_frame(), "c")
    index.save_store(_frame(), "c")

    stored = answer.load_index(root)
    assert isinstance(stored, vectorstore.StoredIndex)
    assert np.allclose(stored.scores(QUERY), answer.normalise_matrix(MATRIX) @ QUERY)
    # The files are still written, so the window and an older checkout keep working.
    monkeypatch.setattr(answer, "VECTOR_STORE", "files")
    assert np.allclose(answer.load_index(root).scores(QUERY), stored.scores(QUERY))


def test_the_index_stage_drops_a_store_it_is_not_refreshing(root, monkeypatch):
    monkeypatch.chdir(root)
    monkeypatch.setattr(index, "EMBED_MODEL", MODEL)
    monkeypatch.setattr(index, "DOCUMENT_PREFIX", "")
    monkeypatch.setattr(index, "VECTOR_STORE", "files")
    write_store(root)

    index.save_artifacts(_frame(), "c")
    index.save_store(_frame(), "c")

    assert not (root / vectorstore.STORE_NAME).exists()


# -- the command --------------------------------------------------------------

def test_the_migrate_command_covers_the_library_and_its_courses(root, monkeypatch, capsys):
    course = root / "courses" / "2"
    course.mkdir(parents=True)
    write_files(root)
    write_files(course)
    (root / "courses" / "3").mkdir()
    monkeypatch.setenv("RAG_LIBRARY", str(root))

    with pytest.raises(SystemExit) as stop:
        web.main(["migrate-index"])

    assert stop.value.code == 0
    assert (root / vectorstore.STORE_NAME).exists()
    assert (course / vectorstore.STORE_NAME).exists()
    assert "4 chunks" in capsys.readouterr().out


def test_the_migrate_command_reports_an_index_it_cannot_trust(root, monkeypatch, capsys):
    write_files(root)
    (root / "embedding_matrix.npy").write_bytes(b"junk")
    monkeypatch.setenv("RAG_LIBRARY", str(root))

    with pytest.raises(SystemExit) as stop:
        web.main(["migrate-index"])

    assert stop.value.code == 1
    assert "matrix" in capsys.readouterr().err


# -- per course, and on startup -----------------------------------------------

def _serve(root, monkeypatch):
    """Run web.main up to the point where it would start listening."""
    monkeypatch.setenv("RAG_LIBRARY", str(root))
    monkeypatch.setattr(web, "VECTOR_STORE", "sqlite")
    started = []
    monkeypatch.setitem(__import__("sys").modules, "uvicorn", type("U", (), {
        "run": staticmethod(lambda app, **kwargs: started.append(app))}))
    web.main([])
    return started


def test_starting_the_app_copies_libraries_indexed_before_the_store_existed(root, monkeypatch):
    course = root / "courses" / "2"
    course.mkdir(parents=True)
    write_files(root)
    write_files(course, CHUNKS[:2], MATRIX[:2])

    assert len(_serve(root, monkeypatch)) == 1

    assert answer.load_index(root).df.shape[0] == 4
    assert answer.load_index(course).df.shape[0] == 2
    assert (root / vectorstore.STORE_NAME).exists() and (course / vectorstore.STORE_NAME).exists()


def test_starting_the_app_leaves_an_existing_store_alone(root, monkeypatch):
    write_files(root)
    write_store(root)
    before = (root / vectorstore.STORE_NAME).stat().st_mtime_ns

    _serve(root, monkeypatch)

    assert (root / vectorstore.STORE_NAME).stat().st_mtime_ns == before


def test_starting_the_app_with_an_untrusted_index_still_serves(root, monkeypatch, capsys):
    write_files(root)
    (root / "embedding_matrix.npy").write_bytes(b"junk")

    assert len(_serve(root, monkeypatch)) == 1
    assert "matrix" in capsys.readouterr().err


def test_each_course_answers_from_its_own_store_only(root, tmp_path):
    from fastapi.testclient import TestClient
    from test_web import _FakeOllama, _stages

    db = web.Store(root / web.DB_NAME)
    second = db.create_course("Second")
    course = root / "courses" / str(second)
    course.mkdir(parents=True)
    write_files(root)                                   # 4 chunks
    write_files(course, CHUNKS[:1], MATRIX[:1])         # 1 chunk
    web.migrate_index_command(root)
    for folder in (root, course):                       # only the stores can answer now
        (folder / "chunks.json").unlink()
        (folder / "embedding_matrix.npy").unlink()

    client = TestClient(web.create_app(root, session_factory=_FakeOllama, scripts=_stages(tmp_path)),
                        base_url="http://localhost")

    assert client.get("/api/status").json()["chunks"] == 4
    assert client.get(f"/api/courses/{second}/status").json()["chunks"] == 1
