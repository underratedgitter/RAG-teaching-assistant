"""Tests for embedding caching and the parallel batch path.

Order is the dangerous part here: retrieval maps embeddings to chunks by
position, so a reordered result silently attaches every answer to the wrong
timestamp.
"""
import hashlib
import json
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from _pipeline import load

ROOT = Path(__file__).parent.parent


def load_module(monkeypatch, model="nomic-embed-text"):
    """Load preprocess_json's helpers without running its pipeline."""
    monkeypatch.setenv("EMBED_MODEL", model)
    return load(
        "preprocess_json.py",
        functions={
            "cache_key", "_matrix", "load_cached", "save_cached", "_vectors", "_embed_batch",
            "create_embedding", "_make_session",
        },
        constants={
            "OLLAMA_URL", "EMBED_MODEL", "EMBED_CONCURRENCY", "PARTIAL_FAILURE",
            "CACHE_DIR", "DOCUMENT_PREFIX", "OLLAMA_TIMEOUT",
        },
        namespace={
            "os": os, "json": json, "hashlib": hashlib, "zipfile": zipfile,
            "time": time, "np": np, "pd": pd, "requests": requests,
            "HTTPAdapter": HTTPAdapter, "Retry": Retry,
            "ThreadPoolExecutor": ThreadPoolExecutor, "as_completed": as_completed,
        },
    )


class _Managed:
    """Stands in for a session that is opened with `with` and closed after."""

    def __init__(self, inner):
        self.inner = inner

    def __enter__(self):
        return self.inner

    def __exit__(self, *exc):
        return False


def _managed(session):
    return lambda: _Managed(session)


def function_source(name):
    """The source of one top-level function, for asserting on its text."""
    src = (ROOT / "preprocess_json.py").read_text(encoding="utf-8")
    start = src.index(f"def {name}")
    rest = src[start:]
    end = re.search(r"\n(?=[^\s#])", rest[len(f"def {name}"):])
    body = rest if end is None else rest[: len(f"def {name}") + end.start()]
    return body


# ── cache key identity ──────────────────────────────────────────────────────

def test_same_text_gives_same_key(monkeypatch):
    m = load_module(monkeypatch)
    assert m["cache_key"](["a", "b"]) == m["cache_key"](["a", "b"])


def test_changed_text_invalidates(monkeypatch):
    m = load_module(monkeypatch)
    assert m["cache_key"](["a", "b"]) != m["cache_key"](["a", "b!"])


def test_reordered_text_invalidates(monkeypatch):
    m = load_module(monkeypatch)
    assert m["cache_key"](["a", "b"]) != m["cache_key"](["b", "a"])


def test_different_model_invalidates(monkeypatch):
    """Embeddings from one model must never be reused for another."""
    a = load_module(monkeypatch, model="nomic-embed-text")["cache_key"](["x"])
    b = load_module(monkeypatch, model="mxbai-embed-large")["cache_key"](["x"])
    assert a != b


def test_concatenation_cannot_collide(monkeypatch):
    """['ab','c'] and ['a','bc'] must not hash the same."""
    m = load_module(monkeypatch)
    assert m["cache_key"](["ab", "c"]) != m["cache_key"](["a", "bc"])


# ── cache round-trip ────────────────────────────────────────────────────────

@pytest.mark.parametrize("vectors", [[[float("nan")]], [[float("inf")]], [[]], [[1], [1, 2]], [1]])
def test_invalid_vectors_cannot_enter_or_survive_the_cache(tmp_path, monkeypatch, vectors):
    monkeypatch.chdir(tmp_path)
    m = load_module(monkeypatch)
    texts = ["text"] * len(vectors)

    class Reply:
        def json(self):
            return {"embeddings": vectors}

    with pytest.raises(ValueError):
        m["_vectors"](Reply(), texts)
    m["save_cached"]("f.json", texts, vectors)
    path = tmp_path / ".embed_cache" / "f.json.npz"
    assert not path.exists()
    if len(vectors) == 1:
        np.savez(path, key=m["cache_key"](texts), embeddings=np.asarray(vectors))
        assert m["load_cached"]("f.json", texts) is None


def test_cache_round_trip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = load_module(monkeypatch)
    texts = ["one", "two"]
    vecs = [[0.1, 0.2], [0.3, 0.4]]

    assert m["load_cached"]("f.json", texts) is None      # cold
    m["save_cached"]("f.json", texts, vecs)
    got = m["load_cached"]("f.json", texts)
    assert got is not None
    # The cache stores float32, so the vectors come back rounded.
    import numpy as np
    assert np.allclose(np.array(got), np.array(vecs, dtype=np.float32), atol=1e-6)


def test_cache_is_stored_as_npz(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = load_module(monkeypatch)
    m["save_cached"]("f.json", ["one"], [[0.1]])
    assert Path(m["CACHE_DIR"], "f.json.npz").exists()


def test_cache_misses_when_text_changes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = load_module(monkeypatch)
    m["save_cached"]("f.json", ["one"], [[0.1]])
    assert m["load_cached"]("f.json", ["one edited"]) is None


def test_corrupt_cache_is_a_miss_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = load_module(monkeypatch)
    os.makedirs(m["CACHE_DIR"], exist_ok=True)
    Path(m["CACHE_DIR"], "f.json.npz").write_bytes(b"not an npz file")
    assert m["load_cached"]("f.json", ["one"]) is None


def test_cache_write_is_atomic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = load_module(monkeypatch)
    m["save_cached"]("f.json", ["one"], [[0.1]])
    leftovers = [p for p in Path(m["CACHE_DIR"]).iterdir() if p.name.endswith(".partial")]
    assert not leftovers, "a .partial file was left behind"


def test_empty_texts_do_not_crash_the_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = load_module(monkeypatch)
    m["save_cached"]("f.json", [], [])
    assert m["load_cached"]("f.json", []) == []


# ── the cache is never unpickled ────────────────────────────────────────────

def test_cache_is_read_without_pickle():
    """A cached file must not be able to execute code when it is read."""
    assert "allow_pickle=False" in function_source("load_cached")


def test_no_joblib_left_in_the_pipeline():
    """joblib.load unpickles, so a tampered artifact would run code."""
    src = (ROOT / "preprocess_json.py").read_text(encoding="utf-8")
    assert "joblib" not in src


# ── task prefixes ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("model", ["nomic-embed-text", "nomic-embed-text:v1.5"])
def test_nomic_models_get_the_document_prefix(monkeypatch, model):
    m = load_module(monkeypatch, model=model)
    assert m["DOCUMENT_PREFIX"] == "search_document: "


@pytest.mark.parametrize(
    "model", ["embeddinggemma", "embeddinggemma:300m", "embeddinggemma-2:270m-q8_0-text"]
)
def test_embeddinggemma_models_get_the_document_prefix(monkeypatch, model):
    m = load_module(monkeypatch, model=model)
    assert m["DOCUMENT_PREFIX"] == "title: none | text: "


def test_other_models_take_raw_text(monkeypatch):
    m = load_module(monkeypatch, model="mxbai-embed-large")
    assert m["DOCUMENT_PREFIX"] == ""


def test_the_prefix_changes_the_cache_key(monkeypatch):
    """Vectors embedded without the prefix must never be reused."""
    m = load_module(monkeypatch)
    assert m["cache_key"](["search_document: a"]) != m["cache_key"](["a"])


# ── parallel batching must preserve order ───────────────────────────────────

def test_parallel_batches_come_back_in_order(monkeypatch):
    m = load_module(monkeypatch)
    import time as _t

    def fake_embed(batch):
        # Finish out of order on purpose: later batches return first.
        _t.sleep(0.02 if batch[0].startswith("a") else 0.001)
        return [[float(ord(t[0])), len(t)] for t in batch]

    m["_embed_batch"] = fake_embed
    texts = [f"{c}{i}" for c in "abcde" for i in range(4)]   # 20 texts
    got = m["create_embedding"](texts, batch_size=4)

    assert len(got) == len(texts)
    expected = [[float(ord(t[0])), len(t)] for t in texts]
    assert got == expected, "batches were reassembled out of order"


def test_parallel_batches_never_share_a_session(monkeypatch):
    """requests.Session is not thread-safe: each batch opens its own."""
    import threading

    m = load_module(monkeypatch)
    users = {}
    lock = threading.Lock()
    barrier = threading.Barrier(3)

    class FakeSession:
        def post(self, url, json, timeout):
            with lock:
                users.setdefault(id(self), set()).add(threading.get_ident())
            barrier.wait(5)   # all three batches are in flight together

            class Reply:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {"embeddings": [[1.0] for _ in json["input"]]}
            return Reply()

    shared = FakeSession()
    m["session"] = shared                     # what the module used to share
    m["_make_session"] = lambda: _Managed(FakeSession())
    m["EMBED_CONCURRENCY"] = 3

    got = m["create_embedding"]([f"t{i}" for i in range(6)], batch_size=2)

    assert len(got) == 6
    assert len(users) == 3
    assert all(len(threads) == 1 for threads in users.values())


def test_single_batch_path_still_works(monkeypatch):
    m = load_module(monkeypatch)
    m["_embed_batch"] = lambda b: [[1.0] for _ in b]
    assert m["create_embedding"](["x", "y"], batch_size=10) == [[1.0], [1.0]]


def test_empty_input_returns_empty(monkeypatch):
    m = load_module(monkeypatch)
    assert m["create_embedding"]([]) == []


def test_failed_batch_falls_back_to_one_at_a_time(monkeypatch):
    """A rejected batch is retried per text, and the vectors keep their order."""
    m = load_module(monkeypatch)
    requests = m["requests"]

    class FakeResponse:
        def __init__(self, texts):
            self.texts = texts

        def raise_for_status(self):
            if len(self.texts) > 1:
                raise requests.exceptions.HTTPError("batch too large")

        def json(self):
            return {"embeddings": [[float(len(t))] for t in self.texts]}

    class FakeSession:
        def post(self, url, json, timeout):
            return FakeResponse(json["input"])

    m["_make_session"] = _managed(FakeSession())
    assert m["_embed_batch"](["a", "bb", "ccc"]) == [[1.0], [2.0], [3.0]]


def test_a_failing_batch_propagates(monkeypatch):
    """A silent partial result would misalign every later chunk."""
    m = load_module(monkeypatch)

    def boom(batch):
        if batch[0] == "c0":
            raise RuntimeError("ollama died")
        return [[0.0] for _ in batch]

    m["_embed_batch"] = boom
    with pytest.raises(RuntimeError):
        m["create_embedding"]([f"{c}0" for c in "abcde"], batch_size=1)


def test_a_failed_batch_stops_the_batches_not_yet_started(monkeypatch):
    """Nothing is saved for a failed file, so the rest of its batches are wasted work.

    With Ollama gone each one would also wait out its own connection retries
    before the file is reported as failed.
    """
    import threading

    m = load_module(monkeypatch)
    m["EMBED_CONCURRENCY"] = 1
    sent = []
    lock = threading.Lock()

    def embed(batch):
        with lock:
            sent.append(batch[0])
        if batch[0] == "t0":
            raise RuntimeError("ollama died")
        time.sleep(0.01)
        return [[0.0] for _ in batch]

    m["_embed_batch"] = embed
    with pytest.raises(RuntimeError):
        m["create_embedding"]([f"t{i}" for i in range(40)], batch_size=1)

    assert len(sent) < 10, f"{len(sent)} of 40 batches were still sent after the first failed"


def test_a_short_reply_is_an_error_not_a_misalignment(monkeypatch):
    """Fewer vectors than texts would shift every later chunk onto the wrong embedding."""
    m = load_module(monkeypatch)

    class FakeResponse:
        def __init__(self, texts):
            self.texts = texts

        def raise_for_status(self):
            pass

        def json(self):
            return {"embeddings": [[float(len(t))] for t in self.texts[:-1]]}

    class FakeSession:
        def post(self, url, json, timeout):
            return FakeResponse(json["input"])

    m["_make_session"] = _managed(FakeSession())
    with pytest.raises(ValueError):
        m["create_embedding"](["a", "bb", "ccc", "dddd"], batch_size=2)


def test_failed_batch_with_failing_single_text_raises(monkeypatch):
    """When a batch fails and a text still fails alone, _embed_batch raises rather than shortening."""
    m = load_module(monkeypatch)
    requests = m["requests"]

    class FakeResponse:
        def __init__(self, texts):
            self.texts = texts

        def raise_for_status(self):
            if len(self.texts) > 1:
                raise requests.exceptions.HTTPError("batch too large")
            if "bad" in self.texts:
                raise requests.exceptions.HTTPError("invalid chunk")

        def json(self):
            return {"embeddings": [[float(len(t))] for t in self.texts]}

    class FakeSession:
        def post(self, url, json, timeout):
            return FakeResponse(json["input"])

    m["_make_session"] = _managed(FakeSession())
    with pytest.raises(requests.exceptions.HTTPError):
        m["_embed_batch"](["a", "bad", "ccc"])



# ── timeouts and retries ────────────────────────────────────────────────────

def test_embedding_requests_wait_as_long_as_ollama_timeout_says(monkeypatch):
    monkeypatch.setenv("OLLAMA_TIMEOUT", "45")
    m = load_module(monkeypatch)
    timeouts = []

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embeddings": [[1.0]]}

    class FakeSession:
        def post(self, url, json, timeout):
            timeouts.append(timeout)
            return FakeResponse()

    m["_make_session"] = _managed(FakeSession())
    m["_embed_batch"](["a"])
    assert timeouts == [45]


def test_the_embedding_timeout_defaults_to_the_dashboards(monkeypatch):
    monkeypatch.delenv("OLLAMA_TIMEOUT", raising=False)
    assert load_module(monkeypatch)["OLLAMA_TIMEOUT"] == 120


def test_a_timed_out_post_is_not_sent_again(monkeypatch):
    """Ollama accepted it and is slow: a retry would queue the same work twice."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    seen = []
    release = threading.Event()

    class Hangs(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.path)
            release.wait(10)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Hangs)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        session = load_module(monkeypatch)["_make_session"]()
        with pytest.raises(requests.exceptions.ReadTimeout):
            session.post(f"http://127.0.0.1:{server.server_address[1]}/api/embed",
                         json={"input": ["a"]}, timeout=0.3)
    finally:
        release.set()
        server.shutdown()
        server.server_close()
    assert seen == ["/api/embed"]


def test_an_unreachable_ollama_is_not_asked_again_text_by_text(monkeypatch):
    m = load_module(monkeypatch)
    calls = []

    class FakeSession:
        def post(self, url, json, timeout):
            calls.append(json["input"])
            raise requests.exceptions.ConnectionError("refused")

    m["_make_session"] = _managed(FakeSession())
    with pytest.raises(requests.exceptions.ConnectionError):
        m["_embed_batch"](["a", "b", "c"])
    assert calls == [["a", "b", "c"]]
