"""The web app: uploads, processing progress, questions and video playback.

Everything runs in-process against a temporary library. Ollama is a fake
session and the three pipeline stages are small scripts that print PROGRESS
lines and exit with the code under test, so no network, ffmpeg or model is used.
"""
import json
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
import requests

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

import media  # noqa: E402
from rag_assistant import answer, web  # noqa: E402

MP4 = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 8
MKV = b"\x1a\x45\xdf\xa3" + b"\x00" * 64
AVI = b"RIFF\x00\x00\x00\x00AVI LIST" + b"\x00" * 64


class _Reply:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class _FakeOllama:
    """Stands in for requests.Session: every question embeds to the first axis."""

    def __init__(self, fail=False):
        self.fail = fail
        self.closed = False

    def post(self, url, json=None, timeout=None):
        if self.fail:
            raise requests.ConnectionError("refused")
        if url.endswith("/api/embed"):
            return _Reply({"embeddings": [[1.0, 0.0]]})
        return _Reply({"response": "It is in Video 1 at 0:00.", "done_reason": "stop"})

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setattr(answer, "EMBED_MODEL", "embed-model")
    monkeypatch.setattr(answer, "DOCUMENT_PREFIX", "")
    monkeypatch.setattr(answer, "QUERY_PREFIX", "")
    monkeypatch.setattr(answer, "OLLAMA_URL", "http://ollama.test")


def _write_index(root):
    chunks = [
        {"number": "1", "title": "Intro", "start": 0, "end": 30, "text": "first", "chunk_id": 0},
        {"number": "2", "title": "Next", "start": 60, "end": 90, "text": "second", "chunk_id": 1},
    ]
    (root / "chunks.json").write_text(json.dumps({
        "corpus_id": "c", "model": "embed-model", "document_prefix": "", "chunks": chunks,
    }), encoding="utf-8")
    np.save(root / "embedding_matrix.npy", np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    (root / "embedding_matrix.meta.json").write_text(
        json.dumps({"corpus_id": "c", "rows": 2, "model": "embed-model"}), encoding="utf-8")


def _script(tmp_path, name, source):
    path = tmp_path / "stages" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return path


def _stages(tmp_path, codes=(0, 0, 0), on_last=""):
    scripts = []
    for number, code in enumerate(codes, 1):
        scripts.append((_script(tmp_path, f"s{number}.py", f"""
            print("PROGRESS 1/2", flush=True)
            print("PROGRESS 2/2", flush=True)
            {on_last if number == len(codes) else ""}
            print("stage {number} says hello", flush=True)
            raise SystemExit({code})
        """), f"Stage {number}"))
    return scripts


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    return root


def make_client(library, tmp_path, **options):
    if "scripts" not in options:
        options["scripts"] = _stages(tmp_path)
    options.setdefault("session_factory", _FakeOllama)
    return TestClient(web.create_app(library, **options), base_url="http://localhost")


@pytest.fixture
def client(library, tmp_path):
    return make_client(library, tmp_path)


def upload(client, name="lecture.mp4", data=MP4, **kwargs):
    return client.post("/api/videos", params={"name": name}, content=data, **kwargs)


def wait_for_job(client, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get("/api/status").json()["job"]
        if job["state"] not in ("queued", "running"):
            return job
        time.sleep(0.05)
    raise AssertionError("the job did not finish")


# ── the page and the status ─────────────────────────────────────────────────

def test_status_of_an_empty_library(client):
    status = client.get("/api/status").json()

    assert status["videos"] == []
    assert status["chunks"] == 0
    assert status["index_problem"] == ""
    assert status["job"]["state"] == "idle"


def test_the_page_and_its_scripts_are_served_with_protective_headers(client):
    page = client.get("/")

    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert page.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert "<script" in page.text and "app.js" in page.text
    for asset in ("app.js", "style.css"):
        assert client.get(f"/static/{asset}").status_code == 200


def test_the_page_has_no_inline_script(client):
    # The CSP forbids inline script; keeping it out of the page is what makes that hold.
    import re

    scripts = re.findall(r"<script\b[^>]*>", client.get("/").text)
    assert scripts and all("src=" in tag for tag in scripts)
    assert " onclick=" not in client.get("/").text


# ── only this machine may talk to it ────────────────────────────────────────

def test_a_request_for_another_host_name_is_refused(client):
    assert client.get("/api/status", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/api/status", headers={"host": "localhost.evil.example"}).status_code == 400


@pytest.mark.parametrize("host", ["localhost", "localhost:8000", "127.0.0.1:8000", "[::1]:8000"])
def test_loopback_host_names_are_accepted(client, host):
    assert client.get("/api/status", headers={"host": host}).status_code == 200


def test_a_post_from_another_origin_is_refused(client, library):
    refused = upload(client, headers={"origin": "http://evil.example"})

    assert refused.status_code == 403
    assert not list((library / "videos").iterdir())


def test_a_post_from_its_own_origin_is_accepted(client):
    assert upload(client, headers={"origin": "http://localhost"}).status_code == 201


def test_the_server_binds_only_to_the_loopback_address():
    assert web.HOST == "127.0.0.1"


# ── uploads ─────────────────────────────────────────────────────────────────

def test_uploading_a_video_stores_it_under_videos(client, library):
    done = upload(client)

    assert done.status_code == 201
    assert done.json() == {"name": "lecture.mp4", "size": len(MP4)}
    assert (library / "videos" / "lecture.mp4").read_bytes() == MP4
    assert [p.name for p in (library / "videos").iterdir()] == ["lecture.mp4"]
    assert client.get("/api/status").json()["videos"] == [{"name": "lecture.mp4", "size": len(MP4)}]


@pytest.mark.parametrize("name,data", [("a.mkv", MKV), ("b.avi", AVI), ("c.mov", MP4)])
def test_every_accepted_container_can_be_uploaded(client, name, data):
    assert upload(client, name, data).status_code == 201


def test_every_video_extension_the_pipeline_accepts_has_a_signature_check():
    assert set(web.SIGNATURES) == set(media.VIDEO_EXTENSIONS)
    assert set(web.MEDIA_TYPES) == set(media.VIDEO_EXTENSIONS)


@pytest.mark.parametrize("name", ["notes.txt", "lecture.mp3", "lecture", "lecture.mp4.exe", "x.partial"])
def test_a_file_that_is_not_a_video_is_refused(client, library, name):
    assert upload(client, name).status_code == 415
    assert not list((library / "videos").iterdir())


@pytest.mark.parametrize("name", [
    "../evil.mp4", "a/b.mp4", "..\\evil.mp4", "C:\\evil.mp4", "/etc/x.mp4", ".hidden.mp4",
    "trailing .mp4 ", " lead.mp4", "dot.mp4.", "bad\x00name.mp4", "new\nline.mp4", "a:b.mp4", "CON.mp4", "nul.tar.mp4",
    "x" * 300 + ".mp4", "",
])
def test_a_name_that_could_leave_the_videos_folder_is_refused(client, library, tmp_path, name):
    refused = upload(client, name)

    assert refused.status_code in (400, 415)
    assert not list((library / "videos").iterdir())
    assert not (tmp_path / "evil.mp4").exists() and not (library / "evil.mp4").exists()


def test_a_file_whose_contents_are_not_a_video_is_refused(client, library):
    refused = upload(client, "fake.mp4", b"MZ\x90\x00 this is not a video at all, just text" * 4)

    assert refused.status_code == 415
    assert not list((library / "videos").iterdir())


def test_a_container_that_does_not_match_its_extension_is_refused(client):
    assert upload(client, "x.mkv", MP4).status_code == 415
    assert upload(client, "y.avi", MKV).status_code == 415


def test_a_file_too_short_to_identify_is_refused(client):
    assert upload(client, "tiny.mp4", b"ftyp").status_code == 415


def test_an_empty_upload_is_refused(client, library):
    assert upload(client, data=b"").status_code == 400
    assert not list((library / "videos").iterdir())


def test_a_disk_error_while_saving_is_reported_and_leaves_nothing(client, library, monkeypatch):
    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(web.os, "replace", full)

    refused = upload(client)

    assert refused.status_code == 500
    assert "No space left" in refused.json()["detail"]
    assert not list((library / "videos").iterdir())


def test_an_upload_over_the_limit_is_refused_and_leaves_nothing(library, tmp_path):
    small = make_client(library, tmp_path, max_upload_bytes=100)

    refused = upload(small)

    assert refused.status_code == 413
    assert not list((library / "videos").iterdir())


def test_an_upload_over_the_limit_is_stopped_even_without_a_declared_length(library, tmp_path):
    small = make_client(library, tmp_path, max_upload_bytes=100)

    def body():
        yield MP4[:50]
        yield MP4[50:]

    refused = small.post("/api/videos", params={"name": "big.mp4"}, content=body())

    assert refused.status_code == 413
    assert not list((library / "videos").iterdir())


def test_a_file_exactly_at_the_limit_is_accepted(library, tmp_path):
    exact = make_client(library, tmp_path, max_upload_bytes=len(MP4))

    assert upload(exact).status_code == 201


def test_uploading_the_same_name_twice_does_not_overwrite(client, library):
    upload(client)

    again = upload(client, data=MP4 + b"changed")

    assert again.status_code == 409
    assert (library / "videos" / "lecture.mp4").read_bytes() == MP4


@pytest.mark.parametrize("other", ["LECTURE.mp4", "Lecture.MP4", "lecture.mp4"])
def test_a_name_that_differs_only_in_case_is_the_same_video(client, other):
    # On macOS and Windows these are one file; two of them must never be written at once.
    upload(client)

    assert upload(client, other).status_code == 409


def test_a_name_that_differs_only_in_unicode_form_is_the_same_video(client):
    assert upload(client, "caf\u00e9.mp4").status_code == 201
    assert upload(client, "cafe\u0301.mp4").status_code == 409


@pytest.mark.parametrize("other", ["lecture.mp4", "LECTURE.MP4"])
def test_a_name_already_being_uploaded_is_refused(library, tmp_path, other):
    app = web.create_app(library, scripts=_stages(tmp_path), session_factory=_FakeOllama)
    assert app.state.library.claim_upload("lecture.mp4") == ""

    refused = TestClient(app, base_url="http://localhost").post(
        "/api/videos", params={"name": other}, content=MP4)

    assert refused.status_code == 409


def test_a_failed_upload_releases_its_name(client):
    assert upload(client, data=b"not a video, not at all" * 3).status_code == 415

    assert upload(client).status_code == 201


def test_partial_uploads_left_by_a_crash_are_removed_at_startup(library, tmp_path):
    videos = library / "videos"
    videos.mkdir()
    (videos / ".old.mp4.partial").write_bytes(b"half")
    (videos / "kept.mp4").write_bytes(MP4)

    client = make_client(library, tmp_path)

    assert sorted(p.name for p in videos.iterdir()) == ["kept.mp4"]
    assert [v["name"] for v in client.get("/api/status").json()["videos"]] == ["kept.mp4"]


def test_a_symlink_in_videos_is_not_listed(library, tmp_path):
    videos = library / "videos"
    videos.mkdir()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(MP4)
    try:
        (videos / "link.mp4").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are not available here")

    assert make_client(library, tmp_path).get("/api/status").json()["videos"] == []


# ── processing ──────────────────────────────────────────────────────────────

def test_processing_without_videos_is_refused(client):
    assert client.post("/api/process").status_code == 409


def test_processing_runs_each_stage_and_reports_progress(client, library):
    upload(client)

    started = client.post("/api/process")
    job = wait_for_job(client)

    assert started.status_code == 202
    assert job["state"] == "done"
    assert job["stage_count"] == 3
    assert job["stage_number"] == 3
    assert (job["done"], job["total"]) == (2, 2)
    assert job["warnings"] == []


def test_stages_run_in_the_library_folder(library, tmp_path):
    marker = _script(tmp_path, "where.py", """
        import os
        open("ran_here.txt", "w").write(os.getcwd())
    """)
    client = make_client(library, tmp_path, scripts=[(marker, "Where")])
    upload(client)

    client.post("/api/process")
    wait_for_job(client)

    assert Path((library / "ran_here.txt").read_text(encoding="utf-8")).resolve() == library.resolve()


def test_a_stage_that_lost_some_files_is_a_warning_and_the_run_goes_on(library, tmp_path):
    client = make_client(library, tmp_path, scripts=_stages(tmp_path, codes=(0, 2, 0)))
    upload(client)

    client.post("/api/process")
    job = wait_for_job(client)

    assert job["state"] == "done"
    assert job["stage_number"] == 3
    assert job["warnings"] == ["Stage 2: some files failed; the rest went on."]


def test_a_failed_stage_stops_the_run_and_says_why(library, tmp_path):
    client = make_client(library, tmp_path, scripts=_stages(tmp_path, codes=(0, 1, 0)))
    upload(client)

    client.post("/api/process")
    job = wait_for_job(client)

    assert job["state"] == "failed"
    assert job["stage_number"] == 2
    assert "Stage 2 failed (exit 1)" in job["message"]
    assert "stage 2 says hello" in job["message"]


def test_a_second_run_cannot_start_while_one_is_going(library, tmp_path):
    slow = _script(tmp_path, "slow.py", """
        import time
        print("PROGRESS 0/1", flush=True)
        time.sleep(1.5)
    """)
    client = make_client(library, tmp_path, scripts=[(slow, "Slow")])
    upload(client)

    assert client.post("/api/process").status_code == 202
    assert client.post("/api/process").status_code == 409
    assert upload(client, "other.mp4").status_code == 409
    assert wait_for_job(client)["state"] == "done"
    assert upload(client, "other.mp4").status_code == 201


def test_processing_picks_up_the_index_it_wrote(library, tmp_path):
    writer = _script(tmp_path, "index.py", f"""
        import json
        import numpy as np
        chunks = {[{"number": "1", "title": "Intro", "start": 0, "end": 30, "text": "first", "chunk_id": 0}]!r}
        json.dump({{"corpus_id": "c", "model": "embed-model", "document_prefix": "", "chunks": chunks}},
                  open("chunks.json", "w"))
        np.save("embedding_matrix.npy", np.array([[1.0, 0.0]], dtype=np.float32))
        json.dump({{"corpus_id": "c", "rows": 1, "model": "embed-model"}},
                  open("embedding_matrix.meta.json", "w"))
    """)
    client = make_client(library, tmp_path, scripts=[(writer, "Index")])
    upload(client)
    assert client.get("/api/status").json()["chunks"] == 0

    client.post("/api/process")
    assert wait_for_job(client)["state"] == "done"

    assert client.get("/api/status").json()["chunks"] == 1


def test_a_run_ends_even_if_reading_the_new_index_goes_wrong(library, tmp_path, monkeypatch):
    client = make_client(library, tmp_path)
    upload(client)

    def broken(root):
        raise MemoryError("out of memory")

    monkeypatch.setattr(web.answer, "load_index", broken)
    client.post("/api/process")
    job = wait_for_job(client)

    assert job["state"] == "failed"
    assert "out of memory" in job["message"]
    assert upload(client, "again.mp4").status_code == 201


def test_a_stage_that_cannot_start_fails_the_run(library, tmp_path, monkeypatch):
    client = make_client(library, tmp_path, scripts=[(tmp_path / "x.py", "Gone")])
    upload(client)
    monkeypatch.setattr(web.sys, "executable", str(tmp_path / "no-such-python"))

    client.post("/api/process")
    job = wait_for_job(client)

    assert job["state"] == "failed"
    assert job["message"].startswith("Gone stopped:")


# ── asking ──────────────────────────────────────────────────────────────────

@pytest.fixture
def indexed(library, tmp_path):
    _write_index(library)
    (library / "videos").mkdir()
    (library / "videos" / "intro.mp4").write_bytes(MP4)
    (library / "audios").mkdir()
    (library / "audios" / "1_intro.mp4.mp3").write_bytes(b"x")
    (library / "audios" / "1_intro.mp4.mp3.source.json").write_text(
        json.dumps({"source": "intro.mp4", "size": 1, "mtime_ns": 1}), encoding="utf-8")
    return make_client(library, tmp_path)


def test_asking_before_anything_is_indexed_says_what_to_do(client):
    refused = client.post("/api/ask", json={"question": "what?"})

    assert refused.status_code == 409
    assert "upload" in refused.json()["detail"].lower()


def test_asking_returns_the_answer_and_where_to_watch(indexed):
    reply = indexed.post("/api/ask", json={"question": "what is first?"})

    assert reply.status_code == 200
    body = reply.json()
    assert body["answer"] == "It is in Video 1 at 0:00."
    assert body["low_relevance"] is False
    assert "Video 1" in body["sources_line"]
    assert body["sources"][0] == {
        "number": "1", "title": "Intro", "start": 0.0, "end": 30.0, "video_url": "/api/videos/1"}


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -5, "soon"])
def test_a_timestamp_that_is_not_a_finite_time_does_not_break_the_answer(library, tmp_path, bad):
    _write_index(library)
    chunks = json.loads((library / "chunks.json").read_text(encoding="utf-8"))
    chunks["chunks"][0]["start"] = bad
    (library / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")

    reply = make_client(library, tmp_path).post("/api/ask", json={"question": "q"})

    assert reply.status_code == 200
    assert reply.json()["sources"][0]["start"] == 0.0


def test_a_source_with_no_video_file_has_no_link(indexed, library):
    (library / "videos" / "intro.mp4").unlink()

    body = indexed.post("/api/ask", json={"question": "what is first?"}).json()

    assert body["sources"][0]["video_url"] is None


def test_the_ollama_session_is_closed_after_each_question(library, tmp_path):
    _write_index(library)
    sessions = []

    def factory():
        sessions.append(_FakeOllama())
        return sessions[-1]

    asked = make_client(library, tmp_path, session_factory=factory)
    asked.post("/api/ask", json={"question": "q"})

    assert len(sessions) == 1 and sessions[0].closed


def test_a_failing_model_is_reported_as_a_bad_gateway_with_a_readable_message(library, tmp_path):
    _write_index(library)
    failing = make_client(library, tmp_path, session_factory=lambda: _FakeOllama(fail=True))

    reply = failing.post("/api/ask", json={"question": "q"})

    assert reply.status_code == 502
    assert "ollama serve" in reply.json()["detail"]


@pytest.mark.parametrize("question", ["", "x" * 2001])
def test_an_empty_or_huge_question_is_refused(indexed, question):
    assert indexed.post("/api/ask", json={"question": question}).status_code == 422


def test_a_blank_question_is_refused(indexed):
    assert indexed.post("/api/ask", json={"question": "   "}).status_code == 422


def test_a_rejected_saved_index_is_explained(library, tmp_path):
    _write_index(library)
    (library / "embedding_matrix.npy").unlink()
    rejected = make_client(library, tmp_path)

    reply = rejected.post("/api/ask", json={"question": "q"})

    assert reply.status_code == 409
    assert "missing" in reply.json()["detail"]
    assert "missing" in rejected.get("/api/status").json()["index_problem"]


# ── playing a video ─────────────────────────────────────────────────────────

def test_a_video_is_served_with_its_type(indexed):
    video = indexed.get("/api/videos/1")

    assert video.status_code == 200
    assert video.headers["content-type"] == "video/mp4"
    assert video.content == MP4


def test_a_video_supports_range_requests_so_the_player_can_seek(indexed):
    part = indexed.get("/api/videos/1", headers={"range": "bytes=10-19"})

    assert part.status_code == 206
    assert part.content == MP4[10:20]
    assert part.headers["content-range"] == f"bytes 10-19/{len(MP4)}"


@pytest.mark.parametrize("number", [0, 2, 99999])
def test_an_unknown_lecture_number_is_not_found(indexed, number):
    assert indexed.get(f"/api/videos/{number}").status_code == 404


@pytest.mark.parametrize("number", ["abc", "1.5", "-1", "%2e%2e%2fsecret"])
def test_a_lecture_number_must_be_a_number(indexed, number):
    assert indexed.get(f"/api/videos/{number}").status_code in (404, 422)


def test_a_video_is_never_found_by_a_path_in_the_url(indexed, library):
    (library / "secret.mp4").write_bytes(MP4)

    for path in ("/api/videos/..%2Fsecret.mp4", "/api/videos/../secret.mp4", "/videos/intro.mp4",
                 "/static/../secret.mp4", "/static/..%2Fsecret.mp4"):
        assert indexed.get(path).status_code in (404, 422)


def test_a_source_record_naming_a_path_outside_videos_is_ignored(library, tmp_path):
    (library / "secret.mp4").parent.mkdir(exist_ok=True)
    (library / "secret.mp4").write_bytes(MP4)
    (library / "audios").mkdir()
    (library / "videos").mkdir()
    (library / "audios" / "1_x.mp4.mp3").write_bytes(b"x")
    for source in ("../secret.mp4", "..\\secret.mp4", str(library / "secret.mp4"), "sub/../../secret.mp4"):
        (library / "audios" / "1_x.mp4.mp3.source.json").write_text(
            json.dumps({"source": source}), encoding="utf-8")

        assert make_client(library, tmp_path).get("/api/videos/1").status_code == 404


def test_a_source_record_naming_something_that_is_not_a_video_is_ignored(library, tmp_path):
    (library / "videos").mkdir()
    (library / "videos" / "notes.txt").write_text("secret", encoding="utf-8")
    (library / "audios").mkdir()
    (library / "audios" / "1_notes.txt.mp3").write_bytes(b"x")
    (library / "audios" / "1_notes.txt.mp3.source.json").write_text(
        json.dumps({"source": "notes.txt"}), encoding="utf-8")

    assert make_client(library, tmp_path).get("/api/videos/1").status_code == 404


def test_audio_made_before_source_records_existed_still_finds_its_video(library, tmp_path):
    (library / "videos").mkdir()
    (library / "videos" / "old.mp4").write_bytes(MP4)
    (library / "audios").mkdir()
    (library / "audios" / "3_old.mp4.mp3").write_bytes(b"x")

    assert make_client(library, tmp_path).get("/api/videos/3").content == MP4


def test_a_symlinked_video_is_not_served(library, tmp_path):
    (library / "videos").mkdir()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(MP4)
    try:
        (library / "videos" / "old.mp4").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are not available here")
    (library / "audios").mkdir()
    (library / "audios" / "3_old.mp4.mp3").write_bytes(b"x")

    assert make_client(library, tmp_path).get("/api/videos/3").status_code == 404


# ── the entry point ─────────────────────────────────────────────────────────

@pytest.fixture
def served(monkeypatch, tmp_path):
    """What main() hands to uvicorn, with no server started."""
    import uvicorn
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: calls.append(options))
    monkeypatch.setenv("RAG_LIBRARY", str(tmp_path))
    return calls


def test_the_server_listens_on_the_loopback_address_unless_told_otherwise(served, monkeypatch):
    monkeypatch.delenv("RAG_WEB_HOST", raising=False)

    web.main()

    assert served[0]["host"] == "127.0.0.1"


def test_a_container_can_bind_all_its_interfaces(served, monkeypatch):
    monkeypatch.setenv("RAG_WEB_HOST", "0.0.0.0")

    web.main()

    assert served[0]["host"] == "0.0.0.0"


def test_an_empty_bind_address_stops_the_server_with_a_sentence(served, monkeypatch, capsys):
    monkeypatch.setenv("RAG_WEB_HOST", "")

    with pytest.raises(SystemExit) as stop:
        web.main()

    assert stop.value.code == 1
    assert "RAG_WEB_HOST" in capsys.readouterr().err
    assert served == []


def test_a_foreign_host_name_is_still_refused_when_bound_to_all_interfaces(tmp_path):
    # The container binds 0.0.0.0, so the Host check is what keeps a page on
    # another site (DNS rebinding) away from it.
    app = web.create_app(tmp_path)
    client = TestClient(app, base_url="http://localhost")

    assert client.get("/api/status", headers={"host": "192.168.1.5:8000"}).status_code == 400

@pytest.mark.parametrize("variable,value", [
    ("RAG_WEB_PORT", "eighty"), ("RAG_WEB_PORT", "0"), ("RAG_WEB_PORT", "70000"),
    ("MAX_UPLOAD_MB", "lots"), ("MAX_UPLOAD_MB", "0"),
])
def test_bad_settings_stop_the_server_with_a_sentence(monkeypatch, capsys, variable, value):
    monkeypatch.setenv(variable, value)

    with pytest.raises(SystemExit) as stop:
        web.main()

    assert stop.value.code == 1
    assert variable in capsys.readouterr().err
