"""Spoken language per course, and Hindi end to end.

Whisper and Ollama are stand-ins, so what is checked here is the plumbing:
the language reaches the transcription stage, Hindi text survives every hop
unchanged, and the model is told to answer in the language of the question.
It is not a test of how well Whisper hears Hindi or the model writes it.
"""
import json
import sqlite3
import time
from contextlib import closing

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from test_resilience import _run_transcription, _StubWhisperModel  # noqa: E402
from test_web import MP4, _FakeOllama, _script, make_client, settings, upload, wait_for_job  # noqa: E402,F401

from rag_assistant import answer  # noqa: E402
from rag_assistant.store import DB_NAME, Store  # noqa: E402

HINDI_QUESTION = "प्रकाश संश्लेषण क्या है?"
HINDI_TEXT = "प्रकाश संश्लेषण वह प्रक्रिया है जिसमें पौधे सूर्य के प्रकाश से भोजन बनाते हैं।"


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    return root


def _env_recorder(tmp_path):
    """Three stand-in stages; the first writes the WHISPER_LANGUAGE it was given to a file."""
    seen = tmp_path / "seen.txt"
    scripts = []
    for number in (1, 2, 3):
        scripts.append((_script(tmp_path, f"s{number}.py", f"""
            import os
            if {number} == 1:
                open({str(seen)!r}, "w", encoding="utf-8").write(os.environ.get("WHISPER_LANGUAGE", "unset"))
            print("PROGRESS 1/1", flush=True)
        """), f"Stage {number}"))
    return scripts, seen


# -- the setting --------------------------------------------------------------

def test_a_course_has_no_language_until_one_is_set(library):
    store = Store(library / DB_NAME)

    assert store.course(1)["language"] is None
    assert store.course_language(1) is None


def test_a_database_made_before_languages_gets_the_column(library):
    with closing(sqlite3.connect(library / DB_NAME)) as db, db:
        db.execute("CREATE TABLE courses (id INTEGER PRIMARY KEY, title TEXT NOT NULL)")
        db.execute("INSERT INTO courses VALUES (1, 'Old course')")

    store = Store(library / DB_NAME)

    assert store.course(1) == {"id": 1, "title": "Old course", "language": None}
    store.set_course_language(1, "hi")
    assert Store(library / DB_NAME).course_language(1) == "hi"


def test_a_course_can_be_created_and_changed_to_hindi(library, tmp_path):
    client = make_client(library, tmp_path)

    created = client.post("/api/courses", json={"title": "Biology", "language": "hi"})
    course = created.json()["id"]
    assert created.status_code == 201 and created.json()["language"] == "hi"
    assert client.put(f"/api/courses/{course}/language", json={"language": "auto"}).status_code == 200
    listed = {c["id"]: c["language"] for c in client.get("/api/courses").json()}
    assert listed[course] == "auto"
    assert client.put(f"/api/courses/{course}/language", json={"language": None}).json()["language"] is None


@pytest.mark.parametrize("bad", ["english", "HI-IN", "h", "hi!", "1234", "../x"])
def test_a_language_that_is_not_a_code_is_refused(library, tmp_path, bad):
    client = make_client(library, tmp_path)

    assert client.put("/api/courses/1/language", json={"language": bad}).status_code == 422
    assert client.post("/api/courses", json={"title": "x", "language": bad}).status_code == 422
    assert client.get("/api/courses").json()[0]["language"] is None


def test_the_language_of_a_missing_course_is_not_found(library, tmp_path):
    client = make_client(library, tmp_path)

    assert client.put("/api/courses/99/language", json={"language": "hi"}).status_code == 404


# -- reaching Whisper ---------------------------------------------------------

def test_a_courses_language_reaches_the_transcription_stage(library, tmp_path, monkeypatch):
    monkeypatch.setenv("WHISPER_LANGUAGE", "en")
    scripts, seen = _env_recorder(tmp_path)
    client = make_client(library, tmp_path, scripts=scripts)
    client.put("/api/courses/1/language", json={"language": "hi"})
    upload(client)

    client.post("/api/process")

    assert wait_for_job(client)["state"] == "done"
    assert seen.read_text(encoding="utf-8") == "hi"


def test_a_course_without_a_language_uses_the_server_setting(library, tmp_path, monkeypatch):
    monkeypatch.setenv("WHISPER_LANGUAGE", "de")
    scripts, seen = _env_recorder(tmp_path)
    client = make_client(library, tmp_path, scripts=scripts)
    upload(client)

    client.post("/api/process")

    assert wait_for_job(client)["state"] == "done"
    assert seen.read_text(encoding="utf-8") == "de"


def test_two_courses_are_transcribed_in_their_own_languages(library, tmp_path, monkeypatch):
    monkeypatch.setenv("WHISPER_LANGUAGE", "en")
    scripts, seen = _env_recorder(tmp_path)
    client = make_client(library, tmp_path, scripts=scripts)
    other = client.post("/api/courses", json={"title": "Hindi course", "language": "hi"}).json()["id"]
    for prefix in ("/api", f"/api/courses/{other}"):
        client.post(prefix + "/videos", params={"name": "a.mp4"}, content=MP4)

    client.post(f"/api/courses/{other}/process")
    wait_for_job(client)                      # the default course is idle; wait on the other one
    for _ in range(300):
        if client.get(f"/api/courses/{other}/status").json()["job"]["state"] == "done":
            break
        time.sleep(0.1)

    assert seen.read_text(encoding="utf-8") == "hi"


def test_whisper_is_asked_for_hindi_and_the_hindi_transcript_is_kept_intact(tmp_path, monkeypatch):
    monkeypatch.setenv("WHISPER_LANGUAGE", "hi")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "audios").mkdir()
    (tmp_path / "jsons").mkdir()
    (tmp_path / "audios" / "1_lecture.mp3").write_bytes(b"ID3" + b"\0" * 512)
    seg = type("Seg", (), {"start": 0.0, "end": 5.0, "text": HINDI_TEXT})

    class HindiModel(_StubWhisperModel):
        def transcribe(self, path, **kw):
            self.inner.calls.append(kw)
            info = type("Info", (), {"duration": 5.0, "language": kw["language"]})
            return iter([seg]), info

    import test_resilience
    monkeypatch.setattr(test_resilience, "_StubWhisperModel", HindiModel)

    assert _run_transcription(monkeypatch) == 0

    assert HindiModel.instances[0].inner.calls[0]["language"] == "hi"
    saved = json.loads((tmp_path / "jsons" / "1_lecture.mp3.json").read_text(encoding="utf-8"))
    assert saved["language"] == "hi"
    assert saved["chunks"][0]["text"] == HINDI_TEXT


# -- answering ----------------------------------------------------------------

class _Recorder(_FakeOllama):
    last_prompt = None
    last_system = None

    def post(self, url, json=None, timeout=None):
        if not url.endswith("/api/embed"):
            _Recorder.last_prompt, _Recorder.last_system = json["prompt"], json["system"]
        return super().post(url, json=json, timeout=timeout)


def test_a_hindi_question_reaches_the_model_with_the_hindi_excerpt_and_a_reply_in_kind(library, tmp_path):
    from test_web import _write_index
    _write_index(library)
    chunks = json.loads((library / "chunks.json").read_text(encoding="utf-8"))
    chunks["chunks"][0]["text"] = HINDI_TEXT
    (library / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    client = make_client(library, tmp_path, session_factory=_Recorder)

    reply = client.post("/api/ask", json={"question": HINDI_QUESTION})

    assert reply.status_code == 200
    assert HINDI_QUESTION in _Recorder.last_prompt
    assert HINDI_TEXT in _Recorder.last_prompt
    assert "language the question is asked in" in _Recorder.last_system
    assert "language the question is asked in" in answer.SYSTEM_PROMPT
