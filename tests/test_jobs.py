"""The processing queue: kept in webapp.db, so it survives a restart.

Same setup as test_web.py (stub stages, fake Ollama, temporary library). A
crash is simulated by writing the rows a killed app would have left behind.
"""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from test_web import _stages, make_client, settings, upload, wait_for_job  # noqa: E402,F401

from rag_assistant import jobs, store as store_module  # noqa: E402
from rag_assistant.store import DB_NAME, MAX_ATTEMPTS, Store  # noqa: E402


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    return root


def _store(library):
    return Store(library / DB_NAME)


def test_a_finished_run_is_still_shown_after_a_restart(library, tmp_path):
    first = make_client(library, tmp_path)
    upload(first)
    first.post("/api/process")
    assert wait_for_job(first)["state"] == "done"

    restarted = make_client(library, tmp_path)

    job = restarted.get("/api/status").json()["job"]
    assert job["state"] == "done"
    assert job["stage_number"] == 3


def test_a_failure_is_still_shown_after_a_restart(library, tmp_path):
    first = make_client(library, tmp_path, scripts=_stages(tmp_path, codes=(0, 1, 0)))
    upload(first)
    first.post("/api/process")
    assert wait_for_job(first)["state"] == "failed"

    job = make_client(library, tmp_path).get("/api/status").json()["job"]

    assert job["state"] == "failed"
    assert "Stage 2 failed" in job["message"]


def test_a_run_that_was_interrupted_carries_on_after_a_restart(library, tmp_path):
    upload_client = make_client(library, tmp_path)
    upload(upload_client)
    store = _store(library)
    store.enqueue_job(1)
    assert store.claim_job()["attempts"] == 1       # the app died here, mid-run

    restarted = make_client(library, tmp_path)

    job = wait_for_job(restarted)
    assert job["state"] == "done"
    assert job["resumed"] is True


def test_a_run_that_keeps_being_interrupted_is_given_up_on(library, tmp_path):
    store = _store(library)
    store.enqueue_job(1)
    for _ in range(MAX_ATTEMPTS):
        assert store.claim_job()["state"] == "running"
        store.recover_jobs()
        if store.latest_job(1)["state"] == "failed":
            break

    job = store.latest_job(1)
    assert job["state"] == "failed"
    assert job["attempts"] == MAX_ATTEMPTS
    assert "Process videos" in job["message"]
    assert store.claim_job() is None


def test_a_waiting_run_starts_after_a_restart(library, tmp_path):
    seed = make_client(library, tmp_path)
    upload(seed)
    _store(library).enqueue_job(1)                  # queued, but the app stopped before running it

    job = wait_for_job(make_client(library, tmp_path))

    assert job["state"] == "done"
    assert job["resumed"] is False


def test_a_course_cannot_be_queued_twice(library):
    store = _store(library)

    assert store.enqueue_job(1) is not None
    assert store.enqueue_job(1) is None
    assert store.latest_job(1)["state"] == "queued"


def test_courses_run_oldest_first_and_one_at_a_time(library):
    store = _store(library)
    second = store.create_course("Second")
    third = store.create_course("Third")
    for course in (second, 1, third):
        store.enqueue_job(course)

    assert store.latest_job(third)["ahead"] == 2
    first = store.claim_job()
    assert first["course_id"] == second
    assert store.claim_job() is None                # one run at a time
    store.finish_job(first["id"], "done")
    assert store.claim_job()["course_id"] == 1
    assert store.latest_job(third)["ahead"] == 1


def test_progress_is_kept_while_a_run_is_going(library):
    store = _store(library)
    store.enqueue_job(1)
    job = store.claim_job()

    store.update_job(job["id"], stage="Index", stage_number=3, done=4, total=9, warnings=["w"])

    now = store.latest_job(1)
    assert (now["stage"], now["stage_number"], now["done"], now["total"], now["warnings"]) == ("Index", 3, 4, 9, ["w"])


def test_old_finished_runs_are_dropped(library):
    store = _store(library)
    for _ in range(store_module.KEEP_FINISHED_JOBS + 5):
        store.enqueue_job(1)
        store.finish_job(store.claim_job()["id"], "done")
    store.enqueue_job(1)

    with store._db() as db:
        assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == store_module.KEEP_FINISHED_JOBS + 1


def test_a_run_that_cannot_start_is_reported_not_left_running(library, tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no such interpreter")

    monkeypatch.setattr(jobs.subprocess, "Popen", refuse)
    client = make_client(library, tmp_path)
    upload(client)
    client.post("/api/process")

    job = wait_for_job(client)

    assert job["state"] == "failed"
    assert "Stage 1 stopped: no such interpreter" in job["message"]


def test_uploads_are_refused_while_a_run_waits(library, tmp_path):
    client = make_client(library, tmp_path)
    upload(client)
    _store(library).enqueue_job(1)

    again = upload(client, name="b.mp4")

    assert again.status_code == 409
