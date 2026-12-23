"""Opening a database made before administrators and teachers were separate roles."""
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from test_accounts import CHEAP, PASSWORD, Site  # noqa: E402
from test_web import settings  # noqa: E402,F401

from rag_assistant import passwords  # noqa: E402
from rag_assistant.store import DB_NAME, Store, _digest  # noqa: E402

# The tables exactly as the version before this change made them.
OLD_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('instructor', 'student'))
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    csrf_token TEXT NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS courses (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    language TEXT
);
CREATE TABLE IF NOT EXISTS enrollments (
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    PRIMARY KEY (course_id, user_id)
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    state TEXT NOT NULL CHECK (state IN ('queued', 'running', 'done', 'failed')),
    stage TEXT NOT NULL DEFAULT '',
    stage_number INTEGER NOT NULL DEFAULT 0,
    done INTEGER NOT NULL DEFAULT 0,
    total INTEGER NOT NULL DEFAULT 0,
    message TEXT NOT NULL DEFAULT '',
    warnings TEXT NOT NULL DEFAULT '[]',
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_by_course ON jobs (course_id, id);
"""


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    hashed = passwords.hash_password(PASSWORD, CHEAP)
    with closing(sqlite3.connect(root / DB_NAME)) as db, db:
        db.executescript(OLD_SCHEMA)
        db.executemany("INSERT INTO users VALUES (?, ?, ?, ?)", [
            (3, "Head", hashed, "instructor"), (5, "deputy", hashed, "instructor"), (8, "pupil", hashed, "student")])
        db.executemany("INSERT INTO courses VALUES (?, ?, ?)", [(1, "Default course", None), (4, "Hindi", "hi")])
        db.execute("INSERT INTO enrollments VALUES (4, 8)")
        db.execute("INSERT INTO sessions VALUES (?, 3, 'csrf', ?)", (_digest("open-session"), time.time() + 600))
        db.execute("INSERT INTO jobs (course_id, state, created_at) VALUES (4, 'done', 1.0)")
    return root


def dump(library):
    with closing(sqlite3.connect(library / DB_NAME)) as db:
        return list(db.iterdump()), db.execute("PRAGMA user_version").fetchone()[0]


def test_every_instructor_becomes_an_administrator_and_nothing_is_lost(library, tmp_path):
    site = Site(library, tmp_path)

    head = site.client()
    head.cookies.set("rag_session", "open-session")     # a browser that was signed in before the upgrade
    assert head.get("/api/me").json()["user"] == {"id": 3, "username": "Head", "role": "administrator"}
    assert {(u["id"], u["username"], u["role"]) for u in head.get("/api/users").json()} == {
        (3, "Head", "administrator"), (5, "deputy", "administrator"), (8, "pupil", "student")}
    assert head.get("/api/courses").json() == [
        {"id": 1, "title": "Default course", "language": None}, {"id": 4, "title": "Hindi", "language": "hi"}]
    assert head.get("/api/courses/4/status").json()["job"]["state"] == "done"
    assert site.sign_in("deputy").get("/api/courses/1/status").status_code == 200
    pupil = site.sign_in("pupil")
    assert [c["id"] for c in pupil.get("/api/courses").json()] == [4]


def test_an_upgraded_database_takes_the_new_roles_and_still_cascades(library, tmp_path):
    site = Site(library, tmp_path)
    head = site.sign_in("head")

    assert head.put("/api/users/5/role", json={"role": "teacher"}).status_code == 200
    assert head.put("/api/courses/4/teachers/5").status_code == 200
    assert [c["id"] for c in site.sign_in("deputy").get("/api/courses").json()] == [4]
    assert head.delete("/api/users/8").status_code == 200
    assert head.get("/api/courses/4/students").json() == []
    with closing(sqlite3.connect(library / DB_NAME)) as db:
        assert db.execute("SELECT COUNT(*) FROM enrollments").fetchone() == (0,)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_the_upgrade_runs_once(library):
    Store(library / DB_NAME)
    first = dump(library)

    Store(library / DB_NAME)

    assert dump(library) == first
    assert first[1] == 1


def test_an_upgrade_that_fails_part_way_leaves_the_old_database(library):
    with closing(sqlite3.connect(library / DB_NAME)) as db, db:
        db.execute("PRAGMA ignore_check_constraints = ON")
        db.execute("UPDATE users SET role = 'unheard of' WHERE id = 8")     # the new table will refuse it
    before = dump(library)

    with pytest.raises(sqlite3.IntegrityError):
        Store(library / DB_NAME)

    assert dump(library) == before


def test_two_processes_can_open_the_old_database_at_the_same_time(library):
    script = textwrap.dedent("""
        import sys
        from rag_assistant.store import Store
        print("ready", flush=True)
        sys.stdin.readline()
        print(sorted(user["role"] for user in Store(sys.argv[1]).users()), flush=True)
    """)
    with closing(sqlite3.connect(library / DB_NAME, isolation_level=None)) as db:
        db.execute("BEGIN IMMEDIATE")       # hold both at the write lock, past their first look at the version
        processes = [subprocess.Popen(
            [sys.executable, "-c", script, str(library / DB_NAME)], cwd=Path(__file__).parent.parent,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
        for process in processes:
            assert process.stdout.readline() == "ready\n"
            process.stdin.write("go\n")
            process.stdin.flush()
        time.sleep(1)
        assert [process.poll() for process in processes] == [None, None]
        db.execute("COMMIT")

    for process in processes:
        out, err = process.communicate(timeout=30)
        assert (process.returncode, out) == (0, "['administrator', 'administrator', 'student']\n"), err
    assert dump(library)[1] == 1


def test_whoever_waited_for_an_upgrade_does_not_repeat_it(library):
    waiting = threading.Thread(target=Store, args=(library / DB_NAME,))
    with closing(sqlite3.connect(library / DB_NAME, isolation_level=None)) as db:
        db.execute("BEGIN IMMEDIATE")
        waiting.start()
        time.sleep(1)       # it has seen the old version by now, and waits for the write lock
        assert waiting.is_alive()
        db.execute("PRAGMA user_version = 1")       # nothing else, so a repeated upgrade would show
        db.execute("COMMIT")
    waiting.join(timeout=30)

    with closing(sqlite3.connect(library / DB_NAME)) as db:
        assert db.execute("SELECT role FROM users ORDER BY id").fetchall() == [
            ("instructor",), ("instructor",), ("student",)]


def test_the_documented_way_back_can_be_followed_by_a_second_upgrade(library):
    store = Store(library / DB_NAME)
    store.set_role(5, "teacher")
    store.assign_teacher(4, 5)
    guide = (Path(__file__).parent.parent / "docs" / "ACCOUNTS.md").read_text(encoding="utf-8")
    command = guide.split('python -c "', 1)[1].split('"\n```', 1)[0]

    subprocess.run([sys.executable, "-c", command], cwd=library, check=True)

    with closing(sqlite3.connect(library / DB_NAME)) as db:
        assert db.execute("SELECT id, role FROM users ORDER BY id").fetchall() == [
            (3, "instructor"), (5, "teacher"), (8, "student")]
    again = Store(library / DB_NAME)
    assert [user["role"] for user in again.users()] == ["teacher", "administrator", "student"]
    assert [user["id"] for user in again.teachers(4)] == [5]
