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

from rag_assistant import passwords, web  # noqa: E402
from rag_assistant.store import DB_NAME, NewerDatabase, Store, _digest  # noqa: E402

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


def documented(heading):
    """The commands of the first code block under a heading of docs/ACCOUNTS.md."""
    guide = (Path(__file__).parent.parent / "docs" / "ACCOUNTS.md").read_text(encoding="utf-8")
    return guide.split(f"{heading}\n", 1)[1].split("```bash\n", 1)[1].split("```", 1)[0]


def test_the_documented_way_back_leaves_the_old_database_whole(library):
    """The copy the guide asks for, put back as it says: valid, unchanged, and upgraded again later."""
    old = dump(library)
    subprocess.run(documented("## Upgrading from the version with instructors"), shell=True, cwd=library, check=True)
    store = Store(library / DB_NAME)
    store.set_role(5, "teacher")
    store.assign_teacher(4, 5)

    subprocess.run(documented("### Going back to the older version"), shell=True, cwd=library, check=True)

    assert dump(library) == old
    with closing(sqlite3.connect(library / DB_NAME)) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    again = Store(library / DB_NAME)
    assert [user["role"] for user in again.users()] == ["administrator", "administrator", "student"]


# ── a database from a newer version ─────────────────────────────────────────

def test_a_database_from_a_newer_version_is_refused_unchanged(library):
    Store(library / DB_NAME)
    with closing(sqlite3.connect(library / DB_NAME)) as db, db:
        db.execute("PRAGMA user_version = 2")
    before = (library / DB_NAME).read_bytes()

    with pytest.raises(NewerDatabase, match="newer version"):
        Store(library / DB_NAME)

    assert (library / DB_NAME).read_bytes() == before
    assert [path.name for path in library.iterdir()] == [DB_NAME]


def test_a_database_that_became_newer_while_waiting_for_it_is_refused(library):
    outcome = []

    def open_it():
        try:
            outcome.append(Store(library / DB_NAME))
        except NewerDatabase as e:
            outcome.append(e)

    waiting = threading.Thread(target=open_it)
    with closing(sqlite3.connect(library / DB_NAME, isolation_level=None)) as db:
        db.execute("BEGIN IMMEDIATE")
        waiting.start()
        time.sleep(1)       # it has seen the old version by now, and waits for the write lock
        assert waiting.is_alive()
        db.execute("PRAGMA user_version = 2")
        db.execute("COMMIT")
    before = dump(library)
    waiting.join(timeout=30)

    assert [type(each) for each in outcome] == [NewerDatabase]
    assert dump(library) == before


@pytest.mark.parametrize("command", [
    [], ["create-user", "newcomer", "--role", "administrator"], ["launch-link", "1"]])
@pytest.mark.parametrize("accounts", ["0", "1"])
def test_every_command_says_that_the_database_is_newer(library, monkeypatch, capsys, command, accounts):
    Store(library / DB_NAME)
    with closing(sqlite3.connect(library / DB_NAME)) as db, db:
        db.execute("PRAGMA user_version = 2")
    before = dump(library)
    for name, value in (("RAG_LIBRARY", str(library)), ("RAG_ACCOUNTS", accounts), ("RAG_LAUNCH_SECRET", "")):
        monkeypatch.setenv(name, value)
    if command[:1] == ["launch-link"]:
        monkeypatch.setenv("RAG_LAUNCH_SECRET", "s" * 40)
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: pytest.fail("the app started"))

    with pytest.raises(SystemExit) as stop:
        web.main(command)

    assert stop.value.code == 1
    message = capsys.readouterr().err
    assert message.startswith("[ERROR]") and "newer version" in message
    assert dump(library) == before


# ── shared accounts of Moodle links in the wrong course ─────────────────────

@pytest.fixture
def mixed_up(library):
    """Hindi's shared account is in the default course too, and the default course's own was taken out."""
    with closing(sqlite3.connect(library / DB_NAME)) as db, db:
        db.executemany("INSERT INTO users VALUES (?, ?, 'launch-only', 'student')",
                       [(9, "moodle-course-4"), (10, "Moodle-Course-1")])
        db.executemany("INSERT INTO enrollments VALUES (?, ?)", [(4, 9), (1, 9)])
        db.executemany("INSERT INTO sessions VALUES (?, ?, 'csrf', ?)", [
            (_digest("visitor-4"), 9, time.time() + 600), (_digest("visitor-1"), 10, time.time() + 600)])
    return library


def test_a_shared_account_found_in_the_wrong_course_is_reported_and_blocked(mixed_up, tmp_path, caplog):
    site = Site(mixed_up, tmp_path)

    reports = [record.getMessage() for record in caplog.records]
    assert len(reports) == 1 and "moodle-course-4" in reports[0] and "course 1 (Default course)" in reports[0]
    visitor = site.client()
    visitor.cookies.set("rag_session", "visitor-4")
    assert visitor.get("/api/courses/1/status").status_code == 404
    assert visitor.get("/api/courses/4/status").status_code == 200
    assert [c["id"] for c in visitor.get("/api/courses").json()] == [4]
    head = site.sign_in("head")
    assert head.get("/api/courses/1/students").json() == []
    # Nothing was deleted, and it is not reported each time.
    with closing(sqlite3.connect(mixed_up / DB_NAME)) as db:
        assert db.execute("SELECT course_id FROM enrollments WHERE user_id = 9 ORDER BY 1").fetchall() == [(1,), (4,)]
    caplog.clear()
    Store(mixed_up / DB_NAME)
    assert caplog.records == []


def test_an_administrator_can_clear_a_reported_enrollment(mixed_up, tmp_path):
    head = Site(mixed_up, tmp_path).sign_in("head")

    assert head.delete("/api/courses/1/students/9").status_code == 200

    with closing(sqlite3.connect(mixed_up / DB_NAME)) as db:
        assert db.execute("SELECT course_id FROM enrollments WHERE user_id = 9").fetchall() == [(4,)]
        assert db.execute("SELECT DISTINCT link_epoch FROM courses").fetchall() == [(0,)]   # no link ended by it


def test_a_database_with_nothing_wrong_gives_no_report(library, caplog):
    Store(library / DB_NAME)

    assert caplog.records == []


def test_account_numbers_go_on_from_the_highest_after_the_upgrade(library):
    store = Store(library / DB_NAME)
    assert store.delete_user(8)

    assert store.create_user("next", "hash", "student") == 9
