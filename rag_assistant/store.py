"""The web app's local database: users, sessions, courses, enrollments and the job queue.

One SQLite file in the library folder, standard library only. Each call opens
its own short-lived connection, so the store is safe to use from the web
server's worker threads. Passwords arrive already hashed (see passwords.py)
and session tokens are stored only as their SHA-256 digest, so a copy of the
file yields neither.
"""
import hashlib
import json
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager

DB_NAME = "webapp.db"
ROLES = ("instructor", "student")
DEFAULT_COURSE = 1      # the library folder itself; later courses live in courses/<id>/
SESSION_SECONDS = 8 * 3600
_ID_LIMIT = 2 ** 63     # SQLite integers end here; a larger id from a request names nothing

_SCHEMA = """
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


MAX_ATTEMPTS = 3        # a run that is interrupted this many times is given up on
KEEP_FINISHED_JOBS = 10     # per course; older finished runs are dropped
_JOB_FIELDS = "id, course_id, state, stage, stage_number, done, total, message, warnings, attempts"
_JOB_UPDATES = {"stage", "stage_number", "done", "total", "message", "warnings"}


class UserExists(Exception):
    """That username is taken."""


def _digest(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _job(row):
    return {"id": row[0], "course_id": row[1], "state": row[2], "stage": row[3],
            "stage_number": row[4], "done": row[5], "total": row[6], "message": row[7],
            "warnings": json.loads(row[8]), "attempts": row[9]}


def _user(row):
    return None if row is None else {"id": row[0], "username": row[1], "role": row[2]}


class Store:
    def __init__(self, path, default_title="Default course"):
        self.path = str(path)
        with self._db() as db:
            db.executescript(_SCHEMA)
            if "language" not in {row[1] for row in db.execute("PRAGMA table_info(courses)")}:
                # A database made before courses had a language: NULL keeps the server-wide setting.
                db.execute("ALTER TABLE courses ADD COLUMN language TEXT")
            db.execute("INSERT OR IGNORE INTO courses (id, title) VALUES (?, ?)",
                       (DEFAULT_COURSE, default_title))

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            with db:    # commits on success, rolls back on an exception
                yield db

    def restored(self):
        """0, or the number a restore gave this library: links made before it carry another."""
        with self._db() as db:
            return db.execute("PRAGMA application_id").fetchone()[0]

    # users

    def create_user(self, username, password_hash, role):
        try:
            with self._db() as db:
                cursor = db.execute(
                    "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                    (username, password_hash, role))
                return cursor.lastrowid
        except sqlite3.IntegrityError:
            raise UserExists(username) from None

    def user(self, user_id):
        if not 0 < user_id < _ID_LIMIT:
            return None
        with self._db() as db:
            return _user(db.execute(
                "SELECT id, username, role FROM users WHERE id = ?", (user_id,)).fetchone())

    def credentials(self, username):
        """(user, password hash) for a username, or None."""
        with self._db() as db:
            row = db.execute(
                "SELECT id, username, role, password_hash FROM users WHERE username = ?",
                (username,)).fetchone()
        return None if row is None else (_user(row), row[3])

    def users(self):
        with self._db() as db:
            return [_user(row) for row in db.execute(
                "SELECT id, username, role FROM users ORDER BY username")]

    def has_instructor(self):
        with self._db() as db:
            return db.execute(
                "SELECT 1 FROM users WHERE role = 'instructor' LIMIT 1").fetchone() is not None

    def delete_user(self, user_id):
        if not 0 < user_id < _ID_LIMIT:
            return False
        with self._db() as db:
            return db.execute("DELETE FROM users WHERE id = ?", (user_id,)).rowcount == 1

    def set_password(self, user_id, password_hash, keep_token=None):
        """Replace a password and end every session except `keep_token`'s."""
        with self._db() as db:
            db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))
            db.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
                       (user_id, _digest(keep_token or "")))

    # sessions

    def open_session(self, user_id, seconds=SESSION_SECONDS):
        """A new session: (token for the cookie, CSRF token for the page)."""
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        now = time.time()
        with self._db() as db:
            db.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
            db.execute(
                "INSERT INTO sessions (token_hash, user_id, csrf_token, expires_at) "
                "VALUES (?, ?, ?, ?)", (_digest(token), user_id, csrf, now + seconds))
        return token, csrf

    def session(self, token):
        """(user, CSRF token) for a live session token, else None."""
        with self._db() as db:
            row = db.execute(
                "SELECT u.id, u.username, u.role, s.csrf_token FROM sessions s "
                "JOIN users u ON u.id = s.user_id WHERE s.token_hash = ? AND s.expires_at >= ?",
                (_digest(token), time.time())).fetchone()
        return None if row is None else (_user(row), row[3])

    def close_session(self, token):
        with self._db() as db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (_digest(token),))

    # courses

    def create_course(self, title, language=None):
        with self._db() as db:
            return db.execute("INSERT INTO courses (title, language) VALUES (?, ?)",
                              (title, language)).lastrowid

    def course_language(self, course_id):
        course = self.course(course_id)
        return None if course is None else course["language"]

    def set_course_language(self, course_id, language):
        """Set the spoken language of a course ("auto" or a code; None = the server's setting)."""
        with self._db() as db:
            db.execute("UPDATE courses SET language = ? WHERE id = ?", (language, course_id))

    def course(self, course_id):
        if not 0 < course_id < _ID_LIMIT:
            return None
        with self._db() as db:
            row = db.execute("SELECT id, title, language FROM courses WHERE id = ?", (course_id,)).fetchone()
        return None if row is None else {"id": row[0], "title": row[1], "language": row[2]}

    def courses(self, user_id=None):
        """Every course, or only those `user_id` is enrolled in."""
        query, args = "SELECT id, title, language FROM courses", ()
        if user_id is not None:
            query += " WHERE id IN (SELECT course_id FROM enrollments WHERE user_id = ?)"
            args = (user_id,)
        with self._db() as db:
            return [{"id": row[0], "title": row[1], "language": row[2]}
                    for row in db.execute(query + " ORDER BY id", args)]

    def enroll(self, course_id, user_id):
        with self._db() as db:
            db.execute("INSERT OR IGNORE INTO enrollments (course_id, user_id) VALUES (?, ?)",
                       (course_id, user_id))

    def unenroll(self, course_id, user_id):
        with self._db() as db:
            db.execute("DELETE FROM enrollments WHERE course_id = ? AND user_id = ?",
                       (course_id, user_id))

    def is_enrolled(self, course_id, user_id):
        with self._db() as db:
            return db.execute("SELECT 1 FROM enrollments WHERE course_id = ? AND user_id = ?",
                              (course_id, user_id)).fetchone() is not None

    def students(self, course_id):
        with self._db() as db:
            return [_user(row) for row in db.execute(
                "SELECT u.id, u.username, u.role FROM enrollments e JOIN users u ON u.id = e.user_id "
                "WHERE e.course_id = ? ORDER BY u.username", (course_id,))]

    # jobs: one processing run per course at a time, run one after another

    def enqueue_job(self, course_id):
        """Queue a run of a course; None when it already has one waiting or running."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")   # one writer decides, so two callers cannot both win
            if db.execute("SELECT 1 FROM jobs WHERE course_id = ? AND state IN ('queued', 'running')",
                          (course_id,)).fetchone():
                return None
            job_id = db.execute("INSERT INTO jobs (course_id, state, created_at) VALUES (?, 'queued', ?)",
                                (course_id, time.time())).lastrowid
            db.execute(
                "DELETE FROM jobs WHERE course_id = ? AND state IN ('done', 'failed') AND id NOT IN "
                "(SELECT id FROM jobs WHERE course_id = ? AND state IN ('done', 'failed') "
                "ORDER BY id DESC LIMIT ?)", (course_id, course_id, KEEP_FINISHED_JOBS))
            return job_id

    def claim_job(self):
        """Start the oldest queued run, unless one is running: its row, or None."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")   # one writer decides, so two callers cannot both win
            if db.execute("SELECT 1 FROM jobs WHERE state = 'running'").fetchone():
                return None
            row = db.execute(f"SELECT {_JOB_FIELDS} FROM jobs WHERE state = 'queued' "
                             "ORDER BY id LIMIT 1").fetchone()
            if row is None:
                return None
            db.execute("UPDATE jobs SET state = 'running', attempts = attempts + 1, stage = '', "
                       "stage_number = 0, done = 0, total = 0, message = '', warnings = '[]' WHERE id = ?", (row[0],))
            return {**_job(row), "state": "running", "attempts": row[9] + 1, "warnings": []}

    def update_job(self, job_id, **fields):
        """Record progress of a running job; `warnings` is a list of strings."""
        assert fields.keys() <= _JOB_UPDATES, fields
        if "warnings" in fields:
            fields["warnings"] = json.dumps(fields["warnings"])
        with self._db() as db:
            db.execute(f"UPDATE jobs SET {', '.join(f'{name} = ?' for name in fields)} "
                       "WHERE id = ? AND state = 'running'", (*fields.values(), job_id))

    def finish_job(self, job_id, state, message=""):
        with self._db() as db:
            db.execute("UPDATE jobs SET state = ?, message = ? WHERE id = ?", (state, message, job_id))

    def recover_jobs(self):
        """After a restart, put runs that were mid-way back in the queue.

        Every stage skips work it has already done, so running one again
        continues where it stopped. A run that has been interrupted
        MAX_ATTEMPTS times is failed instead of looping forever.
        """
        with self._db() as db:
            db.execute(
                "UPDATE jobs SET state = 'failed', message = ? WHERE state = 'running' AND attempts >= ?",
                (f"Stopped {MAX_ATTEMPTS} times before it finished. Press Process videos to try again.",
                 MAX_ATTEMPTS))
            db.execute("UPDATE jobs SET state = 'queued', message = 'Resumed after a restart.' "
                       "WHERE state = 'running'")

    def latest_job(self, course_id):
        """The newest run of a course, with `ahead`: runs that must finish before it starts."""
        with self._db() as db:
            row = db.execute(f"SELECT {_JOB_FIELDS} FROM jobs WHERE course_id = ? ORDER BY id DESC LIMIT 1",
                             (course_id,)).fetchone()
            if row is None:
                return None
            job = _job(row)
            job["ahead"] = 0
            if job["state"] == "queued":
                job["ahead"] = db.execute(
                    "SELECT COUNT(*) FROM jobs WHERE state IN ('queued', 'running') AND id < ?",
                    (job["id"],)).fetchone()[0]
            return job

    def claim_job_available(self):
        """Whether a run is waiting and none is running, so a worker should start it."""
        with self._db() as db:
            return db.execute(
                "SELECT 1 FROM jobs WHERE state = 'queued' AND NOT EXISTS "
                "(SELECT 1 FROM jobs WHERE state = 'running') LIMIT 1").fetchone() is not None

    def has_queued_jobs(self):
        with self._db() as db:
            return db.execute("SELECT 1 FROM jobs WHERE state IN ('queued', 'running')").fetchone() is not None
