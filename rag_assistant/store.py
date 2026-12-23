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
SCHEMA_VERSION = 1      # PRAGMA user_version; 0 is every database made before roles were split
ROLES = ("administrator", "teacher", "student")
DEFAULT_COURSE = 1      # the library folder itself; later courses live in courses/<id>/
SESSION_SECONDS = 8 * 3600
_ID_LIMIT = 2 ** 63     # SQLite integers end here; a larger id from a request names nothing

_USER_COLUMNS = """(
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('administrator', 'teacher', 'student'))
)"""

# Run one statement at a time (split at each semicolon), so all of it fits in one transaction.
_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS users {_USER_COLUMNS};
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
CREATE TABLE IF NOT EXISTS course_teachers (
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
CREATE INDEX IF NOT EXISTS jobs_by_course ON jobs (course_id, id)
"""

# Where each role's courses are listed; an administrator needs no list, and any other role has none.
_MEMBERS = {"teacher": "course_teachers", "student": "enrollments"}


MAX_ATTEMPTS = 3        # a run that is interrupted this many times is given up on
KEEP_FINISHED_JOBS = 10     # per course; older finished runs are dropped
_JOB_FIELDS = "id, course_id, state, stage, stage_number, done, total, message, warnings, attempts"
_JOB_UPDATES = {"stage", "stage_number", "done", "total", "message", "warnings"}


class UserExists(Exception):
    """That username is taken."""


class LastAdministrator(Exception):
    """Refused: it would leave nobody who can manage accounts."""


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
        with closing(sqlite3.connect(self.path, timeout=10, isolation_level=None)) as db:
            if not self._is_current(db):
                self._upgrade(db, default_title)

    @staticmethod
    def _is_current(db):
        return db.execute("PRAGMA user_version").fetchone()[0] >= SCHEMA_VERSION

    def _upgrade(self, db, default_title):
        """Make the tables, or bring an older database up to date, in one transaction.

        `db` is in autocommit mode, so the transaction is exactly what is
        written here. Whoever gets the write lock second finds the work done.
        """
        # Off, or replacing the users table would delete every session and enrollment
        # with it; SQLite ignores this setting once a transaction has begun.
        db.execute("PRAGMA foreign_keys = OFF")
        db.execute("BEGIN IMMEDIATE")
        try:
            if not self._is_current(db):
                had_users = db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' "
                                       "AND name = 'users'").fetchone() is not None
                for statement in _SCHEMA.split(";"):
                    db.execute(statement)
                if had_users:
                    self._split_roles(db)
                if "language" not in {row[1] for row in db.execute("PRAGMA table_info(courses)")}:
                    # A database made before courses had a language: NULL keeps the server-wide setting.
                    db.execute("ALTER TABLE courses ADD COLUMN language TEXT")
                db.execute("INSERT OR IGNORE INTO courses (id, title) VALUES (?, ?)",
                           (DEFAULT_COURSE, default_title))
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise

    @staticmethod
    def _split_roles(db):
        """Turn every instructor, who could manage everything, into an administrator.

        The old table's CHECK allows no new role, so the table is replaced.
        The ids stay, so sessions and enrollments still point at their people.
        """
        db.execute(f"CREATE TABLE new_users {_USER_COLUMNS}")
        db.execute("INSERT INTO new_users (id, username, password_hash, role) "
                   "SELECT id, username, password_hash, "
                   "CASE role WHEN 'instructor' THEN 'administrator' ELSE role END FROM users")
        db.execute("DROP TABLE users")
        db.execute("ALTER TABLE new_users RENAME TO users")

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            with db:    # commits on success, rolls back on an exception
                yield db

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

    def students_of(self, teacher_id):
        """The students of every course that person teaches."""
        with self._db() as db:
            return [_user(row) for row in db.execute(
                "SELECT id, username, role FROM users WHERE role = 'student' AND id IN "
                "(SELECT e.user_id FROM enrollments e JOIN course_teachers t ON t.course_id = e.course_id "
                "WHERE t.user_id = ?) ORDER BY username", (teacher_id,))]

    def has_administrator(self):
        with self._db() as db:
            return db.execute(
                "SELECT 1 FROM users WHERE role = 'administrator' LIMIT 1").fetchone() is not None

    @staticmethod
    def _keep_an_administrator(db, user_id):
        """Raise LastAdministrator if `user_id` is the only one; the caller holds the write lock."""
        administrators = [row[0] for row in db.execute(
            "SELECT id FROM users WHERE role = 'administrator' LIMIT 2")]
        if administrators == [user_id]:
            raise LastAdministrator

    def delete_user(self, user_id):
        if not 0 < user_id < _ID_LIMIT:
            return False
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")   # so two administrators cannot delete each other
            self._keep_an_administrator(db, user_id)
            return db.execute("DELETE FROM users WHERE id = ?", (user_id,)).rowcount == 1

    def set_role(self, user_id, role):
        """Change an account's role and take it out of its courses; it starts the new role in none."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")   # so two administrators cannot demote each other
            if db.execute("SELECT 1 FROM users WHERE id = ? AND role = ?", (user_id, role)).fetchone():
                return
            self._keep_an_administrator(db, user_id)
            db.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
            for table in _MEMBERS.values():
                db.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))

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

    def courses(self, user):
        """The courses `user` may open: all for an administrator, else those they teach or are enrolled in."""
        query, args = "SELECT id, title, language FROM courses", ()
        if user["role"] != "administrator":
            query += f" WHERE id IN (SELECT course_id FROM {_MEMBERS[user['role']]} WHERE user_id = ?)"
            args = (user["id"],)
        with self._db() as db:
            return [{"id": row[0], "title": row[1], "language": row[2]}
                    for row in db.execute(query + " ORDER BY id", args)]

    def may_open(self, course_id, user):
        """Whether the course exists and is one of `user`'s (see courses)."""
        if self.course(course_id) is None:
            return False
        return user["role"] == "administrator" or self._is_member(
            _MEMBERS[user["role"]], course_id, user["id"])

    def _is_member(self, table, course_id, user_id):
        with self._db() as db:
            return db.execute(f"SELECT 1 FROM {table} WHERE course_id = ? AND user_id = ?",
                              (course_id, user_id)).fetchone() is not None

    def _add_member(self, role, course_id, user_id):
        """Only an account that has `role` at this moment is added."""
        with self._db() as db:
            db.execute(f"INSERT OR IGNORE INTO {_MEMBERS[role]} (course_id, user_id) "
                       "SELECT ?, id FROM users WHERE id = ? AND role = ?", (course_id, user_id, role))

    def _remove_member(self, role, course_id, user_id):
        with self._db() as db:
            db.execute(f"DELETE FROM {_MEMBERS[role]} WHERE course_id = ? AND user_id = ?",
                       (course_id, user_id))

    def _members(self, role, course_id):
        with self._db() as db:
            return [_user(row) for row in db.execute(
                f"SELECT u.id, u.username, u.role FROM {_MEMBERS[role]} m JOIN users u ON u.id = m.user_id "
                "WHERE m.course_id = ? ORDER BY u.username", (course_id,))]

    def enroll(self, course_id, user_id):
        self._add_member("student", course_id, user_id)

    def unenroll(self, course_id, user_id):
        self._remove_member("student", course_id, user_id)

    def students(self, course_id):
        return self._members("student", course_id)

    def assign_teacher(self, course_id, user_id):
        self._add_member("teacher", course_id, user_id)

    def unassign_teacher(self, course_id, user_id):
        self._remove_member("teacher", course_id, user_id)

    def teachers(self, course_id):
        return self._members("teacher", course_id)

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
