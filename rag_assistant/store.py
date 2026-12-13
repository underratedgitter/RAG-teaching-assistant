"""The web app's local database: users, sessions, courses and who is enrolled.

One SQLite file in the library folder, standard library only. Each call opens
its own short-lived connection, so the store is safe to use from the web
server's worker threads. Passwords arrive already hashed (see passwords.py)
and session tokens are stored only as their SHA-256 digest, so a copy of the
file yields neither.
"""
import hashlib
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
    title TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS enrollments (
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    PRIMARY KEY (course_id, user_id)
);
"""


class UserExists(Exception):
    """That username is taken."""


def _digest(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _user(row):
    return None if row is None else {"id": row[0], "username": row[1], "role": row[2]}


class Store:
    def __init__(self, path, default_title="Default course"):
        self.path = str(path)
        with self._db() as db:
            db.executescript(_SCHEMA)
            db.execute("INSERT OR IGNORE INTO courses (id, title) VALUES (?, ?)",
                       (DEFAULT_COURSE, default_title))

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

    def create_course(self, title):
        with self._db() as db:
            return db.execute("INSERT INTO courses (title) VALUES (?)", (title,)).lastrowid

    def course(self, course_id):
        if not 0 < course_id < _ID_LIMIT:
            return None
        with self._db() as db:
            row = db.execute("SELECT id, title FROM courses WHERE id = ?", (course_id,)).fetchone()
        return None if row is None else {"id": row[0], "title": row[1]}

    def courses(self, user_id=None):
        """Every course, or only those `user_id` is enrolled in."""
        query, args = "SELECT id, title FROM courses", ()
        if user_id is not None:
            query += " WHERE id IN (SELECT course_id FROM enrollments WHERE user_id = ?)"
            args = (user_id,)
        with self._db() as db:
            return [{"id": row[0], "title": row[1]} for row in db.execute(query + " ORDER BY id", args)]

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
