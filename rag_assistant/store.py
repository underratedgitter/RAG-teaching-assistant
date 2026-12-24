"""The web app's local database: users, sessions, courses, enrollments and the job queue.

One SQLite file in the library folder, standard library only. Each call opens
its own short-lived connection, so the store is safe to use from the web
server's worker threads. Passwords arrive already hashed (see passwords.py)
and session tokens are stored only as their SHA-256 digest, so a copy of the
file yields neither.

What a request was allowed may change before it writes. So each write that a
person asks for takes them as `by` and checks, in the transaction that writes,
that they are still who they were and may still do it (see Store.writing).
"""
import hashlib
import json
import logging
import secrets
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing, contextmanager
from typing import NamedTuple

from .passwords import is_one_time

DB_NAME = "webapp.db"
SCHEMA_VERSION = 1      # PRAGMA user_version; 0 is every database made before roles were split
ROLES = ("administrator", "teacher", "student")
DEFAULT_COURSE = 1      # the library folder itself; later courses live in courses/<id>/
SESSION_SECONDS = 8 * 3600
LAUNCH_PREFIX = "moodle-course-"    # + a course id: the account everyone with that course's Moodle links shares
LAUNCH_ONLY = "launch-only"     # in place of its password hash: verify_password rejects it, so nobody can sign in
_ID_LIMIT = 2 ** 63     # SQLite integers end here; a larger id from a request names nothing

_USER_COLUMNS = """(
    id INTEGER PRIMARY KEY AUTOINCREMENT,   -- so the number of a deleted account is never given out again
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
    language TEXT,
    link_epoch INTEGER NOT NULL DEFAULT 0   -- goes up when the Moodle links made so far must end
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

# A shared account belongs to the one course it is named after. Every query of who is in
# a course (`m`, of the people `u`) says so, and a row that breaks the rule counts for nothing.
_BELONGS = f"(u.username NOT LIKE '{LAUNCH_PREFIX}%' OR u.username = '{LAUNCH_PREFIX}' || m.course_id)"

_log = logging.getLogger(__name__)

MAX_ATTEMPTS = 3        # a run that is interrupted this many times is given up on
KEEP_FINISHED_JOBS = 10     # per course; older finished runs are dropped
_JOB_FIELDS = "id, course_id, state, stage, stage_number, done, total, message, warnings, attempts"
_JOB_UPDATES = {"stage", "stage_number", "done", "total", "message", "warnings"}


class UserExists(Exception):
    """That username is taken."""


class LastAdministrator(Exception):
    """Refused: it would leave nobody who can manage accounts."""


class SharedAccount(Exception):
    """Refused: the account of a course's Moodle links stays a student."""


class AccessChanged(Exception):
    """Whoever asked is no longer the same account with the same role, or has lost the course (`course`)."""

    def __init__(self, course=False):
        super().__init__()
        self.course = course


class NewerDatabase(Exception):
    """The database was made by a version after this one, which cannot know what it would break."""


class Roster(NamedTuple):
    """What a class file is compared with; usernames in lower case."""

    courses: list[tuple[int, str]]      # (id, title) of every course
    roles: dict[str, str]              # current roles of the accounts named in the file
    enrolled: set[tuple[str, int]]      # (username, course id) of those people


def _digest(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _job(row):
    return {"id": row[0], "course_id": row[1], "state": row[2], "stage": row[3],
            "stage_number": row[4], "done": row[5], "total": row[6], "message": row[7],
            "warnings": json.loads(row[8]), "attempts": row[9]}


def _user(row):
    return None if row is None else {"id": row[0], "username": row[1], "role": row[2]}


def _row_id(number):
    """An id from a request; one that SQLite cannot hold becomes 0, which names nothing."""
    return number if 0 < number < _ID_LIMIT else 0


def is_shared(username):
    return username.lower().startswith(LAUNCH_PREFIX)


class Store:
    def __init__(self, path, default_title="Default course", *, upgrade=True):
        self.path = str(path)
        with closing(sqlite3.connect(self.path, timeout=10, isolation_level=None)) as db:
            misplaced = []
            if not self._is_current(db):
                if not upgrade:
                    raise ValueError("Start the app to upgrade the library before importing a class.")
                misplaced = self._upgrade(db, default_title)
        for username, course_id, title in misplaced:
            _log.warning("The Moodle account %s is enrolled in course %s (%s), which is not its own. "
                         "It cannot open that course; nothing was deleted (see docs/ACCOUNTS.md).",
                         username, course_id, title)

    @staticmethod
    def _is_current(db):
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise NewerDatabase(f"{DB_NAME} was made by a newer version of this app (database version {version}, "
                                f"this one knows {SCHEMA_VERSION}). Nothing was changed: start the newer version, "
                                "or put back the copy you made before upgrading.")
        return version == SCHEMA_VERSION

    def _upgrade(self, db, default_title):
        """Make the tables, or bring an older database up to date, in one transaction.

        `db` is in autocommit mode, so the transaction is exactly what is
        written here. Whoever gets the write lock second finds the work done.
        Gives the (username, course id, title) of shared accounts in a wrong course.
        """
        misplaced = []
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
                columns = {row[1] for row in db.execute("PRAGMA table_info(courses)")}
                if "language" not in columns:
                    # A database made before courses had a language: NULL keeps the server-wide setting.
                    db.execute("ALTER TABLE courses ADD COLUMN language TEXT")
                if "link_epoch" not in columns:
                    db.execute("ALTER TABLE courses ADD COLUMN link_epoch INTEGER NOT NULL DEFAULT 0")
                db.execute("INSERT OR IGNORE INTO courses (id, title) VALUES (?, ?)",
                           (DEFAULT_COURSE, default_title))
                misplaced = db.execute(
                    "SELECT u.username, c.id, c.title FROM enrollments m JOIN users u ON u.id = m.user_id "
                    f"JOIN courses c ON c.id = m.course_id WHERE NOT {_BELONGS} ORDER BY u.id, c.id").fetchall()
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            db.execute("COMMIT")
            return misplaced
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

    def restored(self):
        """0, or the number a restore gave this library: links made before it carry another."""
        with self._db() as db:
            return db.execute("PRAGMA application_id").fetchone()[0]

    @contextmanager
    def writing(self, by=None, course_id=None):
        """A transaction that holds the write lock from its start, so what it checks stays true until it ends.

        `by` is who asked, as the request knew them; None is the operator, and
        an id of None the local user when accounts are off. Raises
        AccessChanged if they are not that account with that role any more,
        or, given a course, may not open it any more.
        """
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if by is not None and by["id"] is not None:
                if self._person(db, by["id"]) != by or (
                        course_id is not None and not self._may_open(db, course_id, by)):
                    raise AccessChanged(course=course_id is not None)
            yield db

    # users

    @staticmethod
    def _person(db, user_id):
        return _user(db.execute("SELECT id, username, role FROM users WHERE id = ?",
                                (_row_id(user_id),)).fetchone())

    @staticmethod
    def _credentials(db, username):
        row = db.execute("SELECT id, username, role, password_hash FROM users WHERE username = ?",
                         (username,)).fetchone()
        return None if row is None else (_user(row), row[3])

    def create_user(self, username, password_hash, role, by=None):
        try:
            with self.writing(by) as db:
                return self._new_user(db, username, password_hash, role)
        except sqlite3.IntegrityError:
            raise UserExists(username) from None

    @staticmethod
    def _new_user(db, username, password_hash, role):
        return db.execute("INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                          (username, password_hash, role)).lastrowid

    def credentials(self, username):
        """(user, password hash) for a username, or None."""
        with self._db() as db:
            return self._credentials(db, username)

    def users(self):
        with self._db() as db:
            return [_user(row) for row in db.execute(
                "SELECT id, username, role FROM users ORDER BY username")]

    # CROSS JOIN keeps this order: a teacher's own courses first, so the work is the
    # same whether or not a student they may not know of exists.
    _STUDENTS_OF = ("SELECT DISTINCT u.id, u.username, u.role FROM course_teachers t "
                    "CROSS JOIN enrollments m ON m.course_id = t.course_id CROSS JOIN users u ON u.id = m.user_id "
                    f"WHERE t.user_id = ? AND u.role = 'student' AND {_BELONGS}")

    def students_of(self, teacher_id):
        """The students of every course that person teaches."""
        with self._db() as db:
            return [_user(row) for row in db.execute(self._STUDENTS_OF + " ORDER BY u.username", (teacher_id,))]

    def _student(self, db, user_id, by):
        """That student, if `by` may know of them: a teacher only knows those of their own courses."""
        if by is not None and by["role"] == "teacher":
            return _user(db.execute(self._STUDENTS_OF + " AND m.user_id = ?",
                                    (by["id"], _row_id(user_id))).fetchone())
        person = self._person(db, user_id)
        return person if person is not None and person["role"] == "student" else None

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

    def delete_user(self, user_id, by=None):
        """False if there is no such account."""
        with self.writing(by) as db:
            person = self._person(db, user_id)
            if person is None:
                return False
            self._keep_an_administrator(db, user_id)
            self._end_links(db, self._links_through(db, person))
            db.execute("DELETE FROM users WHERE id = ?", (user_id,))
            return True

    def set_role(self, user_id, role, by=None):
        """Change an account's role and take it out of its courses; it starts the new role in none.

        Gives the account as it is now, or None if there is no such account.
        """
        with self.writing(by) as db:
            person = self._person(db, user_id)
            if person is None:
                return None
            if is_shared(person["username"]):
                raise SharedAccount     # everyone with the link would have the new role too
            if person["role"] == role:
                return person
            self._keep_an_administrator(db, user_id)
            self._end_links(db, self._links_through(db, person))
            db.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
            for table in _MEMBERS.values():
                db.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))
            return {**person, "role": role}

    def set_password(self, checked, password_hash, keep_token=None):
        """Replace a password and end every session except `keep_token`'s.

        `checked` is what credentials() gave when the current password was
        checked; AccessChanged if any of it is different by now.
        """
        user_id = checked[0]["id"]
        with self.writing() as db:
            if self._credentials(db, checked[0]["username"]) != checked:
                raise AccessChanged
            db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))
            db.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
                       (user_id, _digest(keep_token or "")))

    # sessions

    def open_session(self, user_id, seconds=SESSION_SECONDS, checked=None):
        """A new session: (token for the cookie, CSRF token for the page).

        `checked` is what credentials() gave when the password was checked;
        None instead of a session if any of it is different by now.
        """
        with self.writing() as db:
            if checked is not None and self._credentials(db, checked[0]["username"]) != checked:
                return None
            return self._new_session(db, user_id, seconds)

    @staticmethod
    def _new_session(db, user_id, seconds):
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        now = time.time()
        db.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
        db.execute(
            "INSERT INTO sessions (token_hash, user_id, csrf_token, expires_at) "
            "VALUES (?, ?, ?, ?)", (_digest(token), user_id, csrf, now + seconds))
        return token, csrf

    def session(self, token):
        """(user, CSRF token, whether their password is a one-time one) for a live session token, else None."""
        with self._db() as db:
            row = db.execute(
                "SELECT u.id, u.username, u.role, s.csrf_token, u.password_hash FROM sessions s "
                "JOIN users u ON u.id = s.user_id WHERE s.token_hash = ? AND s.expires_at >= ?",
                (_digest(token), time.time())).fetchone()
        return None if row is None else (_user(row), row[3], is_one_time(row[4]))

    def close_session(self, token):
        with self._db() as db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (_digest(token),))

    # Moodle links (launch.py): each is signed with the epoch its course had

    def link_epoch(self, course_id, by=None):
        """The epoch of the links that work for a course now; None if there is no such course."""
        with self._db() if by is None else self.writing(by, course_id) as db:
            return self._link_epoch(db, course_id)

    @staticmethod
    def _link_epoch(db, course_id):
        row = db.execute("SELECT link_epoch FROM courses WHERE id = ?", (_row_id(course_id),)).fetchone()
        return None if row is None else row[0]

    @staticmethod
    def _links_through(db, person):
        """The courses whose links end with an account: those they teach, and the one it is shared by."""
        return [row[0] for row in db.execute(
            "SELECT course_id FROM course_teachers WHERE user_id = ? "
            "UNION SELECT id FROM courses WHERE ? = ? || id COLLATE NOCASE",
            (person["id"], person["username"], LAUNCH_PREFIX))]

    @staticmethod
    def _end_links(db, course_ids):
        """Refuse every link made so far for these courses, and end the sessions they opened.

        Whoever made or was given a link could go on reading with it, and
        nothing tells their visits from others'.
        """
        for course_id in course_ids:
            Store._raise_epoch(db, course_id)
            Store._end_visits(db, course_id)

    @staticmethod
    def _raise_epoch(db, course_id):
        db.execute("UPDATE courses SET link_epoch = link_epoch + 1 WHERE id = ?", (course_id,))

    @staticmethod
    def _end_visits(db, course_id):
        db.execute("DELETE FROM sessions WHERE user_id = (SELECT id FROM users WHERE username = ?)",
                   (f"{LAUNCH_PREFIX}{course_id}",))

    def launch_session(self, course_id, epoch):
        """A session of the course's shared account, for a link of that epoch; None if its links have ended.

        The account is made, and enrolled, the first time only, so one taken
        out of the course stays out. UserExists if a person has its name.
        """
        name = f"{LAUNCH_PREFIX}{course_id}"
        with self.writing() as db:
            if self._link_epoch(db, course_id) != epoch:
                return None
            found = self._credentials(db, name)
            if found is None:
                user_id = self._new_user(db, name, LAUNCH_ONLY, "student")
                self._add_member(db, "student", course_id, "id", user_id)
            elif found[1] != LAUNCH_ONLY:
                raise UserExists(name)
            else:
                user_id = found[0]["id"]
            return self._new_session(db, user_id, SESSION_SECONDS)

    # courses

    def create_course(self, title, language=None, by=None):
        with self.writing(by) as db:
            return db.execute("INSERT INTO courses (title, language) VALUES (?, ?)",
                              (title, language)).lastrowid

    def course_language(self, course_id):
        course = self.course(course_id)
        return None if course is None else course["language"]

    def set_course_language(self, course_id, language, by=None):
        """Set the spoken language of a course ("auto" or a code; None = the server's setting)."""
        with self.writing(by, course_id) as db:
            db.execute("UPDATE courses SET language = ? WHERE id = ?", (language, course_id))

    def course(self, course_id):
        with self._db() as db:
            row = db.execute("SELECT id, title, language FROM courses WHERE id = ?",
                             (_row_id(course_id),)).fetchone()
        return None if row is None else {"id": row[0], "title": row[1], "language": row[2]}

    def courses(self, user):
        """The courses `user` may open: all for an administrator, else those they teach or are enrolled in."""
        query, args = "SELECT id, title, language FROM courses", ()
        if user["role"] != "administrator":
            query += (f" WHERE id IN (SELECT m.course_id FROM {_MEMBERS[user['role']]} m "
                      f"JOIN users u ON u.id = m.user_id WHERE u.id = ? AND u.role = ? AND {_BELONGS})")
            args = (user["id"], user["role"])
        with self._db() as db:
            return [{"id": row[0], "title": row[1], "language": row[2]}
                    for row in db.execute(query + " ORDER BY id", args)]

    def may_open(self, course_id, user):
        """Whether the course exists and is one of `user`'s (see courses)."""
        with self._db() as db:
            return self._may_open(db, course_id, user)

    def _may_open(self, db, course_id, user):
        """One query, and for anyone but an administrator the same one whether or not the course exists."""
        if user["role"] == "administrator":
            return db.execute("SELECT 1 FROM courses WHERE id = ?", (_row_id(course_id),)).fetchone() is not None
        return self._member(db, user["role"], course_id, "id", user["id"]) is not None

    @staticmethod
    def _member(db, role, course_id, key, value):
        """The account whose `key` ("id" or "username") is `value`, if it is in the course in that role."""
        return _user(db.execute(
            f"SELECT u.id, u.username, u.role FROM {_MEMBERS[role]} m JOIN users u ON u.id = m.user_id "
            f"WHERE m.course_id = ? AND u.{key} = ? AND u.role = ? AND {_BELONGS}",
            (_row_id(course_id), value, role)).fetchone())

    def _add_member(self, db, role, course_id, key, value):
        """The one way into a course: the account now in it, or None if it may not be.

        It must have `role`, and a shared account goes into its own course only.
        """
        added = db.execute(
            f"INSERT OR IGNORE INTO {_MEMBERS[role]} (course_id, user_id) "
            "SELECT m.course_id, u.id FROM users u, (SELECT ? AS course_id) m "
            f"WHERE u.{key} = ? AND u.role = ? AND {_BELONGS}", (course_id, value, role)).rowcount == 1
        member = self._member(db, role, course_id, key, value)
        if added and is_shared(member["username"]):
            self._end_visits(db, course_id)     # let back in: for new links, not for whoever was sent out
        return member

    @staticmethod
    def _remove_member(db, role, course_id, user_id):
        """Whether the account was in the course."""
        return db.execute(f"DELETE FROM {_MEMBERS[role]} WHERE course_id = ? AND user_id = ?",
                          (course_id, user_id)).rowcount == 1

    def _members(self, role, course_id):
        with self._db() as db:
            return [_user(row) for row in db.execute(
                f"SELECT u.id, u.username, u.role FROM {_MEMBERS[role]} m JOIN users u ON u.id = m.user_id "
                f"WHERE m.course_id = ? AND u.role = ? AND {_BELONGS} ORDER BY u.username", (course_id, role))]

    def enroll(self, course_id, user_id, by=None):
        """The student, now in the course; None if there is no such student for `by` (see _student)."""
        with self.writing(by, course_id) as db:
            if self._student(db, user_id, by) is None:
                return None
            return self._add_member(db, "student", course_id, "id", user_id)

    def enroll_by_name(self, course_id, username, by=None):
        """The same for an exact username, which a teacher may know without having the student."""
        with self.writing(by, course_id) as db:
            return self._add_member(db, "student", course_id, "username", username)

    def unenroll(self, course_id, user_id, by=None):
        """The student, now not in the course; None if there is no such student for `by`."""
        with self.writing(by, course_id) as db:
            student = self._student(db, user_id, by)
            if (student is not None and self._remove_member(db, "student", course_id, user_id)
                    and student["username"].lower() == f"{LAUNCH_PREFIX}{course_id}"):
                # Its visitors read nothing without the course; _add_member ends their sessions if it comes back.
                self._raise_epoch(db, course_id)
            return student

    def students(self, course_id):
        return self._members("student", course_id)

    def assign_teacher(self, course_id, user_id, by=None):
        """The teacher, now in the course; None if there is no such teacher."""
        with self.writing(by, course_id) as db:
            return self._add_member(db, "teacher", course_id, "id", _row_id(user_id))

    def unassign_teacher(self, course_id, user_id, by=None):
        """The teacher, now not in the course; None if there is no such teacher."""
        with self.writing(by, course_id) as db:
            person = self._person(db, user_id)
            if person is None or person["role"] != "teacher":
                return None
            if self._remove_member(db, "teacher", course_id, user_id):
                self._end_links(db, [course_id])
            return person

    def teachers(self, course_id):
        return self._members("teacher", course_id)

    # a class from a file (class_import.py)

    def roster(self, usernames: set[str]) -> Roster:
        with self._db() as db:
            db.execute("BEGIN")
            return self._roster(db, usernames)

    @staticmethod
    def _roster(db: sqlite3.Connection, usernames: set[str]) -> Roster:
        roles: dict[str, str] = {}
        enrolled: set[tuple[str, int]] = set()
        names = list(usernames)
        # Stay below SQLite's older parameter limit and avoid scanning enrollments once per student.
        for start in range(0, len(names), 500):
            batch = names[start:start + 500]
            placeholders = ",".join("?" for _ in batch)
            roles.update(db.execute(
                f"SELECT lower(username), role FROM users WHERE username IN ({placeholders})", batch))
            enrolled.update(db.execute(
                "SELECT lower(u.username), m.course_id FROM enrollments m JOIN users u ON u.id = m.user_id "
                f"WHERE u.username IN ({placeholders}) AND u.role = 'student' AND {_BELONGS}", batch))
        return Roster(db.execute("SELECT id, title FROM courses").fetchall(), roles, enrolled)

    def import_class(self, usernames: set[str],
                     decide: Callable[[Roster], tuple[list[tuple[str, str]], list[tuple[str, int]]]],
                     by: dict[str, object]) -> None:
        """Make the student accounts and enrollments that `decide(roster)` gives, or none of them.

        It is asked under the write lock, and gives ([(username, password hash)],
        [(username, course id)]) or raises to call the import off.
        """
        with self.writing(by) as db:
            accounts, enrollments = decide(self._roster(db, usernames))
            for username, password_hash in accounts:
                self._new_user(db, username, password_hash, "student")
            for username, course_id in enrollments:
                if self._add_member(db, "student", course_id, "username", username) is None:
                    raise ValueError(f"{username} cannot be enrolled in course {course_id}.")

    # jobs: one processing run per course at a time, run one after another

    def enqueue_job(self, course_id, by=None):
        """Queue a run of a course; None when it already has one waiting or running."""
        with self.writing(by, course_id) as db:     # one writer decides, so two callers cannot both win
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
