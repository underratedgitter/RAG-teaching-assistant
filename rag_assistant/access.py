"""Who may do what in the web app: sessions, roles, courses and enrollment.

Accounts are optional. With them off (the default) every request is the one
local user, who can do everything, and no cookie or token is involved. With
them on:

- A user signs in with a username and password (scrypt hashes, see
  passwords.py). The server answers with a random session token in an
  HttpOnly, SameSite=Strict cookie and, in the body, a separate CSRF token.
- Every request that is not GET or HEAD must repeat the CSRF token in the
  X-CSRF-Token header. A page on another site can neither read the token nor
  make the browser send it.
- An administrator can use every course and manage users, courses and who is
  in them. A teacher can manage the courses they are assigned to: videos,
  processing, settings, Moodle links and enrollment. A student can only read
  the courses they are enrolled in: see the lectures, ask questions, play
  videos. A course that is not yours answers exactly like one that does not
  exist.
- Accounts are never created by visitors, nor by teachers: the first
  administrator comes from `python webapp.py create-user`, the rest from
  administrators, one at a time or a class from a file (class_import.py). A
  teacher enrolls existing students (see _enroll_by_name).
- Whoever signs in with a one-time password can do nothing until they have
  chosen their own.
- The rules are read from the database on every request, so a change of role
  or of courses applies to sessions that are already open. A write checks them
  again in its own transaction, against `request.state.actor`: the user the
  rule of the route let through.
"""
import getpass
import logging
import re
import secrets
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import passwords
from .store import (
    DB_NAME,
    DEFAULT_COURSE,
    LAUNCH_PREFIX,
    ROLES,
    SESSION_SECONDS,
    AccessChanged,
    LastAdministrator,
    SharedAccount,
    Store,
    UserExists,
    is_shared,
)

SESSION_COOKIE = "rag_session"
CSRF_HEADER = "X-CSRF-Token"
SAFE_METHODS = ("GET", "HEAD")
NO_COURSE = "That course is not available."
CHOOSE_PASSWORD = "Choose your own password first: reload the page."
LOCAL_USER = {"id": None, "username": "", "role": "administrator"}

_USERNAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{2,63}")
LOGIN_FAILURES = 5          # wrong passwords for one username ...
LOGIN_WINDOW = 15 * 60      # ... within this many seconds lock it for the rest of the window
_THROTTLE_KEYS = 10_000     # the most usernames remembered at once
HASHES_AT_ONCE = 4          # password checks running at the same moment
IMPORT_HASHES = 2           # ... and, besides those, first passwords being hashed for class files
ENROLL_MISSES = 20          # usernames that are no student's, over all courses of one teacher ...
ENROLL_TRIES = 200          # ... and usernames in all, since one that exists is told too ...
ENROLL_WINDOW = 60 * 60     # ... within this many seconds, then no more until the oldest is that old

_log = logging.getLogger(__name__)


class Credentials(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=1024)


class NewUser(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=1024)
    role: Literal["administrator", "teacher", "student"]


class NewRole(BaseModel):
    role: Literal["administrator", "teacher", "student"]


class StudentName(BaseModel):
    username: str = Field(max_length=64)


class NewCourse(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    language: str | None = Field(default=None, max_length=8)


class CourseLanguage(BaseModel):
    language: str | None = Field(max_length=8)


class PasswordChange(BaseModel):
    current: str = Field(max_length=1024)
    new: str = Field(max_length=1024)


_LANGUAGE = re.compile(r"[a-z]{2,3}")


def check_language(language):
    """The spoken language to store: a lowercase code (en, hi), "auto", or None for the server's setting."""
    if language in (None, ""):
        return None
    language = language.strip().lower()
    if language != "auto" and not _LANGUAGE.fullmatch(language):
        raise HTTPException(422, 'The language must be "auto" or a code such as en, hi or de.')
    return language


def check_username(username):
    if not _USERNAME.fullmatch(username):
        raise ValueError("A username is 3 to 64 letters, digits, dots, dashes or underscores, "
                         "starting with a letter or digit.")
    if is_shared(username):
        raise ValueError(f"Usernames starting with {LAUNCH_PREFIX} are reserved for launch links.")
    return username


def access_changed(request, error):
    """The answer when the store refuses a write: what the rule would have said a moment later."""
    if error.course:
        return JSONResponse({"detail": NO_COURSE}, status_code=404)
    return JSONResponse({"detail": "Your account was changed a moment ago: reload the page."}, status_code=403)


class _Throttle:
    """Counts what happens per key, such as wrong passwords per username, so it cannot be done at speed."""

    def __init__(self, clock=time.monotonic, limit=LOGIN_FAILURES, window=LOGIN_WINDOW):
        self._clock = clock
        self._limit = limit
        self._window = window
        self._failures = {}
        self._lock = threading.Lock()

    def _recent(self, key):
        times = self._failures.get(key)
        if times is not None:
            while times and times[0] <= self._clock() - self._window:
                times.popleft()
            if not times:
                del self._failures[key]
        return times

    def _wait(self, key):
        times = self._recent(key)
        if times is None or len(times) < self._limit:
            return 0
        return max(1, int(times[0] + self._window - self._clock()) + 1)

    def _count(self, key):
        if key not in self._failures and len(self._failures) >= _THROTTLE_KEYS:
            self._make_room()
            if len(self._failures) >= _THROTTLE_KEYS:
                return      # all full of locked keys: those stay locked, a new one goes unrecorded
        self._failures.setdefault(key, deque()).append(self._clock())

    def wait(self, key):
        """Seconds until `key` may try again; 0 when it may now."""
        with self._lock:
            return self._wait(key.lower())

    def fail(self, key):
        with self._lock:
            self._count(key.lower())

    def take(self, key):
        """`wait`, counting this try if it may go ahead, in one step: tries made together cannot all pass."""
        with self._lock:
            wait = self._wait(key.lower())
            if not wait:
                self._count(key.lower())
            return wait

    def give_back(self, key):
        """Uncount the newest try."""
        with self._lock:
            times = self._failures.get(key.lower())
            if times:
                times.pop()

    def _make_room(self):
        """Forget what has expired, then keys that are not locked; never a locked one."""
        for key in list(self._failures):
            times = self._recent(key)
            if times is not None and len(times) < self._limit:
                del self._failures[key]

    def clear(self, key):
        with self._lock:
            self._failures.pop(key.lower(), None)


class Access:
    """The rules, and the routes that manage accounts and courses.

    `library_for(course_id)` gives the Library serving that course.
    """

    def __init__(self, store, enabled, library_for, scrypt_n=passwords.N, secure_cookies=False):
        self.store = store
        self.secure_cookies = secure_cookies
        self.enabled = enabled
        self.library_for = library_for
        self._scrypt_n = scrypt_n
        self._throttle = _Throttle()
        self._misses = _Throttle(limit=ENROLL_MISSES, window=ENROLL_WINDOW)
        self._tries = _Throttle(limit=ENROLL_TRIES, window=ENROLL_WINDOW)
        self._logged = _Throttle(limit=1, window=ENROLL_WINDOW)
        # One scrypt check holds 32 MiB; a spray of logins must not hold one per worker thread.
        self._hashing = threading.BoundedSemaphore(HASHES_AT_ONCE)
        self._importing = threading.BoundedSemaphore(IMPORT_HASHES)     # its own, so signing in never waits for it
        # Checked against when the username is unknown, so a miss costs as much as a hit.
        self._decoy = passwords.hash_password(secrets.token_urlsafe(16), scrypt_n)

    # the rules

    def _session(self, request, one_time=False):
        """(user, session token, CSRF token) of this request; HTTPException if not allowed.

        A one-time password is not enough, except where `one_time` says so.
        """
        if not self.enabled:
            return LOCAL_USER, "", ""
        token = request.cookies.get(SESSION_COOKIE, "")
        found = self.store.session(token) if token else None
        if found is None:
            raise HTTPException(401, "Sign in first.")
        user, csrf, has_one_time = found
        if request.method not in SAFE_METHODS:
            sent = request.headers.get(CSRF_HEADER, "")
            if not secrets.compare_digest(sent.encode("utf-8"), csrf.encode("utf-8")):
                raise HTTPException(403, "The security token is missing or wrong: reload the page.")
        if has_one_time and not one_time:
            raise HTTPException(403, CHOOSE_PASSWORD)
        return user, token, csrf

    def _verify(self, password, stored):
        with self._hashing:
            return passwords.verify_password(password, stored)

    def user(self, request: Request):
        """Whoever is signed in, kept as `request.state.actor` for the write that may follow."""
        request.state.actor = self._session(request)[0]
        return request.state.actor

    def signed_in(self, request: Request):
        """The same with a one-time password too: the rule for choosing another."""
        request.state.actor = self._session(request, one_time=True)[0]

    def administrator(self, request: Request):
        user = self.user(request)
        if user["role"] != "administrator":
            raise HTTPException(403, "Only an administrator can do that.")
        return user

    def staff(self, request: Request):
        """An administrator or a teacher, whichever courses they have."""
        user = self.user(request)
        if user["role"] not in ("administrator", "teacher"):
            raise HTTPException(403, "Only a teacher can do that.")
        return user

    def _open(self, request, user):
        """The requested course, if `user` may open it; else the answer for a course that does not exist."""
        course_id = request.path_params.get("course_id", DEFAULT_COURSE)
        if not self.store.may_open(course_id, user):
            raise HTTPException(404, NO_COURSE)
        return course_id

    def manager(self, request: Request):
        """Lets through an administrator, and a teacher of the requested course; gives the course."""
        return self._open(request, self.staff(request))

    def course_administrator(self, request: Request):
        """Lets through an administrator only, telling other teachers nothing about the course."""
        self.manager(request)
        if request.state.actor["role"] != "administrator":
            raise HTTPException(403, "Only an administrator can do that.")

    def reader(self, request: Request):
        """The Library of the requested course, for anyone who may see it."""
        return self.library_for(self._open(request, self.user(request)))

    def writer(self, request: Request):
        """The Library of the requested course, for those who manage it."""
        return self.library_for(self.manager(request))

    # the routes

    def router(self):
        router = APIRouter()
        administrator = [Depends(self.administrator)]
        manager = [Depends(self.manager)]       # the rule for every route that manages one course
        course_administrator = [Depends(self.course_administrator)]
        course = "/courses/{course_id:int}"
        router.add_api_route("/me", self._me, methods=["GET"])
        router.add_api_route("/courses", self._courses, methods=["GET"])
        router.add_api_route("/courses", self._create_course, methods=["POST"], status_code=201,
                             dependencies=administrator)
        router.add_api_route(course + "/language", self._set_language, methods=["PUT"],
                             dependencies=manager)
        if self.enabled:
            router.add_api_route("/login", self._login, methods=["POST"])
            router.add_api_route("/logout", self._logout, methods=["POST"])
            router.add_api_route("/me/password", self._change_password, methods=["POST"],
                                 dependencies=[Depends(self.signed_in)])
            router.add_api_route("/users", self._users, methods=["GET"],
                                 dependencies=[Depends(self.staff)])
            router.add_api_route("/users", self._create_user, methods=["POST"], status_code=201,
                                 dependencies=administrator)
            router.add_api_route("/users/{user_id}", self._delete_user, methods=["DELETE"],
                                 dependencies=administrator)
            router.add_api_route("/users/{user_id}/role", self._set_role, methods=["PUT"],
                                 dependencies=administrator)
            students, teachers = course + "/students", course + "/teachers"
            router.add_api_route(students, self._students, methods=["GET"], dependencies=manager)
            router.add_api_route(students, self._enroll_by_name, methods=["POST"], dependencies=manager)
            router.add_api_route(students + "/{user_id}", self._enroll, methods=["PUT"],
                                 dependencies=manager)
            router.add_api_route(students + "/{user_id}", self._unenroll, methods=["DELETE"],
                                 dependencies=manager)
            router.add_api_route(teachers, self._teachers, methods=["GET"],
                                 dependencies=course_administrator)
            router.add_api_route(teachers + "/{user_id}", self._assign_teacher, methods=["PUT"],
                                 dependencies=course_administrator)
            router.add_api_route(teachers + "/{user_id}", self._unassign_teacher, methods=["DELETE"],
                                 dependencies=course_administrator)
        return router

    def make_user(self, username, password, role, by=None):
        """Create an account; ValueError with a readable reason if it is not acceptable."""
        check_username(username)
        passwords.check_strength(password)
        try:
            return self.store.create_user(
                username, passwords.hash_password(password, self._scrypt_n), role, by)
        except UserExists:
            raise ValueError("That username is taken.") from None

    def first_passwords(self, usernames: tuple[str, ...]) -> dict[str, tuple[str, str]]:
        """{username: (one-time password, its hash)}; slow, as every hash is meant to be."""
        def make(_: str) -> tuple[str, str]:
            password = passwords.new_one_time()
            with self._importing:
                return password, passwords.hash_password(password, self._scrypt_n, one_time=True)

        with ThreadPoolExecutor(IMPORT_HASHES) as pool:
            return dict(zip(usernames, pool.map(make, usernames), strict=True))

    def _me(self, request: Request):
        if not self.enabled:
            return {"accounts": False, "user": LOCAL_USER, "csrf_token": ""}
        token = request.cookies.get(SESSION_COOKIE, "")
        found = self.store.session(token) if token else None
        if found is None:
            return {"accounts": True, "user": None, "csrf_token": ""}
        return {"accounts": True, "user": found[0], "csrf_token": found[1], "choose_password": found[2]}

    def _login(self, body: Credentials, response: Response):
        wait = self._throttle.wait(body.username)
        if wait:
            raise HTTPException(429, "Too many wrong passwords: try again later.",
                                headers={"Retry-After": str(wait)})
        found = self.store.credentials(body.username)
        correct = self._verify(body.password, found[1] if found else self._decoy)
        if not (found and correct):
            self._throttle.fail(body.username)
            raise HTTPException(401, "Wrong username or password.")
        session = self.store.open_session(found[0]["id"], checked=found)
        if session is None:     # deleted, or given another role or password, since it was looked up
            raise HTTPException(401, "Wrong username or password.")
        self._throttle.clear(body.username)
        token, csrf = session
        response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_SECONDS, path="/",
                            httponly=True, samesite="strict", secure=self.secure_cookies)
        response.headers["Cache-Control"] = "no-store"
        return {"user": found[0], "csrf_token": csrf}

    def _logout(self, request: Request, response: Response):
        _, token, _ = self._session(request, one_time=True)
        self.store.close_session(token)
        response.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="strict")
        return {}

    def _change_password(self, body: PasswordChange, request: Request):
        user, token, _ = self._session(request, one_time=True)
        checked = self.store.credentials(user["username"])
        if checked is None or checked[0] != user:
            raise AccessChanged
        if not self._verify(body.current, checked[1]):
            raise HTTPException(403, "The current password is wrong.")
        try:
            passwords.check_strength(body.new)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        if passwords.is_one_time(checked[1]) and body.new == body.current:
            raise HTTPException(422, "Choose a password other than the one you were given.")
        self.store.set_password(checked, passwords.hash_password(body.new, self._scrypt_n), keep_token=token)
        return {}

    def _users(self, request: Request):
        """Every account for an administrator; for a teacher, the students of their own courses."""
        user = request.state.actor
        return self.store.users() if user["role"] == "administrator" else self.store.students_of(user["id"])

    def _create_user(self, body: NewUser, request: Request):
        try:
            user_id = self.make_user(body.username, body.password, body.role, request.state.actor)
        except ValueError as e:
            raise HTTPException(409 if "taken" in str(e) else 422, str(e)) from None
        return {"id": user_id, "username": body.username, "role": body.role}

    def _delete_user(self, user_id: int, request: Request):
        if user_id == request.state.actor["id"]:
            raise HTTPException(409, "You cannot delete your own account.")
        try:
            found = self.store.delete_user(user_id, request.state.actor)
        except LastAdministrator:
            raise HTTPException(409, "The last administrator cannot be deleted.") from None
        if not found:
            raise HTTPException(404, "There is no such user.")
        return {}

    def _set_role(self, user_id: int, body: NewRole, request: Request):
        if user_id == request.state.actor["id"]:
            raise HTTPException(409, "You cannot change your own role.")
        try:
            person = self.store.set_role(user_id, body.role, request.state.actor)
        except SharedAccount:
            raise HTTPException(409, "An account made by a Moodle link stays a student.") from None
        except LastAdministrator:
            raise HTTPException(409, "The last administrator cannot be given another role.") from None
        if person is None:
            raise HTTPException(404, "There is no such user.")
        return person

    def _courses(self, request: Request):
        return self.store.courses(self.user(request))

    def _create_course(self, body: NewCourse, request: Request):
        title = body.title.strip()
        if not title:
            raise HTTPException(422, "A course needs a title.")
        language = check_language(body.language)
        course_id = self.store.create_course(title, language, request.state.actor)
        return {"id": course_id, "title": title, "language": language}

    def _set_language(self, course_id: int, body: CourseLanguage, request: Request):
        language = check_language(body.language)
        self.store.set_course_language(course_id, language, request.state.actor)
        return {"id": course_id, "language": language}

    def _students(self, course_id: int):
        return self.store.students(course_id)

    def _enroll(self, course_id: int, user_id: int, request: Request):
        self._found("student", self.store.enroll(course_id, user_id, request.state.actor))
        return {}

    @staticmethod
    def _found(role, person):
        if person is None:
            raise HTTPException(404, f"There is no such {role}.")
        return person

    def _enroll_by_name(self, course_id: int, body: StudentName, request: Request):
        """Enroll a student by exact username: how a teacher adds one who is not in their courses yet.

        Ids are guessable and names are not listed, so a teacher cannot browse
        the other students, and only so many names can be tried. A launch
        account goes only into its own course: elsewhere its name would tell
        which other courses exist.
        """
        actor = request.state.actor
        limited = actor["role"] == "teacher"
        if limited:
            self._limit_names(actor)
        person = self._found("student", self.store.enroll_by_name(course_id, body.username.strip(), actor))
        if limited:
            self._misses.give_back(str(actor["id"]))
        return person

    def _limit_names(self, teacher):
        """429 once this teacher has tried too many usernames, whichever courses they tried them in."""
        key = str(teacher["id"])
        wait = self._tries.take(key) or self._misses.take(key)
        if not wait:
            return
        if not self._logged.take(key):
            _log.warning("%s (teacher, account %s) tried too many usernames to enroll and is refused for now: "
                         "the limit is %d that are no student's, or %d in all, in %d minutes.",
                         teacher["username"], key, ENROLL_MISSES, ENROLL_TRIES, ENROLL_WINDOW // 60)
        raise HTTPException(429, "Too many usernames tried: try again later.", headers={"Retry-After": str(wait)})

    def _unenroll(self, course_id: int, user_id: int, request: Request):
        self._found("student", self.store.unenroll(course_id, user_id, request.state.actor))
        return {}

    def _teachers(self, course_id: int):
        return self.store.teachers(course_id)

    def _assign_teacher(self, course_id: int, user_id: int, request: Request):
        self._found("teacher", self.store.assign_teacher(course_id, user_id, request.state.actor))
        return {}

    def _unassign_teacher(self, course_id: int, user_id: int, request: Request):
        self._found("teacher", self.store.unassign_teacher(course_id, user_id, request.state.actor))
        return {}


def create_user_command(argv, root, read_password=getpass.getpass):
    """`python webapp.py create-user NAME [--role administrator|teacher|student]`; the exit code."""
    args = list(argv)
    role = "student"
    if "--role" in args:
        at = args.index("--role")
        role = args[at + 1] if at + 1 < len(args) else ""
        del args[at:at + 2]
    if len(args) != 1 or role not in ROLES:
        print("usage: python webapp.py create-user NAME [--role administrator|teacher|student]  "
              "(default role: student)", file=sys.stderr)
        if role == "instructor":
            print("The instructor role is now two: an administrator manages everything, "
                  "a teacher the courses they are assigned to.", file=sys.stderr)
        return 2
    store = Store(Path(root) / DB_NAME)
    password = read_password("Password: ")
    if read_password("Repeat the password: ") != password:
        print("[ERROR] The two passwords differ.", file=sys.stderr)
        return 1
    access = Access(store, True, None)
    try:
        access.make_user(args[0], password, role)
    except ValueError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    print(f"Created the {role} {args[0]}.")
    return 0
