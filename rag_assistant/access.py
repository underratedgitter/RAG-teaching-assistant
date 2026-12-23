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
  administrators. A teacher enrolls existing students (see _enroll_by_name).
- The rules are read from the database on every request, so a change of role
  or of courses applies to sessions that are already open.
"""
import getpass
import re
import secrets
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from . import passwords
from .store import (
    DB_NAME,
    DEFAULT_COURSE,
    ROLES,
    SESSION_SECONDS,
    LastAdministrator,
    Store,
    UserExists,
)

SESSION_COOKIE = "rag_session"
CSRF_HEADER = "X-CSRF-Token"
SAFE_METHODS = ("GET", "HEAD")
LAUNCH_PREFIX = "moodle-course-"      # accounts made by launch links (launch.py); not for people
LOCAL_USER = {"id": None, "username": "", "role": "administrator"}

_USERNAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{2,63}")
LOGIN_FAILURES = 5          # wrong passwords for one username ...
LOGIN_WINDOW = 15 * 60      # ... within this many seconds lock it for the rest of the window
_THROTTLE_KEYS = 10_000     # the most usernames remembered at once
HASHES_AT_ONCE = 4          # password checks running at the same moment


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
    if username.lower().startswith(LAUNCH_PREFIX):
        raise ValueError(f"Usernames starting with {LAUNCH_PREFIX} are reserved for launch links.")
    return username


class _Throttle:
    """Counts wrong passwords per username so a password cannot be guessed at speed."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._failures = {}
        self._lock = threading.Lock()

    def _recent(self, key):
        failures = self._failures.get(key)
        if failures is not None:
            while failures and failures[0] <= self._clock() - LOGIN_WINDOW:
                failures.popleft()
            if not failures:
                del self._failures[key]
        return failures

    def wait(self, key):
        """Seconds until `key` may try again; 0 when it may now."""
        with self._lock:
            failures = self._recent(key.lower())
            if failures is None or len(failures) < LOGIN_FAILURES:
                return 0
            return max(1, int(failures[0] + LOGIN_WINDOW - self._clock()) + 1)

    def fail(self, key):
        key = key.lower()
        with self._lock:
            if key not in self._failures and len(self._failures) >= _THROTTLE_KEYS:
                self._make_room()
                if len(self._failures) >= _THROTTLE_KEYS:
                    return      # all full of locked usernames: those stay locked, a new one goes unrecorded
            self._failures.setdefault(key, deque()).append(self._clock())

    def _make_room(self):
        """Forget expired failures, then usernames that are not locked; never a locked one."""
        for key in list(self._failures):
            failures = self._recent(key)
            if failures is not None and len(failures) < LOGIN_FAILURES:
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
        # One scrypt check holds 32 MiB; a spray of logins must not hold one per worker thread.
        self._hashing = threading.BoundedSemaphore(HASHES_AT_ONCE)
        # Checked against when the username is unknown, so a miss costs as much as a hit.
        self._decoy = passwords.hash_password(secrets.token_urlsafe(16), scrypt_n)

    # the rules

    def _session(self, request):
        """(user, session token, CSRF token) of this request; HTTPException if not allowed."""
        if not self.enabled:
            return LOCAL_USER, "", ""
        token = request.cookies.get(SESSION_COOKIE, "")
        found = self.store.session(token) if token else None
        if found is None:
            raise HTTPException(401, "Sign in first.")
        user, csrf = found
        if request.method not in SAFE_METHODS:
            sent = request.headers.get(CSRF_HEADER, "")
            if not secrets.compare_digest(sent.encode("utf-8"), csrf.encode("utf-8")):
                raise HTTPException(403, "The security token is missing or wrong: reload the page.")
        return user, token, csrf

    def _verify(self, password, stored):
        with self._hashing:
            return passwords.verify_password(password, stored)

    def user(self, request: Request):
        return self._session(request)[0]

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

    def _course_id(self, request):
        """The requested course, if this user may open it; else the answer for a course that does not exist."""
        course_id = request.path_params.get("course_id", DEFAULT_COURSE)
        if not self.store.may_open(course_id, self.user(request)):
            raise HTTPException(404, "That course is not available.")
        return course_id

    def manager(self, request: Request):
        """Lets through an administrator, and a teacher of the requested course."""
        self.staff(request)
        self._course_id(request)

    def course_administrator(self, request: Request):
        """Lets through an administrator only, telling other teachers nothing about the course."""
        self.manager(request)
        self.administrator(request)

    def reader(self, request: Request):
        """The Library of the requested course, for anyone who may see it."""
        return self.library_for(self._course_id(request))

    def writer(self, request: Request):
        """The Library of the requested course, for those who manage it."""
        course_id = self._course_id(request)
        self.staff(request)
        return self.library_for(course_id)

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
                                 dependencies=[Depends(self.user)])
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

    def make_user(self, username, password, role):
        """Create an account; ValueError with a readable reason if it is not acceptable."""
        check_username(username)
        passwords.check_strength(password)
        try:
            return self.store.create_user(
                username, passwords.hash_password(password, self._scrypt_n), role)
        except UserExists:
            raise ValueError("That username is taken.") from None

    def _me(self, request: Request):
        if not self.enabled:
            return {"accounts": False, "user": LOCAL_USER, "csrf_token": ""}
        token = request.cookies.get(SESSION_COOKIE, "")
        found = self.store.session(token) if token else None
        if found is None:
            return {"accounts": True, "user": None, "csrf_token": ""}
        return {"accounts": True, "user": found[0], "csrf_token": found[1]}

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
        self._throttle.clear(body.username)
        token, csrf = self.store.open_session(found[0]["id"])
        response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_SECONDS, path="/",
                            httponly=True, samesite="strict", secure=self.secure_cookies)
        response.headers["Cache-Control"] = "no-store"
        return {"user": found[0], "csrf_token": csrf}

    def _logout(self, request: Request, response: Response):
        _, token, _ = self._session(request)
        self.store.close_session(token)
        response.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="strict")
        return {}

    def _change_password(self, body: PasswordChange, request: Request):
        user, token, _ = self._session(request)
        _, stored = self.store.credentials(user["username"])
        if not self._verify(body.current, stored):
            raise HTTPException(403, "The current password is wrong.")
        try:
            passwords.check_strength(body.new)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        self.store.set_password(user["id"], passwords.hash_password(body.new, self._scrypt_n),
                                keep_token=token)
        return {}

    def _users(self, request: Request):
        """Every account for an administrator; for a teacher, the students of their own courses."""
        user = self.user(request)
        return self.store.users() if user["role"] == "administrator" else self.store.students_of(user["id"])

    def _create_user(self, body: NewUser):
        try:
            user_id = self.make_user(body.username, body.password, body.role)
        except ValueError as e:
            raise HTTPException(409 if "taken" in str(e) else 422, str(e)) from None
        return {"id": user_id, "username": body.username, "role": body.role}

    def _delete_user(self, user_id: int, request: Request):
        if user_id == self.user(request)["id"]:
            raise HTTPException(409, "You cannot delete your own account.")
        try:
            found = self.store.delete_user(user_id)
        except LastAdministrator:
            raise HTTPException(409, "The last administrator cannot be deleted.") from None
        if not found:
            raise HTTPException(404, "There is no such user.")
        return {}

    def _set_role(self, user_id: int, body: NewRole, request: Request):
        if user_id == self.user(request)["id"]:
            raise HTTPException(409, "You cannot change your own role.")
        person = self.store.user(user_id)
        if person is None:
            raise HTTPException(404, "There is no such user.")
        if person["username"].lower().startswith(LAUNCH_PREFIX):
            # Everyone with the link shares this account: another role would be theirs too.
            raise HTTPException(409, "An account made by a Moodle link stays a student.")
        try:
            self.store.set_role(user_id, body.role)
        except LastAdministrator:
            raise HTTPException(409, "The last administrator cannot be given another role.") from None
        return {**person, "role": body.role}

    def _courses(self, request: Request):
        return self.store.courses(self.user(request))

    def _create_course(self, body: NewCourse):
        title = body.title.strip()
        if not title:
            raise HTTPException(422, "A course needs a title.")
        language = check_language(body.language)
        return {"id": self.store.create_course(title, language), "title": title, "language": language}

    def _set_language(self, course_id: int, body: CourseLanguage):
        language = check_language(body.language)
        self.store.set_course_language(course_id, language)
        return {"id": course_id, "language": language}

    def _check_student(self, user_id, request):
        """404 unless `user_id` is a student this user may see: for a teacher, one from their own courses."""
        user, student = self.user(request), self.store.user(user_id)
        if (student is None or student["role"] != "student"
                or user["role"] == "teacher" and student not in self.store.students_of(user["id"])):
            raise HTTPException(404, "There is no such student.")

    def _students(self, course_id: int):
        return self.store.students(course_id)

    def _enroll(self, course_id: int, user_id: int, request: Request):
        self._check_student(user_id, request)
        self.store.enroll(course_id, user_id)
        return {}

    def _enroll_by_name(self, course_id: int, body: StudentName):
        """Enroll a student by exact username: how a teacher adds one who is not in their courses yet.

        Ids are guessable and names are not listed, so a teacher cannot browse
        the other students. A launch account goes only into its own course:
        elsewhere its name would tell which other courses exist.
        """
        name = body.username.strip()
        found = self.store.credentials(name)
        elsewhere = name.lower().startswith(LAUNCH_PREFIX) and name.lower() != f"{LAUNCH_PREFIX}{course_id}"
        if found is None or found[0]["role"] != "student" or elsewhere:
            raise HTTPException(404, "There is no such student.")
        self.store.enroll(course_id, found[0]["id"])
        return found[0]

    def _unenroll(self, course_id: int, user_id: int, request: Request):
        self._check_student(user_id, request)
        self.store.unenroll(course_id, user_id)
        return {}

    def _check_teacher(self, user_id):
        person = self.store.user(user_id)
        if person is None or person["role"] != "teacher":
            raise HTTPException(404, "There is no such teacher.")

    def _teachers(self, course_id: int):
        return self.store.teachers(course_id)

    def _assign_teacher(self, course_id: int, user_id: int):
        self._check_teacher(user_id)
        self.store.assign_teacher(course_id, user_id)
        return {}

    def _unassign_teacher(self, course_id: int, user_id: int):
        self._check_teacher(user_id)
        self.store.unassign_teacher(course_id, user_id)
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
    password = read_password("Password: ")
    if read_password("Repeat the password: ") != password:
        print("[ERROR] The two passwords differ.", file=sys.stderr)
        return 1
    access = Access(Store(Path(root) / DB_NAME), True, None)
    try:
        access.make_user(args[0], password, role)
    except ValueError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    print(f"Created the {role} {args[0]}.")
    return 0
