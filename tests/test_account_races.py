"""Requests that were allowed, and then found the account changed before they wrote.

Same school as test_course_teachers.py. SQLite lets others read while one
connection holds the write lock, so `overtaken` holds it: the request passes
its checks and waits at its first write, the test makes its change and commits,
and only then does the request go on. That is a real interleaving of two
connections, as between two people or two processes, and the same every time.
"""
# ruff: noqa: F811  (a test's `school` and `ann` are the fixtures imported below)
import asyncio
import sqlite3
import threading
from contextlib import closing

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from test_accounts import CHEAP, PASSWORD  # noqa: E402
from test_course_teachers import (  # noqa: E402,F401
    NO_COURSE,
    ann,
    course_ids,
    follow_link,
    library,
    names,
    school,
)
from test_web import settings  # noqa: E402,F401

from rag_assistant import access, passwords  # noqa: E402
from rag_assistant.store import DB_NAME  # noqa: E402

NEW_PASSWORD = "another long password"


def overtaken(school, request, change):
    """The reply to `request()`, which passed its checks before `change(db)` and writes after it."""
    replies = []
    sender = threading.Thread(target=lambda: replies.append(request()))
    with closing(sqlite3.connect(school.library / DB_NAME, timeout=10, isolation_level=None)) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("BEGIN IMMEDIATE")
        sender.start()
        sender.join(0.5)
        assert sender.is_alive(), f"the request did not wait: {replies}"
        change(db)
        db.execute("COMMIT")
    sender.join(30)
    assert replies, "the request ended with an exception"
    return replies[0]


def accounts(school):
    return {person["username"]: person["role"] for person in school.boss.get("/api/users").json()}


def replace(name, new_name, password_hash="launch-only", role="student", same_id=False):
    """A change: delete one account and make another, as SQLite numbers it or with the very same number."""
    def change(db):
        (user_id,) = db.execute("SELECT id FROM users WHERE username = ?", (name,)).fetchone()
        db.execute("DELETE FROM users WHERE id = ?", (user_id,))
        db.execute("INSERT INTO users (id, username, password_hash, role) VALUES (?, ?, ?, ?)",
                   (user_id if same_id else None, new_name, password_hash, role))
    return change


def set_role(name, role):
    return lambda db: db.execute("UPDATE users SET role = ? WHERE username = ?", (role, name))


# ── the account a request is about ──────────────────────────────────────────

def test_an_account_number_is_never_given_out_again(school):
    last = school.user("tom", "teacher")
    assert school.boss.delete(f"/api/users/{last}").status_code == 200

    assert school.user("tim", "teacher") > last


@pytest.mark.parametrize("same_id", [False, True])
def test_a_role_change_never_reaches_the_shared_account_that_replaced_a_teacher(school, same_id):
    tom, shared = school.user("tom", "teacher"), f"moodle-course-{school.biology}"

    reply = overtaken(school, lambda: school.boss.put(f"/api/users/{tom}/role", json={"role": "administrator"}),
                      replace("tom", shared, same_id=same_id))

    assert reply.status_code == (409 if same_id else 404)
    assert accounts(school)[shared] == "student"


@pytest.mark.parametrize("same_id", [False, True])
def test_an_enrollment_never_reaches_the_shared_account_that_replaced_a_student(school, same_id):
    tom, shared = school.user("tom", "student"), f"moodle-course-{school.biology}"
    students = f"/api/courses/{school.algebra}/students"

    reply = overtaken(school, lambda: school.boss.put(f"{students}/{tom}"),
                      replace("tom", shared, same_id=same_id))

    assert reply.status_code == 404
    assert names(school.boss.get(students)) == ["sam"]


def test_a_teacher_made_a_student_meanwhile_is_not_assigned(school):
    reply = overtaken(
        school, lambda: school.boss.put(f"/api/courses/{school.biology}/teachers/{school.ids['ann']}"),
        set_role("ann", "student"))

    assert reply.status_code == 404
    assert names(school.boss.get(f"/api/courses/{school.biology}/teachers")) == ["ben"]


# ── signing in and changing a password ──────────────────────────────────────

def log_in(school, name="ann"):
    return lambda: school.client().post("/api/login", json={"username": name, "password": PASSWORD})


@pytest.mark.parametrize("change", [
    replace("ann", "moodle-course-2", same_id=True),
    replace("ann", "moodle-course-2"),
    set_role("ann", "administrator"),
    lambda db: db.execute("UPDATE users SET password_hash = ? WHERE username = 'ann'",
                          (passwords.hash_password(NEW_PASSWORD, CHEAP),)),
], ids=["replaced, same number", "replaced", "another role", "another password"])
def test_a_sign_in_that_was_overtaken_opens_no_session(school, change):
    reply = overtaken(school, log_in(school), change)

    assert (reply.status_code, reply.json()) == (401, {"detail": "Wrong username or password."})
    assert "set-cookie" not in reply.headers
    with closing(sqlite3.connect(school.library / DB_NAME)) as db:
        assert db.execute("SELECT COUNT(*) FROM sessions WHERE user_id != ?",
                          (school.ids["boss"],)).fetchone() == (0,)


@pytest.mark.parametrize("change", [
    replace("sam", "moodle-course-2", same_id=True), set_role("sam", "teacher"),
    lambda db: db.execute("UPDATE users SET password_hash = 'newer' WHERE username = 'sam'"),
], ids=["replaced, same number", "another role", "another password"])
def test_a_password_change_that_was_overtaken_changes_nothing(school, change):
    sam = school.sign_in("sam")
    after = []

    def change_and_look(db):
        change(db)
        after.append(db.execute("SELECT * FROM users ORDER BY id").fetchall())

    reply = overtaken(
        school, lambda: sam.post("/api/me/password", json={"current": PASSWORD, "new": NEW_PASSWORD}),
        change_and_look)

    assert reply.status_code == 403
    with closing(sqlite3.connect(school.library / DB_NAME)) as db:
        assert db.execute("SELECT * FROM users ORDER BY id").fetchall() == after[0]


# ── the account that makes a request ────────────────────────────────────────

def leaves(school, name):
    return lambda db: db.execute("DELETE FROM course_teachers WHERE user_id = ?", (school.ids[name],))


@pytest.mark.parametrize("method,path,body", [
    ("PUT", "/language", {"language": "hi"}),
    ("POST", "/process", None),
    ("POST", "/students", {"username": "sue"}),
    ("DELETE", "/students/{sam}", None),
])
def test_a_teacher_removed_meanwhile_changes_nothing(school, ann, method, path, body):
    course = f"/api/courses/{school.algebra}"
    before = [school.boss.get(url).json() for url in ("/api/courses", course + "/status", course + "/students")]

    reply = overtaken(school, lambda: ann.request(method, course + path.format(**school.ids), json=body),
                      leaves(school, "ann"))

    assert (reply.status_code, reply.json()) == NO_COURSE
    assert before == [
        school.boss.get(url).json() for url in ("/api/courses", course + "/status", course + "/students")]


@pytest.mark.parametrize("method,path,body", [
    ("POST", "/api/users", {"username": "mole", "password": PASSWORD, "role": "administrator"}),
    ("PUT", "/api/users/{ann}/role", {"role": "administrator"}),
    ("DELETE", "/api/users/{sam}", None),
    ("POST", "/api/courses", {"title": "Mine"}),
    ("PUT", "/api/courses/{algebra}/teachers/{ben}", None),
    ("DELETE", "/api/courses/{algebra}/teachers/{ann}", None),
])
def test_an_administrator_demoted_meanwhile_changes_nothing(school, method, path, body):
    school.user("deputy", "administrator")
    deputy = school.sign_in("deputy")
    before = {**accounts(school), "deputy": "teacher"}, course_ids(school.boss)

    reply = overtaken(
        school, lambda: deputy.request(method, path.format(algebra=school.algebra, **school.ids), json=body),
        set_role("deputy", "teacher"))

    assert reply.status_code in (403, 404)
    assert (accounts(school), course_ids(school.boss)) == before
    assert names(school.boss.get(f"/api/courses/{school.algebra}/teachers")) == ["ann"]


def test_a_teacher_removed_as_their_upload_is_saved_leaves_no_video(school, ann, monkeypatch):
    """Removed after the last check of the upload, before the file takes its name."""
    checks, real = [], access.Access.writer

    def writer(self, request):
        found = real(self, request)
        checks.append(1)
        if len(checks) == 1:    # the route's own rule is the real one, so this is the check at the end
            school.unassign(school.algebra, "ann")
        return found

    monkeypatch.setattr(access.Access, "writer", writer)

    async def upload():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=school.app), base_url="http://localhost",
                                     cookies=dict(ann.cookies), headers=ann.headers) as client:
            return await client.post(f"/api/courses/{school.algebra}/videos", params={"name": "late.mp4"},
                                     content=b"\x00\x00\x00\x18ftypmp42" + bytes(64))

    reply = asyncio.run(upload())

    folder = school.library / "courses" / str(school.algebra) / "videos"
    assert [path.name for path in folder.iterdir()] == ["intro.mp4"]
    assert (reply.status_code, reply.json()) == NO_COURSE


# ── Moodle links ────────────────────────────────────────────────────────────

def test_a_link_followed_as_its_course_loses_a_teacher_opens_no_session(school):
    follow_link(school, school.algebra)
    link = school.boss.get(f"/api/courses/{school.algebra}/launch-link").json()["url"]
    results = []

    def follow():
        results.append(school.client().get(link, follow_redirects=False).status_code)

    # Many rounds of the two for real: whichever is first, nothing is left open afterwards.
    for _ in range(10):
        link = school.boss.get(f"/api/courses/{school.algebra}/launch-link").json()["url"]
        visitors = [threading.Thread(target=follow) for _ in range(4)]
        for visitor in visitors:
            visitor.start()
        school.unassign(school.algebra, "ann")
        for visitor in visitors:
            visitor.join()
        with closing(sqlite3.connect(school.library / DB_NAME)) as db:
            assert db.execute("SELECT COUNT(*) FROM sessions s JOIN users u ON u.id = s.user_id "
                              "WHERE u.username LIKE 'moodle-%'").fetchone() == (0,)
        school.assign(school.algebra, "ann")
    assert set(results) <= {303, 403}


def test_a_link_followed_as_its_shared_account_is_deleted_is_answered(school):
    name = follow_link(school, school.algebra)
    link = school.boss.get(f"/api/courses/{school.algebra}/launch-link").json()["url"]

    reply = overtaken(school, lambda: school.client().get(link, follow_redirects=False),
                      lambda db: db.execute("DELETE FROM users WHERE username = ?", (name,)))

    assert reply.status_code == 303     # made again, as for the first visitor
    assert names(school.boss.get(f"/api/courses/{school.algebra}/students")) == [name, "sam"]


# ── guessing usernames ──────────────────────────────────────────────────────

def test_guesses_sent_together_get_no_more_than_the_limit(school, ann):
    school.assign(school.biology, "ann")
    replies = []

    def guess(number):
        course = (school.algebra, school.biology)[number % 2]
        replies.append(ann.post(f"/api/courses/{course}/students", json={"username": f"nobody{number}"}).status_code)

    threads = [threading.Thread(target=guess, args=(number,)) for number in range(access.ENROLL_MISSES + 15)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(replies) == [404] * access.ENROLL_MISSES + [429] * 15
