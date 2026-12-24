"""Courses, accounts and roles in the web app.

Same setup as test_web.py: a temporary library, a fake Ollama and stub stages.
Passwords are hashed with a tiny scrypt cost here so the suite stays quick;
the first password tests use the real parameters.
"""
import sqlite3
import threading
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from test_web import MP4, _FakeOllama, _stages, _write_index, settings, wait_for_job  # noqa: E402,F401

from rag_assistant import access, passwords, store, web  # noqa: E402

PASSWORD = "correct horse battery"
CHEAP = 2 ** 4


class Site:
    """An app with accounts on, and clients signed in as different people."""

    def __init__(self, library, tmp_path, accounts=True):
        self.library = library
        self.app = web.create_app(
            library, session_factory=_FakeOllama, scripts=_stages(tmp_path),
            accounts=accounts, scrypt_n=CHEAP)

    def client(self):
        return TestClient(self.app, base_url="http://localhost")

    def user(self, name, role):
        return self.app.state.access.make_user(name, PASSWORD, role)

    def sign_in(self, name):
        """A client signed in as `name`, sending its CSRF token the way the page does."""
        client = self.client()
        reply = client.post("/api/login", json={"username": name, "password": PASSWORD})
        assert reply.status_code == 200, reply.text
        client.headers["X-CSRF-Token"] = reply.json()["csrf_token"]
        return client


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    return root


@pytest.fixture
def site(library, tmp_path):
    site = Site(library, tmp_path)
    # "teacher" manages every course: teachers of one course are in test_course_teachers.py
    site.teacher_id = site.user("teacher", "administrator")
    site.student_id = site.user("student", "student")
    return site


@pytest.fixture
def teacher(site):
    return site.sign_in("teacher")


@pytest.fixture
def student(site):
    return site.sign_in("student")


def make_course(teacher, title="Algorithms"):
    reply = teacher.post("/api/courses", json={"title": title})
    assert reply.status_code == 201, reply.text
    return reply.json()["id"]


def enrol(teacher, course, user_id):
    assert teacher.put(f"/api/courses/{course}/students/{user_id}").status_code == 200


# ── passwords ───────────────────────────────────────────────────────────────

def test_a_password_verifies_only_against_its_own_hash():
    stored = passwords.hash_password(PASSWORD)

    assert stored.startswith("scrypt$32768$8$3$")
    assert PASSWORD not in stored
    assert passwords.verify_password(PASSWORD, stored)
    assert not passwords.verify_password(PASSWORD + "x", stored)


def test_equal_passwords_get_different_hashes():
    assert passwords.hash_password(PASSWORD, CHEAP) != passwords.hash_password(PASSWORD, CHEAP)


@pytest.mark.parametrize("stored", [
    "", "garbage", "scrypt$16$8$3$!!$!!", "md5$16$8$3$AAAA$AAAA", "scrypt$15$8$3$AAAA$AAAA",
    "scrypt$0$8$3$AAAA$AAAA", "scrypt$99999999999$8$3$AAAA$AAAA", "scrypt$16$8$3$AAAA",
])
def test_an_unreadable_or_unreasonable_hash_never_verifies(stored):
    assert not passwords.verify_password(PASSWORD, stored)


@pytest.mark.parametrize("password", ["", "short", "x" * 129])
def test_weak_or_oversized_passwords_are_refused(password):
    with pytest.raises(ValueError):
        passwords.check_strength(password)


# ── accounts off: nothing changes ───────────────────────────────────────────

def test_with_accounts_off_the_one_local_user_needs_no_sign_in(library, tmp_path):
    client = Site(library, tmp_path, accounts=False).client()

    assert client.get("/api/me").json() == {
        "accounts": False, "user": access.LOCAL_USER, "csrf_token": ""}
    assert client.get("/api/status").status_code == 200
    assert client.post("/api/videos", params={"name": "a.mp4"}, content=MP4).status_code == 201
    assert client.post("/api/process").status_code == 202


@pytest.mark.parametrize("method,path", [
    ("post", "/api/login"), ("post", "/api/logout"), ("get", "/api/users"),
    ("post", "/api/users"), ("put", "/api/courses/1/students/1"),
])
def test_with_accounts_off_the_account_routes_do_not_exist(library, tmp_path, method, path):
    client = Site(library, tmp_path, accounts=False).client()

    assert getattr(client, method)(path).status_code in (404, 405)


def test_with_accounts_off_courses_still_work_for_the_local_user(library, tmp_path):
    client = Site(library, tmp_path, accounts=False).client()

    assert client.get("/api/courses").json() == [{"id": 1, "title": "Default course", "language": None}]
    course = make_course(client)

    assert [c["id"] for c in client.get("/api/courses").json()] == [1, course]


# ── courses ─────────────────────────────────────────────────────────────────

def test_each_course_keeps_its_own_lectures_and_index(library, tmp_path):
    client = Site(library, tmp_path, accounts=False).client()
    course = make_course(client)

    reply = client.post(f"/api/courses/{course}/videos", params={"name": "a.mp4"}, content=MP4)

    assert reply.status_code == 201
    assert (library / "courses" / str(course) / "videos" / "a.mp4").read_bytes() == MP4
    assert client.get("/api/status").json()["videos"] == []
    assert [v["name"] for v in client.get(f"/api/courses/{course}/status").json()["videos"]] == ["a.mp4"]


def test_the_default_course_is_the_library_folder_itself(library, tmp_path):
    client = Site(library, tmp_path, accounts=False).client()

    client.post("/api/videos", params={"name": "a.mp4"}, content=MP4)

    assert [v["name"] for v in client.get("/api/courses/1/status").json()["videos"]] == ["a.mp4"]


def test_a_course_answers_from_its_own_index_and_links_its_own_videos(library, tmp_path):
    client = Site(library, tmp_path, accounts=False).client()
    course = make_course(client)
    folder = library / "courses" / str(course)
    client.get(f"/api/courses/{course}/status")      # makes the folder
    _write_index(folder)
    (folder / "videos").mkdir(exist_ok=True)
    (folder / "videos" / "intro.mp4").write_bytes(MP4)
    (folder / "audios").mkdir()
    (folder / "audios" / "1_intro.mp4.mp3").write_bytes(b"x")
    # Restart: indexes are read when a course's library is first opened.
    client = Site(library, tmp_path, accounts=False).client()

    reply = client.post(f"/api/courses/{course}/ask", json={"question": "what?"})

    assert reply.status_code == 200
    assert reply.json()["sources"][0]["video_url"] == f"/api/courses/{course}/videos/1"
    assert client.get(f"/api/courses/{course}/videos/1").content == MP4
    assert client.post("/api/ask", json={"question": "what?"}).status_code == 409


def test_an_unknown_course_is_not_found(library, tmp_path):
    client = Site(library, tmp_path, accounts=False).client()

    assert client.get("/api/courses/99/status").status_code == 404
    assert client.get("/api/courses/abc/status").status_code == 404
    assert client.get("/api/courses/" + "9" * 30 + "/status").status_code == 404
    assert not (library / "courses" / "99").exists()


def test_a_second_course_waits_its_turn(library, tmp_path):
    slow = _stages(tmp_path, on_last="import time; time.sleep(1.5)")
    app = web.create_app(library, session_factory=_FakeOllama, scripts=slow)
    client = TestClient(app, base_url="http://localhost")
    course = make_course(client)
    for prefix in ("/api", f"/api/courses/{course}"):
        client.post(prefix + "/videos", params={"name": "a.mp4"}, content=MP4)

    assert client.post("/api/process").status_code == 202
    other = client.post(f"/api/courses/{course}/process")

    assert other.status_code == 202
    assert other.json()["state"] == "queued"
    assert other.json()["ahead"] == 1
    wait_for_job(client)
    waiting = client.get(f"/api/courses/{course}/status").json()["job"]
    assert waiting["state"] in ("queued", "running", "done")
    for _ in range(300):
        waiting = client.get(f"/api/courses/{course}/status").json()["job"]
        if waiting["state"] == "done":
            break
        time.sleep(0.1)
    assert waiting["state"] == "done"


def test_only_staff_may_set_a_courses_language(site, teacher, student):
    course = make_course(teacher)

    assert site.client().put(f"/api/courses/{course}/language", json={"language": "hi"}).status_code == 401
    assert student.put(f"/api/courses/{course}/language", json={"language": "hi"}).status_code == 403
    assert teacher.put(f"/api/courses/{course}/language", json={"language": "hi"}).status_code == 200
    assert {c["id"]: c["language"] for c in teacher.get("/api/courses").json()}[course] == "hi"


def test_a_course_needs_a_title(library, tmp_path):
    client = Site(library, tmp_path, accounts=False).client()

    assert client.post("/api/courses", json={"title": "   "}).status_code == 422
    assert client.post("/api/courses", json={"title": "x" * 201}).status_code == 422


# ── signing in ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("method,path", [
    ("get", "/api/status"), ("post", "/api/ask"), ("post", "/api/process"),
    ("post", "/api/videos"), ("get", "/api/videos/1"), ("get", "/api/courses"),
    ("post", "/api/courses"), ("get", "/api/courses/1/status"), ("get", "/api/users"),
    ("post", "/api/users"), ("post", "/api/logout"), ("post", "/api/me/password"),
    ("get", "/api/courses/1/students"),
])
def test_nothing_works_without_signing_in(site, method, path):
    reply = getattr(site.client(), method)(path)

    assert reply.status_code == 401


def test_the_page_and_who_am_i_are_open_so_the_sign_in_form_can_load(site):
    client = site.client()

    assert client.get("/").status_code == 200
    assert client.get("/api/me").json() == {"accounts": True, "user": None, "csrf_token": ""}


def test_signing_in_sets_a_locked_down_cookie_and_names_the_user(site):
    reply = site.client().post("/api/login", json={"username": "teacher", "password": PASSWORD})

    assert reply.status_code == 200
    assert reply.json()["user"] == {"id": site.teacher_id, "username": "teacher", "role": "administrator"}
    cookie = reply.headers["set-cookie"].lower()
    assert "rag_session=" in cookie and "httponly" in cookie and "samesite=strict" in cookie
    assert reply.headers["cache-control"] == "no-store"


def test_usernames_ignore_case(site):
    reply = site.client().post("/api/login", json={"username": "TEACHER", "password": PASSWORD})

    assert reply.status_code == 200


def test_a_wrong_password_and_an_unknown_user_get_the_same_answer(site):
    wrong = site.client().post("/api/login", json={"username": "teacher", "password": "nope nope nope"})
    unknown = site.client().post("/api/login", json={"username": "nobody", "password": PASSWORD})

    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()
    assert "set-cookie" not in wrong.headers


def test_the_database_holds_neither_passwords_nor_session_tokens(site, library, teacher):
    token = teacher.cookies["rag_session"]

    dump = "\n".join(sqlite3.connect(library / "webapp.db").iterdump())

    assert PASSWORD not in dump and token not in dump
    assert "scrypt$" in dump


def test_who_am_i_returns_the_csrf_token_of_the_session(site, teacher):
    me = teacher.get("/api/me").json()

    assert me["user"]["username"] == "teacher"
    assert me["csrf_token"] == teacher.headers["X-CSRF-Token"]


def test_signing_out_ends_the_session_everywhere(site, teacher):
    cookie = teacher.cookies["rag_session"]

    assert teacher.post("/api/logout").status_code == 200

    stolen = site.client()
    stolen.cookies.set("rag_session", cookie)
    assert stolen.get("/api/status").status_code == 401


def test_a_forged_or_expired_cookie_does_not_sign_anyone_in(site, library):
    forged = site.client()
    forged.cookies.set("rag_session", "A" * 43)
    expired_token, _ = store.Store(library / "webapp.db").open_session(site.teacher_id, seconds=-5)
    expired = site.client()
    expired.cookies.set("rag_session", expired_token)

    assert forged.get("/api/status").status_code == 401
    assert expired.get("/api/status").status_code == 401


def test_five_wrong_passwords_lock_the_username_for_a_while(site):
    client = site.client()
    for _ in range(access.LOGIN_FAILURES):
        assert client.post("/api/login", json={"username": "teacher", "password": "wrong wrong"}).status_code == 401

    locked = client.post("/api/login", json={"username": "teacher", "password": PASSWORD})

    assert locked.status_code == 429
    assert int(locked.headers["retry-after"]) > 0
    assert site.client().post("/api/login", json={"username": "student", "password": PASSWORD}).status_code == 200


def test_a_good_sign_in_forgets_earlier_mistakes(site):
    client = site.client()
    for _ in range(access.LOGIN_FAILURES - 1):
        client.post("/api/login", json={"username": "teacher", "password": "wrong wrong"})
    assert client.post("/api/login", json={"username": "teacher", "password": PASSWORD}).status_code == 200

    for _ in range(access.LOGIN_FAILURES - 1):
        assert client.post("/api/login", json={"username": "teacher", "password": "wrong wrong"}).status_code == 401


def test_the_lockout_ends_with_its_window(monkeypatch):
    now = [1000.0]
    throttle = access._Throttle(clock=lambda: now[0])
    for _ in range(access.LOGIN_FAILURES):
        throttle.fail("Teacher")

    assert throttle.wait("teacher") > 0
    now[0] += access.LOGIN_WINDOW + 1

    assert throttle.wait("teacher") == 0


def test_the_throttle_cannot_be_made_to_grow_without_end(monkeypatch):
    monkeypatch.setattr(access, "_THROTTLE_KEYS", 50)
    throttle = access._Throttle()

    for number in range(500):
        throttle.fail(f"user{number}")

    assert len(throttle._failures) <= 50


def test_spraying_other_usernames_cannot_unlock_a_locked_one(monkeypatch):
    monkeypatch.setattr(access, "_THROTTLE_KEYS", 50)
    throttle = access._Throttle()
    for _ in range(access.LOGIN_FAILURES):
        throttle.fail("teacher")

    for number in range(500):
        throttle.fail(f"user{number}")

    assert throttle.wait("teacher") > 0


def test_a_flood_of_locked_usernames_does_not_unlock_any(monkeypatch):
    monkeypatch.setattr(access, "_THROTTLE_KEYS", 5)
    throttle = access._Throttle()
    for number in range(5):
        for _ in range(access.LOGIN_FAILURES):
            throttle.fail(f"user{number}")

    throttle.fail("late")

    assert all(throttle.wait(f"user{number}") > 0 for number in range(5))
    assert len(throttle._failures) == 5


def test_only_a_few_password_checks_run_at_once(site, monkeypatch):
    running, peak, lock = [0], [0], threading.Lock()

    def slow_verify(password, stored):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        return False

    monkeypatch.setattr(passwords, "verify_password", slow_verify)
    threads = [threading.Thread(target=site.app.state.access._verify, args=("x", "y")) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert peak[0] == access.HASHES_AT_ONCE


# ── CSRF ────────────────────────────────────────────────────────────────────

def test_a_signed_in_post_without_the_csrf_token_is_refused(site, teacher):
    del teacher.headers["X-CSRF-Token"]

    reply = teacher.post("/api/courses", json={"title": "Sneaky"})

    assert reply.status_code == 403
    assert len(teacher.get("/api/courses").json()) == 1


@pytest.mark.parametrize("token", ["", "wrong"])
def test_a_wrong_csrf_token_is_refused(site, teacher, token):
    teacher.headers["X-CSRF-Token"] = token

    assert teacher.post("/api/courses", json={"title": "Sneaky"}).status_code == 403


def test_another_sessions_csrf_token_is_refused(site, teacher):
    other = site.sign_in("teacher")
    teacher.headers["X-CSRF-Token"] = other.headers["X-CSRF-Token"]

    assert teacher.post("/api/courses", json={"title": "Sneaky"}).status_code == 403


@pytest.mark.parametrize("method,path,extra", [
    ("post", "/api/courses/1/videos?name=a.mp4", {"content": MP4}),
    ("post", "/api/courses/1/process", {}),
    ("post", "/api/courses/1/ask", {"json": {"question": "q"}}),
    ("post", "/api/users", {"json": {"username": "abc", "password": PASSWORD, "role": "student"}}),
    ("delete", "/api/users/2", {}),
    ("put", "/api/courses/1/students/2", {}),
    ("post", "/api/logout", {}),
    ("post", "/api/me/password", {"json": {"current": PASSWORD, "new": PASSWORD + "2"}}),
])
def test_every_state_changing_route_demands_the_csrf_token(site, teacher, method, path, extra):
    del teacher.headers["X-CSRF-Token"]

    assert getattr(teacher, method)(path, **extra).status_code == 403


def test_reading_needs_no_csrf_token_so_video_tags_can_play(site, teacher):
    del teacher.headers["X-CSRF-Token"]

    assert teacher.get("/api/status").status_code == 200


def test_a_request_from_another_site_is_refused_even_with_a_valid_token(site, teacher):
    reply = teacher.post("/api/courses", json={"title": "x"}, headers={"Origin": "http://evil.example"})

    assert reply.status_code == 403


# ── roles ───────────────────────────────────────────────────────────────────

def test_an_administrator_sees_every_course_and_a_student_only_theirs(site, teacher, student):
    second = make_course(teacher)
    enrol(teacher, second, site.student_id)

    assert [c["id"] for c in teacher.get("/api/courses").json()] == [1, second]
    assert [c["id"] for c in student.get("/api/courses").json()] == [second]


def test_a_student_cannot_enter_a_course_they_are_not_in(site, teacher, student):
    second = make_course(teacher)

    for path in ("/api/status", f"/api/courses/{second}/status", "/api/courses/1/status"):
        assert student.get(path).status_code == 404
    assert student.post(f"/api/courses/{second}/ask", json={"question": "q"}).status_code == 404
    assert student.get(f"/api/courses/{second}/videos/1").status_code == 404


def test_a_student_can_read_and_ask_in_their_course(site, teacher, student, library):
    second = make_course(teacher)
    enrol(teacher, second, site.student_id)
    teacher.get(f"/api/courses/{second}/status")
    _write_index(library / "courses" / str(second))
    site = Site(library, library.parent)
    student = site.sign_in("student")

    assert student.get(f"/api/courses/{second}/status").json()["chunks"] == 2
    assert student.post(f"/api/courses/{second}/ask", json={"question": "what?"}).status_code == 200


@pytest.mark.parametrize("method,path,extra", [
    ("post", "/api/courses/{c}/videos?name=a.mp4", {"content": MP4}),
    ("post", "/api/courses/{c}/process", {}),
    ("post", "/api/courses", {"json": {"title": "Mine"}}),
    ("get", "/api/users", {}),
    ("post", "/api/users", {"json": {"username": "abc", "password": PASSWORD, "role": "administrator"}}),
    ("delete", "/api/users/1", {}),
    ("get", "/api/courses/{c}/students", {}),
    ("put", "/api/courses/{c}/students/2", {}),
    ("delete", "/api/courses/{c}/students/2", {}),
])
def test_a_student_cannot_manage_anything(site, teacher, student, method, path, extra):
    course = make_course(teacher)
    enrol(teacher, course, site.student_id)

    reply = getattr(student, method)(path.format(c=course), **extra)

    assert reply.status_code == 403


def test_a_student_cannot_upload_even_where_they_may_read(site, teacher, student, library):
    course = make_course(teacher)
    enrol(teacher, course, site.student_id)

    student.post(f"/api/courses/{course}/videos", params={"name": "a.mp4"}, content=MP4)

    assert not (library / "courses" / str(course) / "videos" / "a.mp4").exists()


# ── managing people ─────────────────────────────────────────────────────────

def test_an_administrator_creates_a_student_who_can_then_sign_in(site, teacher):
    reply = teacher.post("/api/users", json={"username": "ada.l", "password": PASSWORD, "role": "student"})

    assert reply.status_code == 201
    assert "password" not in reply.text and "hash" not in reply.text
    assert site.client().post("/api/login", json={"username": "ada.l", "password": PASSWORD}).status_code == 200
    assert {u["username"] for u in teacher.get("/api/users").json()} == {"teacher", "student", "ada.l"}
    assert all(set(u) == {"id", "username", "role"} for u in teacher.get("/api/users").json())


@pytest.mark.parametrize("body,status", [
    ({"username": "Teacher", "password": PASSWORD, "role": "student"}, 409),
    ({"username": "newone", "password": "short", "role": "student"}, 422),
    ({"username": "x y", "password": PASSWORD, "role": "student"}, 422),
    ({"username": "ab", "password": PASSWORD, "role": "student"}, 422),
    ({"username": "../etc", "password": PASSWORD, "role": "student"}, 422),
    ({"username": "newone", "password": PASSWORD, "role": "admin"}, 422),
])
def test_bad_new_accounts_are_refused(site, teacher, body, status):
    assert teacher.post("/api/users", json=body).status_code == status


def test_deleting_a_user_ends_their_sessions(site, teacher, student):
    assert teacher.delete(f"/api/users/{site.student_id}").status_code == 200

    assert student.get("/api/courses").status_code == 401


def test_an_administrator_cannot_delete_themselves(site, teacher):
    assert teacher.delete(f"/api/users/{site.teacher_id}").status_code == 409
    assert teacher.delete("/api/users/9999").status_code == 404
    assert teacher.delete("/api/users/" + "9" * 30).status_code == 404


def test_enrolling_lists_and_removes_students(site, teacher):
    course = make_course(teacher)

    enrol(teacher, course, site.student_id)
    assert [s["username"] for s in teacher.get(f"/api/courses/{course}/students").json()] == ["student"]
    assert teacher.delete(f"/api/courses/{course}/students/{site.student_id}").status_code == 200
    assert teacher.get(f"/api/courses/{course}/students").json() == []


def test_only_students_in_real_courses_can_be_enrolled(site, teacher):
    course = make_course(teacher)

    assert teacher.put(f"/api/courses/{course}/students/{site.teacher_id}").status_code == 404
    assert teacher.put(f"/api/courses/{course}/students/9999").status_code == 404
    assert teacher.put(f"/api/courses/99/students/{site.student_id}").status_code == 404
    assert teacher.put(f"/api/courses/{course}/students/" + "9" * 30).status_code == 404
    assert teacher.put(f"/api/courses/{'9' * 30}/students/{site.student_id}").status_code == 404
    assert teacher.get(f"/api/courses/{'9' * 30}/students").status_code == 404


def test_changing_a_password_ends_the_other_sessions_and_needs_the_old_one(site):
    first, second = site.sign_in("teacher"), site.sign_in("teacher")

    wrong = first.post("/api/me/password", json={"current": "not it at all", "new": PASSWORD + "2"})
    weak = first.post("/api/me/password", json={"current": PASSWORD, "new": "short"})
    done = first.post("/api/me/password", json={"current": PASSWORD, "new": PASSWORD + "2"})

    assert (wrong.status_code, weak.status_code, done.status_code) == (403, 422, 200)
    assert first.get("/api/courses").status_code == 200
    assert second.get("/api/courses").status_code == 401
    assert site.client().post("/api/login", json={"username": "teacher", "password": PASSWORD}).status_code == 401
    assert site.client().post("/api/login", json={"username": "teacher", "password": PASSWORD + "2"}).status_code == 200


def test_accounts_and_sessions_survive_a_restart(site, library, tmp_path):
    cookie = site.sign_in("teacher").cookies["rag_session"]

    again = Site(library, tmp_path).client()
    again.cookies.set("rag_session", cookie)

    assert again.get("/api/courses").status_code == 200


# ── the command line ────────────────────────────────────────────────────────

def _typed(*answers):
    typed = iter(answers)
    return lambda prompt: next(typed)


def test_create_user_makes_an_account_that_can_sign_in(library, tmp_path, capsys):
    code = access.create_user_command(
        ["boss", "--role", "administrator"], library, _typed(PASSWORD, PASSWORD))

    assert code == 0
    assert "Created the administrator boss" in capsys.readouterr().out
    client = web.create_app(library, scripts=_stages(tmp_path), accounts=True)
    reply = TestClient(client, base_url="http://localhost").post(
        "/api/login", json={"username": "boss", "password": PASSWORD})
    assert reply.status_code == 200 and reply.json()["user"]["role"] == "administrator"


def test_create_user_defaults_to_a_student(library):
    access.create_user_command(["pupil"], library, _typed(PASSWORD, PASSWORD))

    assert store.Store(library / "webapp.db").credentials("pupil")[0]["role"] == "student"


@pytest.mark.parametrize("args,answers,code", [
    ([], (), 2),
    (["a", "b"], (), 2),
    (["boss", "--role", "admin"], (), 2),
    (["boss", "--role"], (), 2),
    (["boss"], (PASSWORD, PASSWORD + "x"), 1),
    (["boss"], ("short", "short"), 1),
    (["no way"], (PASSWORD, PASSWORD), 1),
])
def test_create_user_reports_a_mistake_with_an_exit_code(library, capsys, args, answers, code):
    assert access.create_user_command(args, library, _typed(*answers)) == code
    assert capsys.readouterr().err


def test_create_user_refuses_a_taken_name(library, capsys):
    access.create_user_command(["boss"], library, _typed(PASSWORD, PASSWORD))

    assert access.create_user_command(["BOSS"], library, _typed(PASSWORD, PASSWORD)) == 1
    assert "taken" in capsys.readouterr().err


def test_main_runs_create_user(monkeypatch, library):
    monkeypatch.setenv("RAG_LIBRARY", str(library))
    monkeypatch.setattr(access.getpass, "getpass", _typed(PASSWORD, PASSWORD))
    monkeypatch.setattr(web, "create_user_command", lambda argv, root: access.create_user_command(
        argv, root, _typed(PASSWORD, PASSWORD)))

    with pytest.raises(SystemExit) as stop:
        web.main(["create-user", "boss", "--role", "administrator"])

    assert stop.value.code == 0
    assert store.Store(library / "webapp.db").has_administrator()


def test_main_will_not_start_with_accounts_on_and_nobody_to_sign_in_as(monkeypatch, library, capsys):
    monkeypatch.setenv("RAG_LIBRARY", str(library))
    monkeypatch.setenv("RAG_ACCOUNTS", "1")

    with pytest.raises(SystemExit) as stop:
        web.main([])

    assert stop.value.code == 1
    assert "create-user" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["true", "yes", "2", "on"])
def test_an_unclear_accounts_setting_is_an_error_not_silently_off(monkeypatch, capsys, value):
    monkeypatch.setenv("RAG_ACCOUNTS", value)

    with pytest.raises(SystemExit) as stop:
        web.main([])

    assert stop.value.code == 1
    assert "RAG_ACCOUNTS" in capsys.readouterr().err


def test_main_starts_with_accounts_on_once_an_administrator_exists(monkeypatch, library):
    monkeypatch.setenv("RAG_LIBRARY", str(library))
    monkeypatch.setenv("RAG_ACCOUNTS", "1")
    access.create_user_command(["boss", "--role", "administrator"], library, _typed(PASSWORD, PASSWORD))
    served = {}
    uvicorn = pytest.importorskip("uvicorn")
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: served.update(app=app, **kw))

    web.main([])

    assert served["host"] == "127.0.0.1"
    client = TestClient(served["app"], base_url="http://localhost")
    assert client.get("/api/me").json()["accounts"] is True
