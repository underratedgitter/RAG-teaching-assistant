"""Teachers who manage only the courses they are assigned to.

Same setup as test_accounts.py. "boss" is an administrator; "ann" teaches
Algebra, where "sam" is a student; "ben" teaches Biology, where "sue" is.
Nobody but the boss may open the default course.
"""
import asyncio
import json
import re
import sqlite3
import threading

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.routing import iter_route_contexts  # noqa: E402
from test_accounts import CHEAP, PASSWORD, Site, _typed, enrol, make_course  # noqa: E402
from test_web import MP4, _FakeOllama, _stages, _write_index, settings  # noqa: E402,F401

from rag_assistant import access, answer, rerank, web  # noqa: E402
from rag_assistant.launch import LaunchSettings  # noqa: E402
from rag_assistant.store import DB_NAME, LastAdministrator, Store  # noqa: E402

NO_COURSE = (404, {"detail": "That course is not available."})
MISSING = 99        # no such course, and no such person


class School(Site):
    """The people and courses above, with Moodle links switched on."""

    def __init__(self, library, tmp_path):
        self.library = library
        self.app = web.create_app(
            library, session_factory=_FakeOllama, scripts=_stages(tmp_path), accounts=True, scrypt_n=CHEAP,
            launch=LaunchSettings("s" * 40, "http://localhost"))
        self.ids = {name: self.user(name, role) for name, role in (
            ("boss", "administrator"), ("ann", "teacher"), ("ben", "teacher"),
            ("sam", "student"), ("sue", "student"))}
        self.boss = self.sign_in("boss")
        self.algebra, self.biology = make_course(self.boss, "Algebra"), make_course(self.boss, "Biology")
        for course, teacher, student in ((self.algebra, "ann", "sam"), (self.biology, "ben", "sue")):
            self._fill(library / "courses" / str(course))
            self.assign(course, teacher)
            enrol(self.boss, course, self.ids[student])

    @staticmethod
    def _fill(folder):
        """One lecture that is indexed and can be played."""
        for name in ("videos", "audios"):
            (folder / name).mkdir(parents=True)
        (folder / "videos" / "intro.mp4").write_bytes(MP4)
        (folder / "audios" / "1_intro.mp4.mp3").write_bytes(b"x")
        _write_index(folder)

    def assign(self, course, name):
        assert self.boss.put(f"/api/courses/{course}/teachers/{self.ids[name]}").status_code == 200

    def unassign(self, course, name):
        assert self.boss.delete(f"/api/courses/{course}/teachers/{self.ids[name]}").status_code == 200

    def set_role(self, name, role):
        return self.boss.put(f"/api/users/{self.ids[name]}/role", json={"role": role})


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    return root


@pytest.fixture
def school(library, tmp_path):
    return School(library, tmp_path)


@pytest.fixture
def ann(school):
    return school.sign_in("ann")


def course_ids(client):
    return [course["id"] for course in client.get("/api/courses").json()]


def names(reply):
    assert reply.status_code == 200, reply.text
    return [person["username"] for person in reply.json()]


# ── every course route ──────────────────────────────────────────────────────

# The routes that belong to no course. Any other route counts as a course route
# and must refuse a teacher of another course, so a new route fails the walk
# until it either has the check or is added here on purpose.
NOT_COURSE_ROUTES = {
    ("GET", "/"), ("GET", "/api/me"), ("POST", "/api/me/password"), ("POST", "/api/login"),
    ("POST", "/api/logout"), ("GET", "/api/launch"), ("GET", "/api/courses"), ("POST", "/api/courses"),
    ("GET", "/api/users"), ("POST", "/api/users"), ("DELETE", "/api/users/{user_id}"),
    ("PUT", "/api/users/{user_id}/role"), ("POST", "/api/users/import"), ("POST", "/api/users/import/preview"),
}


def course_routes(app):
    routes = []
    for route in iter_route_contexts(app.routes):
        if route.path == "/static":     # the page's own files
            continue
        assert route.methods, f"{route.path} is of a kind this walk does not know"
        routes += [(method, route.path) for method in sorted(route.methods)]
    assert NOT_COURSE_ROUTES <= set(routes)
    return [route for route in routes if route not in NOT_COURSE_ROUTES]


def answers(client, routes, course, person):
    """What each route answers for `course`; routes without a course id are the default course's."""
    values = {"course_id": course, "user_id": person, "number": 1}
    replies = {}
    for method, path in routes:
        url = re.sub(r"\{(\w+)(?::\w+)?\}", lambda match: str(values[match[1]]), path)
        reply = client.request(method, url)
        is_json = reply.headers.get("content-type") == "application/json"
        replies[method, path] = (reply.status_code, reply.json() if is_json else reply.content)
    return replies


def test_every_course_route_hides_the_course_from_a_teacher_of_another(school, ann):
    routes = course_routes(school.app)
    assert len(routes) >= 18

    others = answers(ann, routes, school.biology, school.ids["sue"])

    assert others == dict.fromkeys(routes, NO_COURSE)
    assert others == answers(ann, routes, MISSING, school.ids["sue"])


def test_the_walk_catches_a_route_added_without_the_check(school, ann):
    @school.app.get("/api/courses/{course_id:int}/report")
    def report(course_id: int):
        return {"course": course_id}

    routes = course_routes(school.app)
    found = answers(ann, routes, school.biology, school.ids["sue"])

    assert [route for route, answer in found.items() if answer != NO_COURSE] == [
        ("GET", "/api/courses/{course_id:int}/report")]


def test_the_same_routes_do_answer_the_courses_own_teacher(school):
    routes = [route for route in course_routes(school.app) if "{course_id" in route[1]]

    found = answers(school.sign_in("ben"), routes, school.biology, school.ids["sue"])

    assert NO_COURSE not in found.values()
    assert {route[1].rsplit("}", 1)[0] for route, answer in found.items() if answer[0] == 403} == {
        "/api/courses/{course_id:int", "/api/courses/{course_id:int}/teachers/{user_id"}
    assert all("/teachers" in route[1] for route, answer in found.items() if answer[0] == 403)


# ── what a teacher can do ───────────────────────────────────────────────────

def test_a_teacher_manages_their_own_course(school, ann):
    course = f"/api/courses/{school.algebra}"

    assert course_ids(ann) == [school.algebra]
    assert [v["name"] for v in ann.get(course + "/status").json()["videos"]] == ["intro.mp4"]
    assert ann.get(course + "/videos/1").content == MP4
    assert ann.post(course + "/ask", json={"question": "what?"}).status_code == 200
    assert ann.post(course + "/videos", params={"name": "b.mp4"}, content=MP4).status_code == 201
    assert ann.put(course + "/language", json={"language": "hi"}).status_code == 200
    assert f"course={school.algebra}&" in ann.get(course + "/launch-link").json()["url"]
    assert ann.post(course + "/process").status_code == 202


def test_an_administrator_manages_every_course(school):
    assert course_ids(school.boss) == [1, school.algebra, school.biology]
    assert school.boss.get(f"/api/courses/{school.biology}/status").status_code == 200
    assert names(school.boss.get("/api/users")) == ["ann", "ben", "boss", "sam", "sue"]


def test_a_teacher_may_have_several_courses_and_a_course_several_teachers(school, ann):
    school.assign(school.biology, "ann")

    assert course_ids(ann) == [school.algebra, school.biology]
    assert names(school.boss.get(f"/api/courses/{school.biology}/teachers")) == ["ann", "ben"]


@pytest.mark.parametrize("method,path,body", [
    ("POST", "/api/courses", {"title": "Mine"}),
    ("POST", "/api/users", {"username": "new.one", "password": PASSWORD, "role": "student"}),
    ("POST", "/api/users", {"username": "new.one", "password": PASSWORD, "role": "administrator"}),
    ("DELETE", "/api/users/{sam}", None),
    ("DELETE", "/api/users/{boss}", None),
    ("PUT", "/api/users/{ann}/role", {"role": "administrator"}),
    ("PUT", "/api/users/{sam}/role", {"role": "teacher"}),
    ("PUT", "/api/users/{boss}/role", {"role": "student"}),
    ("GET", "/api/courses/{algebra}/teachers", None),
    ("PUT", "/api/courses/{algebra}/teachers/{ben}", None),
    ("DELETE", "/api/courses/{algebra}/teachers/{ann}", None),
])
@pytest.mark.parametrize("name", ["ann", "sam"])
def test_only_an_administrator_manages_accounts_courses_and_teachers(school, name, method, path, body):
    before = school.boss.get("/api/users").json()

    reply = school.sign_in(name).request(method, path.format(algebra=school.algebra, **school.ids), json=body)

    assert reply.status_code == 403
    assert school.boss.get("/api/users").json() == before
    assert names(school.boss.get(f"/api/courses/{school.algebra}/teachers")) == ["ann"]


# ── students ────────────────────────────────────────────────────────────────

def test_a_teacher_sees_only_the_students_of_their_courses(school, ann):
    assert names(ann.get("/api/users")) == ["sam"]
    assert names(ann.get(f"/api/courses/{school.algebra}/students")) == ["sam"]
    school.assign(school.biology, "ann")
    assert names(ann.get("/api/users")) == ["sam", "sue"]


def test_a_teacher_cannot_find_other_people_by_trying_ids(school, ann):
    students = f"/api/courses/{school.algebra}/students"

    for method in ("PUT", "DELETE"):
        found = {(reply.status_code, reply.text) for reply in (
            ann.request(method, f"{students}/{person}")
            for person in (school.ids["sue"], school.ids["ben"], school.ids["boss"], MISSING))}
        assert found == {(404, '{"detail":"There is no such student."}')}
    assert names(ann.get(students)) == ["sam"]


def test_a_teacher_enrolls_an_existing_student_by_username_and_can_undo_it(school, ann):
    students = f"/api/courses/{school.algebra}/students"

    assert ann.post(students, json={"username": " SUE "}).status_code == 200

    assert names(ann.get(students)) == ["sam", "sue"]
    assert course_ids(school.sign_in("sue")) == [school.algebra, school.biology]
    assert ann.delete(f"{students}/{school.ids['sue']}").status_code == 200
    assert names(ann.get(students)) == ["sam"]
    assert course_ids(school.sign_in("sue")) == [school.biology]


@pytest.mark.parametrize("username", ["nobody", "ben", "boss", "ann", ""])
def test_only_a_student_can_be_enrolled_by_username(school, ann, username):
    reply = ann.post(f"/api/courses/{school.algebra}/students", json={"username": username})

    assert (reply.status_code, reply.json()) == (404, {"detail": "There is no such student."})


def follow_link(school, course):
    link = school.boss.get(f"/api/courses/{course}/launch-link").json()["url"]
    assert school.client().get(link, follow_redirects=False).status_code == 303
    return f"moodle-course-{course}"


def test_a_launch_account_goes_only_into_its_own_course(school, ann):
    biology, algebra = follow_link(school, school.biology), follow_link(school, school.algebra)
    students = f"/api/courses/{school.algebra}/students"
    own = next(person for person in ann.get(students).json() if person["username"] == algebra)

    assert ann.post(students, json={"username": biology}).status_code == 404
    assert ann.delete(f"{students}/{own['id']}").status_code == 200
    assert ann.post(students, json={"username": algebra}).status_code == 200


# ── changes that apply at once ──────────────────────────────────────────────

def test_removing_a_teacher_applies_to_their_open_session(school, ann):
    routes = course_routes(school.app)
    assert ann.get(f"/api/courses/{school.algebra}/status").status_code == 200

    school.unassign(school.algebra, "ann")

    assert answers(ann, routes, school.algebra, school.ids["sam"]) == dict.fromkeys(routes, NO_COURSE)
    assert course_ids(ann) == [] and names(ann.get("/api/users")) == []


def test_an_upload_under_way_is_dropped_when_its_teacher_is_removed(school, ann):
    async def body():
        yield MP4
        await asyncio.to_thread(school.unassign, school.algebra, "ann")
        yield MP4

    async def upload():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=school.app), base_url="http://localhost",
                                     cookies=dict(ann.cookies), headers=ann.headers) as client:
            return await client.post(f"/api/courses/{school.algebra}/videos", params={"name": "late.mp4"},
                                     content=body())

    reply = asyncio.run(upload())

    assert (reply.status_code, reply.json()) == NO_COURSE
    folder = school.library / "courses" / str(school.algebra) / "videos"
    assert [path.name for path in folder.iterdir()] == ["intro.mp4"]


def test_a_new_role_applies_to_open_sessions_and_starts_with_no_courses(school, ann):
    assert school.set_role("ann", "student").json()["role"] == "student"

    assert ann.get("/api/users").status_code == 403
    assert course_ids(ann) == []
    school.set_role("ann", "teacher")
    assert course_ids(ann) == []
    school.set_role("ann", "administrator")
    assert course_ids(ann) == [1, school.algebra, school.biology]


def test_a_student_made_a_teacher_leaves_their_courses(school):
    sam = school.sign_in("sam")

    school.set_role("sam", "teacher")

    assert sam.get(f"/api/courses/{school.algebra}/status").status_code == 404
    assert names(school.boss.get(f"/api/courses/{school.algebra}/students")) == []


def test_giving_someone_the_role_they_have_changes_nothing(school, ann):
    assert school.set_role("ann", "teacher").status_code == 200

    assert course_ids(ann) == [school.algebra]


def test_deleting_a_teacher_ends_their_session_and_assignments(school, ann):
    assert school.boss.delete(f"/api/users/{school.ids['ann']}").status_code == 200

    assert ann.get("/api/courses").status_code == 401
    assert names(school.boss.get(f"/api/courses/{school.algebra}/teachers")) == []


# ── roles that cannot be given or taken ─────────────────────────────────────

def test_nobody_changes_their_own_role(school):
    assert school.set_role("boss", "teacher").status_code == 409
    assert school.set_role("boss", "administrator").status_code == 409
    assert school.boss.get("/api/me").json()["user"]["role"] == "administrator"


def test_a_role_change_needs_a_real_person_and_a_real_role(school):
    assert school.boss.put(f"/api/users/{MISSING}/role", json={"role": "teacher"}).status_code == 404
    assert school.boss.put("/api/users/" + "9" * 30 + "/role", json={"role": "teacher"}).status_code == 404
    assert school.set_role("ann", "instructor").status_code == 422


def test_the_shared_account_of_a_launch_link_stays_a_student(school):
    name = follow_link(school, school.algebra)
    school.ids[name] = next(u["id"] for u in school.boss.get("/api/users").json() if u["username"] == name)

    assert school.set_role(name, "administrator").status_code == 409


def test_only_a_teacher_can_be_assigned_to_a_course(school):
    for person in (school.ids["sam"], school.ids["boss"], MISSING):
        assert school.boss.put(f"/api/courses/{school.algebra}/teachers/{person}").status_code == 404
    assert school.boss.put(f"/api/courses/{MISSING}/teachers/{school.ids['ann']}").status_code == 404


def test_the_last_administrator_stays(library):
    store = Store(library / DB_NAME)
    only = store.create_user("only", "hash", "administrator")

    with pytest.raises(LastAdministrator):
        store.delete_user(only)
    with pytest.raises(LastAdministrator):
        store.set_role(only, "teacher")
    assert store.has_administrator()


@pytest.mark.parametrize("method,path,body", [
    ("DELETE", "/api/users/{}", None), ("PUT", "/api/users/{}/role", {"role": "student"})])
def test_two_administrators_cannot_remove_each_other_at_the_same_moment(school, method, path, body):
    for number in range(8):
        name = f"second{number}"
        school.ids[name] = school.user(name, "administrator")
        pair = [(school.sign_in("boss"), school.ids[name]), (school.sign_in(name), school.ids["boss"])]
        ready = threading.Barrier(2)

        def remove(client, other, ready=ready):
            ready.wait()
            client.request(method, path.format(other), json=body)

        threads = [threading.Thread(target=remove, args=each) for each in pair]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        store = Store(school.library / DB_NAME)
        left = [u for u in store.users() if u["role"] == "administrator"]
        assert len(left) == 1
        if left[0]["username"] != "boss":       # put the boss back for the next round
            store.delete_user(school.ids["boss"])
            school.ids["boss"] = school.user("boss", "administrator")
            store.delete_user(school.ids[name])


# ── the command line, and accounts off ──────────────────────────────────────

def test_create_user_makes_a_teacher_with_no_courses_yet(library, tmp_path, capsys):
    assert access.create_user_command(["ann", "--role", "teacher"], library, _typed(PASSWORD, PASSWORD)) == 0

    assert "Created the teacher ann" in capsys.readouterr().out
    site = Site(library, tmp_path)
    assert course_ids(site.sign_in("ann")) == []


def test_create_user_explains_what_became_of_the_instructor_role(library, capsys):
    assert access.create_user_command(["ann", "--role", "instructor"], library, _typed()) == 2

    message = capsys.readouterr().err
    assert "administrator|teacher|student" in message and "instructor role is now two" in message


def test_a_teacher_is_not_enough_to_start_with_accounts_on(library, monkeypatch, capsys):
    access.create_user_command(["ann", "--role", "teacher"], library, _typed(PASSWORD, PASSWORD))
    monkeypatch.setenv("RAG_LIBRARY", str(library))
    monkeypatch.setenv("RAG_ACCOUNTS", "1")

    with pytest.raises(SystemExit) as stop:
        web.main([])

    assert stop.value.code == 1
    assert "--role administrator" in capsys.readouterr().err


@pytest.mark.parametrize("method,path", [
    ("GET", "/api/courses/1/teachers"), ("PUT", "/api/courses/1/teachers/1"),
    ("POST", "/api/courses/1/students"), ("PUT", "/api/users/1/role"),
])
def test_with_accounts_off_the_new_routes_do_not_exist(library, tmp_path, method, path):
    reply = Site(library, tmp_path, accounts=False).client().request(method, path)

    assert (reply.status_code, reply.json()) == (404, {"detail": "Not Found"})


# ── the shared accounts of Moodle links ─────────────────────────────────────

def test_a_shared_account_is_never_enrolled_in_another_course(school, ann):
    """By number too, by a teacher of both courses and by an administrator."""
    school.assign(school.biology, "ann")
    follow_link(school, school.algebra)
    shared = next(u["id"] for u in school.boss.get("/api/users").json() if u["username"].startswith("moodle"))
    students = f"/api/courses/{school.biology}/students"

    for person in (ann, school.boss):
        assert person.put(f"{students}/{shared}").status_code == 404
        assert person.post(students, json={"username": f"Moodle-Course-{school.algebra}"}).status_code == 404

    assert names(school.boss.get(students)) == ["sue"]


# ── the same work for an unassigned course and a missing one ────────────────

@pytest.fixture
def statements(monkeypatch):
    """What the app asks SQLite, connection by connection, with every number replaced by N."""
    seen, connect = [], sqlite3.connect

    def traced(*args, **kwargs):
        db = connect(*args, **kwargs)
        seen.append("connect")
        db.set_trace_callback(lambda sql: seen.append(re.sub(r"\d+", "N", sql)))
        return db

    monkeypatch.setattr(sqlite3, "connect", traced)
    return seen


def test_an_unassigned_course_costs_the_same_work_as_a_missing_one(school, ann, statements):
    def work(course):
        done = {}
        for route in course_routes(school.app):
            statements.clear()
            answers(ann, [route], course, school.ids["sue"])
            done[route] = list(statements)
        return done

    unassigned = work(school.biology)

    assert unassigned == work(MISSING)
    assert all(unassigned.values())


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
def test_an_unknown_student_costs_the_same_work_as_somebody_elses(school, ann, statements, method):
    def work(person):
        statements.clear()
        assert ann.request(method, f"/api/courses/{school.algebra}/students/{person}").status_code == 404
        return list(statements)

    assert work(school.ids["sue"]) == work(MISSING) == work(school.ids["ben"])


# ── guessing usernames ──────────────────────────────────────────────────────

def test_a_teacher_cannot_go_on_guessing_usernames(school, ann, caplog):
    school.assign(school.biology, "ann")
    courses = [f"/api/courses/{course}/students" for course in (school.algebra, school.biology)]
    for number in range(access.ENROLL_MISSES):
        assert ann.post(courses[number % 2], json={"username": f"guess{number}"}).status_code == 404

    refused = ann.post(courses[0], json={"username": "sue"})

    assert refused.status_code == 429 and int(refused.headers["Retry-After"]) > 0
    assert names(ann.get(courses[0])) == ["sam"]
    assert ann.post(courses[1], json={"username": "guess"}).status_code == 429     # one budget for all courses
    warnings = [record.getMessage() for record in caplog.records if "ann" in record.getMessage()]
    assert len(warnings) == 1 and "guess" not in warnings[0].replace("guessing", "")
    # another teacher and an administrator have not used theirs up
    assert school.sign_in("ben").post(courses[1], json={"username": "sam"}).status_code == 200
    assert school.boss.post(courses[0], json={"username": "sue"}).status_code == 200


def test_enrolling_a_class_of_existing_students_is_not_guessing(library, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(access, "ENROLL_TRIES", 30)
    school = School(library, tmp_path)
    ann, students = school.sign_in("ann"), f"/api/courses/{school.algebra}/students"
    for number in range(30):
        school.user(f"pupil{number}", "student")
        assert ann.post(students, json={"username": f"pupil{number}"}).status_code == 200

    # Every name that exists is told too, so even these have an end, and are logged.
    assert ann.post(students, json={"username": "sue"}).status_code == 429
    assert any("ann" in record.getMessage() for record in caplog.records)


# ── Moodle links end with the teacher ───────────────────────────────────────

def link_to(person, course):
    return person.get(f"/api/courses/{course}/launch-link").json()["url"]


def visit(school, link):
    visitor = school.client()
    return visitor, visitor.get(link, follow_redirects=False).status_code


@pytest.mark.parametrize("leave", ["unassigned", "another role", "deleted"])
def test_a_removed_teacher_cannot_go_on_reading_through_a_link(school, ann, leave):
    link, other = link_to(ann, school.algebra), link_to(school.boss, school.biology)
    visitor, _ = visit(school, link)
    assert visitor.get(f"/api/courses/{school.algebra}/status").status_code == 200

    if leave == "unassigned":
        school.unassign(school.algebra, "ann")
    elif leave == "another role":
        school.set_role("ann", "student")
    else:
        school.boss.delete(f"/api/users/{school.ids['ann']}")

    assert visitor.get(f"/api/courses/{school.algebra}/status").status_code == 401
    assert visit(school, link)[1] == 403
    assert visit(school, other)[1] == 303                                   # another course's link goes on
    visitor, code = visit(school, link_to(school.boss, school.algebra))     # and a new one works
    assert code == 303 and course_ids(visitor) == [school.algebra]


def test_removing_the_shared_account_ends_reading_and_the_links_at_once(school, ann):
    link = link_to(ann, school.algebra)
    visitor, _ = visit(school, link)
    students = f"/api/courses/{school.algebra}/students"
    name = f"moodle-course-{school.algebra}"
    shared = next(person["id"] for person in ann.get(students).json() if person["username"] == name)

    assert ann.delete(f"{students}/{shared}").status_code == 200

    assert visitor.get(f"/api/courses/{school.algebra}/videos/1").status_code == 404
    assert ann.post(students, json={"username": name}).status_code == 200
    # Letting the account back in brings back neither the old links nor who had followed one.
    assert visit(school, link)[1] == 403
    assert visitor.get(f"/api/courses/{school.algebra}/videos/1").status_code == 401
    assert visit(school, link_to(ann, school.algebra))[1] == 303


def test_deleting_the_shared_account_ends_the_links_too(school):
    link = link_to(school.boss, school.algebra)
    visit(school, link)
    shared = next(u["id"] for u in school.boss.get("/api/users").json() if u["username"].startswith("moodle"))

    assert school.boss.delete(f"/api/users/{shared}").status_code == 200

    assert visit(school, link)[1] == 403


def test_giving_a_teacher_a_role_they_have_or_removing_a_student_keeps_the_links(school, ann):
    link = link_to(ann, school.algebra)

    school.set_role("ann", "teacher")
    ann.delete(f"/api/courses/{school.algebra}/students/{school.ids['sam']}")
    school.unassign(school.algebra, "ben")      # does not teach it

    assert visit(school, link)[1] == 303


# ── what search, the reranker and the answer model get to read ──────────────

@pytest.fixture
def read_by_models(school, monkeypatch):
    """Every text a model was given, with reranking on and a chunk context that names its course."""
    texts = []

    class Encoder:
        def rerank(self, question, passages):
            texts.extend(passages)
            return [0.0] * len(passages)

    def post(self, url, json=None, timeout=None):
        texts.append(str(json.get("prompt") or json["input"]))
        return ask_ollama(self, url, json=json, timeout=timeout)

    ask_ollama = _FakeOllama.post
    monkeypatch.setattr(_FakeOllama, "post", post)
    monkeypatch.setattr(answer, "RERANK_MODEL", "small-model")
    monkeypatch.setattr(rerank, "_load", lambda: (Encoder(), None))
    for course, name in ((school.algebra, "algebra"), (school.biology, "biology")):
        path = school.library / "courses" / str(course) / "chunks.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        for chunk in saved["chunks"]:
            chunk.update(text=f"{name} words", context=f"{name} section")
        path.write_text(json.dumps(saved), encoding="utf-8")
    return texts


def ask(client, course):
    return client.post(f"/api/courses/{course}/ask", json={"question": "which words?"})


@pytest.mark.parametrize("name", ["ann", "sam", "a visitor"])
def test_models_read_only_the_course_a_person_may_open(school, read_by_models, name):
    if name == "a visitor":
        link = school.boss.get(f"/api/courses/{school.algebra}/launch-link").json()["url"]
        person = school.client()
        person.get(link, follow_redirects=False)
        person.headers["X-CSRF-Token"] = person.get("/api/me").json()["csrf_token"]
    else:
        person = school.sign_in(name)
    assert ask(school.boss, school.biology).status_code == 200      # so the other index is in memory
    assert "biology section\nbiology words" in read_by_models
    read_by_models.clear()

    refused = ask(person, school.biology)

    assert (refused.status_code, refused.json()) == NO_COURSE
    assert read_by_models == []

    assert ask(person, school.algebra).status_code == 200
    assert "algebra section\nalgebra words" in read_by_models
    assert "biology" not in " ".join(read_by_models)


def test_a_removed_teachers_question_reaches_no_model(school, ann, read_by_models):
    assert ask(ann, school.algebra).status_code == 200
    read_by_models.clear()

    school.unassign(school.algebra, "ann")

    assert ask(ann, school.algebra).status_code == 404
    assert read_by_models == []
