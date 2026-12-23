"""Signed links that open a course from another site (Moodle).

Same setup as test_accounts.py: a temporary library, a fake Ollama, stub stages.
"""
import hashlib
import hmac
import time
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from test_accounts import CHEAP, PASSWORD, make_course  # noqa: E402
from test_web import MP4, _FakeOllama, _stages, settings  # noqa: E402,F401

from rag_assistant import launch as launch_module  # noqa: E402
from rag_assistant import web  # noqa: E402
from rag_assistant.launch import LaunchSettings, make_query  # noqa: E402

@pytest.fixture
def library(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    return root


SECRET = "s" * 40
PUBLIC = "https://rag.example.edu"
MOODLE = "https://moodle.example.edu"


def site(library, tmp_path, embed=(MOODLE,), public=PUBLIC, secret=SECRET, old_secrets=()):
    settings_ = LaunchSettings(secret, public, embed, old_secrets)
    app = web.create_app(library, session_factory=_FakeOllama, scripts=_stages(tmp_path),
                         accounts=True, scrypt_n=CHEAP, launch=settings_)
    app.state.access.make_user("teacher", PASSWORD, "administrator")
    return app


def client(app, host="rag.example.edu"):
    # Secure cookies are only sent back over https, as in a browser.
    scheme = "http" if host.startswith(("localhost", "127.0.0.1")) else "https"
    return TestClient(app, base_url=f"{scheme}://{host}")


def teacher_client(app, host="rag.example.edu"):
    teacher = client(app, host)
    reply = teacher.post("/api/login", json={"username": "teacher", "password": PASSWORD})
    teacher.headers["X-CSRF-Token"] = reply.json()["csrf_token"]
    return teacher


def link_path(app, course, **options):
    url = teacher_client(app).get(f"/api/courses/{course}/launch-link", params=options).json()["url"]
    parts = urlsplit(url)
    return parts.path + "?" + parts.query


# -- the link -----------------------------------------------------------------

def test_following_a_link_signs_in_to_that_course_only(library, tmp_path):
    app = site(library, tmp_path)
    teacher = teacher_client(app)
    first, second = make_course(teacher, "First"), make_course(teacher, "Second")
    visitor = client(app, "rag.example.edu")

    reply = visitor.get(link_path(app, first), follow_redirects=False)

    assert reply.status_code == 303
    assert reply.headers["location"] == f"/?course={first}"
    assert "samesite=strict" in reply.headers["set-cookie"].lower()
    me = visitor.get("/api/me").json()
    assert me["user"]["username"] == f"moodle-course-{first}" and me["user"]["role"] == "student"
    assert [c["id"] for c in visitor.get("/api/courses").json()] == [first]
    assert visitor.get(f"/api/courses/{first}/status").status_code == 200
    assert visitor.get(f"/api/courses/{second}/status").status_code == 404
    assert visitor.get("/api/status").status_code == 404


def test_a_launch_visitor_can_read_but_not_manage(library, tmp_path):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app), "Biology")
    visitor = client(app)
    visitor.get(link_path(app, course))
    visitor.headers["X-CSRF-Token"] = visitor.get("/api/me").json()["csrf_token"]

    assert visitor.post(f"/api/courses/{course}/process").status_code == 403
    assert visitor.post(f"/api/courses/{course}/videos", params={"name": "a.mp4"}, content=MP4).status_code == 403
    assert visitor.put(f"/api/courses/{course}/language", json={"language": "hi"}).status_code == 403
    assert visitor.get("/api/users").status_code == 403
    assert visitor.get(f"/api/courses/{course}/launch-link").status_code == 403


def test_a_launch_account_cannot_be_signed_into_with_a_password(library, tmp_path):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app))
    client(app).get(link_path(app, course))

    for password in ("", "launch-only", PASSWORD, "x" * 20):
        reply = client(app).post("/api/login", json={"username": f"moodle-course-{course}", "password": password})
        assert reply.status_code == 401


def test_a_person_cannot_be_given_a_launch_account_name(library, tmp_path):
    app = site(library, tmp_path)

    with pytest.raises(ValueError, match="reserved"):
        app.state.access.make_user("Moodle-Course-7", PASSWORD, "student")


def test_a_manual_account_with_the_launch_name_is_not_taken_over(library, tmp_path):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app))
    app.state.access.store.create_user(f"moodle-course-{course}", "scrypt$real$hash", "student")

    reply = client(app).get(link_path(app, course), follow_redirects=False)

    assert reply.status_code == 409
    assert client(app).get("/api/me").json()["user"] is None


def test_the_same_link_works_again(library, tmp_path):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app))
    path = link_path(app, course)

    assert client(app).get(path, follow_redirects=False).status_code == 303
    assert client(app).get(path, follow_redirects=False).status_code == 303
    assert len([u for u in app.state.access.store.users() if u["username"].startswith("moodle-")]) == 1


# -- links that must not work -------------------------------------------------

def _query(course, days=30, embed=False, now=None):
    return "/api/launch?" + make_query(SECRET, course, days, embed, now)


def test_an_expired_link_is_refused(library, tmp_path):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app))

    reply = client(app).get(_query(course, 1, now=time.time() - 2 * 86400))

    assert reply.status_code == 403 and "expired" in reply.json()["detail"]


@pytest.mark.parametrize("change", [
    lambda q: q.replace("course=", "course=9"),
    lambda q: q.replace("embed=0", "embed=1"),
    lambda q: q[:-1] + ("0" if q[-1] != "0" else "1"),
    lambda q: q.split("&sig=")[0],
    lambda q: q.split("&sig=")[0] + "&sig=",
])
def test_a_link_that_was_altered_is_refused(library, tmp_path, change):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app))
    path = change(link_path(app, course))

    assert client(app).get(path).status_code == 403
    assert client(app).get("/api/me").json()["user"] is None


def test_a_link_signed_with_another_secret_is_refused(library, tmp_path):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app))
    forged = "/api/launch?" + make_query("x" * 40, course, 30)

    assert client(app).get(forged).status_code == 403


def test_a_link_to_a_course_that_does_not_exist_is_refused(library, tmp_path):
    app = site(library, tmp_path)

    assert client(app).get(_query(99)).status_code == 404


def test_a_link_cannot_last_longer_than_a_year(library, tmp_path):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app))
    teacher = teacher_client(app)

    assert teacher.get(f"/api/courses/{course}/launch-link", params={"days": 366}).status_code == 422
    assert teacher.get(f"/api/courses/{course}/launch-link", params={"days": 0}).status_code == 422
    assert teacher.get("/api/courses/99/launch-link").status_code == 404


def test_launch_routes_do_not_exist_unless_switched_on(library, tmp_path):
    app = web.create_app(library, session_factory=_FakeOllama, scripts=_stages(tmp_path),
                         accounts=True, scrypt_n=CHEAP)
    visitor = TestClient(app, base_url="http://localhost")

    assert visitor.get(_query(1)).status_code == 404


# -- embedding ----------------------------------------------------------------

def test_the_page_cannot_be_framed_by_anyone_without_embedding(library, tmp_path):
    app = site(library, tmp_path, embed=())

    headers = client(app).get("/").headers

    assert headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in headers["content-security-policy"]


def test_the_page_can_be_framed_only_by_the_named_site(library, tmp_path):
    app = site(library, tmp_path)

    headers = client(app).get("/").headers

    assert "x-frame-options" not in headers
    assert f"frame-ancestors {MOODLE}" in headers["content-security-policy"]


def test_an_embed_link_sets_a_cookie_that_works_inside_a_frame(library, tmp_path):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app))

    reply = client(app).get(link_path(app, course, embed="true"), follow_redirects=False)

    cookie = reply.headers["set-cookie"]
    for part in ("HttpOnly", "Secure", "SameSite=None", "Partitioned"):
        assert part in cookie


def test_an_embed_link_cannot_be_made_while_embedding_is_off(library, tmp_path):
    app = site(library, tmp_path, embed=())
    course = make_course(teacher_client(app))

    assert teacher_client(app).get(f"/api/courses/{course}/launch-link", params={"embed": "true"}).status_code == 409
    assert client(app).get(_query(course, embed=True)).status_code == 403


def test_the_public_host_is_answered_and_others_are_not(library, tmp_path):
    app = site(library, tmp_path)

    assert client(app, "rag.example.edu").get("/").status_code == 200
    assert client(app, "localhost").get("/").status_code == 200
    assert client(app, "evil.example.com").get("/").status_code == 400


def test_without_launch_only_the_loopback_host_is_answered(library, tmp_path):
    app = web.create_app(library, session_factory=_FakeOllama, scripts=_stages(tmp_path))

    assert client(app, "rag.example.edu").get("/").status_code == 400


# -- the settings -------------------------------------------------------------

@pytest.mark.parametrize("secret,public,origins", [
    ("short", PUBLIC, ()),
    (SECRET, "http://rag.example.edu", ()),
    (SECRET, "rag.example.edu", ()),
    (SECRET, "https://rag.example.edu/path", ()),
    (SECRET, PUBLIC, ("https://moodle.example.edu/x",)),
    (SECRET, PUBLIC, ("*",)),
    (SECRET, PUBLIC, ("https://a.com; script-src *",)),
])
def test_unsafe_settings_are_refused(secret, public, origins):
    with pytest.raises(ValueError):
        LaunchSettings(secret, public, origins)


def test_plain_http_is_allowed_on_localhost_only():
    assert LaunchSettings(SECRET, "http://localhost:8000").host == "localhost"
    assert LaunchSettings(SECRET, "http://127.0.0.1:8000").host == "127.0.0.1"


# -- replacing the secret ------------------------------------------------------

NEW_SECRET = "n" * 40


def _without_key(path):
    """The link as it was made before links named their key."""
    before, _, after = path.partition("&key=")
    return before + "&" + after.partition("&")[2]


@pytest.mark.parametrize("made", [lambda path: path, _without_key])
def test_a_link_outlives_its_secret_only_while_that_is_listed_as_old(library, tmp_path, made):
    course = make_course(teacher_client(site(library, tmp_path)))
    path = made(_query(course))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()

    listed = web.create_app(library, session_factory=_FakeOllama, scripts=_stages(tmp_path / "a"), accounts=True,
                            scrypt_n=CHEAP, launch=LaunchSettings(NEW_SECRET, PUBLIC, (), ["o" * 40, SECRET]))
    dropped = web.create_app(library, session_factory=_FakeOllama, scripts=_stages(tmp_path / "b"), accounts=True,
                             scrypt_n=CHEAP, launch=LaunchSettings(NEW_SECRET, PUBLIC, (), ["o" * 40]))

    assert client(listed).get(path, follow_redirects=False).status_code == 303
    assert client(dropped).get(path, follow_redirects=False).status_code == 403


def test_a_link_made_before_key_ids_still_works(library, tmp_path):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app))
    # As the previous version signed and wrote it.
    expires = int(time.time()) + 86400
    message = f"rag-launch-v1|{course}|{expires}|0".encode()
    sig = hmac.new(SECRET.encode(), message, hashlib.sha256).hexdigest()

    reply = client(app).get(f"/api/launch?course={course}&expires={expires}&embed=0&sig={sig}",
                            follow_redirects=False)

    assert reply.status_code == 303


def test_new_links_are_signed_with_the_current_secret_only(library, tmp_path):
    app = site(library, tmp_path, secret=NEW_SECRET, old_secrets=[SECRET])
    course = make_course(teacher_client(app))

    key = parse_qs(urlsplit(link_path(app, course)).query)["key"]

    assert key == [launch_module.key_id(NEW_SECRET)]


@pytest.mark.parametrize("key", [launch_module.key_id("o" * 40), "unknown", "%C3%A9"])
def test_a_link_that_names_another_key_is_refused(library, tmp_path, key):
    app = site(library, tmp_path, old_secrets=["o" * 40])
    course = make_course(teacher_client(app))
    path = _query(course).replace(launch_module.key_id(SECRET), key)

    assert client(app).get(path).status_code == 403


def test_old_secrets_come_from_the_environment_and_must_be_long(monkeypatch):
    monkeypatch.setenv("RAG_LAUNCH_SECRET", NEW_SECRET)
    monkeypatch.delenv("RAG_PUBLIC_URL", raising=False)
    monkeypatch.setenv("RAG_LAUNCH_OLD_SECRETS", f"{SECRET}, {'o' * 40}")
    assert web.launch_settings_from_environment("8000").old_secrets == (SECRET, "o" * 40)

    monkeypatch.setenv("RAG_LAUNCH_OLD_SECRETS", "short")
    with pytest.raises(ValueError, match="RAG_LAUNCH_OLD_SECRETS"):
        web.launch_settings_from_environment("8000")


# -- the command and the environment -----------------------------------------

def test_the_command_prints_a_link_that_works(library, tmp_path, monkeypatch, capsys):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app))
    monkeypatch.setenv("RAG_LAUNCH_SECRET", SECRET)
    monkeypatch.setenv("RAG_PUBLIC_URL", PUBLIC)

    code = web.launch_link_command([str(course), "--days", "7"], library)

    url = capsys.readouterr().out.strip()
    assert code == 0 and url.startswith(PUBLIC + "/api/launch?")
    query = parse_qs(urlsplit(url).query)
    assert float(query["expires"][0]) - time.time() < 7 * 86400 + 5
    assert client(app).get(urlsplit(url).path + "?" + urlsplit(url).query, follow_redirects=False).status_code == 303


@pytest.mark.parametrize("args,env,message", [
    (["1"], {}, "RAG_LAUNCH_SECRET"),
    (["1", "--embed"], {"RAG_LAUNCH_SECRET": SECRET}, "RAG_EMBED_ORIGINS"),
    (["99"], {"RAG_LAUNCH_SECRET": SECRET}, "no such course"),
    (["1", "--days", "0"], {"RAG_LAUNCH_SECRET": SECRET}, "1 to 365"),
    (["1"], {"RAG_LAUNCH_SECRET": "short"}, "at least"),
])
def test_the_command_says_what_is_wrong(library, monkeypatch, capsys, args, env, message):
    web.Store(library / web.DB_NAME)
    for name in ("RAG_LAUNCH_SECRET", "RAG_PUBLIC_URL", "RAG_EMBED_ORIGINS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert web.launch_link_command(args, library) == 1
    assert message in capsys.readouterr().err


def test_launch_links_need_accounts(library, monkeypatch, capsys):
    monkeypatch.setenv("RAG_LIBRARY", str(library))
    monkeypatch.setenv("RAG_LAUNCH_SECRET", SECRET)
    monkeypatch.delenv("RAG_ACCOUNTS", raising=False)

    with pytest.raises(SystemExit) as stop:
        web.main([])

    assert stop.value.code == 1
    assert "RAG_ACCOUNTS=1" in capsys.readouterr().err


def test_a_weak_secret_stops_the_app_starting(library, monkeypatch, capsys):
    monkeypatch.setenv("RAG_LIBRARY", str(library))
    monkeypatch.setenv("RAG_LAUNCH_SECRET", "short")

    with pytest.raises(SystemExit) as stop:
        web.main([])

    assert stop.value.code == 1
    assert "at least" in capsys.readouterr().err


def test_the_module_keeps_its_secret_out_of_links(library, tmp_path):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app))

    assert SECRET not in link_path(app, course)
    assert launch_module.sign(SECRET, course, 1, False) != launch_module.sign(SECRET, course, 1, True)


# -- found in review ----------------------------------------------------------

def test_cookies_are_secure_when_the_public_address_is_https(library, tmp_path):
    app = site(library, tmp_path)
    course = make_course(teacher_client(app))

    launch = client(app).get(link_path(app, course), follow_redirects=False).headers["set-cookie"]
    login = client(app).post("/api/login", json={"username": "teacher", "password": PASSWORD}).headers["set-cookie"]

    assert "Secure" in launch and "Secure" in login


def test_cookies_work_over_plain_http_on_localhost(library, tmp_path):
    app = site(library, tmp_path, public="http://localhost:8000", embed=())
    course = make_course(teacher_client(app, "localhost:8000"))
    path = teacher_client(app, "localhost:8000").get(f"/api/courses/{course}/launch-link").json()["url"]

    reply = client(app, "localhost:8000").get(urlsplit(path).path + "?" + urlsplit(path).query, follow_redirects=False)

    assert "secure" not in reply.headers["set-cookie"].lower()


def test_a_link_does_not_replace_a_real_accounts_session(library, tmp_path):
    app = site(library, tmp_path)
    teacher = teacher_client(app)
    course = make_course(teacher, "Biology")

    reply = teacher.get(link_path(app, course), follow_redirects=False)

    assert reply.status_code == 409 and "teacher" in reply.json()["detail"]
    assert teacher.get("/api/me").json()["user"]["username"] == "teacher"


def test_removing_the_launch_account_from_a_course_stays_removed(library, tmp_path):
    app = site(library, tmp_path)
    teacher = teacher_client(app)
    course = make_course(teacher, "Biology")
    path = link_path(app, course)
    visitor = client(app)
    visitor.get(path)
    launch_user = visitor.get("/api/me").json()["user"]["id"]

    app.state.access.store.unenroll(course, launch_user)

    assert visitor.get(f"/api/courses/{course}/status").status_code == 404
    client(app).get(path)
    assert visitor.get(f"/api/courses/{course}/status").status_code == 404


def test_writes_work_behind_a_proxy_that_rewrites_the_host(library, tmp_path):
    app = site(library, tmp_path)
    proxied = client(app, "127.0.0.1:8000")

    reply = proxied.post("/api/login", json={"username": "teacher", "password": PASSWORD},
                         headers={"Origin": PUBLIC})

    assert reply.status_code == 200
    assert proxied.post("/api/login", json={"username": "teacher", "password": PASSWORD},
                        headers={"Origin": "https://evil.example.com"}).status_code == 403
