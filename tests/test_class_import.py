"""Class imports through the same routes and command an administrator uses."""
# ruff: noqa: F811  (school is an imported pytest fixture)
import csv
import io
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from test_accounts import PASSWORD, _typed, make_course  # noqa: E402
from test_course_teachers import library, school  # noqa: E402,F401

from rag_assistant import passwords, web  # noqa: E402
from rag_assistant.store import DB_NAME  # noqa: E402

IMPORT = "/api/users/import"
PREVIEW = IMPORT + "/preview"
CLASS = b"username,course\nnew.one,Algebra\nnew.two,Biology\nsam,Biology\n"


def test_command(school, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAG_LIBRARY", str(school.library))
    source, target = tmp_path / "class.csv", tmp_path / "first.csv"
    source.write_bytes(CLASS)

    def run(name, expected, *extra, password=PASSWORD):
        monkeypatch.setattr("getpass.getpass", _typed(password))
        with pytest.raises(SystemExit) as stop:
            web.main(["import-class", str(source), "--admin", name, *extra])
        assert stop.value.code == expected
        return capsys.readouterr()

    save = ("--passwords", str(target))
    assert "Only an administrator" in run("ann", 1, *save).err
    assert "Wrong username or password" in run("boss", 1, *save, password="wrong").err
    assert "New accounts: 2" in run("boss", 0).out
    assert not target.exists()
    log = run("boss", 0, *save)
    original = target.read_bytes()
    rows = list(csv.reader(io.StringIO(original.decode("utf-8-sig"))))
    assert len(rows) == 3 and rows[1][1] not in log.out + log.err
    assert "exists" in run("boss", 1, *save).err
    assert target.read_bytes() == original
    assert school.boss.post(PREVIEW, content=CLASS).json()["unchanged_rows"] == 3


def test_excel_preview(school):
    title = "=SUM(1;2)"
    make_course(school.boss, title)
    data = ('\ufeff"username";"course"\r\nNewbie;"=SUM(1;2)"\r\nnewbie;Algebra\r\n'
            'SAM;Biology\r\nsam;Algebra\r\n').encode()
    expected = dict(new_accounts=1, existing_accounts=1, enrollments=3, unchanged_rows=1,
                    problems=[], ignored_columns=[])
    assert school.boss.post(PREVIEW, content=data).json() == expected
    assert school.boss.post(PREVIEW, content=data).json() == expected
    result = school.boss.post(IMPORT, content=data)
    assert result.headers["cache-control"] == "no-store"
    _, row = csv.reader(io.StringIO(result.json()["passwords_csv"]), delimiter=";")
    assert row[0] == "Newbie" and row[2] == "'=SUM(1;2) | Algebra"
    assert school.sign_in("sam").get("/api/me").json()["user"]["username"] == "sam"
    again = school.boss.post(IMPORT, content=data).json()
    assert again["unchanged_rows"] == 4 and again["passwords_csv"] == ""


def test_only_administrators(school):
    for name in ("ann", "sam"):
        client = school.sign_in(name)
        for path in (IMPORT, PREVIEW):
            response = client.post(path, content=CLASS)
            assert response.status_code == 403
            assert response.json() == {"detail": "Only an administrator can do that."}
    assert school.client().post(IMPORT, content=CLASS).status_code == 401
    assert school.boss.get("/static/class-example.csv").text.startswith("username,course")


def test_errors_refuse_every_row(school):
    data = CLASS + (b"NEW.ONE,algebra\nbad name,Unknown\nann,Biology\n"
                    b"moodle-course-1,Algebra\nboss,Algebra\n")
    problems = school.boss.post(PREVIEW, content=data).json()["problems"]
    assert [p["row"] for p in problems] == [5, 6, 6, 7, 8, 9]
    assert school.boss.post(IMPORT, content=data).status_code == 409
    assert school.boss.post(PREVIEW, content=CLASS).json()["enrollments"] == 3


def test_limits(school):
    for data in (b"x" * (1024 * 1024 + 1), b"username,course\n" + b"sam,Algebra\n" * 1001):
        assert school.boss.post(PREVIEW, content=data).status_code == 413
    assert school.boss.post(IMPORT, content=b'username,course\nsam,"oops').status_code == 422


def test_first_sign_in(school, caplog):
    result = school.boss.post(IMPORT, content=CLASS).json()
    _, first, second = csv.reader(io.StringIO(result["passwords_csv"]))
    name, password, _ = first
    assert password != second[1] and password not in caplog.text
    assert password.encode() not in (school.library / DB_NAME).read_bytes()
    student = school.client()
    credentials = {"username": name, "password": password}
    login = student.post("/api/login", json=credentials).json()
    student.headers["X-CSRF-Token"] = login["csrf_token"]
    assert student.get("/api/me").json()["choose_password"]
    assert student.get("/api/courses").status_code == 403
    for new in (password, "short"):
        assert student.post("/api/me/password", json={"current": password, "new": new}).status_code == 422
    assert student.post("/api/me/password", json={"current": password, "new": PASSWORD}).status_code == 200
    assert [c["id"] for c in student.get("/api/courses").json()] == [school.algebra]
    assert school.client().post("/api/login", json=credentials).status_code == 401
    assert not school.sign_in(name).get("/api/me").json()["choose_password"]


def test_concurrent_imports_hash_outside_the_write_lock(school, monkeypatch):
    started = threading.Barrier(3, timeout=10)
    release = threading.Event()
    original = passwords.new_one_time

    def paused():
        started.wait()
        assert release.wait(10)
        return original()

    monkeypatch.setattr(passwords, "new_one_time", paused)
    clients = [school.sign_in("boss") for _ in range(2)]
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(client.post, IMPORT, content=b"username,course\nnew.one,Algebra") for client in clients]
        try:
            started.wait()
            # A login writes a session while both imports are busy.
            school.sign_in("sam")
        finally:
            release.set()
    results = [job.result().json() for job in jobs]
    assert sorted(r["new_accounts"] for r in results) == [0, 1]
    assert sum(bool(r["passwords_csv"]) for r in results) == 1
    assert sum(r["enrollments"] for r in results) == 1


def test_failure_on_second_enrollment_rolls_back_everything(school):
    with sqlite3.connect(school.library / DB_NAME) as db:
        db.execute(f"""CREATE TRIGGER fail_second BEFORE INSERT ON enrollments
                       WHEN NEW.course_id = {school.biology}
                       BEGIN SELECT RAISE(ABORT, 'second enrollment'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="second enrollment"):
        school.boss.post(IMPORT, content=CLASS)
    plan = school.boss.post(PREVIEW, content=CLASS).json()
    assert plan["new_accounts"] == 2 and plan["enrollments"] == 3


def test_row_limit_stops_a_stream_early(school):
    import asyncio

    import httpx

    async def body():
        yield b"username,course\r\n" + b"sam,Algebra\r\n" * 1001
        pytest.fail("read beyond the row limit")

    async def upload():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=school.app),
                                     base_url="http://localhost", cookies=dict(school.boss.cookies),
                                     headers=school.boss.headers) as client:
            return await client.post(PREVIEW, content=body())

    assert asyncio.run(upload()).status_code == 413


def test_whole_class_and_formula_titles(school):
    titles = [prefix + "Math, A" for prefix in "=+-@"]
    for title in titles:
        make_course(school.boss, title)
    data = "username,course\n" + "".join(f'pupil{i},"{titles[i % 4]}"\n' for i in range(200))
    result = school.boss.post(IMPORT, content=data.encode()).json()
    assert result["new_accounts"] == result["enrollments"] == 200
    rows = list(csv.reader(io.StringIO(result["passwords_csv"])))[1:]
    assert len({row[1] for row in rows}) == 200
    assert {row[2] for row in rows} == {"'" + title for title in titles}
