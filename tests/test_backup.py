"""`webapp.py backup` and `webapp.py restore`: a library comes back whole, or not at all.

Everything goes through the command line, in-process where a fault has to be
injected. The libraries are temporary and their content is invented.
"""
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import threading
import tracemalloc
from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from test_accounts import PASSWORD, Site, enrol, make_course  # noqa: E402
from test_web import MP4, _write_index, settings  # noqa: E402,F401

from rag_assistant import backup, ingest, library_lock, store, vectorstore, web  # noqa: E402

ROOT = Path(__file__).parent.parent
VIDEO_TIME = 1_766_543_210_123_456_789      # nanoseconds that no coarser clock can hold


def cli(*args, library):
    """Run webapp.py for real, in its own process."""
    return subprocess.run(
        [sys.executable, str(ROOT / "webapp.py"), *map(str, args)], capture_output=True, text=True,
        timeout=120, env={**os.environ, "RAG_LIBRARY": str(library)})


@pytest.fixture
def run(monkeypatch, capsys):
    """Run webapp.py's main in this process: (exit code, stdout, stderr)."""
    def run(*args, library):
        monkeypatch.setenv("RAG_LIBRARY", str(library))
        code = 0
        try:
            web.main([str(arg) for arg in args])
        except SystemExit as e:
            code = e.code
        captured = capsys.readouterr()
        return code, captured.out, captured.err
    return run


def add_lecture(folder, name="intro.mp4", data=MP4):
    """A processed lecture: the video, its audio with the record of its source, and the transcript."""
    for sub in ("videos", "audios", "jsons", ".embed_cache"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    video = folder / "videos" / name
    video.write_bytes(data)
    os.utime(video, ns=(VIDEO_TIME, VIDEO_TIME))
    audio = folder / "audios" / f"1_{name}.mp3"
    audio.write_bytes(b"audio of " + name.encode())
    ingest._write_source_sidecar(str(audio), str(video))
    (folder / "jsons" / f"{audio.name}.json").write_text('{"chunks": [{"text": "first"}]}', encoding="utf-8")
    (folder / ".embed_cache" / f"{audio.name}.json.npz").write_bytes(b"cache")
    _write_index(folder)


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    add_lecture(root)
    db = store.Store(root / store.DB_NAME)
    db.create_user("teacher", "hash", "administrator")
    return root


@pytest.fixture
def archive(library, tmp_path, run):
    path = tmp_path / "library.tar"
    assert run("backup", path, library=library)[0] == 0
    return path


@pytest.fixture
def new(tmp_path):
    return tmp_path / "new"


def files(folder):
    """Every library file under a folder: {relative name: content}."""
    return {path.relative_to(folder).as_posix(): path.read_bytes()
            for path in sorted(folder.rglob("*")) if path.is_file() and path.name != library_lock.LOCK}


def query(path, sql):
    with closing(sqlite3.connect(path)) as db, db:
        return db.execute(sql).fetchall()


def names(archive):
    with tarfile.open(archive) as tar:
        return tar.getnames()


def leftovers(folder):
    return sorted(path.name for path in folder.glob(".rag-*") if path.name != library_lock.LOCK)


# -- the round trip -----------------------------------------------------------

def test_a_restored_library_signs_in_lists_courses_searches_and_plays(tmp_path, new):
    library = tmp_path / "lib"
    library.mkdir()
    add_lecture(library)
    site = Site(library, tmp_path)
    site.user("teacher", "administrator")
    student_id = site.user("student", "student")
    teacher = site.sign_in("teacher")
    course = make_course(teacher, "Algorithms \u0905")
    enrol(teacher, course, student_id)
    add_lecture(library / "courses" / str(course), "graphs \u0905.mp4", MP4 + b"graphs")
    signed_in = site.sign_in("student")
    assert cli("migrate-index", library=library).returncode == 1    # another model made this index
    vectorstore.write(library / "courses" / str(course) / vectorstore.STORE_NAME,
                      [{"text": "first"}], [[1.0, 0.0]], corpus_id="c", model="embed-model", document_prefix="")
    archive = tmp_path / "library.tar"

    saved = cli("backup", archive, library=library)
    restored = cli("restore", archive, library=new)

    assert (saved.returncode, restored.returncode) == (0, 0), saved.stderr + restored.stderr
    after = Site(new, tmp_path)
    student = after.sign_in("student")
    assert [(c["id"], c["title"]) for c in student.get("/api/courses").json()] == [(course, "Algorithms \u0905")]
    reply = student.post(f"/api/courses/{course}/ask", json={"question": "what is first?"}).json()
    assert reply["sources"][0]["title"] == "Intro"
    assert student.get(reply["sources"][0]["video_url"]).content == MP4 + b"graphs"
    assert student.get("/api/status").status_code == 404         # still not enrolled in the first course
    assert after.sign_in("teacher").get("/api/status").json()["chunks"] == 2

    # A session from before the backup does not work in the restored library.
    old = after.client()
    old.cookies.update(signed_in.cookies)
    assert signed_in.get("/api/courses").status_code == 200
    assert old.get("/api/courses").status_code == 401
    assert "sign in again" in restored.stdout
    assert PASSWORD not in archive.read_bytes().decode("latin-1")

    before, now = files(library), files(new)
    for name in (store.DB_NAME, f"courses/{course}/{vectorstore.STORE_NAME}"):
        before.pop(name), now.pop(name)     # copied by SQLite, not byte for byte
    assert now == before


def test_a_restored_lecture_is_not_converted_or_transcribed_again(archive, new, run, monkeypatch):
    assert run("restore", archive, library=new)[0] == 0

    assert (new / "videos" / "intro.mp4").stat().st_mtime_ns == VIDEO_TIME
    monkeypatch.chdir(new)
    assert ingest._audio_is_current("audios/1_intro.mp4.mp3", "videos/intro.mp4")


def test_that_also_holds_on_a_disk_with_coarser_file_times(archive, new, run, monkeypatch):
    utime = os.utime
    monkeypatch.setattr(os, "utime", lambda path, ns: utime(path, ns=tuple(t // 10 ** 9 * 10 ** 9 for t in ns)))
    assert run("restore", archive, library=new)[0] == 0

    assert (new / "videos" / "intro.mp4").stat().st_mtime_ns != VIDEO_TIME
    monkeypatch.chdir(new)
    assert ingest._audio_is_current("audios/1_intro.mp4.mp3", "videos/intro.mp4")


def test_a_run_that_was_waiting_or_working_does_not_start_by_itself(library, tmp_path, new, run):
    db = store.Store(library / store.DB_NAME)
    db.enqueue_job(1)
    db.claim_job()
    db.enqueue_job(db.create_course("Second"))

    assert run("backup", tmp_path / "b.tar", library=library)[0] == 0
    assert run("restore", tmp_path / "b.tar", library=new)[0] == 0

    rows = query(new / store.DB_NAME, "SELECT state, message FROM jobs")
    assert [state for state, _ in rows] == ["failed", "failed"]
    assert all("Press Process videos" in message for _, message in rows)
    assert query(library / store.DB_NAME, "SELECT state FROM jobs ORDER BY id") == [("running",), ("queued",)]


def test_a_library_that_never_ran_the_web_app_is_backed_up_too(tmp_path, new, run):
    library = tmp_path / "lib"
    add_lecture(library)

    assert run("backup", tmp_path / "b.tar", library=library)[0] == 0
    assert run("restore", tmp_path / "b.tar", library=new)[0] == 0

    assert (new / "videos" / "intro.mp4").read_bytes() == MP4


def test_the_videos_can_be_left_out(library, tmp_path, new, run):
    code, out, _ = run("backup", tmp_path / "small.tar", "--without-videos", library=library)

    assert code == 0 and "Videos that are not in it: 1." in out
    assert not [name for name in names(tmp_path / "small.tar") if "videos/" in name]
    code, out, _ = run("restore", tmp_path / "small.tar", library=new)
    assert code == 0
    assert "videos/intro.mp4" in out and "before you press Process videos" in out
    assert (new / "jsons" / "1_intro.mp4.mp3.json").exists()


# -- what goes into an archive ------------------------------------------------

@pytest.mark.skipif(os.name == "nt", reason="Windows has no such file modes")
def test_only_the_owner_can_read_an_archive(archive):
    assert archive.stat().st_mode & 0o777 == 0o600
    with tarfile.open(archive) as tar:
        assert {member.mode for member in tar} == {0o600}


def test_the_manifest_has_the_versions_sizes_and_checksums(archive, library):
    with tarfile.open(archive) as tar:
        manifest = json.load(tar.extractfile("manifest.json"))

    assert (manifest["format"], manifest["data_version"]) == (backup.FORMAT, backup.DATA_VERSION)
    entry = next(entry for entry in manifest["files"] if entry["path"] == "videos/intro.mp4")
    assert (entry["size"], entry["sha256"]) == (len(MP4), hashlib.sha256(MP4).hexdigest())
    assert manifest["size"] == sum(entry["size"] for entry in manifest["files"])


def test_settings_code_and_unfinished_files_are_not_in_an_archive(library, tmp_path, run, monkeypatch):
    monkeypatch.setenv("RAG_LAUNCH_SECRET", "a-secret-from-the-environment-0123456789")
    (library / ".env").write_text("RAG_LAUNCH_SECRET=a-secret-from-a-file", encoding="utf-8")
    (library / "webapp.py").write_text("code", encoding="utf-8")
    (library / "videos" / ".next.mp4.partial").write_bytes(b"half an upload")
    (library / "jsons" / ".2_next.mp4.mp3.json.partial").write_bytes(b"half a transcript")

    code, out, _ = run("backup", tmp_path / "b.tar", library=library)

    assert code == 0 and "RAG_LAUNCH_SECRET" in out
    data = (tmp_path / "b.tar").read_bytes()
    assert b"a-secret-from" not in data and b"half a" not in data
    assert {name.split("/")[1] for name in names(tmp_path / "b.tar") if "/" in name} == {
        "webapp.db", "videos", "audios", "jsons", ".embed_cache", *backup.INDEX_FILES}


def test_a_folder_of_no_course_is_reported_and_left_out(library, tmp_path, run):
    add_lecture(library / "courses" / "7")

    code, out, _ = run("backup", tmp_path / "b.tar", library=library)

    assert code == 0 and "belongs to no course" in out
    assert not [name for name in names(tmp_path / "b.tar") if "courses" in name]


def test_a_linked_video_is_not_followed_but_is_named_as_missing(library, tmp_path, run):
    (tmp_path / "elsewhere.mp4").write_bytes(b"outside the library")
    try:
        (library / "videos" / "linked.mp4").symlink_to(tmp_path / "elsewhere.mp4")
    except OSError:
        pytest.skip("symlinks are not available here")

    code, out, _ = run("backup", tmp_path / "b.tar", library=library)

    assert code == 0 and "Videos that are not in it: 1." in out
    assert "library/videos/linked.mp4" not in names(tmp_path / "b.tar")


def test_a_large_video_is_never_held_in_memory(library, tmp_path, new, run):
    with open(library / "videos" / "long.mp4", "wb") as handle:
        handle.truncate(96 * 1024 * 1024)
    tracemalloc.start()
    try:
        assert run("backup", tmp_path / "b.tar", library=library)[0] == 0
        assert run("restore", tmp_path / "b.tar", library=new)[0] == 0
        assert tracemalloc.get_traced_memory()[1] < 24 * 1024 * 1024
    finally:
        tracemalloc.stop()


# -- a backup while something writes ----------------------------------------------

def test_a_backup_during_writes_holds_whole_transactions_only(library, tmp_path, new, run):
    database = library / store.DB_NAME
    query(database, "CREATE TABLE pairs (a INTEGER)")
    stop, wrote = threading.Event(), threading.Event()

    def write():
        with closing(sqlite3.connect(database, timeout=30)) as db:
            number = 0
            while not stop.is_set():
                with db:
                    db.execute("INSERT INTO pairs VALUES (?)", (number,))
                    db.execute("INSERT INTO pairs VALUES (?)", (number,))
                number += 1
                wrote.set()

    writer = threading.Thread(target=write)
    writer.start()
    try:
        assert wrote.wait(30)
        results = [run("backup", tmp_path / f"{n}.tar", library=library) for n in range(3)]
    finally:
        stop.set()
        writer.join()

    assert [code for code, _, _ in results] == [0, 0, 0], results
    assert run("restore", tmp_path / "2.tar", library=new)[0] == 0
    assert query(new / store.DB_NAME, "SELECT a FROM pairs GROUP BY a HAVING COUNT(*) != 2") == []
    assert query(new / store.DB_NAME, "SELECT COUNT(*) > 0 FROM pairs") == [(1,)]


def test_a_journal_removed_while_measuring_space_does_not_fail_backup(library, tmp_path, monkeypatch):
    journal = library / f"{store.DB_NAME}-journal"
    journal.write_bytes(b"transient")
    real_stat = Path.stat
    calls = 0

    def vanishing_stat(self, *args, **kwargs):
        nonlocal calls
        if self == journal and kwargs.get("follow_symlinks", True):
            calls += 1
            if calls == 1:      # SQLite removes the journal before stat() measures it
                journal.unlink()
                raise FileNotFoundError(2, "No such file or directory", str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", vanishing_stat)
    manifest = backup.backup(library, tmp_path / "b.tar", say=lambda *_: None)
    assert calls == 1
    assert manifest["format"] == backup.FORMAT


def test_a_change_that_is_not_committed_is_not_in_the_backup(library, tmp_path, new, run):
    with closing(sqlite3.connect(library / store.DB_NAME)) as other:
        other.execute("INSERT INTO courses (title) VALUES ('Not saved yet')")
        assert run("backup", tmp_path / "b.tar", library=library)[0] == 0
        other.rollback()

    assert run("restore", tmp_path / "b.tar", library=new)[0] == 0
    assert query(new / store.DB_NAME, "SELECT id FROM courses") == [(1,)]


def test_files_that_processing_changes_meanwhile_are_not_mixed(library, tmp_path, run, monkeypatch):
    """The index is replaced between the two looks, first its record and only later the rest."""
    look, looks = backup._look, []

    def processing(folder):
        looks.append(folder)
        if len(looks) == 2:
            (library / "jsons" / "2_next.mp4.mp3.json").write_text("{}", encoding="utf-8")
            for name in ("embedding_matrix.meta.json", "chunks.json"):
                path = library / name
                path.write_text(path.read_text(encoding="utf-8").replace('"c"', '"newer"'), encoding="utf-8")
        return look(folder)

    monkeypatch.setattr(backup, "_look", processing)
    code, _, err = run("backup", tmp_path / "b.tar", library=library)

    assert code == 1 and "changed while it was being copied" in err
    assert not (tmp_path / "b.tar").exists() and leftovers(tmp_path) == []


def test_an_index_that_stays_incomplete_is_not_saved(library, tmp_path, run):
    (library / "embedding_matrix.meta.json").unlink()

    code, _, err = run("backup", tmp_path / "b.tar", library=library)

    assert code == 1 and "The search index in" in err and "Process videos" in err
    assert not (tmp_path / "b.tar").exists() and leftovers(tmp_path) == []


def test_a_folder_that_never_settles_is_not_backed_up(library, tmp_path, run, monkeypatch):
    look, looks = backup._look, []

    def busy(folder):
        looks.append(folder)
        (library / "jsons" / "busy.json").write_text("x" * len(looks), encoding="utf-8")
        return look(folder)

    monkeypatch.setattr(backup, "_look", busy)
    code, _, err = run("backup", tmp_path / "b.tar", library=library)

    assert code == 1 and "changed while it was being copied" in err
    assert not (tmp_path / "b.tar").exists() and leftovers(tmp_path) == []


def test_a_video_that_changes_while_it_is_copied_stops_the_backup(library, tmp_path, run, monkeypatch):
    addfile = tarfile.TarFile.addfile

    def replaced(tar, info, handle=None):
        if info.name.endswith("intro.mp4"):
            with open(library / "videos" / "intro.mp4", "ab") as video:
                video.write(b"more")
        addfile(tar, info, handle)

    monkeypatch.setattr(tarfile.TarFile, "addfile", replaced)
    code, _, err = run("backup", tmp_path / "b.tar", library=library)

    assert code == 1 and "changed while it was being copied" in err
    assert not (tmp_path / "b.tar").exists()


# -- a backup that cannot be made ---------------------------------------------

@pytest.mark.parametrize("fault", [KeyboardInterrupt, OSError("No space left on device")])
def test_an_interrupted_backup_leaves_nothing(library, tmp_path, run, monkeypatch, fault):
    def fail(*args, **kwargs):
        raise fault
    monkeypatch.setattr(backup, "_manifest_digest", fail)      # every file is written, the manifest is not

    code, _, err = run("backup", tmp_path / "b.tar", library=library)

    assert code != 0 and "[ERROR]" in err
    assert not (tmp_path / "b.tar").exists() and leftovers(tmp_path) == []


def test_a_killed_backup_leaves_no_file_with_the_name_it_was_given(library, tmp_path):
    script = ("import os, sys; from rag_assistant import backup, web; "
              "backup._manifest_digest = lambda m: os._exit(9); web.main(sys.argv[1:])")
    killed = subprocess.run([sys.executable, "-c", script, "backup", str(tmp_path / "b.tar")], cwd=ROOT,
                            timeout=120, env={**os.environ, "RAG_LIBRARY": str(library)})

    assert killed.returncode == 9
    assert not (tmp_path / "b.tar").exists()
    if os.name != "nt":
        assert [(tmp_path / name).stat().st_mode & 0o777 for name in leftovers(tmp_path)] == [0o700]


def test_a_backup_never_overwrites_a_file(archive, library, run):
    before = archive.read_bytes()

    code, _, err = run("backup", archive, library=library)

    assert code == 1 and "already exists" in err
    assert archive.read_bytes() == before


def test_an_empty_library_is_refused_because_the_setting_is_probably_wrong(tmp_path, run):
    (tmp_path / "empty").mkdir()
    for library in (tmp_path / "empty", tmp_path / "absent"):
        code, _, err = run("backup", tmp_path / "b.tar", library=library)
        assert code == 1 and "RAG_LIBRARY" in err


def test_a_damaged_database_is_not_backed_up_as_if_it_were_fine(library, tmp_path, run):
    (library / store.DB_NAME).write_bytes(b"SQLite format 3\0" + b"\xff" * 5000)

    code, _, err = run("backup", tmp_path / "b.tar", library=library)

    assert code == 1 and store.DB_NAME in err
    assert not (tmp_path / "b.tar").exists()


def test_free_space_is_checked_before_anything_is_copied(library, archive, tmp_path, new, run, monkeypatch):
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=1024))

    for args in (("backup", tmp_path / "b.tar"), ("restore", archive)):
        code, _, err = run(*args, library=library if args[0] == "backup" else new)
        assert code == 1 and "Not enough free disk space" in err
    assert not (tmp_path / "b.tar").exists() and files(new) == {}


# -- archives that are refused ------------------------------------------------

def rebuild(archive, change_manifest=None, change_members=None, sign=True):
    """Write the archive again with its manifest or members changed."""
    with tarfile.open(archive) as tar:
        members = [(member, tar.extractfile(member).read()) for member in tar]
    manifest = json.loads(members.pop()[1])
    for member, _ in members:
        member.pax_headers = {}
    if change_manifest:
        change_manifest(manifest)
        if sign:
            manifest["manifest_sha256"] = backup._manifest_digest(manifest)
    if change_members:
        change_members(members)
    body = json.dumps(manifest).encode()
    info = tarfile.TarInfo("manifest.json")
    info.size = len(body)
    with tarfile.open(archive, "w") as tar:
        for member, data in [*members, (info, body)]:
            tar.addfile(member, io.BytesIO(data) if member.isreg() else None)


def member(name, data=b"x", kind=tarfile.REGTYPE, link=""):
    info = tarfile.TarInfo(name)
    info.type, info.linkname = kind, link
    info.size = len(data) if kind == tarfile.REGTYPE else 0
    return info, data


def refused(run, archive, new, *words):
    code, _, err = run("restore", archive, library=new)
    assert code == 1, err
    assert err.startswith("[ERROR] ") and len(err.splitlines()) == 1, err
    assert all(word in err for word in words), err
    assert not new.exists()     # the archive is checked before the library folder is even made


@pytest.mark.parametrize("name", [
    "/etc/passwd", "library//etc/passwd", "../outside", "library/../outside", "library/videos/../../x.mp4",
    "library/courses/2/../../webapp.db", "C:/Windows/x", "library/videos/./x.mp4",
])
def test_a_path_that_leaves_the_library_is_refused(archive, new, run, name):
    rebuild(archive, change_members=lambda members: members.append(member(name)))

    refused(run, archive, new, "unsafe path")


@pytest.mark.parametrize("name", ["library/.env", "library/webapp.py", "library/rag_assistant/web.py",
                                  "library/videos/sub/x.mp4", "library/courses/x/chunks.json", "notes.txt",
                                  "videos/x.mp4"])
def test_a_file_that_is_no_part_of_a_library_is_refused_even_if_listed(archive, new, run, name):
    entry = {"path": name.removeprefix("library/"), "size": 1, "mtime_ns": 0,
             "sha256": hashlib.sha256(b"x").hexdigest()}
    rebuild(archive, lambda manifest: manifest.update(size=manifest["size"] + 1, files=[*manifest["files"], entry]),
            lambda members: members.append(member(name)))

    refused(run, archive, new, "not part of a library")


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.CHRTYPE, tarfile.BLKTYPE,
                                  tarfile.FIFOTYPE, tarfile.DIRTYPE])
def test_links_devices_and_folders_are_refused(archive, new, run, kind):
    rebuild(archive, change_members=lambda members: members.insert(
        0, member("library/videos/x.mp4", kind=kind, link="/etc/passwd")))

    refused(run, archive, new, "not a plain file")


def test_a_name_that_appears_twice_is_refused(archive, new, run):
    rebuild(archive, change_members=lambda members: members.append(members[-1]))

    refused(run, archive, new, "twice")


def test_a_file_that_is_not_in_the_manifest_is_refused(archive, new, run):
    rebuild(archive, change_members=lambda members: members.append(member("library/videos/extra.mp4")))

    refused(run, archive, new, "not in its manifest", "extra.mp4")


def test_a_file_that_is_missing_is_refused(archive, new, run):
    rebuild(archive, change_members=lambda members: members.pop())

    refused(run, archive, new, "is missing")


def test_a_wrong_checksum_is_refused(archive, new, run):
    data = archive.read_bytes()
    at = data.index(MP4) + 100
    archive.write_bytes(data[:at] + b"\xee" + data[at + 1:])

    refused(run, archive, new, "checksum", "intro.mp4")


def test_a_changed_manifest_is_refused(archive, new, run):
    rebuild(archive, lambda manifest: manifest.update(created="another day"), sign=False)

    refused(run, archive, new, "manifest is damaged")


@pytest.mark.parametrize("field,value,words", [
    ("format", 2, "format version"), ("format", None, "format version"),
    ("data_version", backup.DATA_VERSION + 1, "data version"), ("data_version", "1", "data version"),
    ("files", [{"path": 5}], "manifest is damaged"), ("size", 0, "manifest is damaged"),
])
def test_an_unknown_version_or_a_malformed_manifest_is_refused(archive, new, run, field, value, words):
    rebuild(archive, lambda manifest: manifest.update({field: value}))

    refused(run, archive, new, words)


@pytest.mark.parametrize("keep", [0, 100, 511, 700, 0.3, 0.6, 0.9, -512, -10240, -20480])
def test_an_archive_that_was_cut_off_is_refused(archive, new, run, keep):
    data = archive.read_bytes().rstrip(b"\0")
    data += b"\0" * (-len(data) % 512 + 1024)       # exactly the end mark, no padding after it
    archive.write_bytes(data)
    end = int(len(data) * keep) if isinstance(keep, float) else keep if keep >= 0 else len(data) + keep
    archive.write_bytes(data[:end])

    refused(run, archive, new)


@pytest.mark.parametrize("content", [b"not a tar", b"\0" * 20480, b"PK\x03\x04" + b"x" * 5000])
def test_some_other_file_is_refused(tmp_path, new, run, content):
    (tmp_path / "x.tar").write_bytes(content)

    refused(run, tmp_path / "x.tar", new)


def test_data_after_the_end_is_refused(archive, new, run):
    with open(archive, "ab") as handle:
        handle.write(b"hidden")

    refused(run, archive, new, "after its end")


def test_an_archive_that_does_not_exist_is_an_error_and_not_a_traceback(tmp_path, new, run):
    refused(run, tmp_path / "absent.tar", new, "absent.tar")


def test_a_database_that_cannot_be_used_leaves_no_library(archive, new, run):
    junk = b"SQLite format 3\0" + b"\xff" * 5000

    def swap(members):
        info, _ = members[0]
        assert info.name == "library/webapp.db"
        info.size = len(junk)
        members[0] = (info, junk)

    def describe(manifest):
        entry = manifest["files"][0]
        manifest["size"] += len(junk) - entry["size"]
        entry.update(size=len(junk), sha256=hashlib.sha256(junk).hexdigest())

    rebuild(archive, describe, swap)
    code, _, err = run("restore", archive, library=new)

    assert code == 1 and store.DB_NAME in err
    assert files(new) == {}


# -- where a library is restored to -------------------------------------------

def test_a_library_with_content_is_refused_and_stays_as_it_was(archive, tmp_path, run):
    other = tmp_path / "other"
    add_lecture(other, "own.mp4")
    before = files(other)

    code, _, err = run("restore", archive, library=other)

    assert code == 1 and "--replace" in err
    assert files(other) == before


@pytest.mark.parametrize("make", [
    lambda root: store.Store(root / store.DB_NAME).create_user("someone", "hash", "student"),
    lambda root: store.Store(root / store.DB_NAME).create_course("Second"),
    lambda root: (root / store.DB_NAME).write_bytes(b"not a database at all, but someone's file"),
    lambda root: (root / "chunks.json").write_text("{}", encoding="utf-8"),
])
def test_anything_a_person_made_counts_as_content(archive, new, run, make):
    new.mkdir()
    make(new)

    assert run("restore", archive, library=new)[0] == 1


def test_the_empty_library_the_app_makes_at_its_first_start_can_be_restored_into(archive, new, run, monkeypatch):
    import uvicorn
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    new.mkdir()
    assert run(library=new)[0] == 0
    assert (new / store.DB_NAME).exists()

    code, out, err = run("restore", archive, library=new)

    assert code == 0, err
    assert query(new / store.DB_NAME, "SELECT username FROM users") == [("teacher",)]


def test_replace_moves_the_old_library_aside_and_keeps_it(archive, tmp_path, run):
    other = tmp_path / "other"
    add_lecture(other, "own.mp4", MP4 + b"own")
    add_lecture(other / "courses" / "4", "four.mp4")
    (other / f"{store.DB_NAME}-journal").write_bytes(b"left by a crash")
    (other / "webapp.py").write_text("code next to the library", encoding="utf-8")
    before = files(other)

    code, out, _ = run("restore", archive, "--replace", library=other)

    assert code == 0
    aside, = other.glob("library-before-restore-*")
    assert str(aside) in out
    assert files(aside) == {name: data for name, data in before.items() if name != "webapp.py"}
    assert (other / "webapp.py").exists()
    assert os.listdir(other / "videos") == ["intro.mp4"]
    assert not (other / "courses").exists() and not (other / f"{store.DB_NAME}-journal").exists()


def test_a_restore_is_refused_while_the_app_runs(archive, new, run, monkeypatch):
    import uvicorn
    new.mkdir()
    replies = []
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: replies.append(cli("restore", archive, library=new)))

    assert run(library=new)[0] == 0

    assert replies[0].returncode == 1 and "Stop the app" in replies[0].stderr
    assert run("restore", archive, library=new)[0] == 0


def test_the_app_and_a_backup_wait_for_a_restore(library, tmp_path, run):
    with library_lock.locked(library, exclusive=True):
        for args in ((), ("backup", tmp_path / "b.tar"), ("create-user", "name")):
            code, _, err = run(*args, library=library)
            assert code == 1 and "restore of this library is running" in err


# -- a restore that is cut short ----------------------------------------------

class Killed(BaseException):
    """Stands in for the process dying at this point."""


def test_a_restore_stopped_before_it_switches_changes_nothing(archive, tmp_path, run, monkeypatch):
    other = tmp_path / "other"
    add_lecture(other, "own.mp4")
    before = files(other)

    def stop(path):
        raise KeyboardInterrupt
    monkeypatch.setattr(backup, "_prepare_database", stop)

    assert run("restore", archive, "--replace", library=other)[0] == 130
    assert files(other) == before and leftovers(other) == []


def test_what_a_killed_restore_left_behind_is_named_and_kept(archive, new, run):
    (new / f"{backup.STAGING}dead" / "videos").mkdir(parents=True)

    code, out, _ = run("restore", archive, library=new)

    assert code == 0 and f"{backup.STAGING}dead" in out
    assert leftovers(new) == [f"{backup.STAGING}dead"]


def test_a_restore_cut_short_anywhere_in_the_switch_is_finished_by_the_next_start(
        archive, library, tmp_path, run, monkeypatch):
    import uvicorn
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    rename = os.rename
    whole = files(library)
    whole.pop(store.DB_NAME)

    for stop_at in range(1, 100):
        other = tmp_path / f"other{stop_at}"
        add_lecture(other, "own.mp4")
        add_lecture(other / "courses" / "4", "four.mp4")
        old = files(other)
        done = []

        def dies(source, target, done=done, stop_at=stop_at):
            if len(done) == stop_at:
                raise Killed
            rename(source, target)
            done.append(target)

        monkeypatch.setattr(os, "rename", dies)
        try:
            assert run("restore", archive, "--replace", library=other)[0] == 0
            finished = True
        except Killed:
            finished = False
        monkeypatch.setattr(os, "rename", rename)
        if finished:
            break

        code, out, err = run(library=other)     # starting the app

        assert code == 0 and "Finished a restore" in out, err
        aside, = other.glob("library-before-restore-*")
        assert files(aside) == old
        now = {name: data for name, data in files(other).items() if not name.startswith(aside.name)}
        assert query(other / store.DB_NAME, "SELECT username FROM users") == [("teacher",)]
        now.pop(store.DB_NAME)
        assert now == whole and leftovers(other) == []
    assert stop_at > 10     # one for each entry moved aside and each moved in


def test_a_switch_that_fails_says_how_to_finish_it(archive, new, run, monkeypatch):
    rename = os.rename

    def blocked(source, target):
        if Path(target) == new.resolve() / "videos":
            raise PermissionError(13, "in use")
        rename(source, target)

    monkeypatch.setattr(os, "rename", blocked)
    code, _, err = run("restore", archive, library=new)
    assert code == 1 and "The restore is not finished" in err and "start the app" in err

    code, _, err = run("create-user", library=new)      # still blocked: no command uses a half-made library
    assert code == 1 and "The restore is not finished" in err

    monkeypatch.setattr(os, "rename", rename)
    code, out, _ = run("backup", new.parent / "again.tar", library=new)
    assert code == 0 and "Finished a restore" in out
    assert (new / "videos" / "intro.mp4").read_bytes() == MP4


@pytest.mark.parametrize("args", [("backup",), ("restore",), ("backup", "a", "b"), ("restore", "a", "--force")])
def test_wrong_arguments_show_the_usage(tmp_path, run, args):
    code, _, err = run(*args, library=tmp_path)

    assert code == 2 and "usage: python webapp.py" in err
