"""What a backup or a restore does when something is unclear: it stops, says so and changes nothing.

One group for each way a library could be lost, mixed up or shown to somebody
else. Like test_backup.py this goes through the command line, with temporary
libraries and invented content.
"""
import errno
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tracemalloc
from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from test_accounts import PASSWORD, make_course  # noqa: E402
from test_backup import (  # noqa: E402,F401
    ROOT,
    Killed,
    add_lecture,
    archive,
    cli,
    files,
    leftovers,
    library,
    member,
    new,
    query,
    rebuild,
    refused,
    run,
    settings,
)
from test_launch import client as launch_client  # noqa: E402
from test_launch import link_path, site, teacher_client  # noqa: E402

from rag_assistant import backup, store  # noqa: E402

posix = pytest.mark.skipif(os.name == "nt", reason="POSIX file locks, links and modes")


@pytest.fixture
def serve(run, monkeypatch):  # noqa: F811
    """Start the app on a library; `during` runs while it serves."""
    import uvicorn

    def serve(library, during=lambda: None):  # noqa: F811
        monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: during())
        return run(library=library)
    return serve


def everything(folder):
    """Each file, folder and link under a folder, the lock file aside: nothing may change unnoticed."""
    return {path.relative_to(folder).as_posix(): os.readlink(path) if path.is_symlink()
            else path.read_bytes() if path.is_file() else None
            for path in sorted(folder.rglob("*")) if path.name != ".rag-lock"}


def cut_short(run, monkeypatch, archive, library, after, *options):  # noqa: F811
    """Restore, and die in the switch after so many moves out of or into the library."""
    rename, done = os.rename, []

    def dies(source, target):
        if (library / backup.JOURNAL).exists():
            if len(done) == after:
                raise Killed
            done.append(target)
        rename(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "rename", dies)
        with pytest.raises(Killed):
            run("restore", archive, *options, library=library)
    assert (library / backup.JOURNAL).exists()


@pytest.fixture
def half(tmp_path, archive, run, monkeypatch):  # noqa: F811
    """A library whose replacement was cut short when some entries had moved each way."""
    library = tmp_path / "half"     # noqa: F811
    add_lecture(library, "own.mp4")
    store.Store(library / store.DB_NAME).create_user("own", "hash", "student")
    cut_short(run, monkeypatch, archive, library, 10, "--replace")
    return library


# -- recovery -----------------------------------------------------------------

def test_a_plan_that_names_another_folder_is_refused_and_deletes_nothing(library, tmp_path, serve):  # noqa: F811
    (tmp_path / "sibling").mkdir()
    (tmp_path / "sibling" / "thesis.txt").write_text("somebody's work", encoding="utf-8")
    (library / backup.JOURNAL).write_text(json.dumps(
        {"staging": "../sibling", "set_aside": "aside", "old": [], "new": []}), encoding="utf-8")
    before = everything(tmp_path)

    code, _, err = serve(library)

    assert code == 1 and backup.JOURNAL in err and "Nothing was changed" in err
    assert everything(tmp_path) == before


def test_a_restore_whose_new_files_are_gone_does_not_move_the_old_ones(half, serve):
    staging, = half.glob(f"{backup.STAGING}*")
    shutil.rmtree(staging)
    before = everything(half)

    code, _, err = serve(half)

    assert code == 1 and "Nothing was changed" in err
    assert everything(half) == before


def _edit(change):
    def edit(library):  # noqa: F811
        journal = library / backup.JOURNAL
        plan = json.loads(journal.read_text(encoding="utf-8"))
        change(plan)
        journal.write_text(json.dumps(plan), encoding="utf-8")
    return edit


def _aside(library):  # noqa: F811
    return next(library.glob(f"{backup.SET_ASIDE}*"))


def _staging(library):  # noqa: F811
    return next(library.glob(f"{backup.STAGING}*"))


def _link_staging(library):  # noqa: F811
    staging = _staging(library)
    os.rename(staging, library / "moved")
    staging.symlink_to(library / "moved")


@pytest.mark.parametrize("spoil", [
    pytest.param(_edit(lambda plan: plan["old"].append("webapp.py")), id="a name that is no part of a library"),
    pytest.param(_edit(lambda plan: plan["new"].append("../x")), id="a path"),
    pytest.param(_edit(lambda plan: plan["old"].append(plan["old"][0])), id="a name twice"),
    pytest.param(_edit(lambda plan: plan.update(set_aside="videos")), id="another folder to move to"),
    pytest.param(_edit(lambda plan: plan.update(old=[])), id="no old files"),
    pytest.param(_edit(lambda plan: plan.pop("new")), id="a missing field"),
    pytest.param(lambda root: (root / backup.JOURNAL).write_text("[" * 50_000, encoding="utf-8"), id="deep JSON"),
    pytest.param(lambda root: (root / backup.JOURNAL).write_text("", encoding="utf-8"), id="an empty plan"),
    pytest.param(lambda root: (root / store.DB_NAME).write_bytes(b"made since"), id="a database made since"),
    pytest.param(lambda root: (_aside(root) / "notes.txt").write_text("mine", encoding="utf-8"), id="a new file aside"),
    pytest.param(lambda root: (_staging(root) / "notes.txt").write_text("mine", encoding="utf-8"), id="a new file"),
    pytest.param(lambda root: shutil.rmtree(_aside(root)), id="the old files gone"),
    pytest.param(_link_staging, id="a link in place of the new files", marks=posix),
])
def test_recovery_stops_when_anything_is_not_as_the_restore_left_it(half, serve, run, archive, spoil):  # noqa: F811
    spoil(half)
    before = everything(half)

    for code, _, err in (serve(half), run("restore", archive, "--replace", library=half),
                         run("backup", half.parent / "b.tar", library=half)):
        assert code == 1 and "Nothing was changed" in err and "BACKUP.md" in err
        assert everything(half) == before


def test_a_folder_that_only_looks_like_a_leftover_is_kept(archive, new, run):  # noqa: F811
    (new / f"{backup.STAGING}notes").mkdir(parents=True)
    (new / f"{backup.STAGING}notes" / "mine.txt").write_text("keep", encoding="utf-8")

    code, out, _ = run("restore", archive, library=new)

    assert code == 0 and f"{backup.STAGING}notes" in out
    assert (new / f"{backup.STAGING}notes" / "mine.txt").read_text(encoding="utf-8") == "keep"


@posix
def test_replace_does_not_move_a_linked_folder(archive, tmp_path, run):  # noqa: F811
    library = tmp_path / "linked"   # noqa: F811
    library.mkdir()
    (tmp_path / "disk").mkdir()
    (tmp_path / "disk" / "x.mp4").write_bytes(b"on another disk")
    (library / "videos").symlink_to("../disk")
    before = everything(library)

    code, _, err = run("restore", archive, "--replace", library=library)

    assert code == 1 and "link" in err and "videos" in err
    assert everything(library) == before


# -- one restore, or many users, at a time ------------------------------------

@posix
def test_a_restore_cut_short_while_the_app_starts_is_finished_first(archive, tmp_path, run, serve, monkeypatch):  # noqa: F811
    """The restore begins after the app has looked for one, and before the app has its lock."""
    import fcntl
    library = tmp_path / "other"    # noqa: F811
    add_lecture(library, "own.mp4")
    flock, calls = fcntl.flock, []

    def late(handle, operation):
        calls.append(operation)
        if len(calls) == 1:
            cut_short(run, monkeypatch, archive, library, 10, "--replace")
        flock(handle, operation)

    monkeypatch.setattr(fcntl, "flock", late)
    seen = []
    code, _, err = serve(library, lambda: seen.append((leftovers(library), query(
        library / store.DB_NAME, "SELECT username FROM users"))))

    assert code == 0, err
    assert seen == [([], [("teacher",)])]


def test_a_new_restore_finishes_the_old_one_before_it_looks_for_content(archive, half, run):  # noqa: F811
    code, out, err = run("restore", archive, library=half)

    assert code == 1 and "already has content" in err
    assert "Finished a restore" in out and leftovers(half) == []
    assert query(half / store.DB_NAME, "SELECT username FROM users") == [("teacher",)]


@posix
@pytest.mark.parametrize("options", [(), ("--replace",)])
def test_a_restore_opens_no_database_before_it_has_the_library(
        library, archive, run, serve, monkeypatch, options):  # noqa: F811
    """Opening one can change the files beside it, while another restore moves them."""
    opened, connect, codes = [], sqlite3.connect, []

    def restore():
        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", lambda *args, **kw: opened.append(args) or connect(*args, **kw))
            codes.append(backup.command(["restore", str(archive), *options], library))

    _, _, err = serve(library, during=restore)

    assert codes == [1] and "in use" in err
    assert opened == []


@pytest.mark.parametrize("error", [errno.ENOTSUP, errno.ENOLCK])
def test_a_disk_without_file_locks_is_refused(library, archive, new, run, serve, monkeypatch, error):  # noqa: F811
    import fcntl

    def fail(handle, operation):
        raise OSError(error, os.strerror(error))
    monkeypatch.setattr(fcntl, "flock", fail)
    served = []

    for code, _, err in (serve(library, lambda: served.append(1)), run("restore", archive, library=new),
                         run("backup", new.parent / "b.tar", library=library)):
        assert code == 1 and "cannot be locked" in err
    assert served == [] and files(new) == {} and not (new.parent / "b.tar").exists()


@posix
def test_a_lock_file_of_another_user_is_not_ignored(library, serve):  # noqa: F811
    (library / ".rag-lock").touch()
    (library / ".rag-lock").chmod(0)
    if os.access(library / ".rag-lock", os.R_OK):
        pytest.skip("root may open every file")
    served = []

    code, _, err = serve(library, lambda: served.append(1))

    assert code == 1 and "cannot be locked" in err and served == []


@pytest.mark.parametrize("stage", ["ingest", "transcribe", "index"])
@pytest.mark.parametrize("course", ["", "courses/2"])
def test_a_stage_that_outlives_the_app_still_keeps_a_restore_away(library, archive, run, stage, course):  # noqa: F811
    (library / course).mkdir(parents=True, exist_ok=True)
    script = (f"import time; from rag_assistant import {stage} as stage; "
              "stage.run = lambda: (print('writing', flush=True), time.sleep(100)); stage.main()")
    process = subprocess.Popen([sys.executable, "-c", script], cwd=library / course, stdout=subprocess.PIPE,
                               text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
    try:
        assert process.stdout.readline().strip() == "writing"
        assert not (library / "courses" / ".rag-lock").exists() and not (library / "courses/2/.rag-lock").exists()
        for args in (("restore", archive, "--replace"), ("backup", library.parent / "b.tar")):
            code, _, err = run(*args, library=library)
            assert code == 1 and "in use" in err
    finally:
        process.kill()
        process.communicate()
    assert run("backup", library.parent / "b.tar", library=library)[0] == 0


def test_a_library_that_lies_in_a_folder_named_courses_is_its_own(tmp_path):
    folder = tmp_path / "courses" / "101"
    folder.mkdir(parents=True)

    subprocess.run([sys.executable, "-c", "from rag_assistant import ingest; ingest.run = lambda: 0; ingest.main()"],
                   cwd=folder, check=True, timeout=60, env={**os.environ, "PYTHONPATH": str(ROOT)})

    assert [path.name for path in folder.iterdir()] == [".rag-lock"]
    assert not (tmp_path / ".rag-lock").exists()


# -- who can read what a restore leaves ---------------------------------------

@posix
def test_a_restored_library_and_the_old_one_are_private(archive, tmp_path, run):  # noqa: F811
    library = tmp_path / "other"    # noqa: F811
    old_umask = os.umask(0o022)
    try:
        add_lecture(library, "own.mp4")
        store.Store(library / store.DB_NAME).create_user("own", "hash", "student")
        assert run("restore", archive, "--replace", library=library)[0] == 0
        assert os.umask(0o022) == 0o022     # as the caller had it
        query(library / store.DB_NAME, "CREATE TABLE later (a)")
    finally:
        os.umask(old_umask)

    aside, = library.glob(f"{backup.SET_ASIDE}*")
    assert aside.stat().st_mode & 0o777 == 0o700
    assert (library / store.DB_NAME).stat().st_mode & 0o777 == 0o600
    assert (library / "jsons").stat().st_mode & 0o777 == 0o700


@posix
def test_so_is_a_database_that_the_archive_did_not_have(tmp_path, new, run):  # noqa: F811
    add_lecture(tmp_path / "plain")
    old_umask = os.umask(0o022)
    try:
        assert run("backup", tmp_path / "b.tar", library=tmp_path / "plain")[0] == 0
        assert run("restore", tmp_path / "b.tar", library=new)[0] == 0
    finally:
        os.umask(old_umask)

    assert (new / store.DB_NAME).stat().st_mode & 0o777 == 0o600


@posix
def test_recovery_makes_the_folder_for_the_old_library_private_too(archive, tmp_path, run, serve, monkeypatch):  # noqa: F811
    library = tmp_path / "other"    # noqa: F811
    add_lecture(library, "own.mp4")
    cut_short(run, monkeypatch, archive, library, 0, "--replace")
    for aside in library.glob(f"{backup.SET_ASIDE}*"):
        aside.rmdir()
    old_umask = os.umask(0o022)
    try:
        assert serve(library)[0] == 0
    finally:
        os.umask(old_umask)

    assert _aside(library).stat().st_mode & 0o777 == 0o700


# -- a backup is one state ----------------------------------------------------

def test_a_backup_is_refused_while_the_app_runs(library, tmp_path, run, serve):  # noqa: F811
    replies = []

    assert serve(library, lambda: replies.append(cli("backup", tmp_path / "b.tar", library=library)))[0] == 0

    assert replies[0].returncode == 1 and "Stop the app" in replies[0].stderr
    assert not (tmp_path / "b.tar").exists()
    assert run("backup", tmp_path / "b.tar", library=library)[0] == 0


def _replace_unnoticed(library):  # noqa: F811
    """Another file of the same size and time: neither says that it changed."""
    path = library / "jsons" / "1_intro.mp4.mp3.json"
    stat, twin = path.stat(), library / "twin"
    twin.write_bytes(path.read_bytes().replace(b"first", b"later"))
    os.utime(twin, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(twin, path)


def _rewrite_unnoticed(library):  # noqa: F811
    """The same file, written in place, with its size and time put back."""
    path = library / "jsons" / "1_intro.mp4.mp3.json"
    stat = path.stat()
    path.write_bytes(path.read_bytes().replace(b"first", b"later"))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


@pytest.mark.parametrize("change", [
    lambda library: (library / "videos" / "late.mp4").write_bytes(b"copied in by hand"),  # noqa: F811
    lambda library: (library / "audios" / "1_intro.mp4.mp3").unlink(),  # noqa: F811
    lambda library: add_lecture(library / "courses" / "9"),  # noqa: F811
    pytest.param(_replace_unnoticed, marks=posix),
    pytest.param(_rewrite_unnoticed, marks=posix),
], ids=["added", "removed", "new course", "replaced", "rewritten"])
def test_files_that_change_during_a_backup_stop_it(library, tmp_path, run, monkeypatch, change):  # noqa: F811
    """At the end, when every file has been copied: the database is older than the change."""
    digest = backup._manifest_digest

    def late(manifest):
        if not late.done:
            late.done = True
            change(library)
        return digest(manifest)
    late.done = False
    monkeypatch.setattr(backup, "_manifest_digest", late)

    code, _, err = run("backup", tmp_path / "b.tar", library=library)

    assert code == 1 and "changed" in err
    assert not (tmp_path / "b.tar").exists() and leftovers(tmp_path) == []


@pytest.mark.parametrize("spoil", [
    lambda library: (library / "embedding_matrix.meta.json").unlink(),  # noqa: F811
    lambda library: (library / "embedding_matrix.meta.json").write_text('{"corpus_id": "other"}', encoding="utf-8"),  # noqa: F811
    lambda library: (library / "embedding_matrix.npy").unlink(),  # noqa: F811
])
def test_an_index_whose_files_do_not_belong_together_is_not_saved(library, tmp_path, run, spoil):  # noqa: F811
    spoil(library)

    code, _, err = run("backup", tmp_path / "b.tar", library=library)

    assert code == 1 and "search index" in err and "Process videos" in err
    assert not (tmp_path / "b.tar").exists()


# -- Moodle links -------------------------------------------------------------

def test_links_made_before_a_restore_open_nothing_after_it(library, tmp_path, new, run):  # noqa: F811
    query(library / store.DB_NAME, "DELETE FROM users")
    before = site(library, tmp_path)
    old_link = link_path(before, 1)
    assert run("backup", tmp_path / "b.tar", library=library)[0] == 0
    lost = make_course(teacher_client(before), "Made after the backup")
    lost_link = link_path(before, lost)
    assert launch_client(before).get(lost_link, follow_redirects=False).status_code == 303

    assert run("restore", tmp_path / "b.tar", library=new)[0] == 0

    query(new / store.DB_NAME, "DELETE FROM users")
    after = site(new, tmp_path)
    assert make_course(teacher_client(after), "Another course") == lost     # the number is used again
    for link in (old_link, lost_link):
        assert launch_client(after).get(link, follow_redirects=False).status_code == 403
        keyless = link.replace(link[link.index("&key="):link.index("&sig=")], "")
        assert launch_client(after).get(keyless, follow_redirects=False).status_code == 403
    assert launch_client(after).get(link_path(after, lost), follow_redirects=False).status_code == 303


def test_a_backup_does_not_end_the_links_of_the_library_it_copies(library, tmp_path, run):  # noqa: F811
    query(library / store.DB_NAME, "DELETE FROM users")
    link = link_path(site(library, tmp_path), 1)

    assert run("backup", tmp_path / "b.tar", library=library)[0] == 0

    query(library / store.DB_NAME, "DELETE FROM users")
    assert launch_client(site(library, tmp_path)).get(link, follow_redirects=False).status_code == 303


def test_the_operator_is_told_to_make_new_links(archive, new, run):  # noqa: F811
    assert "Moodle" in run("restore", archive, library=new)[1]


# -- the finished archive -----------------------------------------------------

def test_a_file_that_appears_at_the_last_moment_is_not_overwritten(library, tmp_path, run, monkeypatch):  # noqa: F811
    output = tmp_path / "b.tar"

    def just_before(move):
        def moved(source, target, **options):
            if Path(target) == output:
                output.write_bytes(b"somebody else's file")
            move(source, target, **options)
        return moved

    for name in ("rename", "replace", "link"):
        monkeypatch.setattr(os, name, just_before(getattr(os, name)))
    code, _, err = run("backup", output, library=library)

    assert code == 1 and "already exists" in err
    assert output.read_bytes() == b"somebody else's file" and leftovers(tmp_path) == []


@posix
def test_a_disk_that_cannot_promise_that_is_refused_at_once(library, tmp_path, run, monkeypatch):  # noqa: F811
    def link(source, target, **options):
        raise OSError(errno.ENOTSUP, "Operation not supported")
    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(backup, "_copy_database", lambda *args: pytest.fail("the copy had begun"))

    code, _, err = run("backup", tmp_path / "b.tar", library=library)

    assert code == 1 and "another disk" in err
    assert not (tmp_path / "b.tar").exists() and leftovers(tmp_path) == []


@pytest.mark.parametrize("limit,value", [("MANIFEST_LIMIT", 128), ("FILES_LIMIT", 3)])
def test_a_library_too_large_to_restore_is_not_backed_up(library, tmp_path, run, monkeypatch, limit, value):  # noqa: F811
    monkeypatch.setattr(backup, limit, value, raising=False)

    code, _, err = run("backup", tmp_path / "b.tar", library=library)

    assert code == 1 and "could not be restored" in err
    assert not (tmp_path / "b.tar").exists() and leftovers(tmp_path) == []


@posix
@pytest.mark.parametrize("name", ["videos", "jsons", "courses", "courses/2", "courses/2/videos", store.DB_NAME])
def test_a_linked_folder_is_refused_and_not_followed(library, tmp_path, run, name):  # noqa: F811
    query(library / store.DB_NAME, "INSERT INTO courses (id, title) VALUES (2, 'Second')")
    add_lecture(library / "courses" / "2")
    os.rename(library / name, tmp_path / "outside")
    (library / name).symlink_to(tmp_path / "outside")

    code, _, err = run("backup", tmp_path / "b.tar", library=library)

    assert code == 1 and "link" in err and name in err
    assert not (tmp_path / "b.tar").exists()


# -- databases of another version ---------------------------------------------

def test_a_change_that_the_app_was_killed_in_is_not_backed_up(library, tmp_path, new, run):  # noqa: F811
    """Half of it is in webapp.db already, and the way back is in the journal beside it."""
    database = library / store.DB_NAME
    query(database, "CREATE TABLE filler AS WITH RECURSIVE n(i) AS "
                    "(SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 2000) SELECT i, hex(zeroblob(200)) AS x FROM n")
    subprocess.run([sys.executable, "-c", (
        "import os, sqlite3, sys; db = sqlite3.connect(sys.argv[1], isolation_level=None); "
        "db.execute('PRAGMA cache_size = 5'); db.execute('BEGIN'); "
        "db.execute(\"UPDATE users SET username = 'half'\"); "
        "db.execute('UPDATE filler SET x = hex(randomblob(200))'); os._exit(0)"), str(database)], check=True)
    assert (library / f"{store.DB_NAME}-journal").stat().st_size > 0

    assert run("backup", tmp_path / "b.tar", library=library)[0] == 0
    assert run("restore", tmp_path / "b.tar", library=new)[0] == 0

    assert query(new / store.DB_NAME, "SELECT username FROM users") == [("teacher",)]
    assert query(new / store.DB_NAME, "SELECT count(*) FROM filler WHERE x != hex(zeroblob(200))") == [(0,)]


def test_a_library_of_a_newer_app_is_not_backed_up(library, tmp_path, run):  # noqa: F811
    query(library / store.DB_NAME, f"PRAGMA user_version = {backup.DATA_VERSION}")

    code, _, err = run("backup", tmp_path / "b.tar", library=library)

    assert code == 1 and "newer version" in err
    assert not (tmp_path / "b.tar").exists()


def test_the_database_is_asked_for_its_version_and_not_only_the_manifest(library, archive, new, run):  # noqa: F811
    database = library / store.DB_NAME
    query(database, f"PRAGMA user_version = {backup.DATA_VERSION}")
    data = database.read_bytes()

    def swap(members):
        members[0] = member("library/webapp.db", data)

    def describe(manifest):
        entry = manifest["files"][0]
        manifest["size"] += len(data) - entry["size"]
        entry.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())

    rebuild(archive, describe, swap)
    code, _, err = run("restore", archive, library=new)

    assert code == 1 and "version" in err
    assert files(new) == {}


# -- archives made to exhaust the computer ------------------------------------

def test_a_manifest_that_gives_the_database_another_known_version_is_refused(
        archive, new, run, monkeypatch):  # noqa: F811
    monkeypatch.setattr(backup, "DATA_VERSION", backup.DATA_VERSION + 1)
    rebuild(archive, lambda manifest: manifest.update(data_version=backup.DATA_VERSION))

    code, _, err = run("restore", archive, library=new)

    assert code == 1 and "another data version" in err
    assert files(new) == {}


def _oversized(kind):
    """An archive whose first header says that a name of 200 MB follows."""
    def write(path):
        info = tarfile.TarInfo("long")
        info.type, info.size = kind, 200 * 1024 * 1024
        with open(path, "wb") as handle:
            handle.write(info.tobuf(tarfile.USTAR_FORMAT))
            handle.truncate(info.size + 20480)
    return write


def _many_small(path):
    """A long chain of extended headers, each for the next."""
    info = tarfile.TarInfo("x")
    info.type, info.size = tarfile.XHDTYPE, 60 * 1024
    record = b"%d a=%s\n" % (info.size, b"x" * (info.size - 9))
    assert len(record) == info.size
    path.write_bytes((info.tobuf(tarfile.USTAR_FORMAT) + record) * 900)


@pytest.mark.parametrize("write", [
    _oversized(tarfile.XHDTYPE), _oversized(tarfile.XGLTYPE), _oversized(tarfile.GNUTYPE_LONGNAME),
    _oversized(tarfile.GNUTYPE_LONGLINK), _many_small,
], ids=["pax", "global", "long name", "long link", "chain"])
def test_huge_headers_are_refused_before_they_are_read(tmp_path, new, run, write):  # noqa: F811
    write(tmp_path / "x.tar")
    tracemalloc.start()
    try:
        refused(run, tmp_path / "x.tar", new, "header")
        assert tracemalloc.get_traced_memory()[1] < 16 * 1024 * 1024
    finally:
        tracemalloc.stop()


def test_a_global_header_is_refused(archive, new, run):  # noqa: F811
    data = archive.read_bytes()
    archive.write_bytes(tarfile.TarInfo.create_pax_global_header({"comment": "hidden"}) + data)

    refused(run, archive, new, "header")


def test_an_archive_of_too_many_files_is_refused(archive, new, run, monkeypatch):  # noqa: F811
    monkeypatch.setattr(backup, "FILES_LIMIT", 3, raising=False)

    refused(run, archive, new, "too many files")


def test_a_malformed_header_is_an_error_and_not_a_traceback(archive, new, run):  # noqa: F811
    for body in (b"99 path=x\n", b"no length\n", b"11 size=-9\n", b"13 size=nine\n", b"\xff" * 30):
        info = tarfile.TarInfo("x")
        info.type, info.size = tarfile.XHDTYPE, len(body)
        plain = tarfile.TarInfo("library/videos/x.mp4").tobuf(tarfile.USTAR_FORMAT)
        archive.write_bytes(info.tobuf(tarfile.USTAR_FORMAT) + body.ljust(512, b"\0") + plain + b"\0" * 10240)

        refused(run, archive, new)


def test_a_huge_record_of_a_video_is_not_loaded(library, tmp_path, new, run, monkeypatch):  # noqa: F811
    record = library / "audios" / "1_intro.mp4.mp3.source.json"
    record.write_text(json.dumps(json.loads(record.read_text(encoding="utf-8")) | {"pad": "x" * 40_000_000}),
                      encoding="utf-8")
    assert run("backup", tmp_path / "b.tar", library=library)[0] == 0
    tracemalloc.start()
    try:
        assert run("restore", tmp_path / "b.tar", library=new)[0] == 0
        assert tracemalloc.get_traced_memory()[1] < 24 * 1024 * 1024
    finally:
        tracemalloc.stop()


# -- disk space ---------------------------------------------------------------

def test_the_space_for_every_copy_of_the_database_is_counted(tmp_path, new, run, monkeypatch):  # noqa: F811
    library = tmp_path / "lib"  # noqa: F811
    library.mkdir()
    store.Store(library / store.DB_NAME).create_user("teacher", "hash", "administrator")
    with closing(sqlite3.connect(library / store.DB_NAME)) as db, db:
        db.execute("CREATE TABLE big (data BLOB)")
        db.execute("INSERT INTO big VALUES (zeroblob(4000000))")
    archive = tmp_path / "b.tar"    # noqa: F811
    assert run("backup", archive, library=library)[0] == 0
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda path: usage._replace(free=backup.SPARE_BYTES + 6_000_000))

    code, _, err = run("backup", tmp_path / "c.tar", library=library)
    assert code == 1 and "Not enough free disk space" in err
    code, _, err = run("restore", archive, library=new)
    assert code == 1 and "Not enough free disk space" in err


# -- a manifest that is well formed JSON and still wrong ----------------------

@pytest.mark.parametrize("change", [
    lambda manifest: manifest.update(format=True),
    lambda manifest: manifest.update(format=1.0),
    lambda manifest: manifest.update(data_version=True),
    lambda manifest: manifest["files"][0].update(mtime_ns=True),
    lambda manifest: manifest.update(created="today \x1b[2J"),
    lambda manifest: manifest.update(created="2026-01-31T10:00:00"),
    lambda manifest: manifest.update(videos_left_out=["videos/\x1b[2J"]),
    lambda manifest: manifest.update(videos_left_out=["../../x.mp4"]),
    lambda manifest: manifest.update(videos_left_out=["webapp.db"]),
    lambda manifest: manifest.update(videos_left_out=["videos/intro.mp4"]),
    lambda manifest: manifest.update(videos_left_out=["videos/a.mp4", "videos/a.mp4"]),
])
def test_a_manifest_with_wrong_values_is_refused(archive, new, run, change):  # noqa: F811
    rebuild(archive, change)

    refused(run, archive, new)


def test_a_manifest_that_makes_sense_but_was_changed_is_refused(archive, new, run):  # noqa: F811
    rebuild(archive, lambda manifest: manifest.update(created="2020-01-01T00:00:00+00:00"), sign=False)

    refused(run, archive, new, "its checksum is wrong")


@posix
def test_control_characters_in_a_name_are_not_sent_to_the_terminal(library, tmp_path, new, run):  # noqa: F811
    (library / "videos" / "a\x1b[2J\n.mp4").write_bytes(b"x")

    assert run("backup", tmp_path / "b.tar", "--without-videos", library=library)[0] == 0
    code, out, _ = run("restore", tmp_path / "b.tar", library=new)

    assert code == 0 and "\x1b" not in out and "a\\x1b[2J\\n.mp4" in out


def test_a_password_changed_after_the_backup_is_the_old_one_again(library, tmp_path, new, run):  # noqa: F811
    """Documented, not hidden: accounts and files go back together."""
    assert run("backup", tmp_path / "b.tar", library=library)[0] == 0
    query(library / store.DB_NAME, "UPDATE users SET password_hash = 'newer'")
    add_lecture(library, "later.mp4", PASSWORD.encode())

    assert run("restore", tmp_path / "b.tar", library=new)[0] == 0

    assert query(new / store.DB_NAME, "SELECT password_hash FROM users") == [("hash",)]
    assert os.listdir(new / "videos") == ["intro.mp4"]
