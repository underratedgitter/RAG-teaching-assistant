"""Copy a whole library into one file, and put it back: `webapp.py backup` and `webapp.py restore`.

The archive is a plain tar: every file under `library/`, then `manifest.json`,
which lists each file's size and SHA-256. The manifest is written last, so an
archive that was cut off has none.

Both commands need the library to themselves (see library_lock.py). A backup
looks at every file before and after it copies them and is dropped if anything
changed, so it is one state of the library that really existed. It is read back
with the checks of a restore before it gets its name. Only the names listed
below are ever read, because by default the library is the folder that also
holds the code and perhaps a .env file.

A restore checks the whole archive, writes it to a new folder inside the
library and then moves it into place. The moves are listed in a small file
first; if they are cut short, the next start of the app finishes them. It does
that only if every file is where those moves would have left it. Otherwise it
changes nothing and says so.
"""
import argparse
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import sqlite3
import stat
import sys
import tarfile
import tempfile
import time
from contextlib import closing, contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

from .index import CACHE_DIR
from .library_lock import COURSES, JOURNAL, BackupError, locked
from .media import is_video
from .store import DB_NAME, DEFAULT_COURSE, SCHEMA_VERSION, Store
from .vectorstore import STORE_NAME

FORMAT = 1                  # of the archive
DATA_VERSION = SCHEMA_VERSION + 1   # of the library inside it: 1 more than the newest user_version of webapp.db
PREFIX = "library/"
MANIFEST = "manifest.json"

FOLDERS = ("videos", "audios", "jsons", CACHE_DIR)      # the files directly inside them
INDEX_FILES = ("chunks.json", "embedding_matrix.npy", "embedding_matrix.meta.json")
DATABASES = tuple(name + suffix for name in (STORE_NAME, DB_NAME) for suffix in ("", "-journal", "-wal", "-shm"))
# Everything in the library folder that belongs to a library. The journals go with
# their database: SQLite would apply one left behind to the next file of that name.
ENTRIES = (*FOLDERS, *INDEX_FILES, COURSES, *DATABASES)

STAGING = ".rag-restore-"
BACKUP_STAGING = ".rag-backup-"
SET_ASIDE = "library-before-restore-"

CHUNK = 1024 * 1024
SPARE_BYTES = 64 * CHUNK    # free space to leave on the disk
FILE_OVERHEAD = 8192        # disk space a file takes besides its content: headers, manifest, rounding
MANIFEST_LIMIT = 16 * CHUNK
FILES_LIMIT = 50_000        # files in one archive
HEADER_LIMIT = 64 * 1024    # what the archive may say about one file before its content
RECORD_LIMIT = 64 * 1024    # of a restore's plan, and of the record of an audio file's video
PATH_LIMIT = 512
DATABASE_WAIT = 60          # seconds to wait for another program to let go of a database

_COURSE_FILE = re.compile(
    rf"(?:{COURSES}/[1-9][0-9]*/)?(?:(?:{'|'.join(map(re.escape, FOLDERS))})/[^/]+"
    rf"|{'|'.join(map(re.escape, (*INDEX_FILES, STORE_NAME)))})", re.DOTALL)
_NOT_ON_WINDOWS = re.compile(
    r'[\x00-\x1f<>:"|?*\\]|[. ]$|^(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(?:\.|$)', re.IGNORECASE)


# -- one library, one backup or restore at a time -----------------------------

@contextmanager
def _alone(root):
    """Have the library to oneself, after finishing a restore that was cut short."""
    with locked(root, exclusive=True):
        if _finish_restore(root):
            print("Finished a restore that had been interrupted.")
        for name in ENTRIES:
            _check_kind(root / name)
        yield


@contextmanager
def library_in_use(root):
    """Keep a backup and a restore away while the library is used, after finishing one that was cut short."""
    root = Path(root).resolve()
    while True:
        with locked(root, exclusive=False):
            if not os.path.lexists(root / JOURNAL):
                yield
                return
        with _alone(root):
            pass


# -- small file helpers -------------------------------------------------------

class _Hashing:
    """A file being read, and the SHA-256 of what was read."""

    def __init__(self, handle):
        self._handle = handle
        self._digest = hashlib.sha256()

    def read(self, size=-1):
        data = self._handle.read(size)
        self._digest.update(data)
        return data

    def hexdigest(self):
        return self._digest.hexdigest()


def _is_kind(path):
    """Whether a library's entry is the plain file or the folder its name stands for, and no link."""
    is_file = path.name in (*INDEX_FILES, *DATABASES)
    return ((path.is_file() if is_file else path.is_dir())
            and os.path.normcase(os.path.realpath(path)) == os.path.normcase(path))


def _check_kind(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    is_file = path.name in (*INDEX_FILES, *DATABASES)
    ok = stat.S_ISREG(info.st_mode) if is_file else stat.S_ISDIR(info.st_mode)
    if not (ok and os.path.normcase(os.path.realpath(path)) == os.path.normcase(path)):
        raise BackupError(f"{path} is a link, or not the kind of file that belongs there, so nothing was done. "
                          "Put the real file or folder in its place.")


def _show(text):
    """Text for the terminal: a file name can hold characters that would control it."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)


def _write_text(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def _sync_folder(path):
    """Make renames in a folder survive a power cut, where the system can."""
    if os.name == "nt":
        return
    folder = os.open(path, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def _need_space(folder, needed):
    free = shutil.disk_usage(folder).free
    if free < needed + SPARE_BYTES:
        raise BackupError(f"Not enough free disk space in {folder}: "
                          f"{_size(needed + SPARE_BYTES)} needed, {_size(free)} free.")


def _size(count):
    return f"{count / 1e9:.1f} GB" if count >= 1e9 else f"{count / 1e6:.1f} MB"


def _has_content(root):
    """Whether a library folder holds anything a person put there.

    The app makes empty folders and a database with one empty course as soon
    as it starts; that alone is not content.
    """
    for name in ENTRIES:
        path = root / name
        if name.startswith(DB_NAME) or not os.path.lexists(path):
            continue
        if not path.is_dir() or any(path.iterdir()):
            return True
    database = root / DB_NAME
    if not os.path.lexists(database):
        return False
    try:
        with closing(sqlite3.connect(f"{database.as_uri()}?mode=rw", uri=True, timeout=10)) as db:
            return bool(db.execute(
                "SELECT EXISTS (SELECT 1 FROM users) OR EXISTS (SELECT 1 FROM jobs) "
                "OR EXISTS (SELECT 1 FROM courses WHERE id != ?)", (DEFAULT_COURSE,)).fetchone()[0])
    except sqlite3.Error:
        return True     # not a database this app can read, so not one to replace unasked


# -- backup -------------------------------------------------------------------

def _copy_database(source, target):
    """Copy a database that may be in use, as it is between two transactions."""
    deadline = time.monotonic() + DATABASE_WAIT

    def progress(status, remaining, total):
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) and time.monotonic() > deadline:
            raise BackupError(f"{source} stayed locked by another program. Try again later.")

    target.unlink(missing_ok=True)
    try:
        with (closing(sqlite3.connect(f"{source.as_uri()}?mode=rw", uri=True, timeout=10)) as live,
              closing(sqlite3.connect(target)) as copy):
            live.backup(copy, progress=progress)
            problem = copy.execute("PRAGMA quick_check").fetchone()[0]
    except sqlite3.Error as e:
        problem = str(e)
    if problem != "ok":
        hint = (" It only holds search data: move it away and run `python webapp.py migrate-index`."
                if source.name == STORE_NAME else "")
        raise BackupError(f"{source} could not be copied: {problem}.{hint}")


def _look(root):
    """What there is to copy: ({path: what shows a change of that file}, paths that are not plain files)."""
    found, other = {}, []
    courses = root / COURSES
    numbers = sorted(name for name in os.listdir(courses) if re.fullmatch("[1-9][0-9]*", name)) \
        if courses.exists() else []
    for course in ("", *(f"{COURSES}/{number}/" for number in numbers)):
        _check_kind(root / course)
        for name in (*FOLDERS, *INDEX_FILES, STORE_NAME):
            _check_kind(root / course / name)
            paths = [course + name] if (root / course / name).exists() else []
            if paths and name in FOLDERS:
                paths = [f"{course}{name}/{entry}" for entry in sorted(os.listdir(root / course / name))
                         if not entry.endswith(".partial")]
            for path in paths:
                info = (root / path).lstat()
                if stat.S_ISREG(info.st_mode):
                    found[path] = info.st_size, info.st_mtime_ns, info.st_ino, info.st_ctime_ns
                else:
                    other.append(path)
    return found, other


def _index_agrees(folder):
    """Whether the index files belong together; processing replaces them one after another."""
    if not any((folder / name).exists() for name in INDEX_FILES):
        return True
    try:
        chunks, matrix, meta = INDEX_FILES
        ids = [json.loads((folder / name).read_text(encoding="utf-8"))["corpus_id"] for name in (chunks, meta)]
        return ids[0] == ids[1] and (folder / matrix).exists()
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _in_videos(path):
    return "/videos/" in f"/{path}"


def _add(tar, path, source, mtime_ns):
    """Stream one file into the archive; its manifest entry."""
    with open(source, "rb") as handle:
        info = tarfile.TarInfo(PREFIX + path)
        info.size, info.mode = os.fstat(handle.fileno()).st_size, 0o600
        # Spelled out, because tarfile would round it: the pipeline knows a video by its exact time.
        info.pax_headers = {"mtime": f"{mtime_ns // 10 ** 9}.{mtime_ns % 10 ** 9:09d}"}
        reader = _Hashing(handle)
        tar.addfile(info, reader)
    return {"path": path, "size": info.size, "sha256": reader.hexdigest(), "mtime_ns": mtime_ns}


def _manifest_digest(manifest):
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _course_folders(database, root, say):
    """The path of each course in the copied database, "" for the library folder itself."""
    ids = []
    if database.exists():
        with closing(sqlite3.connect(database)) as db:
            ids = [row[0] for row in db.execute(
                "SELECT id FROM courses WHERE id != ? ORDER BY id", (DEFAULT_COURSE,))]
    paths = [f"{COURSES}/{course}/" for course in ids]
    for folder in sorted((root / COURSES).glob("*")):
        if folder.is_dir() and f"{COURSES}/{folder.name}/" not in paths:
            say(f"[WARNING] Left out: {_show(str(folder))} belongs to no course in {DB_NAME}.")
    return ["", *paths]


def _publish(source, target):
    """Give a finished file its name, unless something has that name: no check beforehand could promise that."""
    try:
        if os.name == "nt":
            os.rename(source, target)       # refuses a name that is taken, only on Windows
        else:
            os.link(source, target)
    except FileExistsError:
        raise BackupError(f"{target} already exists. Choose a new name; a backup is never overwritten.") from None
    except OSError as e:
        raise BackupError(f"A backup cannot be saved safely in {target.parent} ({e.strerror}). Save it on "
                          "another disk of this computer, then copy it.") from e


def backup(root, output, videos=True, say=print):
    """Write the library in `root` to the new file `output`."""
    root, output = Path(root).resolve(), Path(output).absolute()
    if os.path.lexists(output):
        raise BackupError(f"{output} already exists. Choose a new name; a backup is never overwritten.")
    if not output.parent.is_dir():
        raise BackupError(f"There is no folder {output.parent}.")
    with _alone(root):
        if not _has_content(root):
            raise BackupError(f"The library in {root} is empty. Set RAG_LIBRARY to the library's folder.")
        # Only its owner can open this folder. The archive gets its name when it is complete.
        work = Path(tempfile.mkdtemp(prefix=BACKUP_STAGING, dir=output.parent))
        try:
            (work / "probe").touch()
            _publish(work / "probe", work / "probed")       # to know now, not after an hour of copying
            manifest = _write_archive(root, work, videos, say)
            say("Checking the backup...")
            try:
                with open(work / "archive", "rb") as handle:
                    _check_archive(handle)
            except BackupError as e:
                raise BackupError(f"No backup was made, because it could not be restored: {e}") from e
            _publish(work / "archive", output)
            _sync_folder(output.parent)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return manifest


def _write_archive(root, work, videos, say):
    before = _look(root)
    seen, other = before
    database = 0
    for name in DATABASES:
        if name.startswith(DB_NAME):
            with suppress(FileNotFoundError):
                database += (root / name).stat().st_size
    # Databases are copied, and that of the app brought up to date, before they go into the archive.
    _need_space(work, sum(info[0] for path, info in seen.items() if videos or not _in_videos(path))
                + sum(info[0] for path, info in seen.items() if path.endswith(STORE_NAME))
                + 3 * database + FILE_OVERHEAD * len(seen))
    copy, store_copy = work / DB_NAME, work / STORE_NAME
    files, missing = [], []
    try:
        if (root / DB_NAME).exists():
            _copy_database(root / DB_NAME, copy)
            _prepare_database(copy)
        courses = _course_folders(copy, root, say)
        for course in courses:
            if not _index_agrees(root / course):
                raise BackupError(f"The search index in {root / course} is not complete, so no backup was made. "
                                  "Start the app, press Process videos, and back up when that is done.")

        def of_a_course(path):
            return (path[:path.index("/", len(COURSES) + 1) + 1] if path.startswith(f"{COURSES}/") else "") in courses

        for path in filter(of_a_course, other):
            say(f"Left out, a folder or a link: {_show(str(root / path))}")
            if _in_videos(path) and is_video(path):
                missing.append(path)
        with (open(work / "archive", "xb") as raw,
              tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT, copybufsize=CHUNK) as tar):
            if copy.exists():
                files.append(_add(tar, DB_NAME, copy, time.time_ns()))
            for path in filter(of_a_course, seen):
                if _in_videos(path) and not videos:
                    missing.append(path)
                    continue
                source = root / path
                if path.endswith(STORE_NAME):
                    _copy_database(source, store_copy)
                    source = store_copy
                files.append(_add(tar, path, source, seen[path][1]))
            manifest = {
                "format": FORMAT, "data_version": _data_version(copy) if copy.exists() else DATA_VERSION,
                "created": datetime.now(UTC).isoformat(timespec="seconds"),
                "size": sum(entry["size"] for entry in files), "files": files, "videos_left_out": missing,
            }
            manifest["manifest_sha256"] = _manifest_digest(manifest)
            body = json.dumps(manifest, indent=1).encode()
            info = tarfile.TarInfo(MANIFEST)
            info.size, info.mode, info.mtime = len(body), 0o600, int(time.time())
            tar.addfile(info, io.BytesIO(body))
            tar.close()     # writes the end mark, which must be on disk too
            raw.flush()
            os.fsync(raw.fileno())
    finally:
        # The database was copied between the two looks, so all of it is from one moment.
        if _look(root) != before:
            raise BackupError(f"The library in {root} changed while it was being copied, so no backup was made. "
                              "Let no other program write to it, then try again.")
    return manifest


# -- restore: checking the archive --------------------------------------------

def _check_path(path):
    """Refuse a file name that could land outside the library, or is not part of one."""
    parts = path.split("/")
    if (path.startswith(("/", "\\")) or re.match(r"[A-Za-z]:[/\\]", path) or "\0" in path
            or len(path) > PATH_LIMIT or any(part in ("", ".", "..") for part in parts)):
        raise BackupError(f"The archive holds an unsafe path: {path!r}.")
    if path != DB_NAME and not _COURSE_FILE.fullmatch(path):
        raise BackupError(f"The archive holds {path!r}, which is not part of a library.")
    if os.name == "nt" and any(_NOT_ON_WINDOWS.search(part) for part in parts):
        raise BackupError(f"Windows cannot store a file named {path!r}. Restore on another system, "
                          "or rename the file in the original library and back up again.")


def _is_count(value):
    return type(value) is int and value >= 0        # True is an int as well


def _check_entries(manifest):
    """Whether everything in a manifest is of the kind a backup writes; it may raise instead."""
    files, missing = manifest["files"], manifest["videos_left_out"]
    for path in missing:
        _check_path(path)
    paths = {entry["path"] for entry in files}
    return (all(_is_count(entry["size"]) and type(entry["path"]) is str and type(entry["sha256"]) is str
                and type(entry["mtime_ns"]) is int and abs(entry["mtime_ns"]) < 2 ** 63 for entry in files)
            and _is_count(manifest["size"]) and manifest["size"] == sum(entry["size"] for entry in files)
            and len(paths) == len(files) and len(set(missing)) == len(missing) and not paths & set(missing)
            and all(_in_videos(path) and is_video(path) for path in missing)
            and datetime.fromisoformat(manifest["created"]).utcoffset() is not None
            and datetime.fromisoformat(manifest["created"]).isoformat(timespec="seconds") == manifest["created"])


def _read_manifest(body):
    """The archive's manifest, if this app can use the archive it describes."""
    damaged = "The archive's manifest is damaged."
    try:
        manifest = json.loads(body)
        version, data = manifest["format"], manifest["data_version"]
        if type(version) is not int or version != FORMAT:
            raise BackupError(f"The archive has the unknown format version {version!r}; this app reads {FORMAT}.")
        if manifest["manifest_sha256"] != _manifest_digest(manifest):
            raise BackupError("The archive's manifest is damaged: its checksum is wrong.")
        if not _is_count(data) or not 1 <= data <= DATA_VERSION:
            raise BackupError(f"The archive has the unknown data version {data!r}; this app reads up to "
                              f"{DATA_VERSION}. Restore it with the version of the app that made it, or a newer one.")
        if not _check_entries(manifest):
            raise BackupError(damaged)
    except (ValueError, LookupError, TypeError, AttributeError, OverflowError, RecursionError) as e:
        raise BackupError(damaged) from e
    return manifest


class _Headers:
    """The archive as tarfile may read it: only so many bytes for the headers of each file."""

    def __init__(self, handle):
        self._handle = handle
        self.seek, self.tell = handle.seek, handle.tell
        self.left = HEADER_LIMIT

    def read(self, size):
        self.left -= size
        if self.left < 0:
            raise BackupError("The archive is damaged or was not made by this app: a header is too long.")
        return self._handle.read(size)


def _list_archive(handle):
    """Where each file lies in the archive: {name: (offset, size)}. The files themselves are not read."""
    found, headers = {}, _Headers(handle)
    try:
        tar = tarfile.open(fileobj=headers, mode="r:", encoding="utf-8")
        while member := tar.next():
            name = member.name
            if tar.pax_headers:
                raise BackupError("The archive was not made by this app: it has a header for all files.")
            if member.size < 0 or len(name) > len(PREFIX) + PATH_LIMIT:
                raise BackupError("The archive is damaged or was not made by this app: a header makes no sense.")
            if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.issparse():
                raise BackupError(f"The archive holds {name!r}, which is not a plain file "
                                  "(a link, a device or a folder).")
            if name in found:
                raise BackupError(f"The archive holds {name!r} twice.")
            if len(found) > FILES_LIMIT:
                raise BackupError(f"The archive holds too many files; this app reads {FILES_LIMIT}.")
            found[name] = member.offset_data, member.size
            tar.members = []        # tarfile would keep them all
            headers.left = HEADER_LIMIT
    except (tarfile.TarError, OSError, EOFError, ValueError, LookupError, TypeError, ArithmeticError,
            RecursionError) as e:
        raise BackupError(f"The archive is not a backup, or is damaged or cut off ({_show(str(e))}).") from e
    return found


def _check_archive(handle):
    """Read the whole archive and compare it with its manifest: (manifest, {path: offset})."""
    found = _list_archive(handle)
    for name in found:
        if name != MANIFEST:
            _check_path(name.removeprefix(PREFIX))
            if not name.startswith(PREFIX):
                raise BackupError(f"The archive holds {name!r}, which is not part of a library.")
    if next(reversed(found), None) != MANIFEST:
        raise BackupError("The archive does not end with a manifest: it is damaged, cut off, or not "
                          "a file made by `webapp.py backup`.")
    offset, size = found.pop(MANIFEST)

    # A tar ends with two blocks of zeros; anything else there is missing or added data.
    handle.seek(offset + -(-size // 512) * 512)
    zeros = 0
    while block := handle.read(CHUNK):
        if block.count(0) != len(block):
            raise BackupError("The archive is damaged: there is data after its end.")
        zeros += len(block)
    if zeros < 1024:
        raise BackupError("The archive is cut off: its end is missing.")

    if size > MANIFEST_LIMIT:
        raise BackupError("The archive's manifest is damaged: it is too long.")
    handle.seek(offset)
    manifest = _read_manifest(handle.read(size))
    members = {name.removeprefix(PREFIX): place for name, place in found.items()}
    expected = {entry["path"]: entry for entry in manifest["files"]}
    if extra := members.keys() - expected.keys():
        raise BackupError(f"The archive holds a file that is not in its manifest: {min(extra)!r}.")
    if lost := expected.keys() - members.keys():
        raise BackupError(f"The archive is damaged: {min(lost)!r} is missing.")
    for path, entry in expected.items():
        offset, size = members[path]
        if size != entry["size"]:
            raise BackupError(f"The archive is damaged: the size of {path!r} is wrong.")
        _unpack(handle, offset, entry)
    return manifest, {path: offset for path, (offset, _) in members.items()}


def _unpack(handle, offset, entry, out=None):
    """Read one file of the archive, into `out` if there is one, and check it."""
    handle.seek(offset)
    reader, left = _Hashing(handle), entry["size"]
    while left and (data := reader.read(min(CHUNK, left))):
        left -= len(data)
        if out:
            out.write(data)
    if left or reader.hexdigest() != entry["sha256"]:
        raise BackupError(f"The archive is damaged: the checksum of {entry['path']!r} is wrong.")


# -- restore: writing and switching over --------------------------------------

def _write_library(handle, offsets, manifest, staging):
    """Unpack the checked archive into the new folder `staging`; whether the library has accounts."""
    for entry in manifest["files"]:
        target = staging / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(target, "xb") as out:
                _unpack(handle, offsets[entry["path"]], entry, out)
                out.flush()
                os.fsync(out.fileno())
        except FileExistsError:
            raise BackupError(f"This disk cannot tell {entry['path']!r} from another file in the archive "
                              "whose name differs only in capitals or accents.") from None
        os.utime(target, ns=(entry["mtime_ns"], entry["mtime_ns"]))
    _keep_video_times(manifest, staging)
    database = staging / DB_NAME
    if database.exists() and _data_version(database) != manifest["data_version"]:
        raise BackupError(f"The archive is damaged: its {DB_NAME} has another data version than its manifest says.")
    accounts = _prepare_database(database)
    with closing(sqlite3.connect(database)) as db:
        # A new number for this library, which ends the links made before; see launch.py.
        db.execute(f"PRAGMA application_id = {1 + secrets.randbelow(2 ** 31 - 1)}")
    return accounts


def _keep_video_times(manifest, staging):
    """Correct the record of each audio file's video where this disk rounded the video's time.

    The pipeline compares the two and would otherwise convert and transcribe every video again.
    """
    times = {entry["path"]: entry["mtime_ns"] for entry in manifest["files"]}
    for entry in manifest["files"]:
        path = entry["path"]
        folder, audio, name = path.rpartition("audios/")
        if not audio or not name.endswith(".source.json") or entry["size"] > RECORD_LIMIT:
            continue
        try:
            record = json.loads((staging / path).read_text(encoding="utf-8"))
            video = f"{folder}videos/{record['source']}"
            if times.get(video) != record["mtime_ns"]:
                continue
            actual = (staging / video).stat().st_mtime_ns
        except (ValueError, KeyError, TypeError, RecursionError):
            continue    # not a record the pipeline would use either
        if actual != record["mtime_ns"]:
            _write_text(staging / path, json.dumps(record | {"mtime_ns": actual}))


def _data_version(path):
    """The data version of a database, which the database itself records."""
    try:
        with closing(sqlite3.connect(path)) as db:
            return db.execute("PRAGMA user_version").fetchone()[0] + 1
    except sqlite3.Error as e:
        raise BackupError(f"{DB_NAME} cannot be used: {e}.") from e


def _prepare_database(path):
    """Make a copied database safe to start with, nobody signed in and no run waiting; whether it has accounts."""
    version = _data_version(path)
    if not 1 <= version <= DATA_VERSION:
        raise BackupError(f"{DB_NAME} was made by a newer version of the app: its data version is {version}, and "
                          f"this app knows up to {DATA_VERSION}. Use the newer version.")
    try:
        with closing(sqlite3.connect(path)) as db:
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise BackupError(f"{DB_NAME} is damaged.")
        Store(path)     # also brings one made by an older version up to date
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("DELETE FROM sessions")
            db.execute("UPDATE jobs SET state = 'failed', message = ? WHERE state IN ('queued', 'running')",
                       ("Not finished when the backup was made. Press Process videos to go on.",))
            return bool(db.execute("SELECT EXISTS (SELECT 1 FROM users)").fetchone()[0])
    except sqlite3.Error as e:
        raise BackupError(f"{DB_NAME} cannot be used: {e}.") from e


def _refuse_content(root, replace):
    if not replace and _has_content(root):
        raise BackupError(f"The library in {root} already has content, so nothing was restored. "
                          "Restore into an empty folder, or add --replace to move the old library aside.")


def restore(root, archive, replace=False, say=print):
    """Put the library in `archive` into `root`: (manifest, where the old files went or None, has it accounts)."""
    root = Path(root).resolve()
    with open(archive, "rb") as handle:
        if root.is_dir():       # to say so now; what counts is the check below
            with _alone(root):
                _refuse_content(root, replace)
        say("Checking the archive...")
        manifest, offsets = _check_archive(handle)
        root.mkdir(parents=True, exist_ok=True)
        with _alone(root):
            _refuse_content(root, replace)
            for stale in sorted(root.glob(f"{STAGING}*")):
                say(f"[WARNING] {_show(str(stale))} was left by a restore that was stopped, or is not from this "
                    "app. It is not used: delete it if you do not need it.")
            database = sum(entry["size"] for entry in manifest["files"] if entry["path"] == DB_NAME)
            _need_space(root, manifest["size"] + 2 * database + FILE_OVERHEAD * len(offsets))
            say(f"Restoring {len(offsets)} files, {_size(manifest['size'])}...")
            staging = root / (STAGING + secrets.token_hex(8))
            staging.mkdir(0o700)
            try:
                accounts = _write_library(handle, offsets, manifest, staging)
                _plan_switch(root, staging)
            except BaseException:
                if not os.path.lexists(root / JOURNAL):
                    shutil.rmtree(staging, ignore_errors=True)
                raise
            plan = _finish_restore(root)
    return manifest, root / plan["set_aside"] if plan["old"] else None, accounts


def _plan_switch(root, staging):
    """Write down which entries to move. From here on the restore will be finished, not undone."""
    plan = json.dumps({
        "staging": staging.name,
        "set_aside": f"{SET_ASIDE}{time.strftime('%Y%m%d-%H%M%S')}-{staging.name.removeprefix(STAGING)}",
        "old": [name for name in ENTRIES if os.path.lexists(root / name)],
        "new": [name for name in ENTRIES if (staging / name).exists()]})
    # The second copy stays with the new files: it shows that the plan is about them.
    for name in ("plan", JOURNAL):
        _write_text(staging / name, plan)
    for folder, _, _ in os.walk(staging):
        _sync_folder(folder)
    os.rename(staging / "plan", root / JOURNAL)
    _sync_folder(root)


def _unclear(root, problem):
    return BackupError(f"A restore of {root} was cut short, and it is not clear how to finish it: {problem}. "
                       "Nothing was changed. Do not delete anything; see \"When a restore cannot be finished\" "
                       "in docs/BACKUP.md.")


def _read_record(path):
    """The text of a small plain file."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > RECORD_LIMIT:
        raise ValueError("not a file this app wrote")
    return path.read_text(encoding="utf-8")


def _read_plan(root):
    """The plan of the restore that was cut short, if it can only be one that this app wrote."""
    try:
        text = _read_record(root / JOURNAL)
        plan = json.loads(text)
        token = re.fullmatch(re.escape(STAGING) + "([0-9a-f]{16})", plan["staging"])[1]
        ours = (re.fullmatch(rf"{SET_ASIDE}[0-9]{{8}}-[0-9]{{6}}-{token}", plan["set_aside"])
                and all(names == [name for name in ENTRIES if name in names] for names in (plan["old"], plan["new"]))
                and _is_kind(root / plan["staging"]) and _read_record(root / plan["staging"] / JOURNAL) == text)
    except (OSError, ValueError, LookupError, TypeError, RecursionError):
        ours = False
    if not ours:
        raise _unclear(root, f"{JOURNAL} and the folder of new files that belongs to it do not fit together")
    return plan


def _moves_done(root, plan):
    """How many moves of the plan were made. Every entry must be where that many moves put it."""
    old, new, aside, staging = plan["old"], plan["new"], root / plan["set_aside"], root / plan["staging"]
    try:
        in_aside = set(os.listdir(aside)) if os.path.lexists(aside) else set()
        in_staging = set(os.listdir(staging)) - {JOURNAL}
        in_root = {name for name in ENTRIES if os.path.lexists(root / name)}
    except OSError as e:
        raise _unclear(root, e) from e
    done = len(in_aside) + len(new) - len(in_staging)
    out = min(done, len(old))
    into = done - out
    expected = ((aside, in_aside, set(old[:out])), (staging, in_staging, set(new[into:])),
                (root, in_root, {*old[out:], *new[:into]}))
    for folder, there, wanted in expected:
        for name in sorted(there ^ wanted):
            raise _unclear(root, f"{_show(name)} is {'missing from' if name in wanted else 'unexpected in'} {folder}")
        if os.path.lexists(folder) and not _is_kind(folder):
            raise _unclear(root, f"{folder} is a link")
        for name in sorted(there):
            if not _is_kind(folder / name):
                raise _unclear(root, f"{folder / name} is a link, or not the kind of file that belongs there")
    return done


def _finish_restore(root):
    """Do the moves of a planned restore that are not done yet; its plan, or None if there is none."""
    if not os.path.lexists(root / JOURNAL):
        return None
    plan = _read_plan(root)
    done = _moves_done(root, plan)
    staging, aside = root / plan["staging"], root / plan["set_aside"]
    try:
        if plan["old"]:
            aside.mkdir(0o700, exist_ok=True)
        moves = [*((root, aside, name) for name in plan["old"]), *((staging, root, name) for name in plan["new"])]
        for source, target, name in moves[done:]:
            os.rename(source / name, target / name)
            _sync_folder(target)        # so that a power cut cannot undo one move and keep a later one
            _sync_folder(source)
        (root / JOURNAL).unlink()
        _sync_folder(root)
    except OSError as e:
        raise BackupError(f"The restore is not finished: {e}. Close every program that uses {root}, then "
                          "start the app: it finishes the restore first. Until then, do not move or delete "
                          "anything there.") from e
    with suppress(OSError):     # what is left of it does no harm
        (staging / JOURNAL).unlink()
        staging.rmdir()
    return plan


# -- the commands -------------------------------------------------------------

def _backup_command(args, root):
    manifest = backup(root, args.output, videos=not args.without_videos)
    print(f"Wrote {args.output}: {len(manifest['files'])} files, {_size(manifest['size'])}.")
    if manifest["videos_left_out"]:
        print(f"Videos that are not in it: {len(manifest['videos_left_out'])}. "
              "Keep them, or a full backup, as well.")
    print("It holds names and password hashes: keep it where only you can read it. Settings are not in it; "
          "keep RAG_LAUNCH_SECRET and your other settings separately.")


def _restore_command(args, root):
    manifest, aside, accounts = restore(root, args.input, args.replace)
    print(f"Restored the library of {manifest['created']} into {root}.")
    if aside:
        print(f"What was there before is in {aside}.")
    if accounts:
        print("Everyone has to sign in again. Set RAG_ACCOUNTS=1 when you start the app: "
              "without it there is no sign-in and every course is open.\n"
              "Links to courses that were made before, such as those in Moodle, no longer work: make new ones.")
    if manifest["videos_left_out"]:
        print("[WARNING] These videos are not in the backup. Put them back before you press Process videos, "
              "which takes a lecture without its video out of the search:")
        for path in manifest["videos_left_out"]:
            print(f"  {_show(path)}")


def command(argv, root):
    """`backup OUTPUT [--without-videos]` or `restore INPUT [--replace]`; the exit code."""
    parser = argparse.ArgumentParser(prog="python webapp.py")
    commands = parser.add_subparsers(required=True)
    save = commands.add_parser("backup", help="copy the library into one new file")
    save.add_argument("output", metavar="OUTPUT")
    save.add_argument("--without-videos", action="store_true", help="leave the video files out")
    save.set_defaults(run=_backup_command)
    load = commands.add_parser("restore", help="check a backup and put it into an empty library")
    load.add_argument("input", metavar="INPUT")
    load.add_argument("--replace", action="store_true",
                      help="move a library that has content aside instead of refusing")
    load.set_defaults(run=_restore_command)
    args = parser.parse_args(argv)
    # A file name the console cannot show must not stop the command.
    sys.stdout.reconfigure(errors="backslashreplace")
    umask = os.umask(0o077)     # what either command writes is for the user who runs it
    try:
        args.run(args, root)
    except (BackupError, OSError) as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("[ERROR] Stopped before it was done.", file=sys.stderr)
        return 130
    finally:
        os.umask(umask)
    return 0
