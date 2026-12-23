"""Copy a whole library into one file, and put it back: `webapp.py backup` and `webapp.py restore`.

The archive is a plain tar: every file under `library/`, then `manifest.json`,
which lists each file's size and SHA-256. The manifest is written last, so an
archive that was cut off has none.

A backup may run while the app does. Databases are copied with SQLite's online
backup. The other files are copied until two looks at the folder in a row are
the same, so each course is saved as it was at one moment: a file still being
uploaded or made (`.partial`) is left out, a finished one is in. Only the names
listed below are ever read, because by default the library is the folder that
also holds the code and perhaps a .env file.

A restore checks the whole archive, writes it to a new folder inside the
library and then moves it into place. The moves are listed in a small file
first; if they are cut short, the next start of the app finishes them.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tarfile
import tempfile
import time
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .index import CACHE_DIR
from .media import is_video
from .store import DATA_VERSION, DB_NAME, DEFAULT_COURSE, Store
from .vectorstore import STORE_NAME

FORMAT = 1                  # of the archive; DATA_VERSION is that of the library inside it
PREFIX = "library/"
MANIFEST = "manifest.json"

FOLDERS = ("videos", "audios", "jsons", CACHE_DIR)      # the files directly inside them
INDEX_FILES = ("chunks.json", "embedding_matrix.npy", "embedding_matrix.meta.json")
COURSES = "courses"
# Everything in the library folder that belongs to a library. The journals go with
# their database: SQLite would apply one left behind to the next file of that name.
ENTRIES = (*FOLDERS, *INDEX_FILES, COURSES, *(
    name + suffix for name in (STORE_NAME, DB_NAME) for suffix in ("", "-journal", "-wal", "-shm")))

LOCK = ".rag-lock"
JOURNAL = ".rag-restore.json"
STAGING = ".rag-restore-"
BACKUP_STAGING = ".rag-backup-"
SET_ASIDE = "library-before-restore-"

CHUNK = 1024 * 1024
SPARE_BYTES = 64 * CHUNK    # free space to leave on the disk
MANIFEST_LIMIT = 64 * CHUNK
SETTLE_LOOKS = 60           # looks at a course that keeps changing, half a second apart
SETTLE_WAIT = 0.5
DATABASE_WAIT = 60          # seconds to wait for another program to let go of a database
_LOCK_BYTES = 16

_COURSE_FILE = re.compile(
    rf"(?:{COURSES}/[1-9][0-9]*/)?(?:(?:{'|'.join(map(re.escape, FOLDERS))})/[^/]+"
    rf"|{'|'.join(map(re.escape, (*INDEX_FILES, STORE_NAME)))})", re.DOTALL)
_NOT_ON_WINDOWS = re.compile(
    r'[\x00-\x1f<>:"|?*\\]|[. ]$|^(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(?:\.|$)', re.IGNORECASE)


class BackupError(Exception):
    """A backup or restore could not be done; the message is fit to show the user."""


# -- one library, one restore at a time ---------------------------------------

def _try_lock(handle, exclusive):
    """Lock an open file until it is closed; BlockingIOError if someone else holds it."""
    if os.name == "nt":
        import msvcrt
        # Windows has no shared lock here: each reader takes one byte, a restore takes them all.
        for start in ([0] if exclusive else range(_LOCK_BYTES)):
            handle.seek(start)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, _LOCK_BYTES if exclusive else 1)
                return
            except OSError:
                continue
        raise BlockingIOError
    import fcntl
    fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)


@contextmanager
def _locked(root, exclusive):
    try:
        handle = open(root / LOCK, "ab")
    except OSError:
        if exclusive:
            raise
        yield       # a folder that cannot be written to cannot be restored to either
        return
    with handle:
        try:
            _try_lock(handle, exclusive)
        except BlockingIOError:
            raise BackupError(
                "The library is in use. Stop the app (and any backup of it), then try again." if exclusive
                else "A restore of this library is running. Wait until it is done.") from None
        except OSError:
            pass    # a disk without file locks
        yield


@contextmanager
def library_in_use(root):
    """Keep a restore away while the library is used, after finishing one that was cut short."""
    root = Path(root).resolve()
    if (root / JOURNAL).exists():
        with _locked(root, exclusive=True):
            _finish_restore(root)
        print("Finished a restore that had been interrupted.")
    with _locked(root, exclusive=False):
        yield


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


def _signature(stat):
    return stat.st_size, stat.st_mtime_ns


def _look(folder):
    """The finished files of one course: ({name: signature}, names that are not plain files)."""
    found, left_out = {}, []
    names = [f"{name}/{entry}" for name in FOLDERS if (folder / name).is_dir()
             for entry in sorted(os.listdir(folder / name)) if not entry.endswith(".partial")]
    for name in (*names, *INDEX_FILES, STORE_NAME):
        path = folder / name
        try:
            stat = path.lstat()
        except FileNotFoundError:
            continue
        if path.is_file() and not path.is_symlink():
            found[name] = _signature(stat)
        else:
            left_out.append(name)
    return found, left_out


def _index_agrees(folder):
    """Whether the index files belong together; they are replaced one after another."""
    if not any((folder / name).exists() for name in INDEX_FILES):
        return True
    try:
        chunks, _, meta = INDEX_FILES
        ids = [json.loads((folder / name).read_text(encoding="utf-8"))["corpus_id"] for name in (chunks, meta)]
        return ids[0] == ids[1] and (folder / INDEX_FILES[1]).exists()
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _in_videos(name):
    return name.startswith("videos/")


def _copy_course(folder, staging, say):
    """Copy a course's files, except its videos, as they were at one moment.

    Processing may be adding files meanwhile, so what changed is copied again
    until two looks in a row find the same files. Returns what the last look
    saw, and the videos that are only links.
    """
    copied, previous = {}, None
    for look in range(SETTLE_LOOKS):
        if look > 1:
            time.sleep(SETTLE_WAIT)
        seen, left_out = _look(folder)
        if seen == previous:
            agrees = _index_agrees(staging)
            if agrees or look == SETTLE_LOOKS - 1:
                if not agrees:
                    say(f"[WARNING] The saved index in {folder} is incomplete and is copied as it is. "
                        "Press Process videos to rebuild it.")
                for name in left_out:
                    say(f"Left out, a folder or a link: {folder / name}")
                return seen, [name for name in left_out if _in_videos(name) and is_video(name)]
            continue
        previous = seen
        wanted = {name: signature for name, signature in seen.items() if not _in_videos(name)}
        for name in copied.keys() - wanted.keys():
            (staging / name).unlink()
            del copied[name]
        for name, signature in wanted.items():
            if copied.get(name) == signature:
                continue
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                if name == STORE_NAME:
                    _copy_database(folder / name, target)
                else:
                    with open(folder / name, "rb") as source, open(target, "wb") as out:
                        shutil.copyfileobj(source, out, CHUNK)
            except FileNotFoundError:
                target.unlink(missing_ok=True)
                continue    # moved since it was listed; the next look sees that
            copied[name] = signature
    raise BackupError(f"The files in {folder} kept changing. Try again when processing is done.")


def _add(tar, path, source, mtime_ns, expected=None):
    """Stream one file into the archive; its manifest entry."""
    with open(source, "rb") as handle:
        before = _signature(os.fstat(handle.fileno()))
        info = tarfile.TarInfo(PREFIX + path)
        info.size, info.mode = before[0], 0o600
        # Spelled out, because tarfile would round it: the pipeline knows a video by its exact time.
        info.pax_headers = {"mtime": f"{mtime_ns // 10 ** 9}.{mtime_ns % 10 ** 9:09d}"}
        reader = _Hashing(handle)
        try:
            tar.addfile(info, reader)
        finally:
            after = _signature(os.fstat(handle.fileno()))
            if before != after or before != (expected or before):
                raise BackupError(f"{source} changed while it was being copied. Try again.")
    return {"path": path, "size": before[0], "sha256": reader.hexdigest(), "mtime_ns": mtime_ns}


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
            say(f"[WARNING] Left out: {folder} belongs to no course in {DB_NAME}.")
    return ["", *paths]


def backup(root, output, videos=True, say=print):
    """Write the library in `root` to the new file `output`."""
    root, output = Path(root).resolve(), Path(output).absolute()
    if os.path.lexists(output):
        raise BackupError(f"{output} already exists. Choose a new name; a backup is never overwritten.")
    if not output.parent.is_dir():
        raise BackupError(f"There is no folder {output.parent}.")
    if not root.is_dir():
        raise BackupError(f"There is no library folder {root}. Set RAG_LIBRARY to the library's folder.")
    with library_in_use(root):
        if not _has_content(root):
            raise BackupError(f"The library in {root} is empty. Set RAG_LIBRARY to the library's folder.")
        # Only its owner can open this folder. The archive gets its name when it is complete.
        work = Path(tempfile.mkdtemp(prefix=BACKUP_STAGING, dir=output.parent))
        try:
            manifest = _write_archive(root, work, videos, say)
            if os.path.lexists(output):
                raise BackupError(f"{output} was made by another program meanwhile.")
            os.rename(work / "archive", output)
            _sync_folder(output.parent)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return manifest


def _write_archive(root, work, videos, say):
    staging = work / "files"
    staging.mkdir()
    # The database goes first, so every course and finished run it names is already on disk.
    if (root / DB_NAME).exists():
        _copy_database(root / DB_NAME, staging / DB_NAME)
    folders = _course_folders(staging / DB_NAME, root, say)
    small = large = 0
    for folder in folders:
        for name, (size, _) in _look(root / folder)[0].items():
            if _in_videos(name):
                large += size
            else:
                small += size
    _need_space(work.parent, 2 * small + (large if videos else 0))     # copied to staging, then to the archive

    course_files, files, missing = {}, [], []
    for folder in folders:
        (staging / folder).mkdir(parents=True, exist_ok=True)
        course_files[folder], linked = _copy_course(root / folder, staging / folder, say)
        missing += [folder + name for name in linked]

    with (open(work / "archive", "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as raw,
          tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT, copybufsize=CHUNK) as tar):
        if (staging / DB_NAME).exists():
            files.append(_add(tar, DB_NAME, staging / DB_NAME, time.time_ns()))
        for folder, seen in course_files.items():
            for name, signature in seen.items():
                if not _in_videos(name):
                    files.append(_add(tar, folder + name, staging / folder / name, signature[1]))
                elif videos:
                    files.append(_add(tar, folder + name, root / folder / name, signature[1], signature))
                else:
                    missing.append(folder + name)
        manifest = {
            "format": FORMAT, "data_version": DATA_VERSION,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "size": sum(entry["size"] for entry in files), "files": files, "videos_left_out": missing,
        }
        manifest["manifest_sha256"] = _manifest_digest(manifest)
        body = work / MANIFEST
        body.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        info = tarfile.TarInfo(MANIFEST)
        info.size, info.mode, info.mtime = body.stat().st_size, 0o600, int(time.time())
        with open(body, "rb") as handle:
            tar.addfile(info, handle)
        tar.close()     # writes the end mark, which must be on disk too
        raw.flush()
        os.fsync(raw.fileno())
    return manifest


# -- restore: checking the archive --------------------------------------------

def _check_path(path):
    """Refuse a file name that could land outside the library, or is not part of one."""
    parts = path.split("/")
    if (path.startswith(("/", "\\")) or re.match(r"[A-Za-z]:[/\\]", path) or "\0" in path
            or any(part in ("", ".", "..") for part in parts)):
        raise BackupError(f"The archive holds an unsafe path: {path!r}.")
    if path != DB_NAME and not _COURSE_FILE.fullmatch(path):
        raise BackupError(f"The archive holds {path!r}, which is not part of a library.")
    if os.name == "nt" and any(_NOT_ON_WINDOWS.search(part) for part in parts):
        raise BackupError(f"Windows cannot store a file named {path!r}. Restore on another system, "
                          "or rename the file in the original library and back up again.")


def _is_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _read_manifest(tar, member):
    try:
        if member.size > MANIFEST_LIMIT:
            raise ValueError("too long")
        manifest = json.loads(tar.extractfile(member).read())
        version = manifest["format"]
    except (ValueError, KeyError, TypeError, RecursionError, tarfile.TarError, OSError) as e:
        raise BackupError("The archive's manifest is damaged.") from e
    if version != FORMAT:
        raise BackupError(f"The archive has the unknown format version {version!r}; this app reads {FORMAT}.")
    if manifest.get("manifest_sha256") != _manifest_digest(manifest):
        raise BackupError("The archive's manifest is damaged: its checksum is wrong.")
    data = manifest.get("data_version")
    if not _is_count(data) or not 1 <= data <= DATA_VERSION:
        raise BackupError(f"The archive has the unknown data version {data!r}; this app reads up to "
                          f"{DATA_VERSION}. Restore it with the version of the app that made it, or a newer one.")
    files, missing = manifest.get("files"), manifest.get("videos_left_out")
    if not (isinstance(files, list) and isinstance(missing, list) and all(isinstance(v, str) for v in missing)
            and all(isinstance(entry, dict) and isinstance(entry.get("path"), str)
                    and _is_count(entry.get("size")) and isinstance(entry.get("sha256"), str)
                    and isinstance(entry.get("mtime_ns"), int) and abs(entry["mtime_ns"]) < 2 ** 63
                    for entry in files)
            and manifest.get("size") == sum(entry["size"] for entry in files)
            and isinstance(manifest.get("created"), str)):
        raise BackupError("The archive's manifest is damaged.")
    return manifest


def _check_archive(tar, handle):
    """Read the whole archive and compare it with its manifest: (manifest, {path: member})."""
    try:
        listed = tar.getmembers()
    except (tarfile.TarError, OSError, ValueError, EOFError) as e:
        raise BackupError(f"The archive is damaged or cut off ({e}).") from e
    members, manifest_member = {}, None
    for member in listed:
        name = member.name
        if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.issparse():
            raise BackupError(f"The archive holds {name!r}, which is not a plain file "
                              "(a link, a device or a folder).")
        path = name.removeprefix(PREFIX)
        if name == MANIFEST:
            path = name
        else:
            _check_path(path)
            if path == name:
                raise BackupError(f"The archive holds {name!r}, which is not part of a library.")
        if path in members:
            raise BackupError(f"The archive holds {name!r} twice.")
        members[path] = manifest_member = member
    if manifest_member is None or manifest_member.name != MANIFEST:
        raise BackupError("The archive does not end with a manifest: it is damaged, cut off, or not "
                          "a file made by `webapp.py backup`.")
    del members[MANIFEST]

    # A tar ends with two blocks of zeros; anything else there is missing or added data.
    handle.seek(manifest_member.offset_data + -(-manifest_member.size // 512) * 512)
    zeros = 0
    while block := handle.read(CHUNK):
        if block.count(0) != len(block):
            raise BackupError("The archive is damaged: there is data after its end.")
        zeros += len(block)
    if zeros < 1024:
        raise BackupError("The archive is cut off: its end is missing.")

    manifest = _read_manifest(tar, manifest_member)
    expected = {entry["path"]: entry for entry in manifest["files"]}
    if len(expected) != len(manifest["files"]):
        raise BackupError("The archive's manifest names a file twice.")
    if extra := members.keys() - expected.keys():
        raise BackupError(f"The archive holds a file that is not in its manifest: {min(extra)!r}.")
    if lost := expected.keys() - members.keys():
        raise BackupError(f"The archive is damaged: {min(lost)!r} is missing.")
    for path, entry in expected.items():
        _unpack(tar, members[path], entry, None)
    return manifest, members


def _unpack(tar, member, entry, out):
    """Read one file of the archive, into `out` unless that is None, and check it."""
    try:
        reader = _Hashing(tar.extractfile(member))
        size = 0
        while data := reader.read(CHUNK):
            size += len(data)
            if out is not None:
                out.write(data)
    except tarfile.TarError as e:
        raise BackupError(f"The archive is damaged or cut off ({e}).") from e
    if size != entry["size"] or reader.hexdigest() != entry["sha256"]:
        raise BackupError(f"The archive is damaged: the checksum of {entry['path']!r} is wrong.")


# -- restore: writing and switching over --------------------------------------

def _write_library(tar, members, manifest, staging):
    """Unpack the checked archive into the new folder `staging`."""
    for entry in manifest["files"]:
        target = staging / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(target, "xb") as out:
                _unpack(tar, members[entry["path"]], entry, out)
                out.flush()
                os.fsync(out.fileno())
        except FileExistsError:
            raise BackupError(f"This disk cannot tell {entry['path']!r} from another file in the archive "
                              "whose name differs only in capitals or accents.") from None
        os.utime(target, ns=(entry["mtime_ns"], entry["mtime_ns"]))
    _keep_video_times(manifest, staging)
    _prepare_database(staging / DB_NAME)


def _keep_video_times(manifest, staging):
    """Correct the record of each audio file's video where this disk rounded the video's time.

    The pipeline compares the two and would otherwise convert and transcribe every video again.
    """
    times = {entry["path"]: entry["mtime_ns"] for entry in manifest["files"]}
    for path in times:
        folder, audio, name = path.rpartition("audios/")
        if not audio or not name.endswith(".source.json"):
            continue
        try:
            record = json.loads((staging / path).read_text(encoding="utf-8"))
            video = f"{folder}videos/{record['source']}"
            if times.get(video) != record["mtime_ns"]:
                continue
            actual = (staging / video).stat().st_mtime_ns
        except (ValueError, KeyError, TypeError):
            continue    # not a record the pipeline would use either
        if actual != record["mtime_ns"]:
            (staging / path).write_text(json.dumps(record | {"mtime_ns": actual}), encoding="utf-8")


def _prepare_database(path):
    """Make a restored database safe to start with: nobody signed in and no run waiting."""
    try:
        if path.exists():
            with closing(sqlite3.connect(path)) as db:
                if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise BackupError(f"The archive's {DB_NAME} is damaged.")
        Store(path)     # also brings one made by an older version up to date
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("DELETE FROM sessions")
            db.execute("UPDATE jobs SET state = 'failed', message = ? WHERE state IN ('queued', 'running')",
                       ("Not finished when the backup was made. Press Process videos to go on.",))
    except sqlite3.Error as e:
        raise BackupError(f"The archive's {DB_NAME} cannot be used: {e}.") from e


def _refuse_content(root, replace):
    if not replace and _has_content(root):
        raise BackupError(f"The library in {root} already has content, so nothing was restored. "
                          "Restore into an empty folder, or add --replace to move the old library aside.")


def restore(root, archive, replace=False, say=print):
    """Put the library in `archive` into `root`: (manifest, where the old files went or None)."""
    root = Path(root).resolve()
    with open(archive, "rb") as handle:
        _refuse_content(root, replace)
        say("Checking the archive...")
        try:
            tar = tarfile.open(fileobj=handle, mode="r:")
        except (tarfile.TarError, OSError, ValueError, EOFError) as e:
            raise BackupError(f"{archive} is not a backup, or is damaged or cut off ({e}).") from e
        with tar:
            manifest, members = _check_archive(tar, handle)
            root.mkdir(parents=True, exist_ok=True)
            with _locked(root, exclusive=True):
                _finish_restore(root)
                _refuse_content(root, replace)
                for stale in root.glob(f"{STAGING}*"):
                    shutil.rmtree(stale)    # from a restore that was killed before it switched
                _need_space(root, manifest["size"])
                say(f"Restoring {len(manifest['files'])} files, {_size(manifest['size'])}...")
                staging = Path(tempfile.mkdtemp(prefix=STAGING, dir=root))
                try:
                    _write_library(tar, members, manifest, staging)
                    aside = _plan_switch(root, staging)
                except BaseException:
                    if not (root / JOURNAL).exists():
                        shutil.rmtree(staging, ignore_errors=True)
                    raise
                _finish_restore(root)
    return manifest, aside


def _plan_switch(root, staging):
    """Write down which entries to move. From here on the restore will be finished, not undone."""
    old = [name for name in ENTRIES if os.path.lexists(root / name)]
    base = aside = SET_ASIDE + time.strftime("%Y%m%d-%H%M%S")
    number = 1
    while os.path.lexists(root / aside):
        number += 1
        aside = f"{base}-{number}"
    for folder, _, _ in os.walk(staging):
        _sync_folder(folder)
    plan = staging / JOURNAL
    with open(plan, "w", encoding="utf-8") as handle:
        json.dump({"staging": staging.name, "set_aside": aside, "old": old,
                   "new": [name for name in ENTRIES if (staging / name).exists()]}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.rename(plan, root / JOURNAL)
    _sync_folder(root)
    return root / aside if old else None


def _finish_restore(root):
    """Do the moves of a planned restore that are not done yet, if there is one."""
    journal = root / JOURNAL
    if not journal.exists():
        return
    try:
        plan = json.loads(journal.read_text(encoding="utf-8"))
        staging, aside = root / plan["staging"], root / plan["set_aside"]
        if plan["old"]:
            aside.mkdir(exist_ok=True)
        for name in plan["old"]:
            if not os.path.lexists(aside / name):
                os.rename(root / name, aside / name)
        for name in plan["new"]:
            if (staging / name).exists():
                os.rename(staging / name, root / name)
        for folder in (aside, staging, root):
            if folder.exists():
                _sync_folder(folder)
        journal.unlink()
        shutil.rmtree(staging, ignore_errors=True)
    except (OSError, ValueError, KeyError) as e:
        raise BackupError(f"The restore is not finished: {e}. Close every program that uses {root}, then "
                          "start the app: it finishes the restore first. No file has been lost.") from e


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
    manifest, aside = restore(root, args.input, args.replace)
    print(f"Restored the library of {manifest['created']} into {root}.")
    if aside:
        print(f"What was there before is in {aside}.")
    store = Store(Path(root) / DB_NAME)
    if store.users():
        print("Everyone has to sign in again. Set RAG_ACCOUNTS=1 when you start the app: "
              "without it there is no sign-in and every course is open.")
    if manifest["videos_left_out"]:
        print("[WARNING] These videos are not in the backup. Put them back before you press Process videos, "
              "which takes a lecture without its video out of the search:")
        for path in manifest["videos_left_out"]:
            print(f"  {path}")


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
    try:
        args.run(args, root)
    except (BackupError, OSError) as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("[ERROR] Stopped before it was done.", file=sys.stderr)
        return 130
    return 0
