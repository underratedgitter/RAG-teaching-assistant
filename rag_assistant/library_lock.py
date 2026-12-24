"""One backup or restore of a library, or any number of programs using it, at a time.

Every program that writes to a library holds a shared lock on one file in its
folder for as long as it runs: the app, the desktop window, and each stage of
processing, which can outlive the program that started it. A backup and a
restore hold it alone. The system lets go of a lock when its program ends, however
it ends. Where a lock cannot be had, nothing runs.
"""
import errno
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from .store import DB_NAME

LOCK = ".rag-lock"
JOURNAL = ".rag-restore.json"   # there while a restore is moving files; see backup.py
COURSES = "courses"
_LOCK_BYTES = 1024


class BackupError(Exception):
    """The library cannot be used, saved or restored now; the message is fit to show the user."""


def _try_lock(handle, exclusive):
    """Lock an open file until it is closed; False if another program holds it."""
    if os.name != "nt":
        import fcntl
        try:
            fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True
    import msvcrt
    # Windows has no shared lock here: each user takes one byte, a restore takes them all.
    for start in ([0] if exclusive else range(_LOCK_BYTES)):
        handle.seek(start)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, _LOCK_BYTES if exclusive else 1)
            return True
        except OSError as e:
            if e.errno != errno.EACCES:     # that one means held by another program
                raise
    return False


@contextmanager
def locked(root, exclusive):
    """Hold the library's lock; BackupError if another program is in the way or there is no lock to be had."""
    if not root.is_dir():
        raise BackupError(f"There is no library folder {root}. Set RAG_LIBRARY to the library's folder.")
    try:
        handle = open(root / LOCK, "ab")
        try:
            free = _try_lock(handle, exclusive)
        except BaseException:
            handle.close()
            raise
    except OSError as e:
        raise BackupError(f"The library cannot be locked, so nothing was started: {e.strerror or e} "
                          f"({root / LOCK}). Run this as the user who owns the library, and keep the library "
                          "on a disk of this computer, not in a network folder.") from e
    with handle:
        if not free:
            raise BackupError(
                "The library is in use. Stop the app, wait for its processing to end, and check that no backup "
                "or restore of this library is running. Then try again." if exclusive
                else "A backup or a restore of this library is running. Wait until it is done.")
        yield


def _library_of(folder):
    """The library a stage works for when it runs in `folder`: a course is a folder inside one."""
    if folder.parent.name == COURSES and folder.name.isdecimal() and (folder.parents[1] / DB_NAME).exists():
        return folder.parents[1]
    return folder


def run_stage(run):
    """Run a stage of processing in this folder, as a program that uses its library, and exit with its code."""
    # A console that cannot encode a file name must not take a stage down: print
    # the name with escapes instead of raising UnicodeEncodeError mid-run.
    sys.stdout.reconfigure(errors="backslashreplace")
    root = _library_of(Path.cwd())
    try:
        with locked(root, exclusive=False):
            if os.path.lexists(root / JOURNAL):
                raise BackupError("A restore of this library is not finished. Start the app: it finishes it first.")
            code = run()
    except BackupError as e:
        print(f"[ERROR] {e}")
        code = 1
    if code:
        sys.exit(code)
