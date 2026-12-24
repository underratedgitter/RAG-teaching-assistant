"""A whole class from a CSV file: a username and a course in each row.

The file is first compared with the accounts (`make_plan`), which changes
nothing: how many accounts are new, who is to be enrolled, and what is wrong in
which row. An import does what the plan says in one transaction, or nothing at
all when any row has a problem. It only ever adds: students who have no account
yet, and enrollments. What an existing account is called, may do and signs in
with stays as it is, so the same file a second time changes nothing.

Each new student gets a random one-time password (see passwords.py). Hashing
them takes a while, so it is done before the write lock is taken; the plan is
then made again under the lock, since the accounts may have changed meanwhile.
The passwords are given out once, as a CSV file, and never stored or logged.
"""
import argparse
import csv
import getpass
import io
import os
import re
import sqlite3
import sys
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from . import passwords
from .access import Access, check_username
from .store import DB_NAME, AccessChanged, Roster, Store

MAX_BYTES = 1024 * 1024
MAX_ROWS = 1000
_DELIMITERS = ",;"          # Excel writes a semicolon where the comma is the decimal sign
_COLUMNS = ("username", "course")
_SHOWN = 60                 # characters of a cell repeated in a message
_FORMULA = re.compile(r"\s*[=+\-@]")


class ClassFileError(ValueError):
    """The file as a whole cannot be used."""


class ClassFileTooLarge(ClassFileError):
    pass


class ClassRefused(Exception):
    """Nothing was imported, and why."""


@dataclass(frozen=True)
class Row:
    number: int             # as a spreadsheet counts: the header is row 1
    username: str
    course: str
    problems: tuple[str, ...]


@dataclass(frozen=True)
class ClassFile:
    rows: tuple[Row, ...]
    delimiter: str
    ignored: tuple[str, ...]        # columns that are not used


@dataclass(frozen=True)
class Plan:
    """What an import would do. Rows with a problem are in no count."""

    new: tuple[str, ...]                            # usernames that have no account
    enrollments: tuple[tuple[str, int, str], ...]   # (username, course id, course title) still to make
    unchanged: int                                  # rows that are true already
    problems: tuple[tuple[int, str], ...]           # (row number, what is wrong)

    def summary(self) -> dict[str, object]:
        existing = {name.lower() for name, _, _ in self.enrollments} - {name.lower() for name in self.new}
        return {"new_accounts": len(self.new), "existing_accounts": len(existing),
                "enrollments": len(self.enrollments), "unchanged_rows": self.unchanged,
                "problems": [{"row": number, "problem": problem} for number, problem in self.problems]}


# reading the file

class Upload:
    """Bound memory and physical lines as chunks arrive, including split CRLF pairs."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.breaks = 0

    def add(self, chunk: bytes) -> None:
        if not chunk:
            return
        if len(self.data) + len(chunk) > MAX_BYTES:
            raise ClassFileTooLarge(f"The file is larger than {MAX_BYTES // 1024} KB.")
        if self.data.endswith(b"\r") and chunk.startswith(b"\n"):
            self.breaks -= 1
        self.breaks += chunk.count(b"\n") + chunk.count(b"\r") - chunk.count(b"\r\n")
        lines = self.breaks + int(not chunk.endswith((b"\r", b"\n")))
        if lines > MAX_ROWS + 1:
            raise ClassFileTooLarge(f"The file has more than {MAX_ROWS} lines after the header: split it.")
        self.data.extend(chunk)


def _shown(text: str) -> str:
    """A cell for a message: short, and without characters that would act on a terminal."""
    text = "".join(c if c.isprintable() or c in "\u200c\u200d" else "?" for c in text)
    return text if len(text) <= _SHOWN else text[:_SHOWN - 3] + "..."


def _title_key(title: str) -> str:
    """Titles that look the same are the same, however they were typed."""
    return " ".join(unicodedata.normalize("NFC", title).casefold().split())


def _decode(data: bytes) -> str:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Excel's plain "CSV" is in the Windows code page. A wrong guess only makes a title nobody has.
        text = data.decode("cp1252", errors="replace")
    if "\0" in text:
        raise ClassFileError('This is not a CSV file that can be read: save it as "CSV UTF-8".')
    return text


def _records(text: str, delimiter: str) -> Iterator[list[str]]:
    # Strict, or a quote that is never closed would swallow the rows after it without a word.
    return csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)


def _header(text: str) -> tuple[str, list[str]]:
    """(delimiter, column names) from the first row."""
    for delimiter in _DELIMITERS:
        try:
            names = [cell.strip().lower() for cell in next(_records(text, delimiter), [])]
        except csv.Error:
            continue  # a quoted header with the other delimiter
        if all(names.count(column) == 1 for column in _COLUMNS):
            return delimiter, names
    raise ClassFileError("The first row must name the columns: username and course, once each.")


def _row(number: int, cells: list[str], names: list[str]) -> Row:
    cells = [cell.strip() for cell in cells]
    username, course = (cells[at] if at < len(cells) else "" for at in map(names.index, _COLUMNS))
    problems = []
    if not username:
        problems.append("The username is missing.")
    else:
        try:
            check_username(username)
        except ValueError as e:
            problems.append(f'"{_shown(username)}" is not allowed. {e}')
    if not course:
        problems.append("The course is missing.")
    if any(cells[len(names):]):
        problems.append("There are more cells than columns: put quotes around a course title that has a comma "
                        "or semicolon in it.")
    return Row(number, username, course, tuple(problems))


def read_class(data: bytes) -> ClassFile:
    """The rows of a CSV file as Excel or Google Sheets saves it; ClassFileError if it cannot be used."""
    text = _decode(data)
    rows: list[Row] = []
    try:
        delimiter, names = _header(text)
        for number, cells in enumerate(_records(text, delimiter), 1):
            if number == 1 or not any(cell.strip() for cell in cells):
                continue
            rows.append(_row(number, cells, names))
    except csv.Error as e:
        raise ClassFileError(f"The file is not a proper CSV file ({e}).") from None
    if not rows:
        raise ClassFileError("The file names no students.")
    ignored = tuple(_shown(name) for name in names if name and name not in _COLUMNS)
    return ClassFile(tuple(rows), delimiter, ignored)


# what an import would do

def make_plan(file: ClassFile, roster: Roster) -> Plan:
    courses: dict[str, list[tuple[int, str]]] = {}
    for course_id, title in roster.courses:
        courses.setdefault(_title_key(title), []).append((course_id, title))
    listed: dict[tuple[str, str], int] = {}
    new: dict[str, str] = {}
    enrollments: list[tuple[str, int, str]] = []
    problems: list[tuple[int, str]] = []
    unchanged = 0
    for row in file.rows:
        name, title = row.username.lower(), _title_key(row.course)
        found, role = courses.get(title, []), roster.roles.get(name)
        wrong = list(row.problems)
        if name and title and listed.setdefault((name, title), row.number) != row.number:
            wrong.append(f"{_shown(row.username)} is listed for this course in row {listed[name, title]} already.")
        if title and not found:
            wrong.append(f'There is no course called "{_shown(row.course)}".')
        if len(found) > 1:
            wrong.append(f'{len(found)} courses are called "{_shown(row.course)}": '
                         "enroll their students on the page.")
        if role is not None and role != "student":
            wrong.append(f"{_shown(row.username)} has the role {role}. Only students can be enrolled.")
        if wrong:
            problems += [(row.number, problem) for problem in wrong]
            continue
        course_id, title = found[0]
        if (name, course_id) in roster.enrolled:
            unchanged += 1
            continue
        if role is None:
            new.setdefault(name, row.username)
        enrollments.append((new.get(name, row.username), course_id, title))
    return Plan(tuple(new.values()), tuple(enrollments), unchanged, tuple(problems))


def _names(file: ClassFile) -> set[str]:
    return {row.username.lower() for row in file.rows if row.username}


def preview(store: Store, file: ClassFile) -> Plan:
    return make_plan(file, store.roster(_names(file)))


def _refuse_problems(plan: Plan) -> None:
    if plan.problems:
        number, problem = plan.problems[0]
        more = len(plan.problems) - 1
        raise ClassRefused(f"Nothing was imported. Row {number}: {problem}"
                           + (f" ({more} more: preview the file to see them.)" if more else ""))


# importing

FirstPasswords = dict[str, tuple[str, str]]     # by username: a one-time password and its hash


def prepare(access: Access, file: ClassFile) -> FirstPasswords:
    """The slow part, which holds no lock and changes nothing: passwords for the accounts to be made."""
    plan = preview(access.store, file)
    _refuse_problems(plan)
    return access.first_passwords(plan.new)


def carry_out(store: Store, file: ClassFile, first: FirstPasswords, by: dict[str, object],
              keep: Callable[[str], None] | None = None) -> tuple[Plan, str]:
    """Import all of the file or, with an exception, nothing: (what was done, the first passwords as CSV).

    `keep`, if given, gets the passwords before anything is final, so an
    import whose passwords cannot be saved does not happen.
    """
    done: list[tuple[Plan, str]] = []

    def decide(roster: Roster) -> tuple[list[tuple[str, str]], list[tuple[str, int]]]:
        plan = make_plan(file, roster)
        _refuse_problems(plan)
        if not first.keys() >= set(plan.new):
            raise ClassRefused("Nothing was imported: an account in the file was deleted meanwhile. Try again.")
        text = _passwords_csv(file.delimiter, plan, first) if plan.new else ""
        if keep is not None and text:
            keep(text)
        done.append((plan, text))
        return ([(name, first[name][1]) for name in plan.new],
                [(name, course_id) for name, course_id, _ in plan.enrollments])

    store.import_class(_names(file), decide, by)
    return done[0]


def _cell(text: str) -> str:
    """Text that a spreadsheet shows as it is, also when it looks like a formula."""
    return "'" + text if _FORMULA.match(text) else text


def _passwords_csv(delimiter: str, plan: Plan, first: FirstPasswords) -> str:
    """Written the way the class file was, and with a byte order mark, so the same program opens it right."""
    courses: dict[str, list[str]] = {name: [] for name in plan.new}
    for name, _, title in plan.enrollments:
        if name in courses:
            courses[name].append(title)
    out = io.StringIO()
    writer = csv.writer(out, delimiter=delimiter)
    writer.writerow(["username", "first password", "courses"])
    for name, titles in courses.items():
        writer.writerow([_cell(cell) for cell in (name, first[name][0], " | ".join(titles))])
    return "\ufeff" + out.getvalue()


# the routes

class ClassImport:
    """The two routes an administrator imports with; each takes the CSV file as the request's body."""

    def __init__(self, access: Access):
        self._access = access

    def router(self) -> APIRouter:
        router = APIRouter()
        administrator = [Depends(self._access.administrator)]
        router.add_api_route("/users/import/preview", self._preview, methods=["POST"], dependencies=administrator)
        router.add_api_route("/users/import", self._import, methods=["POST"], dependencies=administrator)
        return router

    async def _preview(self, request: Request) -> dict[str, object]:
        file = await _receive(request)
        plan = await run_in_threadpool(preview, self._access.store, file)
        return {**plan.summary(), "ignored_columns": file.ignored}

    async def _import(self, request: Request, response: Response) -> dict[str, object]:
        file = await _receive(request)
        try:
            first = await run_in_threadpool(prepare, self._access, file)
            if await request.is_disconnected():
                # A closed browser, or a proxy that gave up waiting: nobody would get the passwords.
                raise ClassRefused("Nothing was imported: the connection was closed.")
            plan, text = await run_in_threadpool(
                carry_out, self._access.store, file, first, request.state.actor)
        except ClassRefused as e:
            raise HTTPException(409, str(e)) from None
        response.headers["Cache-Control"] = "no-store"
        return {**plan.summary(), "ignored_columns": file.ignored, "passwords_csv": text}


async def _receive(request: Request) -> ClassFile:
    """The class file in the request's body, reading no more of it than is allowed."""
    try:
        declared = request.headers.get("content-length", "")
        if declared.isascii() and declared.isdigit() and (len(declared) > 20 or int(declared) > MAX_BYTES):
            raise ClassFileTooLarge(f"The file is larger than {MAX_BYTES // 1024} KB.")
        upload = Upload()
        async for chunk in request.stream():
            upload.add(chunk)
        return await run_in_threadpool(read_class, bytes(upload.data))
    except ClassFileTooLarge as e:
        raise HTTPException(413, str(e)) from None
    except ClassFileError as e:
        raise HTTPException(422, str(e)) from None


# the command

def import_class_command(argv: list[str], root: str) -> int:
    parser = argparse.ArgumentParser(prog="python webapp.py import-class", allow_abbrev=False)
    parser.add_argument("source", metavar="CLASS.csv")
    parser.add_argument("--admin", required=True, metavar="USERNAME")
    parser.add_argument("--passwords", metavar="NEW.csv", help="import and save first passwords (default: preview)")
    args = parser.parse_args(argv)
    target = args.passwords
    database = Path(root) / DB_NAME
    try:
        if not database.is_file():
            raise ClassFileError(f"There is no {database}: is RAG_LIBRARY the library folder?")
        store = Store(database, upgrade=False)
        checked = store.credentials(args.admin)
        password = getpass.getpass("Administrator password: ")
        if not checked or not passwords.verify_password(password, checked[1]):
            raise ClassRefused("Wrong username or password.")
        actor, stored = checked
        if actor["role"] != "administrator":
            raise ClassRefused("Only an administrator can do that.")
        if passwords.is_one_time(stored):
            raise ClassRefused("Choose your own password on the page first.")
        if target is not None and os.path.lexists(target):
            raise ClassFileError(f"{target} exists already: name a new file for the passwords.")
        with open(args.source, "rb") as source:
            upload = Upload()
            while chunk := source.read(16384):
                upload.add(chunk)
            file = read_class(bytes(upload.data))
        plan = preview(store, file)
        _report(plan, file)
        if plan.problems:
            print("[ERROR] Nothing was imported: correct these rows first.", file=sys.stderr)
            return 1
        if target is None:
            print("Nothing was changed. To import, add: --passwords NEW.csv")
            return 0
        print("Importing...", flush=True)
        _import_to(target, store, file, actor)
    except AccessChanged:
        print("[ERROR] Administrator access changed. Nothing was imported.", file=sys.stderr)
        return 1
    except (EOFError, OSError, ValueError, sqlite3.Error, ClassRefused) as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    return 0


def _report(plan: Plan, file: ClassFile) -> None:
    counts = plan.summary()
    print(f"New accounts: {counts['new_accounts']}\n"
          f"Existing accounts to enroll: {counts['existing_accounts']}\n"
          f"Enrollments to add: {counts['enrollments']}\n"
          f"Rows already in place: {counts['unchanged_rows']}")
    if file.ignored:
        print(f"Columns not used: {', '.join(file.ignored)}")
    for number, problem in plan.problems:
        print(f"Row {number}: {problem}")


def _import_to(target: str, store: Store, file: ClassFile, actor: dict[str, object]) -> None:
    made: list[str] = []

    def keep(text: str) -> None:
        # Only its owner may read it, and a file that is there already is never replaced.
        handle = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        made.append(target)
        with open(handle, "w", encoding="utf-8", newline="") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())

    try:
        plan, _ = carry_out(store, file, prepare(Access(store, True, None), file), by=actor, keep=keep)
    except BaseException:
        for path in made:       # it has the passwords of accounts that were not made
            os.unlink(path)
        raise
    print(f"Imported: {len(plan.new)} new accounts, {len(plan.enrollments)} enrollments.")
    if made:
        print(f"The first passwords are in {target}: hand them out, then delete the file.")
