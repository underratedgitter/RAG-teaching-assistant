"""A local web app over the pipeline: upload lectures, watch them process, ask, play.

`create_app(library)` serves the library in that folder (`videos/`, `audios/`,
`jsons/` and the saved index) as JSON endpoints plus one static page. It is for
the machine it runs on: the server binds to the loopback address, requests
whose Host is not a loopback name are refused (DNS rebinding), and so are
state-changing requests that carry a foreign Origin (a web page in another tab
posting to localhost). Stages run as the same scripts the window runs, as
subprocesses working in the library folder.
"""
import json
import math
import os
import re
import sys
import threading
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import answer, backup, passwords, vectorstore
from .access import Access, access_changed, create_user_command
from .class_import import ClassImport, import_class_command
from .config import VECTOR_STORE
from .jobs import JobRunner
from .launch import LaunchSettings
from .media import VIDEO_EXTENSIONS, is_video
from .store import DB_NAME, DEFAULT_COURSE, AccessChanged, NewerDatabase, Store

HOST = "127.0.0.1"
STATIC_DIR = Path(__file__).parent / "web_static"
SCRIPT_DIR = Path(__file__).parent.parent

STAGES = (
    ("video_to_mp3.py", "Converting videos"),
    ("mp3_to_json.py", "Transcribing audio"),
    ("preprocess_json.py", "Creating embeddings"),
)

LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "[::1]"}
MAX_NAME_LENGTH = 200
SOURCE_LIMIT = 3            # as many passages as the "Sources:" line names

MEDIA_TYPES = {
    ".mp4": "video/mp4", ".mov": "video/quicktime",
    ".mkv": "video/x-matroska", ".avi": "video/x-msvideo",
}
_MP4_ATOMS = {b"ftyp", b"moov", b"mdat", b"free", b"wide", b"skip", b"pnot"}
_WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", *(f"COM{n}" for n in range(1, 10)),
                    *(f"LPT{n}" for n in range(1, 10))}
_BAD_NAME_CHARS = re.compile(r'[\x00-\x1f\x7f<>:"/\\|?*]')
_AUDIO_NUMBER = re.compile(r"(\d+)_.*\.mp3$")
SIGNATURE_BYTES = 12


def _is_mp4_family(head):
    return head[4:8] in _MP4_ATOMS


def _is_matroska(head):
    return head[:4] == b"\x1a\x45\xdf\xa3"


def _is_avi(head):
    return head[:4] == b"RIFF" and head[8:12] == b"AVI "


# What the first bytes of each accepted container look like. A file renamed to
# .mp4 is not a video the pipeline can use, and is refused at the door.
SIGNATURES = {".mp4": _is_mp4_family, ".mov": _is_mp4_family, ".mkv": _is_matroska, ".avi": _is_avi}


def check_video_name(name):
    """The upload name if it is a plain video file name, else an HTTPException.

    Only a bare file name is accepted: no folders, no drive or stream syntax,
    no hidden or control-character names. The name is then joined to videos/
    by the caller, so nothing the client sends can name another location.
    """
    if (
        not name or len(name) > MAX_NAME_LENGTH or name != name.strip()
        or name.startswith(".") or name.endswith(".") or _BAD_NAME_CHARS.search(name)
        or name.split(".")[0].upper() in _WINDOWS_DEVICES
    ):
        raise HTTPException(400, "That is not a usable file name.")
    if not is_video(name):
        raise HTTPException(
            415, "Only video files are accepted: " + ", ".join(VIDEO_EXTENSIONS) + ".")
    return name


def _name_key(name):
    """The name as a case-insensitive, normalising disk (macOS, Windows) would see it."""
    return unicodedata.normalize("NFC", name).casefold()


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Library:
    """The folder the app serves, and what has been loaded from it."""

    def __init__(self, root, max_upload_bytes, session_factory, course_id, jobs):
        self.root = Path(root).resolve()
        self.videos = self.root / "videos"
        self.audios = self.root / "audios"
        self.max_upload_bytes = max_upload_bytes
        self.session_factory = session_factory
        self.course_id = course_id
        self.jobs = jobs
        self.index = None
        self.index_problem = ""
        self._uploading = set()
        self._lock = threading.Lock()
        self.videos.mkdir(exist_ok=True)
        self._remove_stale_uploads()
        self.reload_index()

    def _remove_stale_uploads(self):
        """Drop partial uploads a crash left behind; they are never videos."""
        for stale in self.videos.glob(".*.partial"):
            stale.unlink(missing_ok=True)

    def reload_index(self):
        try:
            self.index = answer.load_index(self.root)
            self.index_problem = ""
        except answer.IndexRejected as e:
            self.index = None
            self.index_problem = str(e)

    def claim_upload(self, name):
        """Reserve a name for an upload: "" if granted, else why it was refused.

        Names are compared the way a case-insensitive disk would, so two
        uploads can never be given the same file.
        """
        key = _name_key(name)
        with self._lock:
            if self.jobs.active(self.course_id):
                return "Videos are processing; upload when they are done."
            if key in self._uploading:
                return "A video with that name is being uploaded."
            if any(_name_key(entry.name) == key for entry in self.videos.iterdir()):
                return "A video with that name is already uploaded."
            self._uploading.add(key)
            return ""

    def release_upload(self, name):
        with self._lock:
            self._uploading.discard(_name_key(name))

    def start_processing(self, by=None):
        """Queue processing for `by`; "busy", "empty" or "queued"."""
        with self._lock:
            if self._uploading:
                return "busy"
            if not self.video_files():
                return "empty"
            return "queued" if self.jobs.submit(self.course_id, by) else "busy"

    def job_snapshot(self):
        return self.jobs.snapshot(self.course_id)

    def video_files(self):
        return sorted(
            entry for entry in self.videos.iterdir()
            if is_video(entry.name) and entry.is_file() and not entry.is_symlink()
        )

    def video_listing(self):
        listing = []
        for entry in self.video_files():
            try:
                listing.append({"name": entry.name, "size": entry.stat().st_size})
            except OSError:
                continue    # removed since it was listed
        return listing

    def video_for(self, number):
        """The file of lecture `number`, found from the audio the pipeline made.

        The name comes from the converter's own record, never from the request,
        and must be a plain video file directly inside videos/.
        """
        try:
            audio_names = sorted(os.listdir(self.audios))
        except OSError:
            return None
        for audio in audio_names:
            match = _AUDIO_NUMBER.fullmatch(audio)
            if not match or match[1] != str(number):
                continue
            for name in self._source_names(audio):
                path = self.videos / name
                if (
                    name == os.path.basename(name) and is_video(name)
                    and path.is_file() and not path.is_symlink()
                    and path.resolve().parent == self.videos.resolve()
                ):
                    return path
        return None

    def _source_names(self, audio):
        names = []
        try:
            record = json.loads((self.audios / f"{audio}.source.json").read_text(encoding="utf-8"))
            if isinstance(record, dict) and isinstance(record.get("source"), str):
                names.append(record["source"])
        except (OSError, ValueError):
            pass
        # Audio converted before records existed is named N_<video file>.mp3.
        names.append(audio.split("_", 1)[1][: -len(".mp3")])
        return names


class Libraries:
    """The Library of each course, made on first use.

    The default course is the library folder itself; every other course has
    its own folder, courses/<id>/, with its own videos, transcripts and index.
    """

    def __init__(self, root, make_library):
        self._root = Path(root).resolve()
        self._make_library = make_library
        self._libraries = {}
        self._lock = threading.Lock()

    def get(self, course_id):
        with self._lock:
            if course_id not in self._libraries:
                folder = self._root if course_id == DEFAULT_COURSE else self._root / "courses" / str(course_id)
                folder.mkdir(parents=True, exist_ok=True)
                self._libraries[course_id] = self._make_library(folder, course_id)
            return self._libraries[course_id]


def create_app(library, max_upload_bytes=2048 * 1024 * 1024, session_factory=answer.new_session,
               scripts=None, accounts=False, scrypt_n=passwords.N, launch=None):
    """The web app serving the library in `library`.

    `session_factory` makes the requests session used to reach Ollama, and
    `scripts` is the (path, label) list of stages to run; both exist so the
    tests can stand in for Ollama and the heavy stages. `accounts` turns on
    sign-in, roles and per-course access (see access.py); `scrypt_n` is the
    password hashing cost, lowered by tests only. `launch` is a LaunchSettings
    (launch.py) that opens the app to signed links from another site; without
    it the app answers only on the loopback address and refuses to be framed.
    """
    scripts = scripts or [(SCRIPT_DIR / script, label) for script, label in STAGES]
    store = Store(Path(library).resolve() / DB_NAME)
    jobs = JobRunner(store, lambda course_id: libraries.get(course_id), scripts)
    libraries = Libraries(
        library, lambda folder, course_id: Library(folder, max_upload_bytes, session_factory, course_id, jobs))
    access = Access(store, accounts, libraries.get, scrypt_n,
                    secure_cookies=bool(launch and launch.public_url.startswith("https://")))
    hosts = LOOPBACK_HOSTS | ({launch.host} if launch else set())
    # Behind a proxy that rewrites Host, the browser's Origin is still the public address.
    public_origins = {urlsplit(launch.public_url).netloc.lower()} if launch else set()
    ancestors = " ".join(launch.embed_origins) if launch and launch.embed_origins else "'none'"
    app = FastAPI(title="RAG Teaching Assistant", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.library = libraries.get(DEFAULT_COURSE)
    app.state.access = access
    app.add_exception_handler(AccessChanged, access_changed)
    jobs.resume()

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "")
        hostname = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        if hostname.lower() not in hosts:
            return JSONResponse({"detail": "This app answers only on localhost."}, status_code=400)
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD") and origin is not None:
            if urlsplit(origin).netloc.lower() not in {host.lower(), *public_origins}:
                return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if ancestors == "'none'":
            response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            f"default-src 'self'; media-src 'self'; frame-ancestors {ancestors}")
        return response

    @app.get("/")
    def page():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # The lecture routes serve the default course at /api/... and any course at
    # /api/courses/<id>/...; access.reader and access.writer decide who may.
    lectures = APIRouter()

    @lectures.get("/status")
    def status(lib: Library = Depends(access.reader)):
        index = lib.index
        return {
            "videos": lib.video_listing(),
            "chunks": 0 if index is None else len(index.df),
            "index_problem": lib.index_problem,
            "job": lib.job_snapshot(),
            "max_upload_bytes": lib.max_upload_bytes,
        }

    def keep(partial, dest, by, course_id):
        """Give an upload its name while nobody can take `by` off the course."""
        with store.writing(by, course_id):
            os.replace(partial, dest)

    @lectures.post("/videos", status_code=201)
    async def upload(request: Request, name: str, lib: Library = Depends(access.writer)):
        name = check_video_name(name)
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > lib.max_upload_bytes:
            raise HTTPException(413, "That file is larger than the upload limit.")
        refusal = lib.claim_upload(name)
        if refusal:
            raise HTTPException(409, refusal)
        dest = lib.videos / name
        partial = lib.videos / f".{name}.partial"
        try:
            size = await _receive(request, partial, lib.max_upload_bytes, Path(name).suffix.lower())
            # A large upload takes long enough for its sender to be taken off the course.
            await run_in_threadpool(access.writer, request)
            await run_in_threadpool(keep, partial, dest, request.state.actor, lib.course_id)
        except OSError as e:
            raise HTTPException(500, f"The file could not be saved: {e.strerror or e}") from e
        finally:
            partial.unlink(missing_ok=True)
            lib.release_upload(name)
        return {"name": name, "size": size}

    @lectures.post("/process", status_code=202)
    def process(request: Request, lib: Library = Depends(access.writer)):
        result = lib.start_processing(request.state.actor)
        if result == "empty":
            raise HTTPException(409, "Upload a video first.")
        if result == "busy":
            raise HTTPException(409, "Videos are uploading or already waiting to be processed.")
        return lib.job_snapshot()

    @lectures.post("/ask")
    def ask(body: Question, request: Request, lib: Library = Depends(access.reader)):
        question = body.question.strip()
        if not question:
            raise HTTPException(422, "Type a question first.")
        index = lib.index
        if index is None:
            detail = "No lectures are indexed yet: upload videos and process them first."
            if lib.index_problem:
                detail += f" (The saved index was not loaded: {lib.index_problem}.)"
            raise HTTPException(409, detail)
        session = lib.session_factory()
        try:
            result = answer.ask(index, question, session)
        except answer.AnswerError as e:
            raise HTTPException(502, str(e)) from e
        finally:
            session.close()
        return {
            "answer": result.text,
            "low_relevance": result.low_relevance,
            "sources_line": result.sources_line,
            "sources": _sources(lib, result.rows, request.url.path.removesuffix("/ask")),
        }

    @lectures.get("/videos/{number}")
    def video(number: int, lib: Library = Depends(access.reader)):
        path = lib.video_for(number)
        if path is None:
            raise HTTPException(404, "That video is not available.")
        return FileResponse(path, media_type=MEDIA_TYPES[path.suffix.lower()])

    app.include_router(lectures, prefix="/api")
    app.include_router(lectures, prefix="/api/courses/{course_id:int}")
    app.include_router(access.router(), prefix="/api")
    if accounts:
        app.include_router(ClassImport(access).router(), prefix="/api")
    if launch:
        app.include_router(launch.build(access).router(), prefix="/api")
    return app


async def _receive(request, partial, limit, extension):
    """Stream the request body to `partial`, enforcing the size and the file type."""
    check = SIGNATURES[extension]
    head = b""
    size = 0
    with open(partial, "xb") as out:
        async for chunk in request.stream():
            if len(head) < SIGNATURE_BYTES:
                head += chunk[: SIGNATURE_BYTES - len(head)]
                if len(head) >= SIGNATURE_BYTES and not check(head):
                    raise HTTPException(415, "That file does not look like a real video.")
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, "That file is larger than the upload limit.")
            await run_in_threadpool(out.write, chunk)
    if size == 0:
        raise HTTPException(400, "The file is empty.")
    if len(head) < SIGNATURE_BYTES or not check(head):
        raise HTTPException(415, "That file does not look like a real video.")
    return size


def _seconds(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return max(0.0, seconds) if math.isfinite(seconds) else 0.0


def _sources(lib, rows, api_prefix="/api"):
    """The passages the answer drew on, each with where to play it."""
    sources = []
    for row in rows:
        number = str(row.get("number", ""))
        start = _seconds(row.get("start"))
        end = _seconds(row.get("end"))
        if any(s["number"] == number and s["start"] == start for s in sources):
            continue
        has_video = number.isdigit() and lib.video_for(int(number)) is not None
        sources.append({
            "number": number,
            "title": str(row.get("title", "")),
            "start": start,
            "end": end,
            "video_url": f"{api_prefix}/videos/{number}" if has_video else None,
        })
    return sources[:SOURCE_LIMIT]


def migrate_index_command(root, only_missing=False):
    """Copy the index of the library and of each course into its vector store; the exit code.

    With `only_missing`, a folder that already has a store is left alone.
    """
    root = Path(root)
    folders = [root, *sorted(path for path in (root / "courses").glob("*") if path.is_dir())]
    code = 0
    for folder in folders:
        if only_missing and (folder / vectorstore.STORE_NAME).exists():
            continue
        try:
            chunks = answer.migrate_index(folder)
        except answer.IndexRejected as e:
            print(f"[ERROR] {folder}: the index was not copied: {e}", file=sys.stderr)
            code = 1
            continue
        if chunks:
            print(f"{folder}: {chunks} chunks copied to {vectorstore.STORE_NAME}")
    return code


def launch_settings_from_environment(port):
    """The LaunchSettings the environment asks for, or None; ValueError if it is set up wrongly."""
    secret = os.environ.get("RAG_LAUNCH_SECRET", "")
    if not secret:
        return None
    origins = os.environ.get("RAG_EMBED_ORIGINS", "").replace(",", " ").split()
    old_secrets = os.environ.get("RAG_LAUNCH_OLD_SECRETS", "").replace(",", " ").split()
    return LaunchSettings(secret, os.environ.get("RAG_PUBLIC_URL", f"http://{HOST}:{port}"), origins, old_secrets)


def launch_link_command(argv, root):
    """`python webapp.py launch-link COURSE_ID [--days N] [--embed]`; the exit code."""
    args = list(argv)
    embed = "--embed" in args
    args = [arg for arg in args if arg != "--embed"]
    days = 30
    if "--days" in args:
        at = args.index("--days")
        try:
            days = int(args[at + 1])
        except (IndexError, ValueError):
            days = 0
        del args[at:at + 2]
    if len(args) != 1 or not args[0].isdigit():
        print("usage: python webapp.py launch-link COURSE_ID [--days N] [--embed]", file=sys.stderr)
        return 2
    try:
        settings = launch_settings_from_environment(os.environ.get("RAG_WEB_PORT", "8000"))
        if settings is None:
            raise ValueError("Set RAG_LAUNCH_SECRET first (and RAG_PUBLIC_URL, the address people use).")
        if embed and not settings.embed_origins:
            raise ValueError("--embed needs RAG_EMBED_ORIGINS, the site that will frame the page.")
        course = Store(Path(root) / DB_NAME).course(int(args[0]))
        if course is None:
            raise ValueError("There is no such course.")
        print(settings.build(Access(Store(Path(root) / DB_NAME), True, None)).url(course["id"], days, embed))
    except ValueError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    """Serve the library on the loopback address; the script entry point.

    `create-user` instead adds an account (see access.py), `import-class` a
    class (see class_import.py). Accounts are switched on with RAG_ACCOUNTS=1. `migrate-index` copies each index into
    a vector store (see vectorstore.py), which VECTOR_STORE=sqlite then uses.
    `backup` and `restore` copy the library to a file and back (see backup.py).
    """
    argv = sys.argv[1:] if argv is None else argv
    root = os.environ.get("RAG_LIBRARY", str(SCRIPT_DIR))
    if argv[:1] in (["backup"], ["restore"]):
        sys.exit(backup.command(argv, root))
    try:
        with backup.library_in_use(root):
            _run(argv, root)
    except (backup.BackupError, NewerDatabase) as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)


def _run(argv, root):
    # Only the container sets this: it must listen on all its interfaces for the
    # published port to reach it, and compose publishes that port on 127.0.0.1.
    host = os.environ.get("RAG_WEB_HOST", HOST)
    if argv[:1] == ["create-user"]:
        sys.exit(create_user_command(argv[1:], root))
    if argv[:1] == ["import-class"]:
        sys.exit(import_class_command(argv[1:], root))
    if argv[:1] == ["migrate-index"]:
        sys.exit(migrate_index_command(root))
    if argv[:1] == ["launch-link"]:
        sys.exit(launch_link_command(argv[1:], root))
    try:
        port = int(os.environ.get("RAG_WEB_PORT", "8000"))
        upload_mb = int(os.environ.get("MAX_UPLOAD_MB", "2048"))
        if not (1 <= port <= 65535 and upload_mb >= 1 and host):
            raise ValueError
        accounts = {"": False, "0": False, "1": True}[os.environ.get("RAG_ACCOUNTS", "")]
    except (ValueError, KeyError):
        print("[ERROR] RAG_WEB_PORT must be a port number (1-65535), MAX_UPLOAD_MB a "
              "whole number of megabytes, 1 or more, RAG_ACCOUNTS 0 or 1, and RAG_WEB_HOST an "
              "address to listen on.", file=sys.stderr)
        sys.exit(1)
    if accounts and not Store(Path(root) / DB_NAME).has_administrator():
        print("[ERROR] RAG_ACCOUNTS=1 but there is no administrator to sign in as. Create one with:\n"
              "  python webapp.py create-user NAME --role administrator", file=sys.stderr)
        sys.exit(1)
    try:
        launch = launch_settings_from_environment(port)
    except ValueError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
    if launch and not accounts:
        print("[ERROR] RAG_LAUNCH_SECRET needs RAG_ACCOUNTS=1: a launch link signs in as an account.",
              file=sys.stderr)
        sys.exit(1)
    if VECTOR_STORE == "sqlite":
        # Libraries indexed before the store existed keep answering: copy each index in once.
        migrate_index_command(root, only_missing=True)
    import uvicorn

    print(f"Open http://{HOST}:{port}/  (Ctrl+C to stop)")
    uvicorn.run(create_app(root, upload_mb * 1024 * 1024, accounts=accounts, launch=launch),
                host=host, port=port, log_level="warning")
