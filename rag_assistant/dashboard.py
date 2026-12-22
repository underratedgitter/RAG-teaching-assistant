"""The desktop window (Tkinter): upload, process, cancel, ask.

It works on the library in the folder that holds this package, and runs that
folder's stage scripts. Settings are checked when this is imported, before the
modules that read them.
"""
import tkinter as tk
from tkinter import filedialog, messagebox
import os
import queue
import shutil
import threading
import subprocess
import sys
import time
import re
import signal
from urllib.parse import urlparse

import requests

from . import preflight
from .media import VIDEO_EXTENSIONS, is_video



def _abort_on_bad_settings():
    """Refuse to start on an unusable environment variable, saying which.

    The settings below are parsed at import, so an unchecked bad value would
    be a traceback before any window exists.
    """
    errors = preflight.check_config()
    if not errors:
        return
    text = "Invalid settings:\n" + "\n".join(f"- {error}" for error in errors)
    print(text, file=sys.stderr)
    try:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("RAG Teaching Assistant", text)
        root.destroy()
    except tk.TclError:
        pass                    # no display: the terminal message stands
    sys.exit(1)


_abort_on_bad_settings()

# Only now: these modules parse the same settings when they are imported.
from .answer import CONTEXT_STEP, Index, IndexRejected, ask, load_index, new_session  # noqa: E402
from .config import ANSWER_MODEL, EMBED_MODEL, OLLAMA_TIMEOUT, OLLAMA_URL, PARTIAL_FAILURE  # noqa: E402

# Seconds to wait for an Ollama the dashboard started to begin answering.
OLLAMA_START_WAIT_S = 30

PIPELINE_STEPS = (
    ("video_to_mp3.py", "Converting videos...", "Converting Videos", "video conversion"),
    ("mp3_to_json.py", "Transcribing (may take minutes)...", "Transcribing Audio", "transcription"),
    ("preprocess_json.py", "Creating embeddings...", "Creating Embeddings", "embedding creation"),
)
# Loading the finished index into memory is the stage after the scripts.
STAGE_COUNT = len(PIPELINE_STEPS) + 1

# The scripts report "PROGRESS done/total" on a line of their own.
_PROGRESS_RE = re.compile(r"PROGRESS (\d+)/(\d+)")

# Seconds a cancelled stage gets to stop on SIGTERM before it is killed.
CANCEL_GRACE_S = 5

# Temp files the scripts write next to their final names and rename into
# place. Only the project root's own names are swept, never a pattern, so a
# user's unrelated "*.partial" there is safe.
ROOT_PARTIAL_FILES = (
    "chunks.json.partial",
    "embedding_matrix.npy.partial",
    "embedding_matrix.meta.json.partial",
    "vectors.db.partial",
)

# Tkinter is not thread-safe, so worker threads queue their UI updates and
# the Tk thread applies whatever is pending every UI_POLL_MS.
UI_POLL_MS = 50
TERMINAL_MAX_LINES = 2000   # older terminal output is dropped from the top


def _parse_progress(line):
    """(done, total) from a "PROGRESS done/total" line, else None."""
    match = _PROGRESS_RE.fullmatch(line.strip())
    return (int(match.group(1)), int(match.group(2))) if match else None


def _stop_process_tree(process, force=False):
    """Signal a stage and everything it started, such as its ffmpeg workers.

    The stage runs in its own process group (see run_script), so one signal
    reaches the workers too; stopping only the stage would leave ffmpeg
    encoding on, with a temp file still open.
    """
    if sys.platform.startswith("win"):
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       capture_output=True)
        return
    try:
        os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass        # gone; macOS answers EPERM for a group of unreaped zombies


def _wait_for_group_exit(process, timeout):
    """Whether every process of a stopped stage's group is gone within timeout."""
    if sys.platform.startswith("win"):
        return True            # taskkill /T has already ended the tree
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.killpg(process.pid, 0)
        except (ProcessLookupError, PermissionError):
            # macOS answers EPERM, not ESRCH, for a group whose only members
            # are zombies awaiting their reap. Everything in it is ours, so
            # EPERM cannot mean a process that is still running.
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


# Hosts on which a program here can start the Ollama server a URL names.
_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def _local_ollama_host(url):
    """The OLLAMA_HOST value that makes a local server listen where url looks.

    None when the URL names another machine: starting a server here would not
    make that address answer.
    """
    parts = urlparse(url)
    if parts.hostname not in _LOOPBACK_HOSTS:
        return None
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    return f"{host}:{parts.port or (443 if parts.scheme == 'https' else 80)}"


def _next_step_hint(videos_dir, chunks):
    """The opening message: what to do next, given what is already in the library."""
    if chunks:
        return "Ready. Type a question below and click Ask."
    try:
        videos = sum(1 for name in os.listdir(videos_dir) if is_video(name))
    except OSError:
        videos = 0
    if videos:
        return (f"{videos} video{'' if videos == 1 else 's'} found. "
                "Click 'Process Videos' to transcribe and index them; the first run takes a while.")
    return ("Welcome. Click 'Upload Videos' to add lecture recordings "
            "(or copy them into the videos folder), then click 'Process Videos'.")


def _format_size(size):
    """A byte count in the unit a person reads: 1.0 KB, 2.5 GB."""
    if size < 1024:
        return f"{size} B"
    value = size / 1024
    for unit in ("KB", "MB", "GB"):
        if round(value, 1) < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024


# RAG Teaching Assistant Dashboard Interface
class RAGDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("RAG Teaching Assistant")
        self.root.geometry("700x650")

        # Set up before anything that can fail, so the fallback UI below
        # never meets a missing attribute.
        self.df = None
        self.embedding_matrix = None
        self.keywords = None
        # Why the saved index was refused, or None. Set by load_embeddings so
        # the window can say so; the terminal line it prints is easy to miss.
        self._index_problem = None
        # Read and written on the Tk thread only. A question and a
        # processing run never overlap, so an answer cannot read a corpus
        # that is being replaced underneath it.
        self._processing = False
        self._answering = False
        self._uploading = False         # a copy into videos/ is running on a worker
        # What the startup checks found missing. Each problem disables only
        # the actions it blocks, and the list is empty until the first check
        # finishes.
        self._problems = []
        # Cancelling is requested from the Tk thread and acted on by the
        # worker. The lock makes "is a stage running, and which" one step, so
        # a cancel cannot fall between a stage being checked and spawned.
        self._cancel = threading.Event()
        self._process_lock = threading.Lock()
        self._current_process = None
        # The only thing a worker thread may do to the UI is put onto this:
        # a str is a terminal line, anything else is called on the Tk thread.
        self._ui_queue = queue.Queue()
        self._poll_id = None

        try:
            self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.videos_dir = os.path.join(self.base_dir, "videos")
            self.audios_dir = os.path.join(self.base_dir, "audios")
            self.jsons_dir = os.path.join(self.base_dir, "jsons")

            # Create directories with error handling
            for dir_path in [self.videos_dir, self.audios_dir, self.jsons_dir]:
                try:
                    os.makedirs(dir_path, exist_ok=True)
                except Exception as e:
                    print(f"Warning: Could not create {dir_path}: {e}")

            self._clear_work_dirs_on_start()
            self._remove_stale_uploads()

            self.load_embeddings()

            self.create_ui()
            if self._index_problem:
                self.log(f"[WARNING] The saved index was not loaded: {self._index_problem}. "
                         "Click 'Process Videos' to rebuild it.")

            threading.Thread(target=self._startup, daemon=True).start()

        except Exception as e:
            print(f"Error during initialization: {e}")
            if not hasattr(self, "terminal"):
                self.create_ui()  # Still create UI so app doesn't crash

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Destroy>", self._stop_polling, add="+")
        self._drain_ui_queue()

    def _clear_work_dirs_on_start(self):
        """Remove the derived work (audios, jsons, embeddings) on launch.

        Off by default. video_to_mp3.py and mp3_to_json.py both skip files
        they have already produced, so that work is meant to be reused —
        wiping it every launch made that skip logic unreachable and forced a
        full re-transcription each session, which is minutes of GPU time per
        lecture.

        The recordings in videos/ are left alone: they are the user's own
        material and cannot be regenerated from anything else.

        Set CLEAR_ON_START=1 to restore the old behaviour for a clean demo.
        """
        if os.environ.get("CLEAR_ON_START") != "1":
            return

        dirs = [self.audios_dir, self.jsons_dir]
        for path in dirs:
            try:
                if os.path.exists(path):
                    for name in os.listdir(path):
                        file_path = os.path.join(path, name)
                        try:
                            if os.path.isfile(file_path):
                                os.remove(file_path)
                            elif os.path.isdir(file_path):
                                shutil.rmtree(file_path)
                        except OSError as e:
                            print(f"Warning: Could not remove {file_path}: {e}")
            except OSError as e:
                print(f"Warning: Could not clear {path}: {e}")

        for cache_name in ("embeddings.joblib", "chunks.json",
                           "embedding_matrix.npy", "embedding_matrix.meta.json", "vectors.db"):
            cache_path = os.path.join(self.base_dir, cache_name)
            try:
                if os.path.exists(cache_path):
                    os.remove(cache_path)
            except OSError as e:
                print(f"Warning: Could not remove {cache_path}: {e}")

    def create_ui(self):
        # Video section
        tk.Label(self.root, text="1. Video Management").pack(anchor="w", padx=10, pady=(10,5))

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(fill="x", padx=10)

        tk.Button(btn_frame, text="Upload Videos", command=self.upload_videos).pack(side="left", padx=(0,5))
        self.process_btn = tk.Button(btn_frame, text="Process Videos", command=self.process_videos)
        self.process_btn.pack(side="left", padx=(0,5))
        self.cancel_btn = tk.Button(btn_frame, text="Cancel", command=self.cancel_processing,
                                    state="disabled")
        self.cancel_btn.pack(side="left", padx=(0,5))
        tk.Button(btn_frame, text="Open Folder", command=self.open_videos_folder).pack(side="left", padx=(0,5))
        tk.Button(btn_frame, text="Clear Terminal", command=self.clear_terminal).pack(side="left", padx=(0,5))
        self.recheck_btn = tk.Button(btn_frame, text="Re-check Setup", command=self.recheck_setup)
        self.recheck_btn.pack(side="left")

        self.status_label = tk.Label(self.root, text="", fg="gray")
        self.status_label.pack(anchor="w", padx=10, pady=5)

        # Shown only while the startup checks have something to report.
        self.setup_label = tk.Label(self.root, text="", fg="red", justify="left", wraplength=660)

        # Separator
        tk.Frame(self.root, height=1, bg="gray").pack(fill="x", padx=10, pady=5)

        # Question section
        tk.Label(self.root, text="2. Ask Question").pack(anchor="w", padx=10, pady=(0,5))

        input_frame = tk.Frame(self.root)
        input_frame.pack(fill="x", padx=10)

        self.question_entry = tk.Entry(input_frame)
        self.question_entry.pack(side="left", fill="x", expand=True, padx=(0,5))
        self.question_entry.bind("<Return>", lambda e: self.ask_question())

        self.ask_btn = tk.Button(input_frame, text="Ask", command=self.ask_question)
        self.ask_btn.pack(side="right")

        # Response section
        tk.Label(self.root, text="Response:").pack(anchor="w", padx=10, pady=(10,5))

        self.response_text = tk.Text(self.root, height=8, wrap="word")
        self.response_text.pack(fill="x", padx=10)

        # Separator
        tk.Frame(self.root, height=1, bg="gray").pack(fill="x", padx=10, pady=10)

        # Terminal section
        tk.Label(self.root, text="Terminal Output:").pack(anchor="w", padx=10, pady=(0,5))

        terminal_frame = tk.Frame(self.root)
        terminal_frame.pack(fill="both", expand=True, padx=10, pady=(0,10))

        self.terminal = tk.Text(terminal_frame, height=12, bg="black", fg="lime",
                                font=("Consolas", 9), wrap="word")
        self.terminal.pack(side="left", fill="both", expand=True)

        scrollbar = tk.Scrollbar(terminal_frame, command=self.terminal.yview)
        scrollbar.pack(side="right", fill="y")
        self.terminal.config(yscrollcommand=scrollbar.set)

        self.update_status()
        self.log(_next_step_hint(self.videos_dir, len(self.df) if self.df is not None else 0))

    def open_videos_folder(self):
        """Reveal the videos folder in the system file manager.

        os.startfile does not exist outside Windows, so this button raised
        AttributeError on macOS and Linux the moment it was clicked.
        """
        path = self.videos_dir
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", path])
            elif sys.platform.startswith("win"):
                os.startfile(path)          # noqa: S606 — Windows only
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as e:
            self.log(f"Could not open {path}: {e}")

    def _ensure_ollama_running(self):
        """Start Ollama if it is not running. True when it was started and now answers.

        Only a server on this machine is started, and only when the ollama
        command exists; a remote OLLAMA_URL is somebody else's to start.
        """
        with self._new_session() as session:
            def answering():
                try:
                    return session.get(f"{OLLAMA_URL}/api/tags", timeout=2).status_code == 200
                except requests.RequestException:
                    return False

            if answering():
                return False

            host = _local_ollama_host(OLLAMA_URL)
            if host is None:
                self.log_safe(f"⚠ Ollama is not reachable at {OLLAMA_URL}, which is not on this "
                              "machine, so it is not started automatically. Start it there.")
                return False
            if shutil.which("ollama") is None:
                self.log_safe("⚠ Ollama is not installed (there is no ollama command). "
                              "Install it from https://ollama.com/download")
                return False

            self.log_safe("⏳ Ollama not detected. Attempting to start Ollama...")
            try:
                # An argument list, and OLLAMA_HOST set to where OLLAMA_URL
                # looks, so the server listens where this program asks.
                subprocess.Popen(["ollama", "serve"],
                                 env={**os.environ, "OLLAMA_HOST": host},
                                 stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
            except OSError as e:
                self.log_safe(f"⚠ Could not auto-start Ollama: {e}")
                return False

            for _ in range(OLLAMA_START_WAIT_S):
                time.sleep(1)
                if answering():
                    self.log_safe("✓ Started Ollama")
                    return True
            self.log_safe("⚠ Ollama started but not ready yet. Please try processing after a moment.")
            return False

    def _startup(self):
        """Check the setup, start Ollama if that is what is missing, then warm the models.

        The checks come first so that a missing ffmpeg is reported at once,
        not after up to OLLAMA_START_WAIT_S seconds spent waiting for Ollama.
        """
        blocked = self._run_preflight()
        if preflight.ASK in blocked and self._ensure_ollama_running():
            blocked = self._run_preflight()
        if preflight.ASK not in blocked:
            # Pre-warm so the first question is not slowed by loading the models.
            self._warm_models()

    def _run_preflight(self):
        """Check every external piece, report it, and return the actions it blocks.

        Runs on a worker thread: the checks touch the network and start a
        child process. The result reaches the widgets through the queue.
        """
        problems = preflight.run_checks(OLLAMA_URL, EMBED_MODEL, ANSWER_MODEL)
        if problems:
            report = preflight.format_problems(problems)
            print(f"[SETUP] Some checks failed:\n{report}", file=sys.stderr)
            self.log_safe("⚠ Setup problems found:\n" + report)
        else:
            self.log_safe("✓ Setup checks passed: ffmpeg, faster-whisper, Ollama and both models.")
        self._ui_queue.put(lambda: self._apply_preflight(problems))
        return preflight.blocked_actions(problems)

    def recheck_setup(self):
        """Run the checks again, after the user has fixed something."""
        self.recheck_btn.config(state="disabled")
        threading.Thread(target=self._run_preflight, daemon=True).start()

    def _apply_preflight(self, problems):
        """Show the problems and lock only what they block (Tk thread only)."""
        self._problems = problems
        if problems:
            self.setup_label.config(text="Setup incomplete (details and fixes in the terminal):\n"
                                    + "\n".join(f"• {p.message}  Fix: {p.fix}" for p in problems))
            self.setup_label.pack(anchor="w", padx=10, after=self.status_label)
        else:
            self.setup_label.pack_forget()
        self.recheck_btn.config(state="normal")
        self._sync_buttons()

    def _warm_models(self):
        """Pre-warm Ollama models to avoid cold-start latency."""
        try:
            with self._new_session() as session:
                session.post(f"{OLLAMA_URL}/api/embed",
                    json={"model": EMBED_MODEL, "input": ["warmup"]}, timeout=OLLAMA_TIMEOUT)
                session.post(f"{OLLAMA_URL}/api/generate",
                    json={"model": ANSWER_MODEL, "prompt": "hi", "stream": False,
                          "options": {"num_predict": 1, "num_ctx": CONTEXT_STEP}},
                    timeout=OLLAMA_TIMEOUT)
            self.log_safe("✓ Ollama models warmed up - ready for queries.")
        except Exception as e:
            self.log_safe(f"⚠ Model warm-up failed: {preflight.describe_ollama_error(e, ANSWER_MODEL)}")

    def _new_session(self):
        """An HTTP session for one worker thread, which must close it."""
        return new_session()

    def log(self, text):
        """Add text to terminal (Tk thread only)"""
        self.terminal.insert("end", text + "\n")
        # "end-1c" sits on the empty line after the last newline.
        excess = int(self.terminal.index("end-1c").split(".")[0]) - 1 - TERMINAL_MAX_LINES
        if excess > 0:
            self.terminal.delete("1.0", f"{excess + 1}.0")
        self.terminal.see("end")

    def log_safe(self, text):
        """Thread-safe logging"""
        self._ui_queue.put(text)

    def _drain_ui_queue(self):
        """Apply the UI updates worker threads queued, then poll again.

        Runs on the Tk thread. Consecutive log lines become one insert, so a
        chatty subprocess costs one widget update per tick, not one per line.
        """
        lines = []
        try:
            # Only what is queued right now: a worker that keeps producing
            # cannot hold the Tk thread in this loop.
            for _ in range(self._ui_queue.qsize()):
                action = self._ui_queue.get_nowait()
                if isinstance(action, str):
                    lines.append(action)
                    continue
                self._flush_log_lines(lines)
                self._apply_ui_action(action)
            self._flush_log_lines(lines)
        finally:
            self._poll_id = self.root.after(UI_POLL_MS, self._drain_ui_queue)

    def _stop_polling(self, event):
        # Tk deletes the poller's command with the window, so a poll still
        # scheduled would fire into nothing: "invalid command name".
        if event.widget is self.root and self._poll_id is not None:
            self.root.after_cancel(self._poll_id)
            self._poll_id = None

    def _flush_log_lines(self, lines):
        if lines:
            text = "\n".join(lines)
            lines.clear()
            self._apply_ui_action(lambda: self.log(text))

    def _apply_ui_action(self, action):
        # One failing update must not drop the ones queued behind it.
        try:
            action()
        except Exception as e:
            print(f"Error applying UI update: {e!r}")

    def clear_terminal(self):
        self.terminal.delete("1.0", "end")

    def load_embeddings(self):
        """Load the saved index, ignoring one that is not trustworthy.

        The checks live in rag_assistant.answer.load_index; this only keeps the
        result, and the reason when it was refused, for the window to show.
        """
        self._index_problem = None
        self.df = None
        self.embedding_matrix = None
        self.keywords = None
        try:
            index = load_index(self.base_dir)
        except IndexRejected as e:
            self._index_problem = str(e)
            print(f"[WARNING] {e}; ignoring it so Process Videos can rebuild.")
            return
        if index is not None:
            self.df = index.df
            self.embedding_matrix = index.matrix
            self.keywords = index.keywords

    def update_status(self):
        """Update status label with error handling"""
        try:
            videos = 0
            chunks = 0

            try:
                if os.path.exists(self.videos_dir):
                    videos = len([f for f in os.listdir(self.videos_dir) if is_video(f)])
            except Exception:
                videos = 0

            chunks = len(self.df) if self.df is not None else 0
            self.status_label.config(text=f"{videos} videos | {chunks} chunks indexed")
        except Exception:
            self.status_label.config(text="Ready")

    def upload_videos(self):
        if self._uploading:
            messagebox.showinfo("Busy", "An upload is already running.")
            return
        files = filedialog.askopenfilenames(
            title="Select Videos",
            filetypes=[("Video files", [f"*{ext}" for ext in VIDEO_EXTENSIONS]
                                       + [f"*{ext.upper()}" for ext in VIDEO_EXTENSIONS])]
        )
        if not files:
            return

        pending = []
        for f in files:
            name = os.path.basename(f)
            if os.path.exists(os.path.join(self.videos_dir, name)):
                self.log(f"Skipped (already uploaded): {name}")
            elif any(name == queued for _, queued, _ in pending):
                self.log(f"Skipped (chosen twice): {name}")
            else:
                try:
                    pending.append((f, name, os.path.getsize(f)))
                except OSError as e:
                    # One unreadable file must not abort the whole batch.
                    self.log(f"Could not upload {name}: {e}")

        needed = sum(size for _, _, size in pending)
        try:
            free = shutil.disk_usage(self.videos_dir).free
        except OSError:
            free = None                 # unknown: let the copy itself report a full disk
        if free is not None and needed > free:
            self.log(f"Not enough disk space to upload {len(pending)} file(s): "
                     f"{_format_size(needed)} needed, {_format_size(free)} free.")
            pending = []
        if not pending:
            self.update_status()
            return

        # A recording can be several gigabytes: copied here it would freeze
        # the window, so the copy runs on a worker and reports through the log.
        self._uploading = True
        self._sync_buttons()
        threading.Thread(target=self._copy_uploads, args=(pending,), daemon=True).start()

    def _copy_uploads(self, pending):
        """Copy the chosen videos into videos/, one at a time (worker thread)."""
        try:
            for index, (source, name, size) in enumerate(pending, 1):
                dest = os.path.join(self.videos_dir, name)
                self.log_safe(f"Uploading {index}/{len(pending)}: {name} ({_format_size(size)})...")
                self._status(f"Uploading {index}/{len(pending)}: {name}")
                # Copy under a name is_video rejects and rename when done: a
                # copy that dies midway must not leave a truncated recording
                # that the next upload skips and the pipeline transcribes.
                partial = os.path.join(self.videos_dir, f".{name}.partial")
                try:
                    shutil.copy2(source, partial)
                    os.replace(partial, dest)
                except OSError as e:
                    self.log_safe(f"Could not upload {name}: {e}")
                    try:
                        os.remove(partial)
                    except OSError:
                        pass
                    continue
                self.log_safe(f"Uploaded: {name}")
        finally:
            self._ui_queue.put(self._uploading_finished)

    def _uploading_finished(self):
        self._uploading = False
        self._sync_buttons()
        self.update_status()

    def _remove_stale_uploads(self):
        """Delete the partial copies an interrupted upload left in videos/.

        Nothing is copying at launch, so any ".<name>.partial" there is the
        remains of a copy that died with the window. Only that naming is
        swept, never a pattern, so a user's own "*.partial" is safe.
        """
        try:
            names = os.listdir(self.videos_dir)
        except OSError:
            return
        for name in names:
            if name.startswith(".") and name.endswith(".partial"):
                try:
                    os.remove(os.path.join(self.videos_dir, name))
                except OSError as e:
                    self.log(f"Could not remove {name}: {e}")

    def process_videos(self):
        try:
            videos = [f for f in os.listdir(self.videos_dir) if is_video(f)]
        except OSError as e:
            self.log(f"Could not read the videos folder: {e}")
            videos = []
        if not videos:
            messagebox.showwarning("No Videos", "Upload videos first!")
            return
        if self._processing:
            return
        if self._answering:
            messagebox.showinfo("Busy", "Wait for the current answer to finish.")
            return
        if self._uploading:
            messagebox.showinfo("Busy", "Wait for the upload to finish.")
            return

        self._cancel.clear()
        self._processing = True
        self._sync_buttons()
        self.clear_terminal()
        threading.Thread(target=self._process, daemon=True).start()

    def run_script(self, script_name, step_name, on_progress=None):
        """Run a script, stream its output to the terminal and return its exit code.

        PROGRESS lines go to `on_progress(done, total)` instead of the
        terminal. Returns None when the run was cancelled, with the script and
        everything it started gone.
        """
        self.log_safe(f"\n{'='*40}")
        self.log_safe(f"  {step_name}")
        self.log_safe(f"{'='*40}")

        with self._process_lock:
            if self._cancel.is_set():
                return None
            process = subprocess.Popen(
                # -u: a piped child block-buffers its output, so scripts that do not
                # flush would show nothing until they exit.
                [sys.executable, "-u", script_name],
                cwd=self.base_dir,
                # File names are printed, so both ends agree on UTF-8 rather
                # than on whatever the console's code page is.
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",   # a non-UTF-8 byte in tool output must not kill the pipeline thread
                bufsize=1,
                # Its own process group, so cancelling reaches ffmpeg as well.
                start_new_session=not sys.platform.startswith("win"),
            )
            self._current_process = process

        try:
            for line in process.stdout:
                text = line.rstrip()
                progress = _parse_progress(text)
                if progress is None:
                    self.log_safe(text)
                elif on_progress is not None:
                    on_progress(*progress)
            process.wait()
        finally:
            with self._process_lock:
                self._current_process = None
            process.stdout.close()

        if self._cancel.is_set():
            # The stage can be gone while its ffmpeg workers are still
            # closing their files; the sweep after this must not race them.
            _wait_for_group_exit(process, CANCEL_GRACE_S + 1)
            return None
        return process.returncode

    def cancel_processing(self):
        """Stop the running stage. Tk thread only.

        The worker thread notices the cancelled run, sweeps the temp files and
        re-enables the buttons. A stage that ignores SIGTERM is killed after
        CANCEL_GRACE_S.
        """
        if not self._processing or self._cancel.is_set():
            return
        self._cancel.set()
        self.log("Cancelling...")
        self._sync_buttons()
        with self._process_lock:
            process = self._current_process
            if process is not None:
                _stop_process_tree(process)
                killer = threading.Timer(CANCEL_GRACE_S, _stop_process_tree, (process, True))
                killer.daemon = True
                killer.start()

    def _on_close(self):
        """Close the window, stopping a running stage first. Tk thread only.

        The stage runs in its own process group (see run_script), so closing
        the window alone would leave it, and its ffmpeg workers, running on
        with temp files open and nobody to report to.
        """
        if self._processing:
            if not messagebox.askyesno(
                "Processing in progress",
                "Processing is still running. Close the window and stop it?\n\n"
                "Finished work is kept; the next run resumes from it.",
            ):
                return
            self._cancel.set()
            with self._process_lock:
                process = self._current_process
            if process is not None:
                _stop_process_tree(process)
                if not _wait_for_group_exit(process, CANCEL_GRACE_S):
                    _stop_process_tree(process, force=True)
                    _wait_for_group_exit(process, CANCEL_GRACE_S)
            self._remove_partial_files()
        self.root.destroy()

    def _remove_partial_files(self):
        """Delete the temp files a stopped stage can leave behind.

        Every output is written to a ".partial" file and renamed when done, so
        a stage that is killed leaves finished files or temp files, never a
        truncated finished file. Only the temp files need removing. The
        stage is gone before this runs, so nothing is still writing them.
        """
        paths = [os.path.join(self.base_dir, name) for name in ROOT_PARTIAL_FILES]
        for folder in (self.audios_dir, self.jsons_dir,
                       os.path.join(self.base_dir, ".embed_cache")):
            try:
                paths.extend(os.path.join(folder, name) for name in os.listdir(folder)
                             if name.endswith(".partial"))
            except OSError:
                continue
        for path in paths:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as e:
                self.log_safe(f"Could not remove {path}: {e}")

    def _cancelled(self):
        self._remove_partial_files()
        self._status("Cancelled")
        self.log_safe("\n[CANCELLED] Processing stopped. Finished work is kept; the next run resumes from it.")

    def _process(self):
        try:
            incomplete = []
            for n, (script, doing, title, noun) in enumerate(PIPELINE_STEPS, 1):
                self._status(f"Step {n}/{STAGE_COUNT}: {doing}")

                def report(done, total, n=n, doing=doing):
                    self._status(f"Step {n}/{STAGE_COUNT}: {doing} {done}/{total} files")

                code = self.run_script(script, f"Step {n}/{STAGE_COUNT}: {title}", report)
                if code is None:
                    self._cancelled()
                    return
                if code == PARTIAL_FAILURE:
                    # One bad lecture must not block the others.
                    incomplete.append(noun)
                elif code != 0:
                    self._status(f"Error in {noun}")
                    return

            if self._cancel.is_set():
                self._cancelled()
                return

            self._status(f"Step {STAGE_COUNT}/{STAGE_COUNT}: Loading the index...")
            self.load_embeddings()
            chunks = len(self.df) if self.df is not None else 0
            if self.df is None:
                # The stages succeeded but their output was refused: there is
                # nothing to ask questions of, whatever the stages reported.
                reason = self._index_problem or "no index was written"
                self._status(f"Error: the index could not be loaded ({reason})")
                self.log_safe(f"\n[ERROR] The index could not be loaded: {reason}.")
            elif incomplete:
                problems = ", ".join(incomplete)
                self._status(f"{chunks} chunks indexed, with failures in {problems} (see terminal)")
                self.log_safe(f"\n[WARNING] Finished with failures in {problems}. {chunks} chunks indexed.")
            else:
                self._status(f"Done! {chunks} chunks indexed")
                self.log_safe(f"\n[SUCCESS] Processing complete! {chunks} chunks indexed.")

        except Exception as e:
            self._status(f"Error: {e}")
            self.log_safe(f"Error: {e}")
        finally:
            self._ui_queue.put(self._processing_finished)

    def _processing_finished(self):
        # No update_status() here: the label already holds the run's outcome
        # (done, partial failure or error), which a plain count would erase.
        self._processing = False
        self._sync_buttons()

    def _sync_buttons(self):
        """Derive both buttons from the busy flags, so no caller can re-enable
        one while the other operation still needs it locked."""
        busy = self._processing or self._answering
        blocked = preflight.blocked_actions(self._problems)
        # Processing reads videos/, which an upload is still writing.
        self.cancel_btn.config(
            state="normal" if self._processing and not self._cancel.is_set() else "disabled")
        self.process_btn.config(
            state="disabled" if busy or self._uploading or preflight.PROCESS in blocked else "normal",
            text="Processing..." if self._processing else "Process Videos",
        )
        self.ask_btn.config(
            state="disabled" if busy or preflight.ASK in blocked else "normal")

    def _status(self, text):
        self._ui_queue.put(lambda: self.status_label.config(text=text))

    def ask_question(self):
        question = self.question_entry.get().strip()
        if not question:
            return
        # The <Return> binding bypasses the disabled Ask button, which let a
        # question start mid-processing (while embeddings reload) or overlap
        # an answer already in flight.
        if self._processing or self._answering:
            return
        # The Return binding bypasses the disabled Ask button here too.
        missing = [p for p in self._problems if preflight.ASK in p.blocks]
        if missing:
            self.response_text.delete("1.0", "end")
            self.response_text.insert("1.0", "Cannot answer yet:\n" + preflight.format_problems(missing))
            return
        if self.df is None:
            message = _next_step_hint(self.videos_dir, 0)
            if self._index_problem:
                message += f"\n\nThe saved index was not loaded: {self._index_problem}."
            self.response_text.delete("1.0", "end")
            self.response_text.insert("1.0", message)
            messagebox.showwarning("No Data", message)
            return

        self._answering = True
        self._sync_buttons()
        self.response_text.delete("1.0", "end")
        self.response_text.insert("1.0", "Thinking...")
        self.log(f"\nQuestion: {question}")
        threading.Thread(target=self._answer, args=(question,), daemon=True).start()

    def _answer(self, question):
        session = self._new_session()
        try:
            result = ask(Index(self.df, self.embedding_matrix, self.keywords), question, session, log=self.log_safe)
            response = f"{result.text}\n\n{result.sources_line}"
            self.log_safe("Done!")
            self._ui_queue.put(lambda: self._show_response(response))
        except Exception as e:
            # Bind the message now: Python unbinds `e` when the except block
            # ends, before Tk runs the callback. Whatever went wrong is shown
            # in the answer area, never raised, so the window stays usable.
            message = f"Error: {e}"
            self.log_safe(message)
            self._ui_queue.put(lambda: self._show_response(message))
        finally:
            session.close()

    def _show_response(self, text):
        # The flag is cleared even if the widget refuses the text, or the
        # buttons would stay locked.
        try:
            self.response_text.delete("1.0", "end")
            self.response_text.insert("1.0", text)
        finally:
            self._answering = False
            self._sync_buttons()


def main():
    """Open the window and run until it is closed."""
    try:
        root = tk.Tk()
        RAGDashboard(root)
        root.mainloop()
    except Exception as e:
        print(f"Fatal error: {e}")
        # Try to show error in GUI
        try:
            messagebox.showerror("Error", f"Application error: {e}\n\nCheck that all dependencies are installed:\npip install -r requirements.txt")
        except Exception:
            print(f"Could not display error dialog: {e}")
        sys.exit(1)
