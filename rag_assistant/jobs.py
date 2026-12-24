"""Runs the processing jobs the store has queued, one at a time.

A job is the three pipeline stages for one course. Its state lives in the
store, not in memory, so it survives a restart: a run that was mid-way when the
app stopped is queued again (the stages skip finished work, so it carries on
where it stopped) and a page opened afterwards shows it. The stages are the
same scripts the window runs, as subprocesses working in the course's folder.
"""
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque

from .config import PARTIAL_FAILURE

_PROGRESS = re.compile(r"PROGRESS (\d+)/(\d+)")
SAVE_EVERY = 0.5        # seconds between progress writes to the store


class JobRunner:
    """Takes queued jobs from `store` and runs them on a background thread."""

    def __init__(self, store, library_for, scripts):
        self._store = store
        self._library_for = library_for     # course id -> the Library to process
        self._scripts = scripts
        self._lock = threading.Lock()
        self._worker = None

    def submit(self, course_id, by=None):
        """Queue a run of `course_id` for `by`; False when it already has one waiting or running."""
        if self._store.enqueue_job(course_id, by) is None:
            return False
        self.wake()
        return True

    def resume(self):
        """Pick up where a previous run of the app stopped."""
        self._store.recover_jobs()
        self.wake()

    def wake(self):
        """Make sure a worker is running while there is anything queued."""
        with self._lock:
            if self._worker is None and self._store.has_queued_jobs():
                self._worker = threading.Thread(target=self._work, daemon=True)
                self._worker.start()

    def snapshot(self, course_id):
        """What the page shows for a course: the state of its latest job."""
        job = self._store.latest_job(course_id)
        shown = {"state": "idle", "stage": "", "stage_number": 0, "stage_count": len(self._scripts),
                 "done": 0, "total": 0, "message": "", "warnings": [], "ahead": 0, "resumed": False}
        if job is not None:
            shown.update({key: job[key] for key in (
                "state", "stage", "stage_number", "done", "total", "message", "warnings", "ahead")},
                resumed=job["attempts"] > 1)
        return shown

    def active(self, course_id):
        return self.snapshot(course_id)["state"] in ("queued", "running")

    def _work(self):
        try:
            while True:
                with self._lock:
                    # The last look for work and the decision to stop are one step under the
                    # lock, so a job queued just now either is seen here or starts a new worker.
                    job = self._store.claim_job()
                    if job is None:
                        self._worker = None
                        return
                self._run(job)
        except BaseException:
            with self._lock:
                self._worker = None
            raise

    def _run(self, job):
        state, message = "failed", ""
        try:
            lib = self._library_for(job["course_id"])
            state, message = self._run_stages(job["id"], lib.root, self._store.course_language(job["course_id"]))
            if state == "done":
                lib.reload_index()
        except Exception as e:  # whatever goes wrong, the run must end rather than stay "running"
            state = "failed"
            stage = (self._store.latest_job(job["course_id"]) or {}).get("stage")
            message = f"{stage or 'The run'} stopped: {e}"
        self._store.finish_job(job["id"], state, message)

    def _run_stages(self, job_id, folder, language):
        """(state, message) of one run; `language` is the course's, or None for WHISPER_LANGUAGE."""
        env = {**os.environ, "PYTHONUTF8": "1"}
        if language:
            env["WHISPER_LANGUAGE"] = language
        warnings = []
        for number, (script, label) in enumerate(self._scripts, 1):
            self._store.update_job(job_id, stage=label, stage_number=number, done=0, total=0)
            tail = deque(maxlen=8)
            saved = 0.0
            process = subprocess.Popen(
                [sys.executable, "-u", str(script)], cwd=folder, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            for line in process.stdout:
                match = _PROGRESS.fullmatch(line.strip())
                if match:
                    now = time.monotonic()
                    if now - saved >= SAVE_EVERY or match[1] == match[2]:
                        saved = now
                        self._store.update_job(job_id, done=int(match[1]), total=int(match[2]))
                elif line.strip():
                    tail.append(line.rstrip())
            code = process.wait()
            if code == PARTIAL_FAILURE:
                warnings.append(f"{label}: some files failed; the rest went on.")
                self._store.update_job(job_id, warnings=warnings)
            elif code != 0:
                detail = "\n".join(tail)
                return "failed", f"{label} failed (exit {code}).\n{detail}".strip()
        return "done", ""
