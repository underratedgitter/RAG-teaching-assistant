"""Tests for the crash-safety of the pipeline's file handling.

These cover failures that only appear after an interruption — a Ctrl+C, a
timeout, a machine going to sleep mid-encode — and which the skip-already-done
logic would otherwise make permanent.
"""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

import media
from _pipeline import ANSWER, INDEX, INGEST, TRANSCRIBE, WHISPER_CONFIG, load

ROOT = Path(__file__).parent.parent


def _extract(path, name):
    """Pull one function out of a pipeline script without running the script."""
    return load(path, functions=[name], namespace={"os": os, "json": json})[name]


# ── mp3_to_json: a corrupt transcript must not be skipped forever ───────────

@pytest.fixture
def jsons_dir(tmp_path, monkeypatch):
    d = tmp_path / "jsons"
    d.mkdir()
    monkeypatch.chdir(tmp_path)
    return d


def test_complete_transcript_is_skipped(jsons_dir):
    already = _extract(TRANSCRIBE, "already_transcribed")
    (jsons_dir / "a.mp3.json").write_text(
        json.dumps({"chunks": [{"text": "hi", "start": 0, "end": 1}]})
    , encoding="utf-8")
    assert already("a.mp3.json") is True


def test_missing_transcript_is_not_skipped(jsons_dir):
    already = _extract(TRANSCRIBE, "already_transcribed")
    assert already("nope.mp3.json") is False


def test_empty_transcript_is_not_skipped(jsons_dir):
    already = _extract(TRANSCRIBE, "already_transcribed")
    (jsons_dir / "a.mp3.json").write_text("", encoding="utf-8")
    assert already("a.mp3.json") is False


def test_truncated_transcript_is_redone_and_removed(jsons_dir):
    """The regression: a half-written JSON used to look finished forever."""
    already = _extract(TRANSCRIBE, "already_transcribed")
    path = jsons_dir / "a.mp3.json"
    path.write_text('{"chunks": [{"text": "hi", "sta', encoding="utf-8")   # killed mid-write

    assert already("a.mp3.json") is False, "corrupt transcript was treated as done"
    assert not path.exists(), "corrupt transcript should be deleted so it is retried"


def test_transcript_with_no_chunks_is_not_skipped(jsons_dir):
    already = _extract(TRANSCRIBE, "already_transcribed")
    (jsons_dir / "a.mp3.json").write_text(json.dumps({"chunks": [], "text": ""}), encoding="utf-8")
    assert already("a.mp3.json") is False


# ── video_to_mp3: partial audio must not be mistaken for a finished file ────

def test_partial_file_is_cleaned_up(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cleanup = _extract(INGEST, "_cleanup")
    p = tmp_path / ".1_x.mp3.partial"
    p.write_bytes(b"\x00" * 10)
    cleanup(str(p))
    assert not p.exists()


def test_cleanup_is_safe_when_file_is_absent(tmp_path):
    cleanup = _extract(INGEST, "_cleanup")
    cleanup(str(tmp_path / "does-not-exist"))   # must not raise


def test_zero_byte_audio_is_not_treated_as_converted(tmp_path, monkeypatch):
    """An interrupted encode can leave an empty file; the size check catches it."""
    h = _video_helpers(tmp_path, monkeypatch)
    video = tmp_path / "videos" / "lecture.mp4"
    audio = tmp_path / "audios" / "1_lecture.mp3"
    video.write_bytes(b"video")
    audio.write_bytes(b"")
    assert h["_audio_is_current"](str(audio), str(video)) is False


# ── video_to_mp3: a replaced video must invalidate its audio/transcript ─────

def _video_helpers(tmp_path, monkeypatch):
    """Load video_to_mp3's helper functions without running the pipeline."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "audios").mkdir(exist_ok=True)
    (tmp_path / "videos").mkdir(exist_ok=True)
    return load(
        INGEST,
        functions="all",
        constants={"PARTIAL_FAILURE"},
        namespace={
            "is_video": media.is_video, "os": os, "json": json, "re": re, "tempfile": tempfile,
            "subprocess": subprocess, "sys": sys, "time": time,
        },
    )


def test_audio_without_sidecar_uses_mtime_fallback(tmp_path, monkeypatch):
    h = _video_helpers(tmp_path, monkeypatch)
    video = tmp_path / "videos" / "lecture.mp4"
    audio = tmp_path / "audios" / "1_lecture.mp3"
    video.write_bytes(b"video")
    audio.write_bytes(b"audio")
    os.utime(audio, (video.stat().st_atime + 10, video.stat().st_mtime + 10))
    assert h["_audio_is_current"](str(audio), str(video)) is True

    os.utime(audio, (video.stat().st_atime - 10, video.stat().st_mtime - 10))
    assert h["_audio_is_current"](str(audio), str(video)) is False


def test_replaced_video_invalidates_audio_and_transcript(tmp_path, monkeypatch):
    """Same filename with new bytes is a new lecture, not a finished one."""
    h = _video_helpers(tmp_path, monkeypatch)
    video = tmp_path / "videos" / "lecture.mp4"
    audio = tmp_path / "audios" / "1_lecture.mp3"
    transcript = tmp_path / "jsons" / "1_lecture.mp3.json"
    transcript.parent.mkdir()
    video.write_bytes(b"first recording")
    audio.write_bytes(b"audio from the first recording")
    transcript.write_text(json.dumps({"chunks": [{"text": "old"}]}), encoding="utf-8")

    h["_write_source_sidecar"](str(audio), str(video))
    assert h["_audio_is_current"](str(audio), str(video)) is True

    video.write_bytes(b"replacement recording, different size")
    assert h["_audio_is_current"](str(audio), str(video)) is False

    h["_remove_transcript"]("1_lecture.mp3")
    assert not transcript.exists(), "stale transcript would be paired with new audio"


# ── video_to_mp3: same stem in different containers is a different lecture ──

def test_same_stem_videos_get_distinct_audio_names(tmp_path, monkeypatch):
    h = _video_helpers(tmp_path, monkeypatch)
    files = ["lecture.mp4", "lecture.mov"]
    for name in files:
        (tmp_path / "videos" / name).write_bytes(b"video")

    jobs = h["_plan_conversions"](files, set())
    by_video = {source: output for output, source in jobs}

    assert by_video["lecture.mp4"] != by_video["lecture.mov"]
    assert by_video["lecture.mp4"].endswith("_lecture.mp4.mp3")
    assert by_video["lecture.mov"].endswith("_lecture.mov.mp3")
    assert len(set(by_video.values())) == 2


def test_same_stem_videos_are_stable_on_repeated_runs(tmp_path, monkeypatch):
    """A second run must reuse both outputs verbatim, not renumber them."""
    h = _video_helpers(tmp_path, monkeypatch)
    files = ["lecture.mp4", "lecture.mov"]
    for name in files:
        (tmp_path / "videos" / name).write_bytes(b"video")

    first = h["_plan_conversions"](files, set())
    for output_name, _ in first:
        (tmp_path / "audios" / output_name).write_bytes(b"audio")

    second = h["_plan_conversions"](files, set(os.listdir(tmp_path / "audios")))
    assert second == first


def test_legacy_audio_is_reused_for_the_only_video_with_that_stem(tmp_path, monkeypatch):
    h = _video_helpers(tmp_path, monkeypatch)
    (tmp_path / "videos" / "lecture.mp4").write_bytes(b"video")
    (tmp_path / "audios" / "7_lecture.mp3").write_bytes(b"legacy audio")

    jobs = h["_plan_conversions"](["lecture.mp4"], {"7_lecture.mp3"})
    assert jobs == [("7_lecture.mp3", "lecture.mp4")]


def test_legacy_audio_is_not_shared_by_two_same_stem_videos(tmp_path, monkeypatch):
    h = _video_helpers(tmp_path, monkeypatch)
    files = ["lecture.mp4", "lecture.mov"]
    for name in files:
        (tmp_path / "videos" / name).write_bytes(b"video")
    (tmp_path / "audios" / "7_lecture.mp3").write_bytes(b"ambiguous audio")

    jobs = h["_plan_conversions"](files, {"7_lecture.mp3"})
    outputs = {source: output for output, source in jobs}

    assert "7_lecture.mp3" not in outputs.values(), \
        "a stem-only mp3 cannot be attributed when two videos share the stem"
    assert outputs["lecture.mp4"] != outputs["lecture.mov"]
    assert outputs["lecture.mp4"].endswith("_lecture.mp4.mp3")
    assert outputs["lecture.mov"].endswith("_lecture.mov.mp3")

    # The fresh names are stable on the next run, even with the legacy file
    # still sitting in audios/.
    for output_name, _ in jobs:
        (tmp_path / "audios" / output_name).write_bytes(b"audio")
    again = h["_plan_conversions"](files, set(os.listdir(tmp_path / "audios")))
    assert again == jobs


def test_legacy_audio_sidecar_pins_it_to_one_same_stem_video(tmp_path, monkeypatch):
    """If the legacy mp3 was matched before, its sidecar breaks the tie."""
    h = _video_helpers(tmp_path, monkeypatch)
    files = ["lecture.mp4", "lecture.mov"]
    for name in files:
        (tmp_path / "videos" / name).write_bytes(b"video")
    legacy = tmp_path / "audios" / "7_lecture.mp3"
    legacy.write_bytes(b"legacy audio")
    h["_write_source_sidecar"](
        str(legacy), str(tmp_path / "videos" / "lecture.mp4")
    )

    outputs = {source: output for output, source in h["_plan_conversions"](files, {"7_lecture.mp3"})}
    assert outputs["lecture.mp4"] == "7_lecture.mp3"
    assert outputs["lecture.mov"] != "7_lecture.mp3"


def test_ensure_source_sidecar_records_legacy_audio_provenance(tmp_path, monkeypatch):
    h = _video_helpers(tmp_path, monkeypatch)
    video = tmp_path / "videos" / "lecture.mp4"
    audio = tmp_path / "audios" / "7_lecture.mp3"
    video.write_bytes(b"video")
    audio.write_bytes(b"legacy audio")

    h["_ensure_source_sidecar"](str(audio), str(video))
    sidecar = h["_read_source_sidecar"](str(audio))
    assert sidecar["source"] == "lecture.mp4"


def test_remove_transcript_only_removes_the_replaced_sources_transcript(tmp_path, monkeypatch):
    h = _video_helpers(tmp_path, monkeypatch)
    jsons = tmp_path / "jsons"
    jsons.mkdir()
    mp4 = jsons / "1_lecture.mp4.mp3.json"
    mov = jsons / "2_lecture.mov.mp3.json"
    mp4_partial = jsons / ".1_lecture.mp4.mp3.json.partial"
    mov_partial = jsons / ".2_lecture.mov.mp3.json.partial"
    for path in (mp4, mov, mp4_partial, mov_partial):
        path.write_text("{}", encoding="utf-8")

    h["_remove_transcript"]("1_lecture.mp4.mp3")

    assert not mp4.exists() and not mp4_partial.exists()
    assert mov.exists() and mov_partial.exists(), "the other video's transcript was deleted"


def test_ambiguous_legacy_corpus_is_preserved_outside_active_inputs(tmp_path, monkeypatch):
    h = _video_helpers(tmp_path, monkeypatch)
    audio = tmp_path / 'audios' / '7_lecture.mp3'
    audio.write_bytes(b'old audio')
    (tmp_path / 'jsons').mkdir()
    transcript = tmp_path / 'jsons' / '7_lecture.mp3.json'
    transcript.write_text('{"chunks": [{"text": "old"}]}', encoding="utf-8")
    h['_quarantine_ambiguous_audio'](['lecture.mp4', 'lecture.mov'], {audio.name})
    assert not audio.exists() and not transcript.exists()
    backup = list((tmp_path / 'audios' / '.ambiguous').iterdir())[0]
    assert (backup / audio.name).read_bytes() == b'old audio'
    assert (backup / transcript.name).exists()


def test_actual_conversion_jobs_do_not_share_outputs(tmp_path, monkeypatch):
    import runpy
    import subprocess
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'videos').mkdir()
    for filename in ('lecture.mp4', 'lecture.mov'):
        (tmp_path / 'videos' / filename).write_bytes(filename.encode())
    calls = []
    def fake_ffmpeg(args, **kwargs):
        from types import SimpleNamespace
        calls.append(args)
        assert args[-3:-1] == ['-f', 'mp3']
        Path(args[-1]).write_bytes(Path(args[args.index('-i') + 1]).read_bytes())
        return SimpleNamespace(returncode=0, stderr=b'')
    monkeypatch.setattr(subprocess, 'run', fake_ffmpeg)
    # ffmpeg is faked above, so the preflight must not depend on a real one being installed (CI has none).
    import shutil
    real_which = shutil.which
    monkeypatch.setattr(shutil, 'which', lambda name, *a, **k: '/usr/bin/ffmpeg' if name == 'ffmpeg' else real_which(name, *a, **k))
    runpy.run_path(str(ROOT / 'video_to_mp3.py'))
    outputs = list((tmp_path / 'audios').glob('*.mp3'))
    assert len(outputs) == 2
    assert {output.read_bytes() for output in outputs} == {b'lecture.mp4', b'lecture.mov'}
    runpy.run_path(str(ROOT / 'video_to_mp3.py'))
    assert len(calls) == 2, 'second run must reuse each source independently'


# ── preprocess_json/dashboard: artifacts must belong to the same corpus ────

def test_artifacts_record_a_matching_corpus_id(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import numpy as np
    import pandas as pd

    monkeypatch.setenv("EMBED_MODEL", "nomic-embed-text")
    ns = load(
        INDEX,
        functions=["cache_key", "save_artifacts", "_plain"],
        constants={"EMBED_MODEL", "DOCUMENT_PREFIX", "CACHE_DIR"},
        namespace={"os": os, "json": json, "hashlib": hashlib, "np": np, "pd": pd},
    )

    df = pd.DataFrame.from_records(
        [
            {
                "number": "1", "title": "Lecture",
                "start": np.int64(0), "end": np.float64(1.5),
                "text": "one", "chunk_id": np.int64(0),
                "embedding": np.array([1.0, 0.0], dtype=np.float32),
            },
            {
                "number": "1", "title": "Lecture",
                "start": np.int64(2), "end": np.float64(3.5),
                "text": "two", "chunk_id": np.int64(1),
                "embedding": np.array([0.0, 1.0], dtype=np.float32),
            },
        ]
    )
    corpus_id = ns["cache_key"](["one", "two"])
    ns["save_artifacts"](df, corpus_id)

    payload = json.loads(Path("chunks.json").read_text(encoding="utf-8"))
    assert payload["corpus_id"] == corpus_id
    assert payload["model"] == "nomic-embed-text"
    assert payload["document_prefix"] == "search_document: "
    assert [c["text"] for c in payload["chunks"]] == ["one", "two"]
    assert all("embedding" not in c for c in payload["chunks"])
    assert isinstance(payload["chunks"][0]["start"], int)
    assert isinstance(payload["chunks"][0]["end"], float)

    # The pickled dataframe is gone: nothing on disk is unpickled any more.
    assert not Path("embeddings.joblib").exists()

    assert np.load("embedding_matrix.npy").shape == (2, 2)
    assert json.loads(Path("embedding_matrix.meta.json").read_text(encoding="utf-8")) == {
        "corpus_id": corpus_id,
        "rows": 2,
        "model": "nomic-embed-text",
    }


@pytest.mark.parametrize(
    "crash_replacing", ["embedding_matrix.npy", "embedding_matrix.meta.json", "chunks.json"]
)
def test_a_crash_between_artifact_writes_never_pairs_chunks_with_a_foreign_matrix(
    tmp_path, monkeypatch, crash_replacing
):
    """The dashboard accepts a corpus when the chunk file and the sidecar agree.

    Replacing the matrix before the sidecar left a window where the new matrix
    sat beside the old sidecar and the old chunks: they agreed, the row counts
    matched, and every answer pointed at the wrong chunk.
    """
    monkeypatch.chdir(tmp_path)
    import numpy as np
    import pandas as pd

    monkeypatch.setenv("EMBED_MODEL", "nomic-embed-text")
    ns = load(
        INDEX,
        functions=["cache_key", "save_artifacts", "_plain"],
        constants={"EMBED_MODEL", "DOCUMENT_PREFIX", "CACHE_DIR"},
        namespace={"os": os, "json": json, "hashlib": hashlib, "np": np, "pd": pd},
    )

    def frame(vectors, texts):
        return pd.DataFrame.from_records([
            {"number": "1", "title": "L", "start": 0.0, "end": 1.0, "text": text,
             "chunk_id": i, "embedding": np.array(vector, dtype=np.float32)}
            for i, (vector, text) in enumerate(zip(vectors, texts, strict=True))
        ])

    old_vectors = [[1.0, 0.0], [0.0, 1.0]]
    new_vectors = [[0.0, 1.0], [1.0, 0.0]]
    old_id, new_id = ns["cache_key"](["a", "b"]), ns["cache_key"](["c", "d"])
    ns["save_artifacts"](frame(old_vectors, ["a", "b"]), old_id)

    real_replace = os.replace

    def crashing_replace(source, target, *args, **kwargs):
        if os.path.basename(target) == crash_replacing:
            raise OSError("power cut")
        return real_replace(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "replace", crashing_replace)
    with pytest.raises(OSError, match="power cut"):
        ns["save_artifacts"](frame(new_vectors, ["c", "d"]), new_id)

    chunks_id = json.loads(Path("chunks.json").read_text(encoding="utf-8"))["corpus_id"]
    meta_id = json.loads(
        Path("embedding_matrix.meta.json").read_text(encoding="utf-8"))["corpus_id"]
    if chunks_id == meta_id:      # what the dashboard would load
        expected = {old_id: old_vectors, new_id: new_vectors}[chunks_id]
        assert np.load("embedding_matrix.npy").tolist() == expected


def test_matrix_from_another_corpus_is_rejected():
    ns = load(ANSWER, functions=["_matrix_matches_dataframe"])

    class Frame:
        attrs = {"corpus_id": "new"}

        def __len__(self):
            return 2

    matches = ns["_matrix_matches_dataframe"]
    assert matches(Frame(), {"corpus_id": "new", "rows": 2}) is True
    assert matches(Frame(), {"corpus_id": "old", "rows": 2}) is False
    assert matches(Frame(), {}) is False


# ── the scripts stay importable/parseable ───────────────────────────────────

@pytest.mark.parametrize(
    "script", ["video_to_mp3.py", "mp3_to_json.py", "preprocess_json.py", "dashboard.py", "rag_assistant/dashboard.py",
     "rag_assistant/ingest.py", "rag_assistant/transcribe.py", "rag_assistant/index.py",
     "rag_assistant/answer.py", "rag_assistant/config.py"]
)
def test_script_compiles(script):
    src = (ROOT / script).read_text(encoding="utf-8")
    compile(src, script, "exec")


def test_atomic_writes_are_used_everywhere_output_is_produced():
    """Every producer writes to a temp path and renames."""
    for script in ("rag_assistant/ingest.py", "rag_assistant/transcribe.py"):
        src = (ROOT / script).read_text(encoding="utf-8")
        assert "os.replace(" in src, f"{script} should rename atomically"
        assert ".partial" in src, f"{script} should stage output in a temp file"


# ── cross-platform behaviour ────────────────────────────────────────────────

def test_open_folder_does_not_use_windows_only_api():
    """os.startfile does not exist on macOS or Linux.

    Regression: the Open Folder button called it unconditionally and raised
    AttributeError on any non-Windows machine.
    """
    src = (ROOT / "rag_assistant/dashboard.py").read_text(encoding="utf-8")
    lines = src.splitlines()
    calls = [n for n, line in enumerate(lines, 1)
             if re.search(r"os\.startfile\s*\(", line)]
    assert calls, "expected a Windows branch to still exist"
    for line_no in calls:
        window = "\n".join(lines[max(0, line_no - 5): line_no])
        assert re.search(r"sys\.platform.*win", window), (
            f"the os.startfile call at line {line_no} is not inside a Windows branch"
        )


def test_gpu_offload_is_not_assumed_on_intel_mac():
    """num_gpu must not be sent where no GPU offload exists."""
    src = (ROOT / "rag_assistant/answer.py").read_text(encoding="utf-8")
    assert '"num_gpu": 99' not in src.replace('GENERATION_OPTIONS["num_gpu"] = 99', ""), \
        "num_gpu should be conditional, not inlined in the request"
    assert "_has_gpu_offload" in src


def _pick_device(cuda_devices=0):
    """Load pick_device() alone, with a stub CTranslate2 reporting N GPUs."""
    ns = load(TRANSCRIBE, functions=["pick_device"], namespace={
        "os": os,
        "ctranslate2": type("ct", (), {
            "get_cuda_device_count": staticmethod(lambda: cuda_devices)}),
    })
    return ns["pick_device"]


def test_whisper_device_selection_falls_back_to_cpu(monkeypatch):
    """No CUDA must resolve to CPU rather than erroring."""
    monkeypatch.delenv("WHISPER_DEVICE", raising=False)
    assert _pick_device(cuda_devices=0)() == "cpu"


def test_whisper_device_selection_finds_cuda(monkeypatch):
    monkeypatch.delenv("WHISPER_DEVICE", raising=False)
    assert _pick_device(cuda_devices=1)() == "cuda"


def test_whisper_device_can_be_forced(monkeypatch):
    monkeypatch.setenv("WHISPER_DEVICE", "cpu")
    assert _pick_device(cuda_devices=1)() == "cpu"


def test_model_load_failure_is_reported_not_raised(monkeypatch):
    """Previously a failure on 'tiny' propagated as an unhandled traceback."""
    monkeypatch.delenv("WHISPER_DEVICE", raising=False)

    class AlwaysFailingWhisperModel:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Model initialization failed")

    ns = load(
        TRANSCRIBE,
        functions=["pick_device", "load_model", "resolve_model"],
        constants=WHISPER_CONFIG,
        namespace={
            "os": os,
            "json": json,
            "ctranslate2": type("ct", (), {
                "get_cuda_device_count": staticmethod(lambda: 0)}),
            "download_model": lambda name, **kwargs: name,
            "WhisperModel": AlwaysFailingWhisperModel,
        },
    )
    with pytest.raises(SystemExit) as exc_info:
        ns["load_model"]()
    assert "Could not load any Whisper model" in str(exc_info.value)


# ── mp3_to_json: the faster-whisper path ───────────────────────────────────

def _transcription_helpers(model, beam_size=1, use_vad=True, language="en", condition=False, prompt=None):
    """Load transcribe()/transcribe_with_fallback() against a stub model.

    Only the two functions are compiled. Slicing the file out by hand also ran
    the module-level statements that follow them, and the first of those
    reads the audios/ directory — which a fresh checkout does not have.
    """
    return load(
        TRANSCRIBE,
        functions=["transcribe", "transcribe_with_fallback"],
        namespace={"os": os, "model": model,
                   "_beam_size": beam_size, "_use_vad": use_vad,
                   "_language": language,
                   "_condition_on_previous": condition, "_initial_prompt": prompt},
    )


class _Seg:
    def __init__(self, start, end, text):
        self.start, self.end, self.text = start, end, text


class _Info:
    duration = 10.0
    language = "en"


class _StubModel:
    """Records how it was called; optionally fails when VAD is requested."""

    def __init__(self, fail_on_vad=False):
        self.fail_on_vad = fail_on_vad
        self.calls = []

    def transcribe(self, path, **kw):
        self.calls.append(kw)
        if self.fail_on_vad and kw.get("vad_filter"):
            raise RuntimeError("vad model missing")
        return iter([_Seg(0.0, 5.0, "hello"), _Seg(5.0, 10.0, "world")]), _Info()


class _StubWhisperModel:
    """Stands in for faster_whisper.WhisperModel, so the loop can run."""

    instances = []

    def __init__(self, *args, **kwargs):
        self.inner = _StubModel()
        _StubWhisperModel.instances.append(self)

    def transcribe(self, path, **kw):
        return self.inner.transcribe(path, **kw)


def _run_transcription(monkeypatch):
    """Run mp3_to_json.py's own loop against a stubbed Whisper model.

    Nothing else in the suite runs that loop, so a mistake in it — a wrong
    path, a broken skip check — would reach a user before any test saw it.
    """
    import runpy
    import types

    fake_ctranslate2 = types.ModuleType("ctranslate2")
    fake_ctranslate2.get_cuda_device_count = lambda: 0
    fake_faster_whisper = types.ModuleType("faster_whisper")
    fake_faster_whisper.WhisperModel = _StubWhisperModel
    fake_utils = types.ModuleType("faster_whisper.utils")
    fake_utils.download_model = lambda name, **kwargs: name
    fake_faster_whisper.utils = fake_utils
    monkeypatch.setitem(sys.modules, "ctranslate2", fake_ctranslate2)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_faster_whisper)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", fake_utils)
    _StubWhisperModel.instances = []
    # The stage module binds faster-whisper when it is imported, so it has to be
    # imported afresh to see the stub.
    import rag_assistant
    monkeypatch.delitem(sys.modules, "rag_assistant.transcribe", raising=False)
    monkeypatch.delattr(rag_assistant, "transcribe", raising=False)

    try:
        # run_name matters: with the default "<run_path>", a script that ever
        # gains an `if __name__ == "__main__":` guard would quietly stop
        # running its pipeline, and these tests would pass without testing.
        runpy.run_path(str(ROOT / "mp3_to_json.py"), run_name="__main__")
    except SystemExit as exit_error:
        return exit_error.code
    return 0


def test_the_transcription_loop_writes_a_transcript(tmp_path, monkeypatch):
    """The loop must find its audio, transcribe it and write the transcript."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "audios").mkdir()
    (tmp_path / "jsons").mkdir()
    (tmp_path / "audios" / "1_lecture.mp3").write_bytes(b"ID3" + b"\0" * 512)

    code = _run_transcription(monkeypatch)

    assert code == 0
    transcript = tmp_path / "jsons" / "1_lecture.mp3.json"
    assert transcript.exists(), "the loop finished without writing a transcript"
    payload = json.loads(transcript.read_text(encoding="utf-8"))
    assert [chunk["text"] for chunk in payload["chunks"]] == ["hello", "world"]
    assert payload["chunks"][0]["title"] == "lecture"


def test_the_transcription_loop_skips_a_finished_transcript(tmp_path, monkeypatch):
    """A transcript that is already there must not be redone.

    Re-transcribing every lecture costs the model load and the hours it
    takes; the skip is what makes a second run cheap.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "audios").mkdir()
    (tmp_path / "jsons").mkdir()
    (tmp_path / "audios" / "1_lecture.mp3").write_bytes(b"ID3" + b"\0" * 512)
    done = tmp_path / "jsons" / "1_lecture.mp3.json"
    done.write_text(
        json.dumps({"chunks": [{"text": "kept", "start": 0, "end": 1}]}),
        encoding="utf-8",
    )

    code = _run_transcription(monkeypatch)

    assert code == 0
    assert json.loads(done.read_text(encoding="utf-8"))["chunks"][0]["text"] == "kept"
    assert not _StubWhisperModel.instances, "the model was loaded for a file that was already done"


def test_vad_failure_retries_without_vad():
    """A broken VAD must cost speed, not the lecture."""
    model = _StubModel(fail_on_vad=True)
    ns = _transcription_helpers(model)
    segments, info = ns["transcribe_with_fallback"]("audios/x.mp3")
    assert [s.text for s in segments] == ["hello", "world"]
    assert [c["vad_filter"] for c in model.calls] == [True, False]


def test_transcription_failure_without_vad_still_raises():
    """Only VAD gets a second chance; a real failure must not be swallowed."""
    class Broken(_StubModel):
        def transcribe(self, path, **kw):
            raise RuntimeError("corrupt audio")

    ns = _transcription_helpers(Broken())
    with pytest.raises(RuntimeError, match="corrupt audio"):
        ns["transcribe_with_fallback"]("audios/x.mp3")


@pytest.mark.parametrize("setting, expected", [
    (None, "en"),          # unset: the behaviour before the setting existed
    ("auto", None),        # faster-whisper detects the language when given None
    ("de", "de"),
])
def test_the_transcription_language_comes_from_the_environment(monkeypatch, setting, expected):
    if setting is None:
        monkeypatch.delenv("WHISPER_LANGUAGE", raising=False)
    else:
        monkeypatch.setenv("WHISPER_LANGUAGE", setting)
    ns = load(TRANSCRIBE, constants={"_language"}, namespace={"os": os})
    assert ns["_language"] == expected


@pytest.mark.parametrize("language", ["en", None, "fr"])
def test_transcription_asks_the_model_for_the_configured_language(language):
    model = _StubModel()
    ns = _transcription_helpers(model, language=language)
    ns["transcribe"]("audios/x.mp3", False)
    assert model.calls[0]["language"] == language


@pytest.mark.parametrize("environment, condition, prompt", [
    ({}, False, None),
    ({"WHISPER_CONDITION_ON_PREVIOUS_TEXT": "", "WHISPER_INITIAL_PROMPT": "  "}, False, None),
    ({"WHISPER_CONDITION_ON_PREVIOUS_TEXT": "0"}, False, None),
    ({"WHISPER_CONDITION_ON_PREVIOUS_TEXT": "1", "WHISPER_INITIAL_PROMPT": " TLB, ASID "}, True, "TLB, ASID"),
])
def test_the_stage_passes_the_prompting_settings_to_the_model(tmp_path, monkeypatch, environment, condition, prompt):
    for name in ("WHISPER_CONDITION_ON_PREVIOUS_TEXT", "WHISPER_INITIAL_PROMPT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "audios").mkdir()
    (tmp_path / "audios" / "1_lecture.mp3").write_bytes(b"ID3" + b"\0" * 512)

    assert _run_transcription(monkeypatch) == 0

    [call] = _StubWhisperModel.instances[0].inner.calls
    assert call["condition_on_previous_text"] is condition
    assert call["initial_prompt"] == prompt


def test_segments_are_drained_not_returned_lazily():
    """faster-whisper returns a generator; a lazy return would defer all the
    work past the error handling meant to contain it."""
    ns = _transcription_helpers(_StubModel())
    segments, _ = ns["transcribe"]("audios/x.mp3", False)
    assert isinstance(segments, list) and len(segments) == 2


def test_the_helpers_load_without_the_media_directories(tmp_path, monkeypatch):
    """A fresh checkout has no audios/ — loading the helpers must not need it.

    The regression: the helpers used to be cut out of mp3_to_json.py by
    slicing its source, and the slice also ran the pipeline statement that
    lists the audios/ directory. Locally that directory exists, so the tests
    passed; in CI it does not, and all three failed.
    """
    monkeypatch.chdir(tmp_path)
    ns = _transcription_helpers(_StubModel())
    assert callable(ns["transcribe"])
    assert callable(ns["transcribe_with_fallback"])


def test_the_helpers_run_no_pipeline_code(tmp_path, monkeypatch):
    """Only the two functions may be compiled.

    Anything else the slice picks up runs for real — a directory read, a
    model load — and makes the test depend on the machine it runs on.
    """
    monkeypatch.chdir(tmp_path)
    ns = _transcription_helpers(_StubModel())
    loaded = set(ns) - {"__builtins__", "os", "model", "_beam_size", "_use_vad", "_language",
                        "_condition_on_previous", "_initial_prompt"}
    assert loaded == {"transcribe", "transcribe_with_fallback"}


@pytest.mark.parametrize(
    "script", ["video_to_mp3.py", "mp3_to_json.py", "preprocess_json.py", "dashboard.py", "rag_assistant/dashboard.py",
     "rag_assistant/ingest.py", "rag_assistant/transcribe.py", "rag_assistant/index.py",
     "rag_assistant/answer.py", "rag_assistant/config.py"]
)
def test_a_module_level_directory_read_follows_its_creation(script):
    """A fresh clone has no audios/, jsons/ or videos/.

    Module-level code has to create a directory before it lists one, or the
    script dies on a clean checkout.
    """
    tree = ast.parse((ROOT / script).read_text(encoding="utf-8"))
    created = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue          # a function body, not module-level code
        for call in ast.walk(node):
            if not (isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)):
                continue
            first = call.args[0] if call.args else None
            if call.func.attr == "makedirs":
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    created.add(first.value)
            elif call.func.attr == "listdir":
                assert isinstance(first, ast.Constant), (
                    f"{script} lists a directory it does not name literally")
                assert first.value in created, (
                    f"{script} lists {first.value!r} at module level before creating it"
                )


def test_greedy_decoding_is_the_default():
    """beam_size=5 is faster-whisper's default and several times slower."""
    src = (ROOT / "rag_assistant/transcribe.py").read_text(encoding="utf-8")
    assert 'os.environ.get("WHISPER_BEAM_SIZE", "1")' in src


def test_compute_type_matches_the_device():
    """float16 is a GPU feature; int8 is what makes the CPU path usable."""
    src = (ROOT / "rag_assistant/transcribe.py").read_text(encoding="utf-8")
    assert '"float16" if device == "cuda" else "int8"' in src


def test_torch_is_no_longer_a_dependency():
    """Transcription runs on CTranslate2; nothing else in the repo needs torch."""
    reqs = [ln.split("#")[0].strip()
            for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    assert not any(ln.startswith("torch") for ln in reqs if ln)
    for script in ("rag_assistant/transcribe.py", "rag_assistant/index.py", "rag_assistant/dashboard.py"):
        assert "import torch" not in (ROOT / script).read_text(encoding="utf-8")


def test_only_audio_without_a_video_is_orphaned(tmp_path, monkeypatch):
    h = _video_helpers(tmp_path, monkeypatch)
    existing = {"1_lecture.mp3", "2_gone.mp4.mp3", "3_new.mkv.mp3", ".4_x.mp3.partial", "notes.txt"}
    for name in existing:
        (tmp_path / "audios" / name).write_bytes(b"audio")
    files = ["lecture.mp4", "new.mkv"]
    jobs = h["_plan_conversions"](files, existing)

    assert h["_orphaned_audio"](files, jobs, existing) == ["2_gone.mp4.mp3"]


def test_ambiguous_legacy_audio_is_not_orphaned(tmp_path, monkeypatch):
    """Two videos share its stem: the ambiguity path moves it once they are converted."""
    h = _video_helpers(tmp_path, monkeypatch)
    existing = {"7_lecture.mp3"}
    (tmp_path / "audios" / "7_lecture.mp3").write_bytes(b"audio")
    files = ["lecture.mp4", "lecture.mov"]
    jobs = h["_plan_conversions"](files, existing)

    assert h["_orphaned_audio"](files, jobs, existing) == []


def test_a_recording_with_no_speech_is_finished_not_failed(tmp_path, monkeypatch):
    """Silence has nothing to transcribe: say so once, and never redo it."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "audios").mkdir()
    (tmp_path / "jsons").mkdir()
    (tmp_path / "audios" / "1_silent.mp4.mp3").write_bytes(b"ID3" + b"\0" * 512)
    monkeypatch.setattr(_StubModel, "transcribe", lambda self, path, **kw: (iter([]), _Info()))

    assert _run_transcription(monkeypatch) == 0

    transcript = tmp_path / "jsons" / "1_silent.mp4.mp3.json"
    payload = json.loads(transcript.read_text(encoding="utf-8"))
    assert payload["chunks"] == [] and payload["no_speech"] is True

    assert _run_transcription(monkeypatch) == 0
    assert not _StubWhisperModel.instances, "a silent recording was transcribed again"
