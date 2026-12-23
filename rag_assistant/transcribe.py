"""Stage 2: transcribe every mp3 with faster-whisper, keeping segment timestamps.

Works on the library in the current directory: `audios/` in, `jsons/` out.
Picks CUDA when it is there and the CPU otherwise, loads the best Whisper model
that works (falling back through smaller sizes and lower precisions), and
writes each transcript atomically so an interrupted run leaves nothing a later
run would mistake for finished. `run()` returns the stage's exit code: 0 all
ok, 2 some files failed, 1 none succeeded.

faster-whisper is imported if it is installed; the stage scripts run
`preflight.require(whisper=True)` first, which says what to install when it is
not.
"""
import json
import os
import sys
import time

from .config import PARTIAL_FAILURE
from .media import strip_video_extension

try:
    import ctranslate2
    from faster_whisper import WhisperModel
    from faster_whisper.utils import download_model
except ImportError:
    ctranslate2 = WhisperModel = download_model = None


def pick_device():
    """CUDA where present, otherwise CPU.

    Transcription runs on CTranslate2 now, which reports its own GPUs — so
    this no longer needs torch loaded just to answer one question. Metal is
    not a CTranslate2 backend, so an Apple machine lands on CPU like any
    other host without CUDA; WHISPER_DEVICE still forces the choice.
    """
    forced = os.environ.get("WHISPER_DEVICE")
    if forced:
        return forced
    try:
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:
        pass
    return "cpu"


device = pick_device()

# Weight precision is the second-biggest lever after model size. float16
# halves the work a GPU does per layer; int8 does the same for a CPU, where
# integer kernels are what the vector units are actually good at. Neither is
# a meaningful accuracy loss for speech. Override with WHISPER_COMPUTE_TYPE.
_default_compute = "float16" if device == "cuda" else "int8"
_compute = os.environ.get("WHISPER_COMPUTE_TYPE", _default_compute)

# Model size is the biggest lever on transcription time, and the right
# default depends on the hardware. Override with WHISPER_MODEL=small|base|tiny.
_default_model = "small" if device == "cuda" else "base"
_preferred = os.environ.get("WHISPER_MODEL", _default_model)

_model_ladder = [_preferred] + [m for m in ("small", "base", "tiny") if m != _preferred]

# Precision fallbacks, tried per model size. A GPU too old for float16, or one
# short on VRAM, still gets a transcript rather than an error.
if device == "cuda":
    _compute_ladder = [_compute] + [c for c in ("float16", "int8_float16", "float32") if c != _compute]
else:
    _compute_ladder = [_compute] + [c for c in ("int8", "float32") if c != _compute]

# Whisper decoding is sequential, so extra threads only help the encoder — but
# that is where a CPU run spends most of its time.
_cpu_threads = int(os.environ.get("WHISPER_CPU_THREADS", "0")) or (os.cpu_count() or 4)

model = None


def resolve_model(name, allow_download=True):
    """The local folder holding a Whisper model's weights.

    Looks in the cache first, so a model that is already downloaded loads with
    no network at all, and fetches it only when it is not there (and
    allow_download says so). Done once per model rather than once per
    precision: a failed download is the same failure however the weights
    would have been loaded.
    """
    if os.path.isdir(name):
        return name
    try:
        return download_model(name, local_files_only=True)
    except Exception:
        if not allow_download:
            raise
        return download_model(name)


def load_model():
    """Load the Whisper model, falling back across precision and hardware."""
    weights = {}
    unavailable = []

    def weights_of(name):
        if name not in weights:
            try:
                # After one failed download the smaller models are tried from
                # the cache only: the next download would wait out the same
                # network failure.
                weights[name] = resolve_model(name, allow_download=not unavailable)
            except Exception as e:
                print(f"[WARNING] Could not get the '{name}' model: {e}")
                unavailable.append((name, e))
                weights[name] = None
        return weights[name]

    for _name in _model_ladder:
        path = weights_of(_name)
        if path is None:
            continue
        for _ct in _compute_ladder:
            try:
                loaded = WhisperModel(
                    path,
                    device=device,
                    compute_type=_ct,
                    cpu_threads=_cpu_threads if device == "cpu" else 0,
                )
                print(f"Loaded '{_name}' model ({_ct})")
                return loaded
            except Exception as e:
                print(f"[WARNING] Failed to load '{_name}' model as {_ct}: {e}")

    if device == "cuda":
        print("[WARNING] CUDA model loading failed — falling back to CPU")
        for _name in _model_ladder:
            path = weights_of(_name)
            if path is None:
                continue
            for _ct in ("int8", "float32"):
                try:
                    loaded = WhisperModel(
                        path,
                        device="cpu",
                        compute_type=_ct,
                        cpu_threads=_cpu_threads,
                    )
                    print(f"Loaded '{_name}' model ({_ct})")
                    return loaded
                except Exception as e:
                    print(f"[WARNING] Failed to load '{_name}' model as {_ct}: {e}")

    if len(unavailable) == len(_model_ladder):
        raise SystemExit(
            f"Could not download the Whisper model '{_preferred}' ({unavailable[0][1]}). "
            "The first transcription downloads the weights and needs an internet "
            "connection; after that they are cached and nothing more is fetched. "
            "Connect and run this again, or set WHISPER_MODEL to a folder that "
            "already holds a downloaded model."
        )
    raise SystemExit(
        "Could not load any Whisper model. Check the install and free disk space."
    )


# Greedy decoding. Beam search explores five candidate transcripts per window
# and picks the best; on lecture speech it changes almost nothing and costs
# several times the decode time. Raise with WHISPER_BEAM_SIZE if a recording
# is genuinely hard to hear.
_beam_size = int(os.environ.get("WHISPER_BEAM_SIZE", "1"))

# Voice-activity detection drops silence before it reaches the model. Lecture
# recordings are full of pauses, and every skipped second is a second the
# model never has to decode. Set WHISPER_VAD=0 to disable.
_use_vad = os.environ.get("WHISPER_VAD", "1") != "0"

# The spoken language. "en" is the long-standing behaviour, and it avoids
# language detection misreading a recording that opens with silence or music.
# Set WHISPER_LANGUAGE to another ISO 639-1 code (de, fr, hi, ...) for other
# lectures, or to "auto" to let the model detect it per recording.
_language = os.environ.get("WHISPER_LANGUAGE", "en")
if _language == "auto":
    _language = None

# Whether each 30-second window is decoded with the text of the one before it.
# Off, because a mistake or a repeated phrase then carries into every window
# after it. Set WHISPER_CONDITION_ON_PREVIOUS_TEXT=1 to turn it on.
_condition_on_previous = os.environ.get("WHISPER_CONDITION_ON_PREVIOUS_TEXT", "0") == "1"

# Names and terms to expect, for example "Lecture on TLBs, ASIDs and Belady's
# anomaly." It stands in for the text before the recording, so with the setting
# above off it only reaches the first window.
_initial_prompt = os.environ.get("WHISPER_INITIAL_PROMPT", "").strip() or None


def split_audio_name(audio):
    """Extract (number, title) from an audio filename."""
    name = os.path.splitext(os.path.basename(audio))[0]
    if "_" in name:
        parts = name.split("_", 1)
        number = parts[0]
        title = parts[1] if len(parts) > 1 else name
        title = strip_video_extension(title)
    else:
        number = "1"
        title = name
    return number, title


def already_transcribed(json_filename):
    """True only if the existing JSON is complete and parseable.

    A transcript recording that the audio has no speech counts as complete.

    Checking the filename alone meant a transcript truncated by a crash or a
    Ctrl+C was skipped on every later run — permanently, and silently, since
    the file looked done. Anything unreadable is deleted so it gets redone.
    """
    path = os.path.join("jsons", json_filename)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("transcript root must be an object")
        return bool(data.get("chunks")) or data.get("no_speech") is True
    except (ValueError, OSError):   # ValueError covers JSON and Unicode decode errors
        print(f"  [!] {json_filename} is corrupt — re-transcribing")
        try:
            os.remove(path)
        except OSError:
            pass
        return False


def transcribe(path, use_vad):
    """Run one file and drain the segment generator.

    faster-whisper returns segments lazily, so the work happens here, not in
    the transcribe() call — which is also why progress can be reported at all.
    """
    segments, info = model.transcribe(
        path,
        language=_language,
        task="transcribe",
        beam_size=_beam_size,
        vad_filter=use_vad,
        vad_parameters={"min_silence_duration_ms": 500} if use_vad else None,
        condition_on_previous_text=_condition_on_previous,
        initial_prompt=_initial_prompt,
    )
    collected = []
    total = getattr(info, "duration", 0) or 0
    next_mark = 0.1
    for seg in segments:
        collected.append(seg)
        if total:
            done = seg.end / total
            if done >= next_mark:
                print(f"      {min(done, 1.0) * 100:.0f}%", flush=True)
                next_mark = done + 0.1
    return collected, info


def transcribe_with_fallback(path, use_vad=None):
    """Transcribe, dropping VAD if VAD is what broke.

    VAD is a second model in front of the real one, with its own weights to
    load. When it fails the recording is still perfectly transcribable — just
    without the silence-skipping — so a failure here costs speed, not the
    lecture.
    """
    use_vad = _use_vad if use_vad is None else use_vad
    try:
        return transcribe(path, use_vad)
    except Exception as e:
        if not use_vad:
            raise
        print(f"  [WARNING] VAD failed ({e}) — retrying without it", flush=True)
        return transcribe(path, False)


def run():
    """Transcribe the mp3s in audios/ into jsons/ and return the exit code."""
    global model
    if WhisperModel is None:
        print("[ERROR] faster-whisper is not installed. Install it with: pip install -r requirements.txt")
        return 1
    os.makedirs("audios", exist_ok=True)
    os.makedirs("jsons", exist_ok=True)
    print(f"Using: {device.upper()}")

    audios = sorted([f for f in os.listdir("audios") if f.endswith('.mp3')])
    print(f"Found {len(audios)} audio files", flush=True)

    # Loading the model costs seconds and gigabytes, so skip it when every file
    # is already transcribed.
    pending = {a for a in audios if not already_transcribed(f"{a}.json")}
    if pending:
        model = load_model()

    start_total = time.time()
    results = {"success": 0, "skipped": 0, "failed": 0}
    audio_seconds = 0.0
    print(f"PROGRESS 0/{len(audios)}", flush=True)

    for idx, audio in enumerate(audios, 1):
        json_filename = f"{audio}.json"
        if audio not in pending:
            print(f"[{idx}/{len(audios)}] Skipping {audio} (exists)", flush=True)
            results["skipped"] += 1
            print(f"PROGRESS {idx}/{len(audios)}", flush=True)
            continue

        number, title = split_audio_name(audio)

        print(f"[{idx}/{len(audios)}] Transcribing: {audio}", flush=True)
        start = time.time()

        try:
            # Validate file exists and is readable
            audio_path = f"audios/{audio}"
            if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
                print("  [!] Invalid audio file (empty or missing)")
                results["failed"] += 1
                continue

            segments, info = transcribe_with_fallback(audio_path)

            chunks = []
            text_parts = []
            malformed = 0
            for seg in segments:
                try:
                    chunk = {
                        "number": number,
                        "title": title,
                        "start": float(seg.start),
                        "end": float(seg.end),
                        "text": str(seg.text).strip()
                    }
                    if chunk["text"]:  # Only add non-empty chunks
                        chunks.append(chunk)
                        text_parts.append(chunk["text"])
                except (ValueError, AttributeError, TypeError) as e:
                    print(f"  [WARNING] Skipped malformed segment: {e}")
                    malformed += 1
                    continue

            if not chunks and malformed:
                print("  [!] No valid chunks extracted")
                results["failed"] += 1
                continue
            # Nothing malformed and nothing said: the recording has no speech. That
            # is an answer, not a failure, so it is recorded and never redone.
            no_speech = not chunks

            # Save with error handling
            try:
                # Write to a temp file and rename, so an interrupted save cannot
                # leave a half-written transcript that later runs treat as done.
                tmp_path = f"jsons/.{json_filename}.partial"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "chunks": chunks,
                        "text": " ".join(text_parts),
                        "language": getattr(info, "language", "en") or "en",
                        **({"no_speech": True} if no_speech else {}),
                    }, f, ensure_ascii=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, f"jsons/{json_filename}")

                elapsed = time.time() - start
                spoken = getattr(info, "duration", 0) or 0
                audio_seconds += spoken
                speed = f", {spoken / elapsed:.0f}x realtime" if elapsed > 0 and spoken else ""
                if no_speech:
                    print(f"  [=] No speech detected ({elapsed:.1f}s); recorded an empty transcript", flush=True)
                else:
                    print(f"  [+] Created {len(chunks)} chunks ({elapsed:.1f}s{speed})", flush=True)
                results["success"] += 1
            except Exception as e:
                print(f"  [!] Failed to save JSON: {e}")
                try:
                    if os.path.exists(f"jsons/.{json_filename}.partial"):
                        os.remove(f"jsons/.{json_filename}.partial")
                except OSError:
                    pass
                results["failed"] += 1

            # Deliberately nothing freed between files. CTranslate2 keeps the
            # model resident and reuses its own buffers, so the next lecture
            # starts decoding immediately instead of re-allocating.

        except Exception as e:
            print(f"  [!] Transcription failed: {e}", flush=True)
            results["failed"] += 1
            # Continue with next file instead of crashing.
        finally:
            # Every path out of the loop body, including the early `continue`s,
            # counts the file as handled.
            print(f"PROGRESS {idx}/{len(audios)}", flush=True)

    elapsed_total = time.time() - start_total
    overall = f" — {audio_seconds / elapsed_total:.0f}x realtime" if elapsed_total > 0 and audio_seconds else ""
    print(f"\nDone! ({elapsed_total:.1f}s total{overall})")
    print(f"  Success: {results['success']}, Skipped: {results['skipped']}, Failed: {results['failed']}")

    if results["failed"] > 0:
        # Exit 1 when nothing at all is usable, so the dashboard stops here and
        # names this stage instead of failing later in embedding.
        usable = results["success"] + results["skipped"]
        return PARTIAL_FAILURE if usable else 1

    if results["success"] > 0 or results["skipped"] > 0:
        print("[STATUS] Ready for next step")
    return 0


def main():
    """The script entry point: run, and exit with the stage's code if it is not 0."""
    # A console that cannot encode a file name must not take a stage down: print
    # the name with escapes instead of raising UnicodeEncodeError mid-run.
    sys.stdout.reconfigure(errors="backslashreplace")
    code = run()
    if code:
        sys.exit(code)
