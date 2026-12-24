# RAG Teaching Assistant

Drop lecture videos in. Ask a question. Get an answer grounded in what was actually said, with the timestamp where it was said.

Runs entirely on your machine — Whisper for transcription, Ollama for embeddings and generation. No API key, no upload, nothing leaves the laptop. Two things are downloaded once and then cached: the Whisper weights (from the Hugging Face Hub, on the first transcription) and the Ollama models (`ollama pull`). Until both are on disk the first run needs an internet connection; after that it works offline.

Transcription is the slow stage, so it runs on [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2) rather than the reference PyTorch implementation: same weights, roughly **18–27× realtime on a plain CPU**, and no 2 GB torch install to sit through.

---

## Quickstart

From a fresh clone, one command:

```bash
./scripts/start.sh        # or: make start    (macOS: double-click start.command)
```

It creates `.venv` (with [uv](https://docs.astral.sh/uv/) if you have it, otherwise `python3 -m venv`), installs `requirements.txt`, checks that ffmpeg, faster-whisper, Ollama and both models are in place (the [startup checks](#startup-checks)), and opens the dashboard. When something is missing it prints the exact command that fixes it (`brew install ffmpeg`, `ollama pull qwen2.5:1.5b`) and, on an interactive terminal, offers to pull the missing models. It never pulls without a yes or `RAG_AUTO_PULL=1`. A missing piece does not stop the dashboard opening: you can still ask questions of an already-processed library without ffmpeg.

Running it again is quick: dependencies are reinstalled only when `requirements.txt` changes, so a second launch is the preflight and the window, about a second. `make check` (or `.venv/bin/python preflight.py`) runs the checks alone, and `make check` works before the first `make start`, using `python3` until `.venv` exists.

**Your first five minutes.** The window tells you the next step as it opens. With nothing in the library: click **Upload Videos**, choose one or more recordings, then **Process Videos** (the first run downloads the Whisper weights and transcribes, so it is slow once). When the status bar shows chunks indexed, type a question and click **Ask**. Next launch it opens straight to Ask.

Prefer containers, a GPU or a step-by-step guide for your system? See [docs/INSTALL.md](docs/INSTALL.md): Docker (`docker compose up -d --build`, with an Ollama service), native macOS, Linux and Windows, and NVIDIA GPU setup for both.

On Windows, double-click `start.bat` or run the PowerShell twin of the launcher, which makes the same checks (Python 3.11–3.14 from python.org includes Tk; [ffmpeg](https://ffmpeg.org/) and [Ollama](https://ollama.com/download) installed first):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

The launcher needs Python 3.11–3.14 with Tk and stops with the package to install if Tk is missing (`brew install python-tk`, `sudo apt install python3-tk`). Intel Macs have no `onnxruntime` wheel for Python 3.14, so use 3.11–3.13 there; with uv installed the launcher fetches a suitable Python itself.

The last line the checks print is a summary, `Ready: everything checked is in place.` or `Missing: ffmpeg, model qwen2.5:1.5b. The fixes are listed above.`, so the result is visible before the window opens.

For CI or a headless smoke test, `RAG_NO_GUI=1 ./scripts/start.sh` (on Windows, `$env:RAG_NO_GUI = '1'` then `scripts\start.ps1`) does the same setup and checks, confirms `dashboard.py` imports, and exits without opening the window.

---

## How it works

Four stages, each a script you can run on its own.

```
videos/  ──video_to_mp3──>  audios/  ──mp3_to_json──>  jsons/  ──preprocess_json──>  chunks.json + embedding_matrix.npy (+ embedding_matrix.meta.json)
                                                                                            │
                                                                                      dashboard.py
```

**1. `video_to_mp3.py`** — extracts audio with ffmpeg. Runs conversions in a thread pool, and skips anything already converted, so re-running after adding one video costs one video.

Audio names include the full source basename (`1_lecture.mp4.mp3`), so an MP4
and MOV with the same stem remain separate lectures. Unambiguous old audio names
are reused. After successful replacement conversions, ambiguous legacy audio and
transcripts are preserved in `audios/.ambiguous/` rather than indexed twice.

A video you delete from `videos/` leaves the library the next time you run **Process Videos**: its audio, source record and transcript are moved to `audios/.orphaned/` (kept, not deleted), so it stops being transcribed and indexed, and `preprocess_json.py` drops the cached embeddings of any transcript that is gone.

**2. `mp3_to_json.py`** — transcribes with faster-whisper, keeping each segment's `start` and `end` timestamps. Picks CUDA when it's available and falls back to CPU, and picks its precision to match: `float16` on a GPU, `int8` on a CPU. Voice-activity detection drops silence before it reaches the model, so the pauses in a lecture cost nothing. A recording with no speech at all is written as an empty transcript marked `no_speech`, counted as done and skipped on later runs rather than re-transcribed and reported as a failure. Decoding is greedy rather than beam search — on lecture speech the transcript is the same and the decode is several times quicker.

The Whisper weights are looked up in the Hugging Face cache first and fetched only if they are missing, once per model rather than once per precision. With no network and nothing cached, the stage stops with a message saying the first transcription needs an internet connection (or a `WHISPER_MODEL` folder that already holds a model). `python preflight.py` and the dashboard's startup checks report the same thing before you start, and only when the weights are neither cached nor downloadable.

If the `small` model won't load it degrades to `base`, then `tiny`, and each size falls back through lower precisions first, rather than failing outright — a machine with less VRAM gets a worse transcript instead of no transcript.

**3. `preprocess_json.py`** — Whisper's segments are too short to retrieve against on their own, so `merge_segments()` combines them into ~150-word chunks with a 30-word overlap. Overlap matters: it stops an answer being cut in half at a chunk boundary. A lecture's last few sentences (under a third of a chunk of new words) are folded into the chunk before instead of becoming a near-duplicate of it. Chunks are embedded with `nomic-embed-text` in batches of 128, several batches in flight at once, with a retrying HTTP session and a per-item retry when a whole batch is rejected. Connection failures are retried, but a request that times out (`OLLAMA_TIMEOUT`) is not sent a second time, and once Ollama is unreachable the stage stops and lists the files it did not embed instead of waiting out every one.

Embeddings are cached per file under `.embed_cache/`, keyed by a hash of that file's chunk text and the model name. Adding one lecture to a library of twenty re-embeds one lecture, not twenty. Editing a transcript or switching embedding model invalidates only what changed.

Each script also prints `PROGRESS done/total` on a line of its own after every file it handles (converted, skipped or failed), which is what the dashboard's status bar reads. File names of any kind (spaces, quotes, leading dashes, non-ASCII) go through all four stages, and a console that cannot display a name prints it with escapes instead of aborting the stage.

Each script first checks the tools it depends on and exits `1` with a fix if one is missing (see [Startup checks](#startup-checks)). Then it exits `0` when every input succeeded, `2` when some inputs failed but the rest were processed, and `1` when inputs were given but none could be processed (`preprocess_json.py` also exits `1` when there are no transcripts at all). The dashboard carries on past a `2`, so one unreadable lecture does not block the others, and says which stage had failures.

The dashboard also checks model identity before loading saved embeddings. After
changing `EMBED_MODEL`, run **Process Videos** again to regenerate embeddings
from the transcripts.

Nothing on disk is pickled. Chunks are stored as `chunks.json`, vectors as
`embedding_matrix.npy` with its identity in `embedding_matrix.meta.json`, and
the per-file cache as `.npz`, all read without pickle, so a tampered file
cannot run code when it is loaded. The dashboard loads the corpus only when
all three agree on corpus, model and row count. An `embeddings.joblib` and
`.embed_cache/*.joblib` files left by an older version are ignored and can be
deleted; the first **Process Videos** run after upgrading re-embeds the whole
library in the new format (audio and transcripts are reused).

`nomic-embed-text` expects task prefixes, so chunks are embedded as
`search_document: …` and questions as `search_query: …`. EmbeddingGemma
(`embeddinggemma`, `embeddinggemma-2`) gets its own: `title: none | text: …`
and `task: search result | query: …`. Other embedding models get the raw text.

**4. `dashboard.py`** — a Tkinter interface. Your question is embedded, compared against every chunk by cosine similarity; a keyword search (BM25, in memory, offline) ranks the same chunks by the question's own words, which finds acronyms and names that embeddings blur; the two rankings are merged by reciprocal rank fusion, and of the top 8 those above a 0.3 similarity threshold or found by keyword are passed to `qwen2.5:1.5b` as context. If no chunk clears the threshold, shared words or not, it falls back to the best 3, and the model is told those scored as unrelated and to say the lectures do not cover the question unless an excerpt clearly answers it. Each answer ends with a "Sources:" line naming the lecture and M:SS–M:SS range of the best 3 chunks it was given, built from the retrieval results rather than from the model's text; after a fallback the same line is headed "Closest passages (low relevance):" instead, because those chunks are not what the answer rests on. The terminal shows the similarity scores of the chunks each answer used, which is what to look at when tuning `SIMILARITY_THRESHOLD`. Ollama silently drops the start of a prompt that overflows its context window, so each request sets `num_ctx` from the estimated prompt size plus `NUM_PREDICT` (rounded up to a multiple of 4096), excerpts are capped to a budget that keeps the whole request within 8192 tokens (lowest-ranked first to go, and the Sources line names only what was sent), and the best excerpt is placed last, next to the question. Instructions go in the system prompt, and the excerpts and the question are wrapped in per-request tags and treated as data, so text inside a lecture cannot pose as an instruction.

**Uploading from the dashboard.** **Upload Videos** copies the chosen files into `videos/` on a background thread, so a multi-gigabyte recording does not freeze the window. It checks that the disk has room for the whole selection first, logs `Uploading 2/5: name (1.8 GB)...` for each file, and keeps **Process Videos** disabled until the copy is done. Each file is copied to `videos/.<name>.partial` and renamed when complete; a copy that was interrupted (the window closed, power lost) leaves only that temp file, which is deleted the next time the dashboard starts.

**Processing from the dashboard.** **Process Videos** runs the three scripts in turn and then loads the index, so the status bar reads `Step N/4: … done/total files`. **Cancel** (enabled only while a run is going) stops the running stage and everything it started, such as the ffmpeg workers, with `SIGTERM` and a kill after 5 seconds, then deletes the `.partial` temp files they left and re-enables the buttons. Closing the window while a run is going asks first, then stops the stage and its workers the same way before the window closes, so nothing keeps running unseen. Because every output is written to a temp file and renamed, a cancelled or killed stage never leaves a truncated file behind; finished work is kept and the next run resumes from it.

If the saved index is refused at launch or after a run (for example it was built with another `EMBED_MODEL`, or its matrix is missing), the reason is written to the terminal pane and the "No Data" dialog, and a run whose index cannot be loaded ends with an error rather than "Processing complete".

The corpus matrix is normalised once, in place, at load (float32, no second copy), so a question is a single matrix–vector product and allocates nothing the size of the corpus. A synthetic 50k-chunk, 768-dimension library (154 MB) loads in about a second and answers in roughly 10 ms.

The model is instructed to answer **only** from the supplied excerpts, which is what keeps it honest about material it hasn't seen.

---

## Requirements

- Python 3.11–3.14
- [ffmpeg](https://ffmpeg.org/) on `PATH`
- [Ollama](https://ollama.com/) running locally

Runs on Windows, macOS and Linux. Hardware decides the speed, not the code:

| Machine | Whisper runs on | Precision | Default model |
|---|---|---|---|
| NVIDIA GPU | CUDA | `float16` | `small` |
| Apple / no GPU | CPU | `int8` | `base` |

CTranslate2 has no Metal backend, so an Apple machine transcribes on the CPU —
which is now fast enough that it stopped being the problem it was. A measured
run of the `base` model on an Intel Mac, no GPU at all: **46 seconds of speech
in 1.7 s, 27× realtime**. An hour of lecture lands in about two minutes.

A CUDA build needs NVIDIA's cuBLAS and cuDNN libraries on `PATH`; if they are
missing, the loader falls back through `int8_float16` and `float32` and, in
the worst case, the CPU. Override anything with `WHISPER_MODEL=small` if you
would rather wait for the accuracy.

To set up by hand instead of using the [Quickstart](#quickstart) launcher:

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

ollama pull nomic-embed-text     # embeddings
ollama pull qwen2.5:1.5b         # answering
```

### Settings

Everything is overridable by environment variable, and every value is validated
before anything runs (see [Startup checks](#startup-checks)):

| Variable | Default | Valid values | Does |
|---|---|---|---|
| `WHISPER_MODEL` | `small` on CUDA, else `base` | a Whisper size (`tiny`, `base`, `small`, `medium`, `large-v3`, `turbo`, `distil-*`, a `.en` variant), a Hugging Face repo id or a local model directory | transcription accuracy vs speed |
| `WHISPER_DEVICE` | auto | `cpu`, `cuda` | force the device |
| `WHISPER_COMPUTE_TYPE` | `float16` on CUDA, else `int8` | `int8`, `int8_float16`, `int8_float32`, `int16`, `float16`, `bfloat16`, `float32` | weight precision |
| `WHISPER_BEAM_SIZE` | `1` | whole number, 1-20 | raise to 5 for hard-to-hear audio |
| `WHISPER_VAD` | `1` | `0`, `1` | `0` transcribes silence too |
| `WHISPER_LANGUAGE` | `en` | `auto` or a lowercase language code (`en`, `de`, `fr`, ...) | spoken language; `auto` lets Whisper detect it per recording, which can misjudge a recording that opens with silence or music |
| `WHISPER_CONDITION_ON_PREVIOUS_TEXT` | `0` | `0`, `1` | `1` gives Whisper the text of the previous 30-second window: more consistent wording, but a mistake or a repeated phrase can carry through the rest of the recording |
| `WHISPER_INITIAL_PROMPT` | unset | any text | names and terms Whisper should expect; it only reaches the first 30-second window unless `WHISPER_CONDITION_ON_PREVIOUS_TEXT=1`. Lectures that already have a transcript keep it: to redo one, move its `.json` file out of `jsons/` and press Process videos |
| `VECTOR_STORE` | `files` (`sqlite` in Docker) | `files`, `sqlite` | where search reads the index from; see The vector store below |
| `WHISPER_CPU_THREADS` | all cores | whole number, 0-512 (`0` = all cores) | encoder threads on a CPU run |
| `OLLAMA_URL` | `http://localhost:11434` | an `http://` or `https://` address | where Ollama listens |
| `OLLAMA_TIMEOUT` | `120` | whole number of seconds, 1-3600 | how long the dashboard and `preprocess_json.py` wait for Ollama to embed or write an answer; raise it on a slow machine |
| `EMBED_MODEL` | `nomic-embed-text` | an Ollama model name | embedding model |
| `CHUNK_CONTEXT` | `0` | `0`, `1` | `1` describes each section of a lecture and searches the description too; see Chunk context below |
| `EMBED_CONCURRENCY` | `3` | whole number, 1-32 | embedding batches in flight at once |
| `ANSWER_MODEL` | `qwen2.5:1.5b` | an Ollama model name | answering model |
| `RERANK_MODEL` | unset (off) | a cross-encoder name [fastembed supports](https://qdrant.github.io/fastembed/examples/Supported_Models/) | reorders the best 24 chunks before the top 8 are used; see Reranking below |
| `NUM_PREDICT` | `300` | whole number, 16-4096 | most tokens the model may write for one answer; an answer that reaches it ends with `[answer truncated]` |
| `SIMILARITY_THRESHOLD` | `0.3` | number, -1 to 1 | cosine similarity below which a chunk is treated as unrelated, unless keyword search found it |
| `TOP_K` | `8` | whole number, 1-100 | chunks passed to the model as context |
| `FALLBACK_K` | `3` | whole number, 1-100 | chunks used when nothing clears the threshold |
| `RAG_NO_GUI` | unset | `0`, `1` | `1` makes `scripts/start.sh` (or `start.ps1`) set up and check everything, then exit without opening the window |
| `RAG_WEB_HOST` | `127.0.0.1` | an address to listen on | the web app's bind address; only the Docker image changes it (see [INSTALL](docs/INSTALL.md#docker)) |
| `RAG_AUTO_PULL` | unset | `0`, `1` | `1` lets `preflight.py` (and so the launcher) pull missing Ollama models without asking |
| `CLEAR_ON_START` | unset | `0`, `1` | `1` wipes the derived work (audio, transcripts, embeddings) on launch, for a clean demo; `videos/` is kept |

### Chunk context

A chunk from the middle of a lecture often never names its subject. With `CHUNK_CONTEXT=1`, Process Videos puts the
lecture's title and one sentence on the surrounding section (6 chunks, about five minutes) in front of each chunk before
it is embedded and keyword-searched. The sentence is written by `ANSWER_MODEL`, which must be pulled for that stage too.
It is only searched: answers and sources still use the lecture's own words. Each section is described once and kept in
`.embed_cache/`; if the model fails, the title is used alone and the next run tries again.

It is off by default because switching it on or off re-embeds every lecture and adds one model call per section.
Indexes made without it keep working.

### Reranking

Off by default. A cross-encoder reads the question together with each of the best 24 chunks (and its context, if it has
one, cut to the room the question and the chunk leave) and puts the ones that answer it first, before the top `TOP_K` go
to the answer model. A question too long to fit beside the longest of these chunks is cut too, to the same words for all
of them so that their scores compare. It always gets room for its first 64 tokens, and is then cut back to the last whole
character, so slightly fewer can be left. Only the reranker's copy is cut. If the model's tokenizer cannot be read, sizes
are counted in bytes and that room is 256 bytes; a very long question can then still cost a chunk some of its end, if it
is mostly punctuation or other text with a token for every byte or two. To turn it on:

```bash
pip install -r requirements-rerank.txt
export RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2      # 80 MB, English
export FASTEMBED_CACHE_PATH=~/.cache/fastembed         # the default is a temporary folder
```

The first question downloads the model from Hugging Face; after that it is read from the cache folder. If the package or
the model is missing, answers use the search order and the terminal says why. The Docker image does not include it.
`make eval` shows whether it helps.

### Startup checks

The dashboard checks its setup at launch, and each pipeline script checks what
it needs before it starts. Nothing is guessed: a missing piece is reported with
the command that fixes it.

| Check | Fix shown | Disables |
|---|---|---|
| `ffmpeg` on `PATH` | `brew install ffmpeg`, `winget install ffmpeg` or `sudo apt install ffmpeg` | Process Videos |
| `faster-whisper` imports | `python -m pip install -r requirements.txt` | Process Videos |
| Whisper weights are cached, or the Hugging Face Hub is reachable to fetch them | connect once, or set `WHISPER_MODEL` to a downloaded model folder | Process Videos |
| Ollama answers at `OLLAMA_URL` | `ollama serve` | Process Videos and Ask |
| `EMBED_MODEL` is pulled | `ollama pull nomic-embed-text` (or your model) | Process Videos and Ask |
| `ANSWER_MODEL` is pulled | `ollama pull qwen2.5:1.5b` (or your model) | Ask |

The dashboard runs these checks first, then, only if Ollama is not answering, starts it (`ollama serve`, listening where `OLLAMA_URL` points) and checks again. It does this only when `OLLAMA_URL` names this machine (`localhost`, `127.0.0.1` or `::1`) and the `ollama` command exists; for a remote Ollama it says so and leaves it alone.

Problems appear in red under the buttons and in the terminal pane (and on the
launching terminal), and only the buttons that need the missing piece are
disabled. Fix the problem, then click **Re-check Setup**; no restart is needed.
A script run on its own prints the same message to stderr and exits `1`.

`python preflight.py` runs the same checks from the command line, which is what the launcher and `make check` call. It needs only the Python standard library, so it works before requirements are installed. It prints one line per piece, the fix for each gap, and exits `0` when everything is ready and `1` otherwise. When a model is missing and the `ollama` CLI is there, it offers to pull it (a yes at the prompt on a terminal, or `RAG_AUTO_PULL=1`); it never pulls unasked.

An invalid setting is reported by name and the reason (for example
`TOP_K='many' must be a whole number`) before anything starts; the dashboard
shows it in a dialog and exits `1`.

If Ollama fails while you are asking a question (not running, too slow, or the
model is missing), the answer area shows a one-line explanation and the fix,
and the window stays usable: ask again once it is fixed.

---

## Running it

Without the dashboard's buttons, from the activated `.venv` (the launcher creates it):

```bash
source .venv/bin/activate      # Windows: .venv\Scripts\activate
mkdir -p videos audios jsons
# put lecture recordings in videos/   (.mp4 .avi .mkv .mov)

python video_to_mp3.py       # extract audio
python mp3_to_json.py        # transcribe, with timestamps
python preprocess_json.py    # chunk and embed
python dashboard.py          # ask questions
```

The same code is a package, with no user interface in it, for other programs to call. The stages work in the current directory and return the exit code described above; answering takes a loaded index and a requests session:

```python
import requests
from rag_assistant import ingest, transcribe, index, answer

ingest.run(); transcribe.run(); index.run()          # videos/ -> audios/ -> jsons/ -> the index
found = answer.load_index(".")                       # None until a library has been indexed
reply = answer.ask(found, "What is a pointer?", requests.Session())
print(reply.text, reply.sources_line)                # raises answer.AnswerError, with a readable message
```

Importing these modules reads the settings from the environment, so check them first with `rag_assistant.preflight.check_config()`, as the scripts do.

### Web app

A browser version of the dashboard, for this computer only:

```bash
pip install -r requirements-web.txt     # FastAPI and uvicorn; the dashboard does not need them
python webapp.py                        # then open http://127.0.0.1:8000/
```

Upload lecture videos, press Process videos to watch the three stages progress, ask a question, and click a timestamp in the answer or in Sources to play that video from that moment. It works on the current folder's library, or on the folder in `RAG_LIBRARY`; `RAG_WEB_PORT` (default 8000) and `MAX_UPLOAD_MB` (default 2048) change the port and the size limit.

It is built to be reachable only from the machine it runs on: the server binds to `127.0.0.1` (the [Docker image](docs/INSTALL.md#docker) sets `RAG_WEB_HOST=0.0.0.0` inside the container, and compose publishes the port on `127.0.0.1` only), requests with any other Host are refused (DNS rebinding), and so are POSTs carrying another site's Origin. Uploads take a bare file name only (no folders, hidden names or device names), one of `.mp4 .avi .mkv .mov`, whose first bytes must match that container, under the size limit; they are written to a temporary file and renamed into `videos/`, and never overwrite. A video is played by its lecture number, resolved on the server from the audio the pipeline made, so no request names a path. Browsers play `.mp4` best; a `.mkv` or `.avi` may not play in every browser.

#### Courses and accounts

**Opening a course from Moodle.** `python webapp.py launch-link COURSE_ID` prints a signed link to paste into Moodle as a URL resource; following it signs the student in to that course only, read-only. It can also be framed inside a Moodle page. It is off unless `RAG_LAUNCH_SECRET` is set. Setup, limits and revoking are in [docs/MOODLE.md](docs/MOODLE.md).

**Spoken language per course.** In the web app a teacher of the course picks each course's spoken language from the *Spoken language* list under the course picker (or `PUT /api/courses/<id>/language` with `{"language": "hi"}`; `"auto"` detects it per video; empty uses the server's `WHISPER_LANGUAGE`). Processing then runs the transcription stage with that language, so an English course and a Hindi course can sit side by side. It applies to videos transcribed from then on: a video that already has a transcript keeps it, so to redo one in another language move its file from `jsons/` out of the way and press Process videos. The question's language is not a setting: the model is told to answer in the language the question is written in, whatever language the excerpts are in. For Hindi, retrieval needs an embedding model that reads Hindi: `nomic-embed-text` is mostly English, so set `EMBED_MODEL` to a multilingual one you have pulled (for example `bge-m3`; this app never pulls models for you) and press Process videos again to re-embed. Tested here with Hindi text through the web app, the transcription stage and the prompt using stand-ins for Whisper and Ollama; how well a real Whisper model hears Hindi, or a real model writes it, is not tested.

**The vector store.** By default the index is `chunks.json` plus `embedding_matrix.npy`, held in memory. Set `VECTOR_STORE=sqlite` (the Docker image does) and the index stage also writes `vectors.db` into the course's folder, one SQLite file per course, so a question is answered only from that course's vectors, read a block at a time (about 12 MB at once however large the library). It is exact search, not approximate, runs fully offline and needs nothing beyond Python's `sqlite3`: no extra service, download or account. Libraries indexed before the store existed need no re-embedding: `python webapp.py migrate-index` copies the library's and every course's index into a store (the files stay, so switching back to `VECTOR_STORE=files` works), and with `VECTOR_STORE=sqlite` the app does the same for any folder without a store each time it starts. A store made with another `EMBED_MODEL` or prefix is refused with a message rather than searched; run Process Videos to rebuild. In Docker, `vectors.db` lives on the `library` volume with the rest of each course.

**The processing queue.** Press Process videos and the run is written to `webapp.db` before it starts, so it is not lost if the app stops. Runs go one after another (a run is heavy on the machine), oldest first: pressing it for a second course while another is processing queues it, and that course's page says how many runs are ahead. After a restart the page shows the last run's result, and a run that was cut off is put back in the queue and carries on where it stopped, because every stage skips work it has already done. A run that is cut off three times in a row is marked failed instead of looping; press Process videos to try again. The last 10 runs of each course are kept. An upload that was cut off leaves only a `.partial` file, which is deleted at the next start, so upload that video again.

Lectures belong to courses. The library folder itself is the first course; each course you create from the page gets its own folder, `courses/<id>/`, with its own videos, transcripts and index, so a question is answered only from that course's lectures. Courses, accounts, sessions and the processing queue are kept in `webapp.db` (SQLite) in the library folder.

Accounts are off by default: one person, no sign-in, as before. To turn them on:

```bash
python webapp.py create-user NAME --role administrator   # asks for the password; run once per account
RAG_ACCOUNTS=1 python webapp.py
```

An administrator can use every course and, from the page, create courses and accounts and assign teachers; a teacher manages only the courses they are assigned to and enrolls students in them (roles, rules and upgrading: [docs/ACCOUNTS.md](docs/ACCOUNTS.md)). A student sees only the courses they are enrolled in and can read the lectures, ask questions and play videos there. Nobody can sign themselves up; `create-user NAME` (no `--role`) makes a student. `RAG_ACCOUNTS` must be `0` or `1`, and the app will not start with accounts on and no administrator.

Passwords are 10-128 characters, stored as salted scrypt hashes (N=2^15, r=8, p=3). A session is a random token in an HttpOnly, SameSite=Strict cookie, stored only as its SHA-256, lasting 8 hours and ended by signing out, by changing the password (`POST /api/me/password`) or by deleting the account. Every request other than GET must also carry the session's CSRF token in the `X-CSRF-Token` header, which the page does for you. Five wrong passwords for a username lock it for 15 minutes (which also means anyone who can reach the server can lock an account out for that long), and at most four password checks run at once. If you delete `webapp.db`, delete `courses/` too: course numbers start again and would pick up the old folders. The server still listens on `127.0.0.1` only, over plain HTTP, so the cookie is not marked Secure; do not put it behind a public address without HTTPS in front.

Every stage is resumable. Each skips work it has already done, so adding a
lecture later does not re-process the library — and output is written to a
temporary file and renamed into place, so an interrupted run leaves no
half-finished transcript that later runs would mistake for a complete one.

---

## Why local

The obvious build here is Whisper API plus a hosted embedding model, and it would be less code. This runs offline instead because lecture recordings are often not yours to upload, an always-on API key is a running cost for something used in bursts, and once the Whisper weights and Ollama models have been downloaded the whole pipeline still works on a train.

The trade is quality: `qwen2.5:1.5b` is a small model, and answers are correspondingly plainer than a frontier model would give. Retrieval quality is doing most of the work, which is where the chunking and overlap earn their place.

---

## Layout

```
rag_assistant/ingest.py      ffmpeg extraction, thread-pooled, resumable, atomic
rag_assistant/transcribe.py  faster-whisper transcription with timestamps, model ladder
rag_assistant/index.py       segment merging, batched embeddings, retry logic
rag_assistant/answer.py      loading the index, dot-product retrieval, prompt assembly, the answer
rag_assistant/keywords.py    keyword search (BM25) over the chunks
rag_assistant/rerank.py      the optional reranker
rag_assistant/context.py     the optional description of each section
rag_assistant/dashboard.py   Tkinter UI (lite mode): buttons, cancel and progress; asks via rag_assistant.answer
rag_assistant/config.py      the Ollama and model settings every stage shares
rag_assistant/preflight.py   startup checks, settings validation, readable Ollama errors
rag_assistant/media.py       the one list of video extensions
video_to_mp3.py       `python video_to_mp3.py`: runs the ingest stage (the launchers and dashboard call these)
mp3_to_json.py        `python mp3_to_json.py`: runs the transcribe stage
preprocess_json.py    `python preprocess_json.py`: runs the index stage
rag_assistant/web.py       the web app: FastAPI backend (uploads, progress, questions, video serving)
rag_assistant/access.py    optional accounts: sign-in, roles, CSRF, courses and enrollment routes
rag_assistant/library_lock.py  keeps a backup or a restore away while the library is used
rag_assistant/store.py     the web app's SQLite database (users, sessions, courses, enrollments)
rag_assistant/passwords.py scrypt password hashing
rag_assistant/web_static/ its page, script and style
webapp.py             `python webapp.py`: serves the web app on 127.0.0.1
Dockerfile            the web app as a container image (ffmpeg included; Ollama is a separate service)
docker-compose.yml    the app plus Ollama, with volumes and health checks, published on 127.0.0.1 only
docker-compose.gpu.yml  override that adds an NVIDIA GPU to both services
docs/INSTALL.md       install guide: Docker, macOS, Linux, Windows, NVIDIA GPU
docs/BACKUP.md        backing up and restoring a library (`webapp.py backup`, `webapp.py restore`)
dashboard.py          `python dashboard.py`: opens the desktop window
preflight.py          `python preflight.py`, the check the launchers run (same module as rag_assistant.preflight)
media.py              the old import name for rag_assistant.media
scripts/start.sh      one-command launcher: .venv, requirements, preflight, dashboard
scripts/start.ps1     the same launcher for Windows PowerShell
start.command         macOS double-click wrapper for scripts/start.sh
start.bat             Windows double-click wrapper for scripts/start.ps1
Makefile              make start / make check / make eval
evals/                synthetic lectures, questions and the retrieval and faithfulness measurements
tests/                pipeline, dashboard, audio and crash-safety tests
tests/_pipeline.py    shared loader compiling script definitions in isolation
pyproject.toml        package metadata, ruff and pytest settings
requirements.txt      runtime dependencies
requirements-web.txt  adds FastAPI and uvicorn for the web app
requirements-rerank.txt  adds the optional reranker
requirements-dev.txt  adds the pinned test and lint tools CI uses
project_blueprint.txt older design notes (predates the pickle-free storage)
```

## Tests

```bash
pip install -r requirements-dev.txt && pytest tests/ -q
```

Tests covering audio conversion, transcription loop and device fallbacks, PyAV
compatibility, chunk sizing, timestamp correctness, overlap, content
preservation, linear scaling, embedding-cache invalidation, parallel batch
ordering, the crash-safety of every file the pipeline writes (including a stage
killed midway), corpus and model identity on load, prompt construction, the
dashboard's threading, cancelling a run, progress reporting, a 50k-chunk
memory bound, and all four stages on awkward file names. They need no models
and no network: the end-to-end tests use stand-in ffmpeg, Whisper and Ollama
on 127.0.0.1.

## Measuring retrieval

`make eval` (after `pip install -r requirements.txt`) asks 48 questions about three lectures and reports how often the
passage that answers each one is found: recall@1, @3 and @8 (the share of questions with an answering chunk in the first
1, 3 or 8) and MRR@8 (the mean of 1/rank, 0 when it is not in the first 8). The lectures in `evals/lectures/` are
**synthetic**: written for this purpose, not transcribed from real recordings, with timestamps computed from word
counts. 27 questions name a term as the lecture does; 21 ask in other words. Another 12 are unanswerable: most are close
to a lecture's subject but not covered by it, two have nothing to do with any. They do not count towards these numbers.

With Ollama running, embeddings come from `EMBED_MODEL`. Without it (or with `python -m evals --stand-in`) a stand-in
that only matches shared words takes its place, so ranking changes can be compared on any machine. The stand-in's numbers
say nothing about a real embedding model. Measured with the stand-in, over 35 chunks:

| Ranking | recall@1 | recall@3 | recall@8 | MRR@8 |
|---|---|---|---|---|
| cosine similarity | 0.354 | 0.583 | 0.833 | 0.498 |
| with keyword search (how the app ranks) | 0.479 | 0.771 | 0.875 | 0.625 |

Recall@8 measures the ranking, not what the answer model gets to read. The app sends it the first `TOP_K` (8) chunks, but
only the first `FALLBACK_K` (3) when no chunk clears `SIMILARITY_THRESHOLD`. So the report also gives "evidence sent": the
share of questions whose answering passage is in the excerpts the app would really send, chosen by the app's own code.
With the stand-in that is 0.792 (38 of 48 questions) against a recall@8 of 0.875 (42 of 48), because its similarities are
low and 38 of the 48 questions get only 3 chunks.

With Ollama's embeddings it also reports for how many unanswerable and answerable questions no chunk clears
`SIMILARITY_THRESHOLD`, which is when the app tells the model that the lectures may not cover the question.

`python -m evals --answers` also writes an answer to each question with `ANSWER_MODEL` and reports faithfulness: the
share of an answer's claims that the retrieved passages support, as
[Ragas](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/) defines it. A model does the
judging (`--judge MODEL`, by default `ANSWER_MODEL`), and a small one judges poorly, so name a stronger one if you have
it. The same judge measures abstention: the share of the unanswerable questions where the answer says that the lectures
do not cover them. No numbers are given here because none have been measured with a real model yet.
