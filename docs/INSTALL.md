# Installing RAG Teaching Assistant

Everything runs on your own computer. Nothing is sent to a cloud service and no account or API key is needed. Two things are downloaded once and then cached: the Ollama models and the Whisper weights.

Pick one way:

| | Best for | You need |
|---|---|---|
| [Docker](#docker) | the same setup on any machine, a server in a lab, nothing installed on the host | Docker with Compose v2 |
| [macOS](#macos), [Linux](#linux), [Windows](#windows) | the desktop window (Tkinter) and the quickest start on a laptop | Python 3.11-3.14, ffmpeg, Ollama |
| [NVIDIA GPU](#nvidia-gpu) | faster transcription on either route | an NVIDIA card and driver |

Whatever you pick, the answering model is small (`qwen2.5:1.5b`, about 1 GB) and runs on a CPU, and a 1-hour lecture transcribes in a few minutes on a plain CPU.

## Docker

Two services: `ollama` (embeddings and answers) and `app` (the web app, from the [Dockerfile](../Dockerfile)). Only the app is reachable from outside the containers, and only on this computer: compose publishes it on `127.0.0.1`, because the app has no sign-in.

```bash
git clone https://github.com/underratedgitter/RAG-teaching-assistant.git
cd RAG-teaching-assistant

docker compose up -d --build

# once, to download the two models into the ollama volume (about 1.3 GB)
docker compose exec ollama ollama pull nomic-embed-text
docker compose exec ollama ollama pull qwen2.5:1.5b
```

Open <http://127.0.0.1:8000/>. Upload a lecture, press Process videos, then ask. The first transcription downloads the Whisper weights into the `whisper` volume, so it needs internet once and is slow once.

`docker compose ps` shows both services as `healthy` when they are ready. The app waits for Ollama's health check before it starts.

### Where your data lives

Three named volumes, which survive `docker compose down` and rebuilds:

| Volume | Holds |
|---|---|
| `library` (mounted at `/data`) | uploaded videos, audio, transcripts, the index |
| `whisper` (mounted at `/cache`) | Whisper weights |
| `ollama` | Ollama models |

Compose prefixes the project name, so the full names are `rag-teaching-assistant_library` and so on (`docker volume ls`).

To back up the library, with the app stopped (choose a new name in the third line, because `docker cp` overwrites):

```bash
docker compose stop app
docker compose run -T --no-deps --name rag-backup app python webapp.py backup /tmp/library.tar
docker cp rag-backup:/tmp/library.tar ./library-2026-01-31.tar
docker rm rag-backup
docker compose start app
```

The file holds names and password hashes and is not encrypted, so keep it where only you can read it. [BACKUP.md](BACKUP.md) says what is in it, which settings to keep separately, and how to [restore it](BACKUP.md#with-docker).

```bash
docker compose down        # stop, keep the data
docker compose down -v     # stop and DELETE the library, the Whisper weights and the models
```

### Settings

Any variable in the README's [Settings](../README.md#settings) table goes under `environment:` for the `app` service in `docker-compose.yml` (for example `WHISPER_LANGUAGE: auto` or `ANSWER_MODEL`; pull the matching model into `ollama` first). Two host-side variables, set in the shell or a `.env` file next to the compose file:

| Variable | Default | Does |
|---|---|---|
| `RAG_PORT` | `8000` | the port on this computer |
| `OLLAMA_TAG` | `latest` | the `ollama/ollama` image tag, to pin a version |

The image itself sets `RAG_LIBRARY=/data` and `RAG_WEB_HOST=0.0.0.0` (listen on all of the container's interfaces so the published port reaches it). Leave those alone; the Host and Origin checks that protect the app still apply.

### Sign-in for a shared computer

By default there are no accounts. To use the course and sign-in features (README: [Web app](../README.md#web-app)), create an administrator inside the container, then switch accounts on:

```bash
docker compose exec app python webapp.py create-user NAME --role administrator   # asks for the password
```

Add `RAG_ACCOUNTS: "1"` under `environment:` for `app` and run `docker compose up -d`. The accounts are stored in the `library` volume. Teachers and students are then added from the page: see [ACCOUNTS.md](ACCOUNTS.md). The port stays published on this computer only.

### Updating

```bash
git pull
docker compose up -d --build
```

### Ollama on the host instead (macOS)

Docker on a Mac cannot use the Apple GPU, so Ollama in a container is CPU-only there. To use an Ollama installed on the Mac, which can, run only the app and point it at the host:

```bash
OLLAMA_URL=http://host.docker.internal:11434 docker compose up -d --build --no-deps app
```

## macOS

1. Install [Homebrew](https://brew.sh/), then `brew install python@3.13 python-tk ffmpeg` and [Ollama](https://ollama.com/download).
2. `git clone https://github.com/underratedgitter/RAG-teaching-assistant.git && cd RAG-teaching-assistant`
3. `./scripts/start.sh` (or double-click `start.command`).

The launcher makes `.venv`, installs the requirements, checks ffmpeg, Ollama and both models, and opens the desktop window. When a model is missing it prints the `ollama pull` to run and offers to run it. For the browser version instead: `.venv/bin/pip install -r requirements-web.txt && .venv/bin/python webapp.py`.

Apple machines transcribe on the CPU (CTranslate2 has no Metal backend); it is fast enough, about 27x realtime for the `base` model on an Intel Mac. Intel Macs have no `onnxruntime` wheel for Python 3.14, so use 3.11-3.13 there.

## Linux

```bash
sudo apt install python3 python3-venv python3-tk ffmpeg      # Debian, Ubuntu
curl -fsSL https://ollama.com/install.sh | sh                # or see https://ollama.com/download
git clone https://github.com/underratedgitter/RAG-teaching-assistant.git && cd RAG-teaching-assistant
./scripts/start.sh
```

The Python must be 3.11-3.14. On a server with no display, skip Tk and use the web app, or the Docker route above: `.venv/bin/pip install -r requirements-web.txt && .venv/bin/python webapp.py`.

## Windows

1. Install Python 3.11-3.14 from [python.org](https://www.python.org/downloads/) (it includes Tk), [ffmpeg](https://ffmpeg.org/) (`winget install ffmpeg`) and [Ollama](https://ollama.com/download).
2. Download or clone the repository.
3. Double-click `start.bat`, or in PowerShell: `powershell -ExecutionPolicy Bypass -File scripts\start.ps1`.

It runs the same checks as the macOS and Linux launcher. For the browser version, in the same folder: `.venv\Scripts\pip install -r requirements-web.txt` then `.venv\Scripts\python webapp.py`.

Docker Desktop with the WSL 2 backend also works: follow the [Docker](#docker) steps in a WSL terminal.

## NVIDIA GPU

A GPU speeds up transcription (Whisper runs in `float16` on CUDA, and `small` becomes the default model) and Ollama's answers. The code picks CUDA by itself when it can load it and falls back to the CPU otherwise.

### With Docker

1. Install the NVIDIA driver on the host, then the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), and restart Docker. Check it with `docker run --rm --gpus all ubuntu nvidia-smi`.
2. Start with the GPU override on top of the normal file:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

The override builds the image with `WITH_CUDA=1`, which adds NVIDIA's cuBLAS and cuDNN (about 1 GB), and reserves the GPU for both `ollama` and `app`. Everything else, including the localhost-only port, is unchanged. Use the same `-f` pair for later `up`, `down` and `logs` commands.

On Docker Desktop for Windows the GPU is passed through the WSL 2 backend with a current NVIDIA driver; there is no GPU in Docker on macOS.

### Without Docker

Transcription needs CUDA 12 libraries that the NVIDIA driver does not include: cuBLAS 12 and cuDNN 9. In the launcher's virtual environment:

```bash
.venv/bin/pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
export LD_LIBRARY_PATH=$(.venv/bin/python -c 'import os, nvidia.cublas.lib, nvidia.cudnn.lib as c; print(os.path.dirname(nvidia.cublas.lib.__file__) + ":" + os.path.dirname(c.__file__))'):$LD_LIBRARY_PATH
```

(On Windows, install the same packages or the CUDA 12 and cuDNN 9 runtimes from NVIDIA and put their `bin` folders on `PATH`.) If the libraries cannot be found the loader steps down through `int8_float16` and `float32` and finally the CPU, so a missing library costs speed, not the run. Ollama uses the GPU on its own once its driver is installed.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `docker compose up` says a port is in use | set `RAG_PORT=8001` (or any free port) and open that port |
| The page loads but Process videos fails at "Creating embeddings" | the models are not pulled: run the two `ollama pull` commands above, then Process videos again |
| First transcription fails offline | the Whisper weights download once from the Hugging Face Hub; connect once |
| `docker compose ps` shows `ollama` unhealthy | give it a minute on first start; `docker compose logs ollama` says why |
| GPU not used in Docker | `docker run --rm --gpus all ubuntu nvidia-smi` must work first; then use both `-f` files on every command |
| The launcher says Tk is missing | install your Python's Tk package (`brew install python-tk`, `sudo apt install python3-tk`) |
| Anything else | `python preflight.py` (or `make check`) lists what is missing and the command that fixes it |
