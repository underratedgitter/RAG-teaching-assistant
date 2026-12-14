# The web app (webapp.py) as a container. Ollama is a separate service: see
# docker-compose.yml. docs/INSTALL.md walks through using it.
#
#   docker build -t rag-teaching-assistant .
#   docker build --build-arg WITH_CUDA=1 -t rag-teaching-assistant:gpu .
FROM python:3.12-slim-bookworm

# 1 adds NVIDIA's cuBLAS and cuDNN, which faster-whisper needs to transcribe on
# a GPU. The CPU image stays about a gigabyte smaller without them.
ARG WITH_CUDA=0

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    RAG_LIBRARY=/data \
    RAG_WEB_HOST=0.0.0.0 \
    VECTOR_STORE=sqlite \
    HF_HOME=/cache/huggingface \
    LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib

# ffmpeg extracts the audio; the Python packages come from requirements-web.txt.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 rag \
    && mkdir -p /data /cache \
    && chown rag:rag /data /cache

WORKDIR /app

COPY requirements.txt requirements-web.txt ./
RUN pip install -r requirements-web.txt \
    && if [ "$WITH_CUDA" = "1" ]; then pip install "nvidia-cublas-cu12" "nvidia-cudnn-cu12==9.*"; fi

COPY *.py ./
COPY rag_assistant ./rag_assistant

# /data holds the library (videos, transcripts, index) and /cache the Whisper
# weights; compose mounts a volume on each so they outlive the container.
USER rag
EXPOSE 8000
CMD ["python", "webapp.py"]
