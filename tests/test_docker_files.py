"""The container files keep the app local-only and the image small and unprivileged.

Docker itself is not needed: these read the files as text. CI also builds the
image and runs `docker compose config` on both compose files.
"""
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
COMPOSE = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
GPU_COMPOSE = (ROOT / "docker-compose.gpu.yml").read_text(encoding="utf-8")
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
DOCKERIGNORE = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()


def services(text):
    """Service name -> its block of the compose file, comments dropped."""
    body = text.split("\nservices:\n")[1].split("\nvolumes:")[0]
    lines = [line for line in body.splitlines() if not line.lstrip().startswith("#")]
    blocks, name = {}, None
    for line in lines:
        key = re.match(r"^  (\w+):\s*$", line)
        if key:
            name = key.group(1)
            blocks[name] = []
        elif name:
            blocks[name].append(line)
    return {name: "\n".join(block) for name, block in blocks.items()}


def published_ports(block):
    listed = re.search(r"^    ports:\n((?:      - .*\n?)+)", block, re.MULTILINE)
    return re.findall(r'- "?([^"\n]+)"?', listed.group(1)) if listed else []


def test_the_only_published_port_is_bound_to_the_loopback_address():
    ports = [port for block in services(COMPOSE).values() for port in published_ports(block)]

    assert len(ports) == 1
    assert ports[0].startswith("127.0.0.1:")


def test_ollama_is_not_published_to_the_host():
    assert published_ports(services(COMPOSE)["ollama"]) == []


def test_the_gpu_override_publishes_nothing():
    assert "ports:" not in GPU_COMPOSE


def test_the_container_listens_on_all_interfaces_and_runs_unprivileged():
    assert "RAG_WEB_HOST" in DOCKERFILE
    assert re.search(r"^USER rag$", DOCKERFILE, re.MULTILINE)


def test_the_build_context_leaves_out_media_secrets_and_history():
    for name in ("videos", "audios", "jsons", ".git", ".env", ".venv"):
        assert any(line.strip("/") == name or line.startswith(name) for line in DOCKERIGNORE), name


def test_every_service_has_a_healthcheck():
    assert all("healthcheck:" in block for block in services(COMPOSE).values())


def test_the_image_keeps_each_course_index_in_the_sqlite_vector_store():
    # vectors.db is stdlib sqlite3 in the course folder on the library volume: no extra service or download.
    assert re.search(r"^\s+VECTOR_STORE=sqlite\b", DOCKERFILE, re.MULTILINE)
