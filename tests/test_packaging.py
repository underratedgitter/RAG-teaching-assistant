"""pyproject.toml describes the package the scripts and the Docker image use."""
import tomllib
from pathlib import Path

import pytest

import rag_assistant

ROOT = Path(__file__).parent.parent
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _requirements(name):
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line and not line.startswith(("#", "-r"))]


@pytest.mark.parametrize("extra", ["web", "rerank"])
def test_an_extra_matches_its_requirements_file(extra):
    assert PROJECT["project"]["optional-dependencies"][extra] == _requirements(f"requirements-{extra}.txt")


def test_every_file_of_the_package_is_shipped():
    package = Path(rag_assistant.__file__).parent
    folders = {p.parent for p in package.rglob("*") if p.is_file() and "__pycache__" not in p.parts}

    assert PROJECT["tool"]["setuptools"]["packages"] == ["rag_assistant"]
    assert PROJECT["tool"]["setuptools"]["package-data"]["rag_assistant"] == ["web_static/*"]
    assert folders == {package, package / "web_static"}
