"""Text files are read and written as UTF-8, whatever the platform default is.

Windows opens text files as cp1252, which cannot decode dashboard.py (it
contains "\u2014" and "\u2039"), so a bare read_text() there fails with
UnicodeDecodeError. Every file this project reads or writes is UTF-8.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).parent.parent
SOURCES = sorted(
    path for path in ROOT.rglob("*.py")
    if not {".venv", "venv", ".git"} & set(path.relative_to(ROOT).parts)
)


def _is_binary_open(call):
    mode = call.args[1] if len(call.args) > 1 else next(
        (kw.value for kw in call.keywords if kw.arg == "mode"), None)
    return isinstance(mode, ast.Constant) and "b" in str(mode.value)


def _text_calls_without_encoding(path):
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call) or any(kw.arg == "encoding" for kw in node.keywords):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in {"read_text", "write_text"}:
            found.append(node.lineno)
        elif isinstance(func, ast.Name) and func.id == "open" and not _is_binary_open(node):
            found.append(node.lineno)
    return found


def test_every_text_read_and_write_names_its_encoding():
    missing = [f"{path.relative_to(ROOT)}:{line}"
               for path in SOURCES for line in _text_calls_without_encoding(path)]
    assert missing == []
