"""Loading the pipeline scripts' functions into a test namespace.

The scripts are top-level scripts, so the tests pull the pieces they need out
of them. Cutting the source out by hand also ran whatever module-level
statements sat between the functions — and one of those read the audios/
directory, which a fresh checkout does not have, so the tests passed on a
developer machine and failed in CI. Parsing the source and compiling only the
named definitions cannot do that: nothing unnamed ever runs.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).parent.parent

# Where each stage's code lives. Settings come from config.py, so a stage is
# loaded together with it.
CONFIG = "rag_assistant/config.py"
INGEST = ("rag_assistant/ingest.py", CONFIG)
TRANSCRIBE = ("rag_assistant/transcribe.py", CONFIG)
INDEX = ("rag_assistant/index.py", CONFIG)
ANSWER = ("rag_assistant/answer.py", CONFIG)

# The module-level settings mp3_to_json.py derives from the environment before
# it loads a model. load_model() reads them, so they travel with it.
WHISPER_CONFIG = {
    "device", "_default_compute", "_compute", "_default_model", "_preferred",
    "_model_ladder", "_compute_ladder", "_cpu_threads",
}


def answer_stage(namespace=None):
    """The answer stage's code and settings, as the window's tests need them.

    The window's methods call into rag_assistant/answer.py, so the namespace
    they run in holds all of it, built from the environment as it is now.
    """
    import json
    import os
    import platform
    import re
    import secrets
    from dataclasses import dataclass

    import numpy as np
    import pandas as pd
    import requests
    from requests.adapters import HTTPAdapter

    from rag_assistant import rerank
    from rag_assistant.keywords import KeywordIndex, searchable

    base = {
        "json": json, "os": os, "platform": platform, "re": re, "secrets": secrets,
        "dataclass": dataclass, "np": np, "pd": pd, "requests": requests,
        "HTTPAdapter": HTTPAdapter, "KeywordIndex": KeywordIndex, "rerank": rerank,
        "searchable": searchable,
    }
    return load(
        ANSWER, functions="all", constants="all",
        classes={"Index", "IndexRejected", "Answer", "AnswerError"},
        namespace={**base, **(namespace or {})},
    )


def load(path, functions=(), constants=(), classes=(), namespace=None):
    """Compile the named functions, classes and constants of a module or script.

    `path` may be a tuple of paths, in which case the names are looked up in
    each. `functions` may be "all" for every top-level function, `constants`
    for every plain module-level assignment. Otherwise `constants`
    names module-level assignments to compile as well; a constant assigned
    inside a branch brings its whole branch with it. Anything not named stays
    out — module-level code is what reads directories, loads models and talks
    to the network.
    """
    paths = (path,) if isinstance(path, str) else tuple(path)
    wanted_functions = None if functions == "all" else set(functions)
    all_constants = constants == "all"
    wanted_constants = set() if all_constants else set(constants)
    wanted_classes = set(classes)

    found = set()
    found_constants = set()
    ns = dict(namespace or {})
    for name in paths:
        source = ROOT / name
        tree = ast.parse(source.read_text(encoding="utf-8"))
        body = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                if wanted_functions is None or node.name in wanted_functions:
                    body.append(node)
                    found.add(node.name)
            elif isinstance(node, ast.ClassDef):
                if node.name in wanted_classes:
                    body.append(node)
                    found.add(node.name)
            elif isinstance(node, ast.Assign):
                if all_constants or _assigns(node, wanted_constants):
                    body.append(node)
                    found_constants |= _targets(node)
            elif isinstance(node, ast.If) and _assigns_anywhere(node, wanted_constants):
                body.append(node)
                found_constants |= {
                    target.id
                    for child in ast.walk(node)
                    if isinstance(child, ast.Assign)
                    for target in child.targets
                    if isinstance(target, ast.Name)
                }
        if body:
            exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), ns)

    missing = (set() if wanted_functions is None else set(functions)) | wanted_classes
    missing -= found
    if missing:
        raise LookupError(f"{path} no longer defines {sorted(missing)}")
    missing = wanted_constants - found_constants
    if missing:
        raise LookupError(f"{path} no longer defines {sorted(missing)}")
    return ns


def _targets(node):
    return {target.id for target in node.targets if isinstance(target, ast.Name)}


def _assigns(node, names):
    return bool(_targets(node) & names)


def _assigns_anywhere(node, names):
    return any(
        isinstance(child, ast.Assign) and _assigns(child, names)
        for child in ast.walk(node)
    )
