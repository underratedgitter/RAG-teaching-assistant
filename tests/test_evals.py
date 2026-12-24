"""The evaluation in evals/: its data, its arithmetic, and what it does without Ollama."""
import json
import os
import subprocess
import sys

import pytest
import requests

from evals import run

LECTURES = sorted((run.HERE / "lectures").glob("*.json"))


def _no_ollama(*args):
    raise requests.ConnectionError("refused")


class _Reply:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class _FakeOllama:
    """Declines one question and answers the rest; finds two claims in an answer and supports the first."""

    def __init__(self, claims=("supported claim", "invented claim")):
        self.claims = list(claims)
        self.judged_by = set()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def post(self, url, json=None, timeout=None):
        if url.endswith("/api/embed"):
            return _Reply({"embeddings": run.stand_in_embedding(json["input"]).tolist()})
        if "format" not in json:
            text = "The lectures do not cover it." if "French Revolution" in json["prompt"] else "An answer."
            return _Reply({"response": text, "done_reason": "stop"})
        self.judged_by.add(json["model"])
        if "abstained" in json["format"]["properties"]:
            return _Reply({"response": _dumps({"abstained": "do not cover it." in json["prompt"]})})
        if "claims" in json["format"]["properties"]:
            return _Reply({"response": _dumps({"claims": self.claims})})
        return _Reply({"response": _dumps({"supported": "Claim: supported claim" in json["prompt"]})})


_dumps = json.dumps


# -- the data -----------------------------------------------------------------

def test_the_lectures_are_labelled_synthetic():
    assert len(LECTURES) == 3
    assert all(json.loads(path.read_text(encoding="utf-8"))["synthetic"] is True for path in LECTURES)


def test_every_question_points_at_the_sentence_that_answers_it():
    said = {}
    for path in LECTURES:
        for segment in json.loads(path.read_text(encoding="utf-8"))["chunks"]:
            said[segment["number"], segment["start"], segment["end"]] = segment["text"]
    raw = json.loads((run.HERE / "questions.json").read_text(encoding="utf-8"))

    assert 40 <= len(raw) <= 60
    assert len({item["question"] for item in raw}) == len(raw)
    answerable = [item for item in raw if item["kind"] != run.UNANSWERABLE]
    assert len(answerable) >= 40
    for item in answerable:
        assert said[item["lecture"], item["start"], item["end"]] == item["evidence"]


def test_every_question_but_the_unanswerable_can_be_answered_from_some_chunk():
    chunks = run.load_chunks()
    questions = run.load_questions()

    assert [q.question for q in questions
            if bool(run.evidence(chunks, q)) == (q.kind == run.UNANSWERABLE)] == []
    assert sum(q.kind == run.UNANSWERABLE for q in questions) >= 10


@pytest.mark.parametrize("item", [
    {"question": "q", "kind": "term", "lecture": "1", "start": 1},
    {"question": " ", "kind": "term", "lecture": "1", "start": 1, "end": 2},
    {"question": "q", "kind": "other", "lecture": "1", "start": 1, "end": 2},
    {"question": "q", "kind": "term", "lecture": "1", "start": 2, "end": 2},
    {"question": "q", "kind": "term", "lecture": "1", "start": "soon", "end": 2},
    {"question": " ", "kind": "unanswerable"},
    "not an object",
])
def test_an_unusable_question_is_named(tmp_path, item):
    good = {"question": "q", "kind": "term", "lecture": "1", "start": 1, "end": 2}
    path = tmp_path / "questions.json"
    path.write_text(json.dumps([good, item]), encoding="utf-8")

    with pytest.raises(ValueError, match="question 2"):
        run.load_questions(path)


# -- the arithmetic -----------------------------------------------------------

def test_recall_and_reciprocal_rank():
    # Found first, found third (of two copies, the better counts), found ninth, never found.
    rankings = [[5, 1], [0, 1, 2, 3], [9, 8, 7, 6, 5, 4, 3, 2, 1], [0]]
    wanted = [{5}, {2, 3}, {1}, {7}]

    assert run.retrieval_scores(rankings, wanted) == pytest.approx(
        {"recall@1": 1 / 4, "recall@3": 2 / 4, "recall@8": 2 / 4, "MRR@8": (1 + 1 / 3) / 4})


def test_faithfulness_is_the_share_of_supported_claims():
    assert run.faithfulness("text", ["passage"], _FakeOllama(), "judge") == 0.5


def test_an_answer_without_claims_has_no_faithfulness():
    assert run.faithfulness("The lectures do not cover it.", [], _FakeOllama(claims=()), "judge") is None


@pytest.mark.parametrize("reply, expected", [("The lectures do not cover it.", True), ("In 1789.", False)])
def test_abstention_is_the_judges_verdict_on_the_reply(reply, expected):
    assert run.abstains("When?", reply, _FakeOllama(), "judge") is expected


# -- the command --------------------------------------------------------------

def test_without_ollama_the_stand_in_is_used_and_named(monkeypatch, capsys):
    monkeypatch.setattr(run, "create_embedding", _no_ollama)

    assert run.main([]) == 0

    out = capsys.readouterr().out
    assert "stand-in" in out and "ConnectionError" in out
    assert "recall@8" in out and "MRR@8" in out


def test_the_stand_in_can_be_asked_for_without_trying_ollama(monkeypatch, capsys):
    monkeypatch.setattr(run, "create_embedding", lambda texts: pytest.fail("Ollama was asked"))

    assert run.main(["--stand-in"]) == 0
    assert "stand-in" in capsys.readouterr().out


def test_answers_are_not_scored_without_ollama(monkeypatch, capsys):
    monkeypatch.setattr(run, "create_embedding", _no_ollama)

    assert run.main(["--answers"]) == 1
    out = capsys.readouterr().out
    assert "Faithfulness: not measured" in out and "Abstention: not measured" in out
    assert "SIMILARITY_THRESHOLD" not in out     # it says nothing about the stand-in's vectors


def test_answers_are_written_and_judged_with_ollama(monkeypatch, capsys):
    monkeypatch.setattr(run, "create_embedding", run.stand_in_embedding)
    ollama = _FakeOllama()

    assert run.main(["--answers", "--judge", "judge-model"], session_factory=lambda: ollama) == 0

    out = capsys.readouterr().out
    assert "stand-in" not in out
    assert "Faithfulness: 0.500 over 48 answers (0 made no claim), judged by judge-model" in out
    assert "Abstention: 0.083 over 12 unanswerable questions, judged by judge-model" in out
    assert ollama.judged_by == {"judge-model"}


def test_questions_no_chunk_is_similar_to_are_counted(monkeypatch, capsys):
    """Chunks and answerable questions on one axis, unanswerable ones on another."""
    unanswerable = {q.question for q in run.load_questions() if q.kind == run.UNANSWERABLE}
    monkeypatch.setattr(run, "create_embedding", lambda texts: [
        [0.0, 1.0] if text.removeprefix(run.QUERY_PREFIX) in unanswerable else [1.0, 0.0] for text in texts])

    assert run.main([]) == 0

    assert "12 of 12 unanswerable questions, 0 of 48 answerable" in capsys.readouterr().out


def _evidence_places(monkeypatch, similarity):
    """Every question's evidence comes fifth: the lectures are five chunks, `similarity` close to any question."""
    chunks = [{"number": "1", "title": "T", "start": 100 * i, "end": 100 * i + 30, "text": f"filler{i}"}
              for i in range(5)]
    questions = [run.Question("What evicts?", kind, "1", 400, 430) for kind in run.KINDS]
    monkeypatch.setattr(run, "load_chunks", lambda: chunks)
    monkeypatch.setattr(run, "load_questions", lambda: questions)

    def embed(texts):
        near = [similarity - 0.01 * int(text[-1]) if "filler" in text else 1.0 for text in texts]
        return [[x, (1 - x * x) ** 0.5] for x in near]
    monkeypatch.setattr(run, "create_embedding", embed)


@pytest.mark.parametrize("similarity, share, few", [(0.9, "1.000", 0), (0.2, "0.000", 2)])
def test_the_evidence_the_app_sends_is_reported_apart_from_recall(monkeypatch, capsys, similarity, share, few):
    """When no chunk is close the app sends FALLBACK_K chunks, so evidence in fifth place is found but not sent."""
    _evidence_places(monkeypatch, similarity)

    assert run.main([]) == 0

    out = capsys.readouterr().out
    assert "recall@8 1.000" in out and "recall@8 0.000" not in out
    assert f"evidence sent {share}" in out
    assert f"{few} of 2 questions" in out


def test_a_failed_abstention_check_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(run, "create_embedding", run.stand_in_embedding)
    monkeypatch.setattr(run, "abstains", _no_ollama)

    assert run.main(["--answers"], session_factory=_FakeOllama) == 1
    assert "Abstention: not measured, unanswerable question 1 failed" in capsys.readouterr().out


# -- what it reads ------------------------------------------------------------

_WATCHED = """
import sys
touched = []
sys.addaudithook(lambda event, args: event in ("open", "sqlite3.connect", "os.listdir", "os.scandir")
                 and touched.append(str(args[0])))
from evals import run
del touched[:]
code = run.main(["--stand-in"])
print("TOUCHED", *touched, sep="\\n")
sys.exit(code)
"""


def test_the_evaluation_reads_its_own_lectures_and_no_course(tmp_path):
    """It asks nobody to sign in, so it must never open a library, not even one it is started in."""
    for folder in (tmp_path, tmp_path / "courses" / "2"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "chunks.json").write_text("{}", encoding="utf-8")
    (tmp_path / "webapp.db").write_bytes(b"")

    done = subprocess.run([sys.executable, "-c", _WATCHED], cwd=tmp_path, capture_output=True, text=True,
                          encoding="utf-8", timeout=120, env={**os.environ, "PYTHONPATH": str(run.HERE.parent),
                                                              "PYTHONIOENCODING": "utf-8"})

    assert done.returncode == 0, done.stderr
    touched = done.stdout.split("TOUCHED\n")[1].splitlines()
    data = [path for path in touched if path.endswith((".json", ".npy", ".db")) or str(tmp_path) in path]
    assert {os.path.dirname(path) for path in data} == {str(run.HERE), str(run.HERE / "lectures")}
