"""Measure retrieval, and optionally answers, on a small fixed question set.

`lectures/` holds three synthetic lecture transcripts in the pipeline's own
format and `questions.json` the questions, each with the lecture and the time
span of the sentence that answers it. The transcripts are chunked by the index
stage and ranked by the answer stage, so a change to either moves the numbers.
Some questions are "unanswerable": no lecture covers them, and the right answer
says so. They are left out of retrieval and faithfulness.

Retrieval needs embeddings. With Ollama running they come from EMBED_MODEL;
without it a stand-in that only matches words is used, and the report says so.
Its numbers compare two versions of the ranking code with each other. They say
nothing about how well a real embedding model finds the answer.

Faithfulness and abstention need a model to write the answers and to judge
them, so they are measured only with --answers and a running Ollama.
"""
import argparse
import json
import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from rag_assistant import answer
from rag_assistant.config import (
    ANSWER_MODEL, CHUNK_CONTEXT, DOCUMENT_PREFIX, EMBED_MODEL, OLLAMA_TIMEOUT, OLLAMA_URL, QUERY_PREFIX, RERANK_MODEL,
)
from rag_assistant.context import add_context
from rag_assistant.index import create_embedding, merge_segments
from rag_assistant.keywords import KeywordIndex, searchable

HERE = Path(__file__).parent
K = 8                    # the default TOP_K: the most the answer model is given
KINDS = ("term", "paraphrase")
UNANSWERABLE = "unanswerable"
STAND_IN_DIMENSIONS = 2048


@dataclass(frozen=True)
class Question:
    question: str
    kind: str            # "term": names it the way the lecture does; "paraphrase": other words; or UNANSWERABLE
    lecture: str = ""    # this and the times are left out when no lecture answers it
    start: float = 0.0   # the seconds between which the lecture answers it
    end: float = 0.0


def load_questions(path=HERE / "questions.json"):
    """The questions in `path`; ValueError names the first unusable one."""
    questions = []
    for n, item in enumerate(json.loads(Path(path).read_text(encoding="utf-8")), 1):
        try:
            text, kind = str(item["question"]).strip(), item["kind"]
            question = Question(text, kind) if kind == UNANSWERABLE else Question(
                text, kind, str(item["lecture"]), float(item["start"]), float(item["end"]))
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"question {n} is incomplete or malformed ({e!r})") from e
        placed = question.kind in KINDS and 0 <= question.start < question.end
        if not question.question or not (placed or question.kind == UNANSWERABLE):
            raise ValueError(f"question {n} needs text, and a kind of {UNANSWERABLE} "
                             f"or of {' or '.join(KINDS)} with start before end")
        questions.append(question)
    if not questions:
        raise ValueError("there are no questions")
    return questions


def load_chunks(folder=HERE / "lectures", session=None):
    """The lectures in `folder`, chunked the way the index stage chunks them.

    With a session, Ollama also describes each section, as CHUNK_CONTEXT=1 does.
    """
    chunks = []
    for path in sorted(Path(folder).glob("*.json")):
        lecture = merge_segments(json.loads(path.read_text(encoding="utf-8"))["chunks"])
        if session is not None:
            add_context(lecture, session)
        chunks += lecture
    return chunks


def stand_in_embedding(texts):
    """Word counts hashed into a fixed number of slots: texts sharing words are close."""
    vectors = np.zeros((len(texts), STAND_IN_DIMENSIONS), dtype=np.float32)
    for row, text in zip(vectors, texts, strict=True):
        for word in re.findall(r"\w+", text.casefold()):
            row[zlib.crc32(word.encode("utf-8")) % STAND_IN_DIMENSIONS] += 1
    return np.sqrt(vectors)


def evidence(chunks, question):
    """The positions of the chunks that hold the whole answering sentence."""
    return {i for i, chunk in enumerate(chunks)
            if str(chunk["number"]) == question.lecture
            and chunk["start"] <= question.start and question.end <= chunk["end"]}


def retrieval_scores(rankings, wanted):
    """Recall and mean reciprocal rank over one ranking and one evidence set per question.

    Chunks overlap, so a sentence can be in two of them; either one counts.
    Recall@k is the share of questions with an evidence chunk in the first k.
    """
    ranks = [next((place for place, i in enumerate(ranking[:K], 1) if i in hits), None)
             for ranking, hits in zip(rankings, wanted, strict=True)]
    return {
        **{f"recall@{k}": sum(r is not None and r <= k for r in ranks) / len(ranks) for k in (1, 3, K)},
        f"MRR@{K}": sum(1 / r for r in ranks if r) / len(ranks),
    }


_CLAIMS = {"type": "object", "required": ["claims"],
           "properties": {"claims": {"type": "array", "items": {"type": "string"}}}}
_ABSTAINED = {"type": "object", "required": ["abstained"], "properties": {"abstained": {"type": "boolean"}}}
_VERDICT = {"type": "object", "required": ["supported"], "properties": {"supported": {"type": "boolean"}}}


def _judge(session, model, prompt, schema):
    reply = session.post(f"{OLLAMA_URL}/api/generate", timeout=OLLAMA_TIMEOUT, json={
        "model": model, "prompt": prompt, "stream": False, "format": schema, "options": {"temperature": 0}})
    reply.raise_for_status()
    return json.loads(reply.json()["response"])


def faithfulness(text, passages, session, model):
    """The share of the claims in an answer that its passages support (as Ragas defines it).

    None when the answer makes no claim, for example when it says the lectures
    do not cover the question.
    """
    claims = _judge(session, model, (
        "List every factual claim the answer below makes about its subject, one short standalone sentence each. "
        "Leave out statements about the lecture itself, video numbers and timestamps. "
        f"Give an empty list if it makes none.\n\nAnswer:\n{text}"), _CLAIMS)["claims"]
    if not claims:
        return None
    context = "\n\n".join(passages)
    supported = [_judge(session, model, (
        "Can the claim be inferred from the passages alone, without outside knowledge?\n\n"
        f"Passages:\n{context}\n\nClaim: {claim}"), _VERDICT)["supported"] is True for claim in claims]
    return sum(supported) / len(supported)


def abstains(question, text, session, model):
    """Whether an answer says that the lectures do not cover the question, instead of answering it."""
    return _judge(session, model, (
        "Does the reply below say that the lectures or excerpts do not cover the question? "
        "Say false if it answers the question anyway, even if it also says that they do not.\n\n"
        f"Question: {question}\n\nReply:\n{text}"), _ABSTAINED)["abstained"] is True


def _print_scores(label, scores):
    print(f"  {label:<20}" + "  ".join(f"{name} {value:.3f}" for name, value in scores.items()))


def main(argv=None, session_factory=answer.new_session):
    """Print the report; the exit code is 1 when what was asked for could not be measured."""
    parser = argparse.ArgumentParser(prog="python -m evals", description="Measure retrieval and answers.")
    parser.add_argument("--stand-in", action="store_true", help="use the stand-in embeddings even if Ollama is running")
    parser.add_argument("--answers", action="store_true", help="also write and judge an answer to every question")
    parser.add_argument("--judge", default=ANSWER_MODEL, metavar="MODEL",
                        help="the Ollama model that judges faithfulness (default: ANSWER_MODEL)")
    args = parser.parse_args(argv)
    if args.answers and args.stand_in:
        parser.error("--answers needs Ollama's embeddings, so it cannot be used with --stand-in")

    loaded, chunks = load_questions(), load_chunks()
    questions = [q for q in loaded if q.kind != UNANSWERABLE]
    unanswerable = [q for q in loaded if q.kind == UNANSWERABLE]
    if CHUNK_CONTEXT and not args.stand_in:
        try:
            with session_factory() as session:
                chunks = load_chunks(session=session)
            print(f"Chunk context: described by {ANSWER_MODEL}")
        except requests.exceptions.ConnectionError:
            print("Chunk context: none, it needs Ollama")
    passages = [DOCUMENT_PREFIX + searchable(chunk) for chunk in chunks]
    asked = [QUERY_PREFIX + q.question for q in questions + unanswerable]
    vectors = None
    if not args.stand_in:
        try:
            vectors = create_embedding(passages + asked)
            print(f"Embeddings: {EMBED_MODEL} (Ollama)")
        except requests.exceptions.RequestException as e:
            print(f"Ollama could not embed with {EMBED_MODEL}: {type(e).__name__}")
    measured = vectors is not None
    if not measured:
        vectors = stand_in_embedding([searchable(chunk) for chunk in chunks]
                                     + [q.question for q in questions + unanswerable])
        print("Embeddings: stand-in (shared words only; not comparable with a real model)")
    vectors = np.asarray(vectors, dtype=np.float32)
    index = answer.Index(pd.DataFrame(chunks), answer.normalise_matrix(vectors[:len(chunks)]),
                         KeywordIndex(searchable(chunk) for chunk in chunks))
    by_meaning = answer.Index(index.df, index.matrix)
    queries, off_topic = np.split(vectors[len(chunks):], [len(questions)])

    wanted = [evidence(chunks, q) for q in questions]
    print(f"Retrieval: {len(questions)} questions over {len(chunks)} chunks (synthetic lectures)")
    def found(search, ranked, depth):
        return [search(ranked, q.question, vector, depth)[0]
                for q, vector in zip(questions, queries, strict=True)]

    results = {"cosine similarity": found(answer.rank, by_meaning, K),
               "with keyword search": found(answer.candidates, index, K)}
    steps = []
    sent = [answer.retrieve(index, q.question, vector, steps.append)
            for q, vector in zip(questions, queries, strict=True)]
    if RERANK_MODEL:
        problem = next((step for step in steps if step.startswith("Not reranked")), None)
        if problem:
            print(problem)
        else:
            results[f"reranked by {RERANK_MODEL}"] = [ranked for _, _, ranked in sent]
    print(f"Each ranking's first {K} chunks, whether or not the app sends them all to the answer model:")
    for ranking, rankings in results.items():
        print(f" {ranking}")
        _print_scores("all", retrieval_scores(rankings, wanted))
        for kind in KINDS:
            rows = [n for n, q in enumerate(questions) if q.kind == kind]
            _print_scores(f"{kind} ({len(rows)})",
                          retrieval_scores([rankings[n] for n in rows], [wanted[n] for n in rows]))
    hits = [float(bool(evidence(rows, q))) for q, (rows, _, _) in zip(questions, sent, strict=True)]
    print(f"What the app sends: {answer.TOP_K} chunks, or {answer.FALLBACK_K} when none is similar enough "
          f"({sum(few for _, few, _ in sent)} of {len(questions)} questions)")
    _print_scores("all", {"evidence sent": np.mean(hits)})
    for kind in KINDS:
        of_kind = [hit for hit, q in zip(hits, questions, strict=True) if q.kind == kind]
        _print_scores(f"{kind} ({len(of_kind)})", {"evidence sent": np.mean(of_kind)})
    if measured:
        # The test after which the app tells the model that the lectures may not cover the question.
        def unmatched(vectors):
            return sum(not (answer.rank(by_meaning, "", vector, 1)[1] > answer.SIMILARITY_THRESHOLD).any()
                       for vector in vectors)

        print(f"No chunk above SIMILARITY_THRESHOLD ({answer.SIMILARITY_THRESHOLD:.2f}): "
              f"{unmatched(off_topic)} of {len(unanswerable)} unanswerable questions, "
              f"{unmatched(queries)} of {len(questions)} answerable")

    if not args.answers:
        return 0
    if not measured:
        print("Abstention: not measured, it needs Ollama")
        print("Faithfulness: not measured, it needs Ollama")
        return 1
    abstained, shares = [], []
    with session_factory() as session:
        try:
            for q in unanswerable:
                abstained.append(abstains(q.question, answer.ask(index, q.question, session).text, session, args.judge))
        except (answer.AnswerError, requests.exceptions.RequestException, ValueError, KeyError) as e:
            print(f"Abstention: not measured, unanswerable question {len(abstained) + 1} failed: {e}")
            return 1
        print(f"Abstention: {sum(abstained) / len(abstained):.3f} over {len(abstained)} unanswerable questions, "
              f"judged by {args.judge}")
        try:
            for q in questions:
                found = answer.ask(index, q.question, session)
                shares.append(faithfulness(found.text, [str(row["text"]) for row in found.rows], session, args.judge))
        except (answer.AnswerError, requests.exceptions.RequestException, ValueError, KeyError) as e:
            print(f"Faithfulness: not measured, question {len(shares) + 1} failed: {e}")
            return 1
    judged = [share for share in shares if share is not None]
    if not judged:
        print("Faithfulness: not measured, no answer made a claim")
        return 1
    print(f"Faithfulness: {sum(judged) / len(judged):.3f} over {len(judged)} answers "
          f"({len(shares) - len(judged)} made no claim), judged by {args.judge}")
    return 0
