"""The optional reranker, with a stand-in for the fastembed package."""
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, processors

from evals import run
from rag_assistant import answer, preflight, rerank
from rag_assistant.keywords import KeywordIndex

TEXTS = [f"filler {i}" for i in range(29)] + ["the answer"]


class _Ollama:
    def post(self, url, json=None, timeout=None):
        return self

    def raise_for_status(self):
        pass

    def json(self):
        return {"embeddings": [[1.0, 0.0]], "response": "An answer.", "done_reason": "stop"}


def _tokenizer(limit=512):
    """A real tokenizer, set up as fastembed sets one up: a pair over the limit loses the end of its longer half."""
    vocabulary = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "question": 3, "chunk": 4, ".": 5,
                  "why": 6, "\u4e2d": 7, "\u6587": 8, "end": 9}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=False)     # one token per Chinese character
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.BertProcessing(("[SEP]", 2), ("[CLS]", 1))
    tokenizer.enable_truncation(limit)
    return tokenizer


def _tokenizer_by_character():
    """One token per character, so that a cut may come anywhere."""
    tokenizer = _tokenizer()
    tokenizer.normalizer = normalizers.Sequence([])
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    return tokenizer


class _Encoder:
    """Prefers texts with the word "answer", then the order it was given."""
    made = []
    asked = []
    seen = []
    model = SimpleNamespace(tokenizer=_tokenizer())     # where fastembed keeps it

    def __init__(self, name):
        if name == "missing-model":
            raise ValueError("not supported")
        self.made.append(name)

    def rerank(self, question, texts):
        self.asked.append(question)
        self.seen.append(texts)
        if question == "breaks":
            raise RuntimeError("bad input")
        return (float("answer" in text) for text in texts)


@pytest.fixture
def fastembed(monkeypatch):
    module = ModuleType("fastembed.rerank.cross_encoder")
    module.TextCrossEncoder = _Encoder
    for name in ("fastembed", "fastembed.rerank"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(_Encoder, "made", [])
    monkeypatch.setattr(_Encoder, "asked", [])
    monkeypatch.setattr(_Encoder, "seen", [])


@pytest.fixture
def use(monkeypatch):
    def use(model):
        monkeypatch.setattr(rerank, "_loaded", {})
        for module in (rerank, answer, run):
            monkeypatch.setattr(module, "RERANK_MODEL", model)
    return use


def _index(answer_at):
    """30 chunks, ever less similar to the question; the answering one at `answer_at`."""
    texts = TEXTS[:-1]
    texts.insert(answer_at, TEXTS[-1])
    similarity = np.linspace(0.9, 0.4, len(texts))
    matrix = np.stack([similarity, np.sqrt(1 - similarity ** 2)], axis=1).astype(np.float32)
    # A minute apart, so no two are merged into one excerpt.
    df = pd.DataFrame([{"number": "1", "title": "T", "start": 90 * i, "end": 90 * i + 30, "text": text,
                        "chunk_id": i} for i, text in enumerate(texts)])
    return answer.Index(df, matrix, KeywordIndex(texts))


def _used(index, question="q"):
    steps = []
    result = answer.ask(index, question, _Ollama(), log=steps.append)
    return [row["text"] for row in result.rows], steps


def test_a_chunk_beyond_the_top_is_brought_forward(fastembed, use):
    use("small-model")

    texts, _ = _used(_index(answer_at=20))

    assert texts[0] == "the answer"
    assert len(texts) == answer.TOP_K


def test_only_the_best_chunks_are_read(fastembed, use):
    use("small-model")

    texts, _ = _used(_index(answer_at=rerank.RERANK_DEPTH))

    assert "the answer" not in texts


def test_the_model_reads_the_context_with_the_text(fastembed, use):
    use("small-model")
    index = _index(answer_at=0)
    index.df["context"] = [f"about {i}" for i in range(len(index.df))]
    index.df.loc[20, "context"] = "names the answer"

    texts, _ = _used(index)

    assert texts[:2] == ["the answer", index.df["text"][20]]     # the context is read, never quoted
    [read] = _Encoder.seen
    assert "names the answer\n" + index.df["text"][20] in read


def test_the_evaluation_gives_the_reranker_the_same_text(fastembed, use, monkeypatch):
    use("small-model")
    chunks = [{**chunk, "context": "section on paging"} for chunk in run.load_chunks()]
    monkeypatch.setattr(run, "load_chunks", lambda: chunks)

    assert run.main(["--stand-in"]) == 0

    assert _Encoder.seen
    assert all(text.startswith("section on paging\n") for texts in _Encoder.seen for text in texts)


def _read(question, **chunk):
    """The text the model is given for one chunk."""
    assert rerank.reorder(question, [chunk], pytest.fail) == [0]
    return _Encoder.seen[-1][0]


@pytest.mark.parametrize("question_words, context_kept", [
    (5, 300),        # everything fits
    (260, 98),       # 512, less the question, the chunk, 3 special tokens and 1 to tell "full" from "cut"
    (358, 0),        # one token of room, which is that spare one
    (400, 0),        # the question and the chunk alone are over the limit
])
def test_context_only_gets_the_room_the_question_and_the_chunk_leave(fastembed, use, question_words, context_kept):
    use("small-model")
    question, text = "question " * question_words, "chunk " * 150

    passage = _read(question, context="." * 300, text=text)

    def kept(passage):
        return [_tokenizer().encode(question, passage).tokens.count(token) for token in ("question", "chunk")]

    assert kept(passage) == kept(text)
    assert passage == ("." * context_kept + "\n" + text if context_kept else text)


def test_without_a_tokenizer_every_byte_counts_as_a_token(fastembed, use, monkeypatch):
    use("small-model")
    monkeypatch.delattr(_Encoder, "model")

    assert _read("q" * 100, context="about paging", text="t" * 200) == "about paging\n" + "t" * 200
    # 512 less 8 for special tokens, 100 and 200 leaves 204 bytes: 68 of these three-byte letters.
    assert _read("q" * 100, context="\u0915" * 300, text="t" * 200) == "\u0915" * 68 + "\n" + "t" * 200
    assert _read("q" * 100, context="about paging", text="t" * 900) == "t" * 900


@pytest.fixture(params=["tokenizer", "bytes"])
def either_way(request, fastembed, use, monkeypatch):
    """A reranker whose tokenizer can be asked, and one whose cannot."""
    use("small-model")
    if request.param == "bytes":
        monkeypatch.delattr(_Encoder, "model")
    return request.param


def _kept(passage):
    """The question's and the chunk's tokens that the model is left with, for the question it was asked."""
    pair = _tokenizer().encode(_Encoder.asked[-1], passage)
    return [[token for token, part in zip(pair.tokens, pair.sequence_ids, strict=True) if part == half]
            for half in (0, 1)]


@pytest.mark.parametrize("context", ["", "about paging"])
def test_a_long_question_gives_way_to_the_chunk(either_way, context):
    question, text = "why " * 300, "\u4e2d\u6587 " * 150 + "end"

    passage = _read(question, context=context, text=text)

    assert passage == text      # the context went first
    asked, read = _kept(passage)
    assert read == ["\u4e2d", "\u6587"] * 150 + ["end"]
    # 512 less the chunk, 3 special tokens and the spare one; without a tokenizer, the least it is cut to.
    assert asked == ["why"] * (207 if either_way == "tokenizer" else 64)


@pytest.mark.parametrize("chunk_words", [5, 600])
def test_a_short_question_is_never_cut(either_way, chunk_words):
    question = "What does the TLB cache, and why is a miss so much slower than a hit? "

    _read(question, text="chunk " * chunk_words)

    assert _Encoder.asked == [question]


def test_a_long_question_that_fits_is_not_cut(either_way):
    question = "why " * 100

    _read(question, text="chunk " * 10)

    assert _Encoder.asked == [question]


def test_a_chunk_longer_than_the_window_leaves_the_question_its_least(either_way):
    passage = _read("why " * 300, context="about paging", text="chunk " * 600)

    assert passage == "chunk " * 600
    assert _kept(passage) == [["why"] * 64, ["chunk"] * (512 - 3 - 64)]


def test_a_question_is_cut_between_characters(either_way):
    question = "\u4e2d\u6587" * 200

    _read(question, text="chunk " * 600)

    [asked] = _Encoder.asked
    assert asked and question.startswith(asked) and len(asked) == (64 if either_way == "tokenizer" else 85)


@pytest.mark.parametrize("unit, parts", [
    ("\u0915\u093f\u0924\u0928\u093e ", ["\u0915\u093f", "\u0915\u093f\u0924", "\u0915\u093f\u0924\u0928\u093e"]),     # ki-ta-naa
    ("\u0915\u093f ", ["\u0915\u093f"]),
    ("\u0915\u094d\u0937 ", ["\u0915\u094d\u0937"]),             # two consonants written as one
    ("e\u0301 ", ["e\u0301"]),
    ("\U0001f469\U0001f3fd\u200d\U0001f52c ", ["\U0001f469\U0001f3fd\u200d\U0001f52c"]),    # woman, skin tone, joiner, microscope
], ids=["word", "vowel sign", "conjunct", "accent", "emoji"])
def test_a_cut_keeps_a_letter_and_its_marks_together(either_way, monkeypatch, unit, parts):
    if either_way == "tokenizer":
        monkeypatch.setattr(_Encoder, "model", SimpleNamespace(tokenizer=_tokenizer_by_character()))

    def whole(cut, pad):
        rest = cut[pad:]
        return len(cut) > 40 and rest[len(rest) // len(unit) * len(unit):] in ["", *parts]

    for pad in range(len(unit.encode())):       # so that the cut comes at every place in the unit
        text = "." * pad + unit * 200
        _read(text, text="chunk " * 600)
        assert text.startswith(_Encoder.asked[-1]) and whole(_Encoder.asked[-1], pad)

        context = _read("q", context=text, text="chunk").removesuffix("\nchunk")
        assert len(context) < len(text) and text.startswith(context) and whole(context, pad)


def test_context_is_left_out_when_not_even_its_first_letter_fits(either_way, monkeypatch):
    if either_way == "tokenizer":
        monkeypatch.setattr(_Encoder, "model", SimpleNamespace(tokenizer=_tokenizer_by_character()))
    # Room for the letter "ka", but not for the vowel sign that belongs to it.
    text = "x" * (505 if either_way == "tokenizer" else 500)

    assert _read("q", context="\u0915\u093f " * 5, text=text) == text
    assert _read("q", context="\u0915 " * 5, text=text) == "\u0915\n" + text


def test_a_question_of_nothing_but_marks_is_cut_but_not_dropped(either_way):
    _read("\u0301" * 2000, text="chunk")

    assert 0 < len(_Encoder.asked[-1]) <= 2000


def test_only_the_reranker_gets_the_cut_question(fastembed, use, monkeypatch):
    use("small-model")
    index = _index(answer_at=0)
    index.df["text"] = "chunk " * 400
    question, sent = "why " * 300, []
    monkeypatch.setattr(_Ollama, "post", lambda self, url, json=None, timeout=None: sent.append(json) or self)

    answer.ask(index, question, _Ollama())

    assert len(_Encoder.asked[0]) < len(question)
    embedded, generated = sent
    assert question in embedded["input"][0] and question.strip() in generated["prompt"]


def test_a_chunk_without_context_is_read_as_it_is(fastembed, use):
    """A table with context in only some rows holds NaN in the others."""
    use("small-model")
    index = _index(answer_at=0)
    index.df["context"] = [np.nan, "about 1"] + [np.nan] * (len(index.df) - 2)

    _used(index)

    [read] = _Encoder.seen
    assert "the answer" in read and "about 1\n" + index.df["text"][1] in read
    assert not any("nan" in text for text in read)


def test_the_evaluation_reranks_only_what_the_app_would(fastembed, use, monkeypatch):
    """A chunk below the similarity threshold that shares no word with the question is not a candidate."""
    use("small-model")
    chunks = [{"number": "1", "title": "T", "start": 60 * i, "end": 60 * i + 30, "text": text}
              for i, text in enumerate(("paging moves frames", "indexes sort rows", "slopes fit lines"))]
    questions = [run.Question("What evicts?", kind, "1", 0, 30) for kind in run.KINDS]
    monkeypatch.setattr(run, "load_chunks", lambda: chunks)
    monkeypatch.setattr(run, "load_questions", lambda: questions)
    monkeypatch.setattr(run, "create_embedding", lambda texts: [
        [0.0, 1.0] if "indexes" in text or "slopes" in text else [1.0, 0.0] for text in texts])

    assert run.main([]) == 0

    assert _Encoder.seen == [["paging moves frames"]] * 2


def test_the_model_is_loaded_once(fastembed, use):
    use("small-model")
    index = _index(0)

    _used(index)
    _used(index)

    assert _Encoder.made == ["small-model"]


def test_it_is_off_by_default(fastembed, use):
    use("")

    texts, steps = _used(_index(answer_at=20))

    assert "the answer" not in texts
    assert _Encoder.made == []
    assert not any("rerank" in step.lower() for step in steps)


@pytest.mark.parametrize("model, question, reason", [
    ("missing-model", "q", "could not be loaded: not supported"),
    ("small-model", "breaks", "failed: bad input"),
])
def test_a_model_that_cannot_be_used_leaves_the_search_order(fastembed, use, model, question, reason):
    use("")
    expected, _ = _used(_index(20), question)
    use(model)

    texts, steps = _used(_index(20), question)

    assert texts == expected
    assert any(reason in step for step in steps)


def test_a_missing_package_leaves_the_search_order_and_names_the_fix(use, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    use("small-model")

    texts, steps = _used(_index(20))
    _used(_index(20))

    assert len(texts) == answer.TOP_K
    assert any("requirements-rerank.txt" in step for step in steps)
    assert capsys.readouterr().err.count("Not reranking") == 1


def test_the_evaluation_adds_a_row_for_the_reranker(fastembed, use, capsys):
    use("small-model")
    assert run.main(["--stand-in"]) == 0
    assert "reranked by small-model" in capsys.readouterr().out

    use("missing-model")
    assert run.main(["--stand-in"]) == 0
    out = capsys.readouterr().out
    assert "reranked by" not in out and "could not be loaded" in out


def test_an_empty_setting_means_off():
    assert preflight.check_config({"RERANK_MODEL": ""}) == []
