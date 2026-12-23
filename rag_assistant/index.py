"""Stage 3: chunk the transcripts, embed them with Ollama and save the index.

Works on the library in the current directory: `jsons/` in, `chunks.json`,
`embedding_matrix.npy` and `embedding_matrix.meta.json` out. Whisper's
segments are merged into ~150-word chunks with a 30-word overlap; chunks are
embedded in parallel batches and cached per file under `.embed_cache/`, keyed by
the file's chunk text and the model, so adding one lecture re-embeds one
lecture. Nothing is pickled. `run()` returns the stage's exit code: 0 all ok,
2 some files failed, 1 nothing could be indexed.
"""
import hashlib
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import vectorstore
from .answer import normalise_matrix
from .config import (
    CHUNK_CONTEXT, DOCUMENT_PREFIX, EMBED_MODEL, OLLAMA_TIMEOUT, OLLAMA_URL, PARTIAL_FAILURE, VECTOR_STORE,
)
from .context import add_context
from .keywords import searchable

# Batches in flight at once. Ollama serialises work internally, so a few is
# plenty — this is about not leaving the GPU idle between requests.
EMBED_CONCURRENCY = int(os.environ.get("EMBED_CONCURRENCY", "3"))

CACHE_DIR = ".embed_cache"


def cache_key(texts):
    """Identity of a file's chunked text, plus the model that embedded it."""
    h = hashlib.sha256()
    h.update(EMBED_MODEL.encode())
    for t in texts:
        h.update(b"\x00")
        h.update(t.encode("utf-8"))
    return h.hexdigest()


def _matrix(vectors, rows):
    """`vectors` as float32, checked: `rows` finite vectors of one width."""
    array = np.asarray(vectors, dtype=np.float32)
    if rows == 0 and not array.size:
        return np.empty((0, 0), dtype=np.float32)
    if array.ndim != 2 or array.shape[0] != rows or not array.shape[1]:
        raise ValueError("Expected one non-empty vector of equal width per text")
    if not np.isfinite(array).all():
        raise ValueError("Embedding contains a non-finite value")
    return array


def load_cached(json_file, texts):
    """Embeddings from a previous run, if this file's text is unchanged."""
    path = os.path.join(CACHE_DIR, f"{json_file}.npz")
    if not os.path.exists(path):
        return None
    try:
        # allow_pickle=False: a cached file must never be able to run code.
        with np.load(path, allow_pickle=False) as blob:
            key = blob["key"].item()
            embeddings = blob["embeddings"]
            if key == cache_key(texts):
                return _matrix(embeddings, len(texts)).tolist()
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        pass
    return None


def save_cached(json_file, texts, embeddings):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{json_file}.npz")
    tmp = path + ".partial"
    try:
        array = _matrix(embeddings, len(texts))
        # The file object is passed to np.savez on purpose: given a filename,
        # numpy would append ".npz" to the temp path.
        with open(tmp, "wb") as handle:
            np.savez(handle, key=np.array(cache_key(texts)), embeddings=array)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception as e:
        print(f"   [WARNING] Could not cache embeddings for {json_file}: {e}")
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def prune_cache(json_files):
    """Delete cached embeddings and section descriptions whose transcript is gone.

    A lecture whose video was deleted has its transcript moved out of
    jsons/, and its cache would otherwise sit in .embed_cache/ for good.
    """
    kinds = (".npz", ".context.json")
    wanted = {name + kind for name in json_files for kind in kinds}
    try:
        cached = os.listdir(CACHE_DIR)
    except OSError:
        return
    for name in cached:
        if name.endswith(kinds) and name not in wanted:
            try:
                os.remove(os.path.join(CACHE_DIR, name))
            except OSError as e:
                print(f"   [WARNING] Could not remove stale cache {name}: {e}")


def _plain(value):
    """numpy scalars are not JSON types; unwrap them before dumping."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_artifacts(df, corpus_id):
    """Write the chunk records and the embedding matrix as one validated pair.

    ``chunks.json`` carries the corpus id, the embedding model and the task
    prefix; the matrix sidecar records the same identity. The dashboard refuses
    artifacts whose corpus or model does not match, so a crash between writes
    cannot leave row numbers pointing at the wrong chunks, and changing
    EMBED_MODEL cannot silently reuse vectors from the previous model.

    Nothing is pickled: reading a tampered artifact would otherwise execute
    code.
    """
    tmp_chunks = "chunks.json.partial"
    tmp_matrix = "embedding_matrix.npy.partial"
    tmp_meta = "embedding_matrix.meta.json.partial"

    try:
        matrix = np.vstack(df["embedding"].values).astype(np.float32, copy=False)
        # Sidecar first, then matrix, then chunks. The dashboard accepts a
        # corpus when the chunk file and the sidecar name the same id, so the
        # sidecar must change before the matrix does: a crash after the matrix
        # but before the sidecar would leave the old chunks and sidecar, which
        # agree, in front of a matrix that belongs to the new corpus.
        meta = {"corpus_id": corpus_id, "rows": len(df), "model": EMBED_MODEL}
        with open(tmp_meta, "w", encoding="utf-8") as handle:
            json.dump(meta, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_meta, "embedding_matrix.meta.json")

        with open(tmp_matrix, "wb") as handle:
            np.save(handle, matrix)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_matrix, "embedding_matrix.npy")

        columns = [c for c in df.columns if c != "embedding"]
        chunks = [
            {name: _plain(value) for name, value in row.items()}
            for row in df[columns].to_dict(orient="records")
        ]
        payload = {
            "corpus_id": corpus_id,
            "model": EMBED_MODEL,
            "document_prefix": DOCUMENT_PREFIX,
            "chunks": chunks,
        }
        # Written last: the chunk records are what the dashboard reads to
        # decide the artifacts are current, so they must not exist before the
        # matrix they describe.
        with open(tmp_chunks, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_chunks, "chunks.json")
    finally:
        for path in (tmp_chunks, tmp_matrix, tmp_meta):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass


def save_store(df, corpus_id):
    """Bring the vector store in step with the files save_artifacts just wrote.

    With VECTOR_STORE=sqlite it is rewritten from `df`. Otherwise one left
    from an earlier run is removed, since it describes the old corpus. A crash
    between the two leaves the old store whole, so it still answers, from the
    old corpus, until the next run.
    """
    if VECTOR_STORE != "sqlite":
        if os.path.exists(vectorstore.STORE_NAME):
            os.remove(vectorstore.STORE_NAME)
        return
    matrix = normalise_matrix(np.vstack(df["embedding"].values))
    vectorstore.write(
        vectorstore.STORE_NAME, df.drop(columns="embedding").to_dict("records"), matrix,
        corpus_id=corpus_id, model=EMBED_MODEL, document_prefix=DOCUMENT_PREFIX)


def _make_session():
    """A session with retry logic and connection pooling.

    allowed_methods matters: urllib3 only retries idempotent verbs by default
    (GET, PUT, HEAD, DELETE, OPTIONS, TRACE), so without naming POST this whole
    retry block did nothing — every embedding call had zero retries.

    read=False: a read timeout means Ollama took the request and is slow or
    stuck, so sending the POST again would queue the same work a second time.
    The timeout surfaces at once as ReadTimeout (read=0 would instead be
    reported as a connection error).
    """
    session = requests.Session()
    retry = Retry(
        total=4,
        connect=3,
        read=False,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["POST", "GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4)
    session.mount('http://', adapter)
    session.mount('https://', adapter)   # a remote OLLAMA_URL over TLS gets the same retries
    return session


def _vectors(response, texts):
    """The embeddings in a reply, which must be one per text.

    Chunks are matched to vectors by position, so a reply with fewer vectors
    than texts would silently attach every later vector to the wrong chunk.
    """
    vectors = response.json()["embeddings"]
    if len(vectors) != len(texts):
        raise ValueError(f"Ollama returned {len(vectors)} embeddings for {len(texts)} texts")
    _matrix(vectors, len(texts))
    return vectors


def _embed_batch(batch):
    """Embed one batch, falling back to one-at-a-time if the batch fails."""
    # One session per call, so the threads of create_embedding never share
    # one: requests.Session is not documented as thread-safe.
    with _make_session() as session:
        try:
            r = session.post(f"{OLLAMA_URL}/api/embed",
                json={"model": EMBED_MODEL, "input": batch},
                timeout=OLLAMA_TIMEOUT)
            r.raise_for_status()
            return _vectors(r, batch)
        except requests.exceptions.ConnectionError:
            # Nobody is listening: asking again one text at a time would only
            # wait out the same refusal once per text.
            raise
        except requests.exceptions.RequestException as e:
            print(f"   [WARNING] Embedding request failed: {e}")
            if len(batch) == 1:
                raise
            # Retrying one at a time isolates a transient or size-related batch
            # failure. A text that still fails alone raises, so the file is
            # reported as failed rather than saved with misaligned embeddings.
            out = []
            for text in batch:
                r = session.post(f"{OLLAMA_URL}/api/embed",
                    json={"model": EMBED_MODEL, "input": [text]},
                    timeout=OLLAMA_TIMEOUT)
                r.raise_for_status()
                out.extend(_vectors(r, [text]))
            return out


def create_embedding(text_list, batch_size=128):
    """Embed a list of texts, several batches in flight at once.

    Ollama serves concurrent requests, and a single batch leaves the GPU idle
    while the next one is being serialised and sent. Overlapping a few keeps
    it fed. Results are reassembled in the original order — retrieval maps
    embeddings to chunks positionally, so order is not optional.
    """
    if not text_list:
        return []

    batches = [text_list[i:i + batch_size] for i in range(0, len(text_list), batch_size)]
    if len(batches) == 1:
        return _embed_batch(batches[0])

    results = [None] * len(batches)
    with ThreadPoolExecutor(max_workers=EMBED_CONCURRENCY) as pool:
        futures = {pool.submit(_embed_batch, b): i for i, b in enumerate(batches)}
        try:
            for fut in as_completed(futures):
                results[futures[fut]] = fut.result()   # raises if a batch failed
        except BaseException:
            # The file is reported as failed and nothing of it is saved, so
            # batches that have not started are not worth sending; leaving
            # them queued made the failure wait for every one of them.
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    return [vec for batch in results for vec in batch]


def merge_segments(chunks, target_words=150, overlap_words=30):
    """Merge small Whisper segments into larger overlapping chunks for retrieval.

    The buffer holds whole segments rather than bare strings, so a chunk's
    start/end span every segment it contains — including the overlap carried
    over from the previous chunk. Previously `start` was reset to the segment
    that triggered the flush, which put every overlapped chunk's timestamp
    ~12 seconds later than the words it actually quotes.

    The running word count also replaces a `sum(...)` that re-split every
    buffered segment on every iteration, which made this quadratic.
    """
    if not chunks:
        return chunks

    title = chunks[0].get("title", "")
    number = chunks[0].get("number", "1")

    merged = []
    buf = []       # segment dicts, so overlap keeps its own timing
    buf_words = 0  # running total
    carried = 0    # segments at the front of buf that the previous chunk already holds

    def flush():
        merged.append({
            "number": number, "title": title,
            "start": buf[0]["start"],
            "end": buf[-1]["end"],
            "text": " ".join(s["text"] for s in buf).strip(),
        })

    for seg in chunks:
        if buf_words >= target_words:
            flush()
            # Carry the tail forward as overlap, timestamps included. The
            # overlap must stay below the target: a carried segment that
            # already fills a chunk would trigger a flush on every following
            # segment and repeat itself in each of those chunks.
            tail, running = [], 0
            for s in reversed(buf):
                words = len(s["text"].split())
                if running >= overlap_words or running + words >= target_words:
                    break
                running += words
                tail.insert(0, s)
            buf, buf_words = tail, running
            carried = len(tail)
        buf.append(seg)
        buf_words += len(seg["text"].split())

    if buf:
        new = buf[carried:]
        if merged and sum(len(s["text"].split()) for s in new) < target_words / 3:
            # A last chunk that is mostly the overlap already in the chunk
            # before it would be a near-duplicate that ranks beside it, so
            # its few new words join that chunk instead.
            merged[-1]["end"] = new[-1]["end"]
            merged[-1]["text"] = (merged[-1]["text"] + " " + " ".join(s["text"] for s in new)).strip()
        else:
            flush()
    return merged


def run():
    """Embed the transcripts in jsons/ and save the index; return the exit code."""
    print("="*50)
    print("  Generating Embeddings")
    print("="*50)

    start_time = time.time()

    os.makedirs("jsons", exist_ok=True)
    # Sorted so chunk_ids are stable from run to run; listdir order is arbitrary.
    jsons = sorted(f for f in os.listdir("jsons") if f.endswith('.json'))
    print(f"\n[*] Found {len(jsons)} JSON files")
    prune_cache(jsons)
    print(f"PROGRESS 0/{len(jsons)}", flush=True)

    my_dicts = []
    chunk_id = 0
    total_chunks = 0
    failed = []
    cached_files = 0
    ollama_down = False   # once set, only files whose embeddings are cached can still be indexed
    not_tried = 0

    for json_idx, json_file in enumerate(jsons, 1):
        try:
            with open(f"jsons/{json_file}", encoding="utf-8") as f:
                content = json.load(f)

            raw_chunks = content['chunks']
            if not raw_chunks:
                # A recording with no speech: finished, with nothing to index.
                print(f"\n[=] [{json_idx}/{len(jsons)}] {json_file}: no speech, nothing to index")
                continue
            # Merge small segments into bigger overlapping chunks
            merged_chunks = merge_segments(raw_chunks, target_words=150, overlap_words=30)
            chunk_count = len(merged_chunks)
            print(f"\n[+] [{json_idx}/{len(jsons)}] {json_file}: {len(raw_chunks)} segs -> {chunk_count} chunks")

            # Embedding is the expensive stage, and adding one lecture used to
            # re-embed the entire library. Cached by a hash of this file's chunk
            # text plus the model name, so unchanged files cost nothing and a
            # changed transcript or a different model invalidates itself. The
            # hash covers the prefixed text, so switching the task prefix cannot
            # reuse vectors that were embedded without it.
            described = True
            if CHUNK_CONTEXT:
                with _make_session() as session:
                    described = add_context(merged_chunks, None if ollama_down else session,
                                            os.path.join(CACHE_DIR, f"{json_file}.context.json"))
            texts = [DOCUMENT_PREFIX + searchable(c) for c in merged_chunks]
            embeddings = load_cached(json_file, texts) if described else None
            # Every row of the index has one width; a cached file that differs is embedded again.
            width = len(my_dicts[0]["embedding"]) if my_dicts else None
            if embeddings and width is not None and len(embeddings[0]) != width:
                embeddings = None
            if embeddings is None:
                if ollama_down:
                    # Later files may still have cached embeddings, so they are
                    # read; one that needs Ollama is not tried, not waited on.
                    failed.append((json_file, "not embedded: Ollama is unreachable"))
                    not_tried += 1
                    continue
                embeddings = create_embedding(texts, batch_size=128)
                if embeddings and width is not None and len(embeddings[0]) != width:
                    raise ValueError("Embedding width differs from the other transcripts")
                save_cached(json_file, texts, embeddings)
            else:
                cached_files += 1
                print("   [=] Reusing cached embeddings")
            # Straight to float32 once the file is done: a list of Python floats
            # takes around 30 bytes a value against 4 in an array, and keeping
            # every file's lists until the matrix is built used gigabytes at 50k
            # chunks. Only one file's lists are alive at a time now.
            embeddings = np.asarray(embeddings, dtype=np.float32)

            for i, chunk in enumerate(merged_chunks):
                chunk['chunk_id'] = chunk_id
                chunk['embedding'] = embeddings[i]
                chunk_id += 1
                my_dicts.append(chunk)

            # Counted only once the chunks are actually embedded and kept, so a
            # skipped file cannot inflate the total.
            total_chunks += chunk_count
            print(f"   [OK] Embedded {chunk_count} chunks")
        except requests.exceptions.ConnectionError as e:
            # Ollama is gone, not unhappy with this one file: the rest would each
            # wait out the same refusal, so stop asking it. Files with cached
            # embeddings are still indexed; stopping here used to save an index
            # without them, replacing a complete one.
            print(f"   [ERROR] Failed to process {json_file}: {e}")
            failed.append((json_file, str(e)))
            ollama_down = True
        except Exception as e:
            # Embedding is the slow part of this pipeline. Aborting the whole run
            # for one unreadable file threw away every file already embedded, so
            # record it and keep going — the failures are reported at the end.
            print(f"   [ERROR] Failed to process {json_file}: {e}")
            failed.append((json_file, str(e)))
            continue
        finally:
            print(f"PROGRESS {json_idx}/{len(jsons)}", flush=True)

    if ollama_down:
        print(f"\n[ERROR] Ollama is unreachable; {not_tried} file(s) not embedded"
              " after the first failure (files with cached embeddings were still indexed).")

    if not my_dicts:
        print("\n[ERROR] No chunks to process!")
        if failed:
            print("    every file failed:")
            for name, err in failed:
                print(f"      {name}: {err}")
        return 1

    if ollama_down and os.path.exists("chunks.json"):
        # Saving now would replace an index that has these lectures with one that
        # lacks the files Ollama could not embed.
        print("\n[WARNING] Ollama was unreachable; previous index kept unchanged"
              f" ({len(failed)} file(s) not updated).")
        return PARTIAL_FAILURE

    print(f"\n[>] Creating DataFrame with {len(my_dicts)} total chunks...")
    df = pd.DataFrame.from_records(my_dicts)

    # Tie the chunk records and the matrix together. The id covers every chunk
    # text (with its task prefix) and the embedding model, so a matrix from
    # another run cannot be mistaken for this one even when both happen to have
    # the same number of rows.
    corpus_id = cache_key([DOCUMENT_PREFIX + searchable(chunk) for chunk in my_dicts])

    print("[*] Saving embeddings...")
    save_artifacts(df, corpus_id)
    save_store(df, corpus_id)

    elapsed = time.time() - start_time
    print("\n[SUCCESS] Complete!")
    print(f"   Files embedded: {len(jsons) - len(failed)}/{len(jsons)}"
          f"  ({cached_files} reused from cache)")
    print(f"   Total chunks: {total_chunks}")
    print(f"   Time: {elapsed:.1f}s")
    if elapsed > 0:
        print(f"   Speed: {total_chunks/elapsed:.1f} chunks/sec")

    if failed:
        print(f"\n[WARNING] {len(failed)} file(s) were skipped:")
        for name, err in failed:
            print(f"     {name}: {err}")
        print("   Everything else was embedded and saved.")


    if failed:
        return PARTIAL_FAILURE

    return 0


def main():
    """The script entry point: run, and exit with the stage's code if it is not 0."""
    # A console that cannot encode a file name must not take a stage down: print
    # the name with escapes instead of raising UnicodeEncodeError mid-run.
    sys.stdout.reconfigure(errors="backslashreplace")
    code = run()
    if code:
        sys.exit(code)
