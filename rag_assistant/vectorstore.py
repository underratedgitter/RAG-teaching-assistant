"""A local vector store in one SQLite file, read without loading the vectors.

`chunks.json` and `embedding_matrix.npy` hold the whole matrix in memory once
loaded. The store keeps each chunk's record (JSON) and its unit-length vector
(little-endian float32 bytes) in a table, and a question is scored a block of
rows at a time, so memory use stays the size of one block however large the
library grows. The search is still exact, not approximate.

Nothing is pickled: records are JSON and vectors are raw bytes, so reading a
tampered file cannot run code. `write` builds the file next to its final name
and renames it into place, so a crash leaves the old store or none.
"""
import json
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .keywords import KeywordIndex, searchable

STORE_NAME = "vectors.db"
FORMAT = 1
BLOCK_ROWS = 4096        # rows scored at once: 4096 x 768 floats is 12 MB
_VECTOR = np.dtype("<f4")
_SCHEMA = (
    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "CREATE TABLE chunks (id INTEGER PRIMARY KEY, record TEXT NOT NULL, vector BLOB NOT NULL)",
)


class StoreRejected(Exception):
    """The store exists but cannot be trusted; the message says why."""


def write(path, records, matrix, *, corpus_id, model, document_prefix):
    """Save `records` and `matrix`, whose rows must be unit length, as the store at `path`."""
    matrix = np.asarray(matrix, dtype=_VECTOR)
    if matrix.ndim != 2 or matrix.shape[0] != len(records) or not matrix.shape[1]:
        raise ValueError("the matrix needs one non-empty row for each chunk record")
    path = Path(path).resolve()
    partial = path.with_name(path.name + ".partial")
    partial.unlink(missing_ok=True)
    try:
        with closing(sqlite3.connect(partial)) as db:
            # The file is fsynced and renamed below; a journal would only slow the bulk load.
            db.execute("PRAGMA journal_mode = OFF")
            db.execute("PRAGMA synchronous = OFF")
            for statement in _SCHEMA:
                db.execute(statement)
            meta = {"format": FORMAT, "corpus_id": corpus_id, "model": model,
                    "document_prefix": document_prefix, "rows": len(records),
                    "dim": matrix.shape[1]}
            db.executemany("INSERT INTO meta VALUES (?, ?)",
                           [(key, json.dumps(value)) for key, value in meta.items()])
            for start in range(0, len(records), BLOCK_ROWS):
                db.executemany("INSERT INTO chunks VALUES (?, ?, ?)", [
                    (start + i, json.dumps(record, ensure_ascii=False), row.tobytes())
                    for i, (record, row) in enumerate(
                        zip(records[start:start + BLOCK_ROWS], matrix[start:start + BLOCK_ROWS], strict=True))
                ])
            db.commit()
        with open(partial, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


@dataclass(frozen=True)
class StoredIndex:
    """A loaded store: the chunk records and their words in memory, the vectors left in the file."""
    df: pd.DataFrame
    path: Path
    dim: int
    keywords: KeywordIndex

    def _connect(self):
        return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)

    def _blocks(self):
        """Each block of vectors, in row order, as a (rows, dim) array."""
        rows = len(self.df)
        with closing(self._connect()) as db:
            for start in range(0, rows, BLOCK_ROWS):
                stop = min(start + BLOCK_ROWS, rows)
                blobs = [blob for (blob,) in db.execute(
                    "SELECT vector FROM chunks WHERE id >= ? AND id < ? ORDER BY id", (start, stop))]
                if len(blobs) != stop - start or any(len(b) != self.dim * 4 for b in blobs):
                    raise ValueError("the vector store changed since it was loaded")
                yield start, np.frombuffer(b"".join(blobs), dtype=_VECTOR).reshape(-1, self.dim)

    def scores(self, query):
        """The dot product of each stored row with `query`."""
        query = np.asarray(query, dtype=np.float32)
        if query.shape != (self.dim,):
            raise ValueError(f"the question has {query.size} dimensions, the index {self.dim}")
        out = np.empty(len(self.df), dtype=np.float32)
        for start, block in self._blocks():
            out[start:start + len(block)] = block @ query
        return out

    @property
    def matrix(self):
        """Every vector as one array, for a caller that wants them all in memory."""
        out = np.empty((len(self.df), self.dim), dtype=np.float32)
        for start, block in self._blocks():
            out[start:start + len(block)] = block
        return out


def read(path, model, document_prefix):
    """The store at `path`; StoreRejected unless it was made by this model and prefix."""
    path = Path(path).resolve()
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            meta = {key: json.loads(value) for key, value in db.execute("SELECT key, value FROM meta")}
            records = [json.loads(record) for (record,) in db.execute(
                "SELECT record FROM chunks ORDER BY id")]
            count, shortest, longest, first, last = db.execute(
                "SELECT COUNT(*), MIN(LENGTH(vector)), MAX(LENGTH(vector)), MIN(id), MAX(id) "
                "FROM chunks").fetchone()
    except (sqlite3.Error, ValueError) as e:
        raise StoreRejected(f"the vector store could not be read ({e})") from e

    corpus_id, dim, rows = meta.get("corpus_id"), meta.get("dim"), meta.get("rows")
    if meta.get("format") != FORMAT or not isinstance(corpus_id, str) or not corpus_id:
        raise StoreRejected("the vector store is not one this version wrote")
    if meta.get("model") != model:
        raise StoreRejected(
            f"the vector store was embedded with {meta.get('model')!r}, not {model!r}")
    if meta.get("document_prefix") != document_prefix:
        raise StoreRejected("the vector store was embedded with a different text prefix")
    if not (isinstance(dim, int) and dim > 0 and rows == count == len(records) > 0):
        raise StoreRejected("the vector store has no usable chunks")
    if not all(isinstance(record, dict) for record in records):
        raise StoreRejected("the vector store has a chunk record that is not an object")
    if (first, last) != (0, rows - 1) or shortest != dim * 4 or longest != dim * 4:
        raise StoreRejected("the vector store's vectors do not match its chunks")

    df = pd.DataFrame.from_records(records)
    df.attrs["corpus_id"] = corpus_id
    df.attrs["embedding_model"] = model
    return StoredIndex(df, path, dim, KeywordIndex(searchable(record) for record in records))
