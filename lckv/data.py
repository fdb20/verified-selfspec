"""Long prompts from PG-19 books.

The long-context runs use the four PG-19 test books with at least 261,920 tokens; a
prompt is the first ``length`` tokens of a book. Serving runs cut the same books into
disjoint windows. The texts come from one fixed revision of ``emozilla/pg19`` on the
Hugging Face Hub.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

PG19_REPO = "emozilla/pg19"
PG19_FILE = "data/test-00000-of-00001-29a571947c0b5ccc.parquet"
PG19_REVISION = "c021754c8e01c5b1cc83a1f549c1f97fbbb756b8"
LONG_BOOKS = ("30312", "3608", "45313", "55871")


def pg19_texts(book_ids=LONG_BOOKS):
    """{book id: text} for the given PG-19 test books."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(PG19_REPO, PG19_FILE, repo_type="dataset", revision=PG19_REVISION)
    table = pq.read_table(path, columns=["short_book_title", "url", "text"]).to_pylist()
    texts = {}
    for row in table:
        book = row["url"].rstrip("/").split("/")[-1]
        if book in book_ids:
            texts[book] = row["text"]
    missing = set(book_ids) - set(texts)
    if missing:
        raise KeyError(f"PG-19 test split has no books {sorted(missing)}")
    return texts


def book_prompts(tokenizer, length, batch):
    """The first ``length`` tokens of each of the first ``batch`` long books."""
    texts = pg19_texts(LONG_BOOKS[:batch])
    return [
        tokenizer.encode(texts[b], add_special_tokens=False)[:length] for b in LONG_BOOKS[:batch]
    ]


def book_windows(tokenizer, length, books=LONG_BOOKS):
    """{"<book>-w<i>": tokens}: each book's disjoint ``length``-token windows from token 0."""
    windows = {}
    for book, text in pg19_texts(books).items():
        tokens = tokenizer.encode(text, add_special_tokens=False)
        for i in range(len(tokens) // length):
            windows[f"{book}-w{i}"] = tokens[i * length : (i + 1) * length]
    return windows


def load_prompts(path):
    """Token rows from a JSON (or gzipped JSON) file: a list of rows or {name: row}."""
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
