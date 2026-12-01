"""A tiny BM25 keyword search over the document chunks.

Deliberately simple (no embeddings, no extra dependencies) so students can read
it, and so retrieval misses are easy to explain during the eval.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from ._data import load_document_chunks

STOPWORDS = set("""a an and are as at be by can do does for from get how i in is it me my of on or our
the their there this to was we what when where which who will with you your""".split())


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


@lru_cache(maxsize=1)
def _index():
    chunks = load_document_chunks()
    docs = [tokenize(f"{c['section']} {c['text']}") for c in chunks]
    df = Counter(t for d in docs for t in set(d))
    avgdl = sum(map(len, docs)) / max(len(docs), 1)
    return chunks, docs, df, avgdl


def bm25_search(query: str, top_k: int = 3, k1: float = 1.5, b: float = 0.75) -> list[dict]:
    chunks, docs, df, avgdl = _index()
    n = len(docs)
    q = tokenize(query)
    scored = []
    for chunk, doc in zip(chunks, docs):
        tf = Counter(doc)
        score = 0.0
        for term in q:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(doc) / avgdl))
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda x: -x[0])
    return [{"score": round(s, 3), **c} for s, c in scored[:top_k]]
