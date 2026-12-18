"""BM25 retrieval over a small in-memory corpus, with abstention.

Implemented from scratch (no rank_bm25 dependency) so the ranking maths is
inspectable in one file: term frequency saturation (k1), length
normalisation (b), and inverse document frequency.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by for from how in into is it of on or that the "
    "this to what when which who why with does do can".split()
)

# Queries whose best BM25 score falls below this threshold abstain.
# Chosen on the labelled eval set (evals/queries.json); see README.
ABSTAIN_THRESHOLD = 2.0


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    body: str


@dataclass(frozen=True)
class Hit:
    doc_id: str
    title: str
    snippet: str
    score: float


def load_corpus(path: Path) -> list[Document]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Document(**d) for d in data["documents"]]


class BM25Index:
    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        df: Counter[str] = Counter()
        for doc in documents:
            # Title terms count twice: titles are dense relevance signals.
            tokens = tokenize(doc.title) * 2 + tokenize(doc.body)
            counts = Counter(tokens)
            self._tf.append(counts)
            self._len.append(len(tokens))
            df.update(counts.keys())
        self._avg_len = sum(self._len) / max(len(self._len), 1)
        n = len(documents)
        self._idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_terms: list[str], doc_index: int) -> float:
        tf = self._tf[doc_index]
        length_norm = 1 - self.b + self.b * self._len[doc_index] / self._avg_len
        total = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self._idf.get(term, 0.0)
            total += idf * (freq * (self.k1 + 1)) / (freq + self.k1 * length_norm)
        return total

    def search(self, query: str, top_k: int = 3) -> list[Hit]:
        terms = tokenize(query)
        if not terms:
            return []
        distinct = set(terms)
        scored = []
        for i in range(len(self.documents)):
            # Coverage guard: a multi-term query must match at least two
            # distinct terms in a document. One shared word (e.g. "match"
            # in a football question) is not evidence of relevance.
            matched = distinct & self._tf[i].keys()
            if len(distinct) >= 2 and len(matched) < 2:
                continue
            score = self.score(terms, i)
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda pair: (-pair[0], self.documents[pair[1]].id))
        hits = []
        for score, i in scored[:top_k]:
            doc = self.documents[i]
            hits.append(
                Hit(
                    doc_id=doc.id,
                    title=doc.title,
                    snippet=make_snippet(doc.body, terms),
                    score=round(score, 4),
                )
            )
        return hits


def make_snippet(body: str, query_terms: list[str], width: int = 320) -> str:
    """Return the sentence window around the first query-term match.

    Falls back to the opening of the document. Snippets are quoted verbatim
    so a reader (or an eval) can check that the citation bears the answer.
    """
    sentences = re.split(r"(?<=[.!?])\s+", body)
    term_set = set(query_terms)
    best_idx, best_overlap = 0, -1
    for idx, sentence in enumerate(sentences):
        overlap = len(term_set & set(tokenize(sentence)))
        if overlap > best_overlap:
            best_idx, best_overlap = idx, overlap
    snippet = sentences[best_idx].strip()
    # Add the following sentence when the match sentence is short, so the
    # cited span usually contains the full answer, not half of it.
    if len(snippet) < 160 and best_idx + 1 < len(sentences):
        snippet = snippet + " " + sentences[best_idx + 1].strip()
    return snippet[:width].strip()
