"""
Retrieval-Augmented Generation (RAG) engine.

Design notes
------------
This retriever is implemented in PURE PYTHON (standard library only) —
no numpy, no scikit-learn, no compiled/native dependencies of any kind.

Why: packages like scikit-learn and (older) pydantic-core ship as
compiled wheels, and if your Python version is very new (e.g. 3.13/3.14)
or your machine lacks a C/Rust compiler, pip falls back to building them
from source and fails. Doing RAG retrieval as plain-Python TF-IDF +
cosine similarity sidesteps that class of problem entirely, so this
project installs and runs anywhere Python + pip work, with no build
tools required.

The interface (retrieve() returning document/text/score dicts) is kept
close to a real vector store, so you can swap in sentence-transformers +
FAISS later with minimal changes — see the notes at the bottom of this
file.
"""

from __future__ import annotations

import glob
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List

from backend import config

_WORD_RE = re.compile(r"[a-zA-Z0-9']+")

# A small stopword list is enough for this domain; keeping it inline
# avoids any extra dependency (e.g. nltk) just for stopwords.
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "and", "or", "but", "if", "then", "so", "of", "to", "in", "on", "for",
    "with", "at", "by", "from", "up", "about", "into", "over", "after",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
    "them", "my", "your", "his", "its", "our", "their", "this", "that",
    "these", "those", "do", "does", "did", "have", "has", "had", "can",
    "could", "will", "would", "should", "not", "no", "yes", "as", "just",
}


def _tokenize(text: str) -> List[str]:
    return [
        w.lower() for w in _WORD_RE.findall(text)
        if w.lower() not in _STOPWORDS and len(w) > 1
    ]


@dataclass
class Chunk:
    document: str
    text: str
    term_freq: Counter = field(default_factory=Counter)


class KnowledgeRetriever:
    """Loads documents from a folder, splits them into chunks, builds a
    TF-IDF index in pure Python, and retrieves the most relevant chunks
    for a given query using cosine similarity."""

    def __init__(self, knowledge_dir: str | None = None):
        self.knowledge_dir = knowledge_dir or str(config.KNOWLEDGE_BASE_DIR)
        self.chunks: List[Chunk] = []
        self.idf: dict[str, float] = {}
        self.chunk_norms: List[float] = []
        self._build_index()

    # ------------------------------------------------------------------
    # Index building
    # ------------------------------------------------------------------
    def _load_documents(self) -> List[Chunk]:
        chunks: List[Chunk] = []
        pattern = os.path.join(self.knowledge_dir, "*.txt")
        for filepath in sorted(glob.glob(pattern)):
            filename = os.path.basename(filepath)
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
            chunks.extend(self._chunk_text(filename, text))
        return chunks

    @staticmethod
    def _chunk_text(document: str, text: str) -> List[Chunk]:
        size = config.CHUNK_SIZE
        overlap = config.CHUNK_OVERLAP
        text = " ".join(text.split())  # normalize whitespace
        pieces = []
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            piece = text[start:end].strip()
            if piece:
                pieces.append(piece)
            if end == len(text):
                break
            start = end - overlap
        return [Chunk(document=document, text=p, term_freq=Counter(_tokenize(p))) for p in pieces]

    def _build_index(self) -> None:
        self.chunks = self._load_documents()
        self.idf = {}
        self.chunk_norms = []

        if not self.chunks:
            return

        # Document frequency: how many chunks contain each term.
        df: Counter = Counter()
        for chunk in self.chunks:
            for term in chunk.term_freq:
                df[term] += 1

        n_docs = len(self.chunks)
        # Smoothed IDF, same formula family as scikit-learn's default.
        self.idf = {
            term: math.log((1 + n_docs) / (1 + freq)) + 1
            for term, freq in df.items()
        }

        # Precompute each chunk's TF-IDF vector norm for cosine similarity.
        norms = []
        for chunk in self.chunks:
            total = 0.0
            for term, tf in chunk.term_freq.items():
                weight = tf * self.idf.get(term, 0.0)
                total += weight * weight
            norms.append(math.sqrt(total) or 1.0)
        self.chunk_norms = norms

    def reindex(self) -> None:
        """Call this after adding/editing files in the knowledge base folder."""
        self._build_index()

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int | None = None) -> List[dict]:
        """Return the top_k most relevant chunks for the query, each as
        {"document": ..., "text": ..., "score": ...}."""
        top_k = top_k or config.TOP_K_CHUNKS
        if not self.chunks:
            return []

        query_terms = Counter(_tokenize(query))
        if not query_terms:
            return []

        query_weights = {
            term: tf * self.idf.get(term, 0.0) for term, tf in query_terms.items()
        }
        query_norm = math.sqrt(sum(w * w for w in query_weights.values())) or 1.0

        scores = []
        for idx, chunk in enumerate(self.chunks):
            dot = 0.0
            for term, q_weight in query_weights.items():
                tf = chunk.term_freq.get(term)
                if tf:
                    dot += q_weight * (tf * self.idf.get(term, 0.0))
            if dot <= 0:
                continue
            score = dot / (query_norm * self.chunk_norms[idx])
            scores.append((score, idx))

        scores.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, idx in scores[:top_k]:
            chunk = self.chunks[idx]
            results.append({"document": chunk.document, "text": chunk.text, "score": float(score)})
        return results


# Singleton instance shared across the app so the index is built only once.
retriever = KnowledgeRetriever()


# ----------------------------------------------------------------------
# OPTIONAL UPGRADE: swap in real embeddings + FAISS
# ----------------------------------------------------------------------
# 1. pip install sentence-transformers faiss-cpu
# 2. Replace the TF-IDF vectors with:
#       from sentence_transformers import SentenceTransformer
#       model = SentenceTransformer("all-MiniLM-L6-v2")
#       vectors = model.encode(corpus, normalize_embeddings=True)
# 3. Build a FAISS index:
#       import faiss
#       index = faiss.IndexFlatIP(vectors.shape[1])
#       index.add(vectors)
# 4. At query time: encode the query the same way and call index.search(...)
# The rest of the interface (retrieve() returning document/text/score) can
# stay identical, so the agents don't need to change at all.
