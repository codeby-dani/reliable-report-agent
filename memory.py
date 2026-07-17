"""Vector-similarity task memory.

A minimal, dependency-light persistent memory layer for the report agent. Stores
past (query, summary) turns as embedding vectors and retrieves the most similar
prior turns to give the agent persistent context across calls.

Backends are pluggable:
  * Embeddings: OpenAI (`text-embedding-3-small`) when OPENAI_API_KEY is set,
    otherwise a deterministic local hashing embedding so the service runs and is
    testable offline with no API key and no network.
  * Store: an in-memory numpy matrix with cosine-similarity search, persisted to
    a JSON file so context survives process restarts.

This mirrors the persistent-context requirement of a long-running assistant: the
same architecture swaps the local embedding for a real one and the JSON file for
a managed vector DB without touching the retrieval logic.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, asdict
from typing import Callable, List

import numpy as np

_LOCAL_DIM = 256


def _local_embed(text: str) -> List[float]:
    """Deterministic offline embedding: hash tokens into a fixed-width bag vector.

    Crude compared to a learned embedding, but real cosine geometry — similar
    strings share tokens and therefore point in similar directions. Used only as
    the no-API-key fallback so the demo is fully runnable offline.
    """
    vec = np.zeros(_LOCAL_DIM, dtype=np.float32)
    for token in text.lower().split():
        h = int(hashlib.md5(token.encode()).hexdigest(), 16)
        vec[h % _LOCAL_DIM] += 1.0
    norm = np.linalg.norm(vec)
    return (vec / norm).tolist() if norm else vec.tolist()


def _openai_embed(text: str) -> List[float]:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model="text-embedding-3-small").embed_query(text)


def default_embedder() -> Callable[[str], List[float]]:
    return _openai_embed if os.getenv("OPENAI_API_KEY") else _local_embed


@dataclass
class MemoryRecord:
    query: str
    summary: str
    embedding: List[float]


class VectorMemory:
    def __init__(self, path: str = "memory_store.json", embedder: Callable[[str], List[float]] | None = None):
        self.path = path
        self.embed = embedder or default_embedder()
        self.records: List[MemoryRecord] = []
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.path):
            with open(self.path) as f:
                raw = json.load(f)
            self.records = [MemoryRecord(**r) for r in raw]

    def _save(self) -> None:
        with open(self.path, "w") as f:
            json.dump([asdict(r) for r in self.records], f)

    def add(self, query: str, summary: str) -> None:
        self.records.append(MemoryRecord(query, summary, self.embed(query)))
        self._save()

    def recall(self, query: str, k: int = 2, min_score: float = 0.2) -> List[dict]:
        """Return up to k prior turns most similar to `query` above min_score."""
        if not self.records:
            return []
        q = np.asarray(self.embed(query), dtype=np.float32)
        matrix = np.asarray([r.embedding for r in self.records], dtype=np.float32)
        # cosine similarity (vectors from the embedders are already ~unit norm,
        # but normalize defensively so any embedder plugs in cleanly)
        qn = q / (np.linalg.norm(q) or 1.0)
        mn = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9)
        scores = mn @ qn
        order = np.argsort(scores)[::-1][:k]
        return [
            {"query": self.records[i].query, "summary": self.records[i].summary, "score": float(scores[i])}
            for i in order
            if scores[i] >= min_score
        ]

    def size(self) -> int:
        return len(self.records)
