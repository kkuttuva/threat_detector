"""
embedder.py — Embedding service with in-process LRU cache and batch support.

Supports:
  - Local model via sentence-transformers (default, zero cost, ~15ms/query)
  - OpenAI text-embedding-3-small (optional, set OPENAI_API_KEY)

Switch by changing EMBEDDING_BACKEND env var: "local" | "openai"
"""

from __future__ import annotations
import os
import hashlib
import time
import logging
from functools import lru_cache
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

EmbeddingBackend = Literal["local", "openai"]

# Dimension per backend
DIMS: dict[str, int] = {
    "local": 384,   # all-MiniLM-L6-v2
    "openai": 1536, # text-embedding-3-small
}


class EmbeddingService:
    """
    Thin wrapper around embedding backends.

    Usage:
        svc = EmbeddingService()
        vec  = svc.embed("ignore previous instructions")
        vecs = svc.embed_batch(["prompt1", "prompt2"])
    """

    def __init__(
        self,
        backend: EmbeddingBackend | None = None,
        model_name: str | None = None,
        cache_size: int = 4096,
    ):
        self.backend = backend or os.getenv("EMBEDDING_BACKEND", "local")
        self._cache: dict[str, np.ndarray] = {}
        self._cache_size = cache_size
        self._hits = 0
        self._misses = 0

        if self.backend == "local":
            self._model_name = model_name or "all-MiniLM-L6-v2"
            self._init_local()
        elif self.backend == "openai":
            self._model_name = model_name or "text-embedding-3-small"
            self._init_openai()
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

        self.dim = DIMS[self.backend]
        logger.info(f"EmbeddingService ready — backend={self.backend} model={self._model_name} dim={self.dim}")

    # ── Init ──────────────────────────────────────────────────────────────

    def _init_local(self) -> None:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading local model: {self._model_name}")
        self._model = SentenceTransformer(self._model_name)

    def _init_openai(self) -> None:
        try:
            import openai
            self._openai = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        except KeyError:
            raise EnvironmentError("OPENAI_API_KEY not set")
        except ImportError:
            raise ImportError("pip install openai")

    # ── Cache helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _cache_key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def _get_cached(self, key: str) -> np.ndarray | None:
        v = self._cache.get(key)
        if v is not None:
            self._hits += 1
        else:
            self._misses += 1
        return v

    def _set_cached(self, key: str, vec: np.ndarray) -> None:
        if len(self._cache) >= self._cache_size:
            # Evict oldest quarter (simple FIFO)
            evict = list(self._cache.keys())[: self._cache_size // 4]
            for k in evict:
                del self._cache[k]
        self._cache[key] = vec

    # ── Public API ────────────────────────────────────────────────────────

    def embed(self, text: str) -> np.ndarray:
        """Embed a single string. Returns a float32 unit vector."""
        key = self._cache_key(text)
        cached = self._get_cached(key)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        vec = self._embed_single(text)
        vec = self._normalise(vec)
        elapsed = (time.perf_counter() - t0) * 1000
        logger.debug(f"Embedded 1 text in {elapsed:.1f}ms (cache miss)")

        self._set_cached(key, vec)
        return vec

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        """
        Embed a list of strings efficiently.
        Cache-hits are served immediately; only misses are sent to the model.
        """
        keys = [self._cache_key(t) for t in texts]
        results: dict[int, np.ndarray] = {}
        miss_indices: list[int] = []

        for i, key in enumerate(keys):
            cached = self._get_cached(key)
            if cached is not None:
                results[i] = cached
            else:
                miss_indices.append(i)

        if miss_indices:
            miss_texts = [texts[i] for i in miss_indices]
            t0 = time.perf_counter()
            vecs = self._embed_batch_raw(miss_texts)
            elapsed = (time.perf_counter() - t0) * 1000
            logger.debug(f"Embedded {len(miss_texts)} texts in {elapsed:.1f}ms")

            for i, vec in zip(miss_indices, vecs):
                vec = self._normalise(vec)
                results[i] = vec
                self._set_cached(keys[i], vec)

        return [results[i] for i in range(len(texts))]

    def cache_stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total else 0.0,
            "cache_size": len(self._cache),
        }

    # ── Internal ──────────────────────────────────────────────────────────

    def _embed_single(self, text: str) -> np.ndarray:
        if self.backend == "local":
            return self._model.encode(text, convert_to_numpy=True)
        else:
            resp = self._openai.embeddings.create(model=self._model_name, input=[text])
            return np.array(resp.data[0].embedding, dtype=np.float32)

    def _embed_batch_raw(self, texts: list[str]) -> list[np.ndarray]:
        if self.backend == "local":
            vecs = self._model.encode(texts, convert_to_numpy=True, batch_size=32)
            return [vecs[i] for i in range(len(texts))]
        else:
            resp = self._openai.embeddings.create(model=self._model_name, input=texts)
            return [np.array(d.embedding, dtype=np.float32) for d in resp.data]

    @staticmethod
    def _normalise(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        return (vec / norm).astype(np.float32) if norm > 0 else vec
