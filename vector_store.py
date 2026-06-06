"""
vector_store.py — Qdrant-backed threat vector store.

Handles:
  - Collection bootstrap (creates if not exists)
  - Upsert of threat_prompts with full metadata as payload
  - ANN search returning ranked VectorMatch list
  - Batch ingestion from ThreatPrompt objects

Run with in-memory Qdrant (no server needed) for dev/test:
    store = ThreatVectorStore(in_memory=True)

Point at a real Qdrant instance for production:
    store = ThreatVectorStore(host="localhost", port=6333)
"""

from __future__ import annotations

import hashlib
import logging
import time
from typing import Optional
from uuid import UUID

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
    Query,
)

from models import (
    ActionTaken,
    AttackCategory,
    Severity,
    ThreatPrompt,
    VectorMatch,
)

logger = logging.getLogger(__name__)

COLLECTION_NAME = "threat_prompts"


class ThreatVectorStore:
    """
    Wraps Qdrant for threat prompt storage and similarity search.

    Key design choices:
      - Full threat metadata stored as Qdrant payload (no separate DB round-trip on search)
      - Supports filtered search (e.g. only search within a specific attack_category)
      - Returns raw VectorMatch objects; scoring/aggregation done in VectorSearchLayer
    """

    def __init__(
        self,
        in_memory: bool = False,
        host: str = "localhost",
        port: int = 6333,
        vector_dim: int = 384,
    ):
        self.vector_dim = vector_dim
        if in_memory:
            self._client = QdrantClient(":memory:")
            logger.info("ThreatVectorStore: in-memory mode")
        else:
            self._client = QdrantClient(host=host, port=port)
            logger.info(f"ThreatVectorStore: connected to {host}:{port}")

        self._ensure_collection()

    # ── Setup ─────────────────────────────────────────────────────────────

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self._client.get_collections().collections]
        if COLLECTION_NAME not in existing:
            self._client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=self.vector_dim,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(f"Created Qdrant collection: {COLLECTION_NAME}")
        else:
            logger.info(f"Collection already exists: {COLLECTION_NAME}")

    # ── Ingestion ─────────────────────────────────────────────────────────

    def upsert(self, threat: ThreatPrompt, embedding: np.ndarray) -> None:
        """Insert or update a single threat prompt with its embedding."""
        point = PointStruct(
            id=str(threat.id),
            vector=embedding.tolist(),
            payload=self._to_payload(threat),
        )
        self._client.upsert(collection_name=COLLECTION_NAME, points=[point])

    def upsert_batch(
        self,
        threats: list[ThreatPrompt],
        embeddings: list[np.ndarray],
        batch_size: int = 128,
    ) -> None:
        """Batch upsert for initial dataset ingestion. Chunked for memory safety."""
        total = len(threats)
        for start in range(0, total, batch_size):
            chunk_t = threats[start : start + batch_size]
            chunk_e = embeddings[start : start + batch_size]
            points = [
                PointStruct(
                    id=str(t.id),
                    vector=e.tolist(),
                    payload=self._to_payload(t),
                )
                for t, e in zip(chunk_t, chunk_e)
            ]
            self._client.upsert(collection_name=COLLECTION_NAME, points=points)
            logger.info(f"Upserted {start + len(chunk_t)}/{total} threat prompts")

    # ── Search ────────────────────────────────────────────────────────────

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        score_threshold: float = 0.30,   # discard very distant results
        filter_category: Optional[AttackCategory] = None,
        filter_min_confidence: float = 0.0,
    ) -> list[VectorMatch]:
        """
        Run ANN search against the threat collection.

        Args:
            query_vector:        Normalised embedding of the incoming prompt.
            top_k:               Max neighbours to retrieve.
            score_threshold:     Minimum cosine similarity to include a result.
            filter_category:     Optionally restrict to one attack category.
            filter_min_confidence: Exclude low-confidence entries (e.g. auto-flagged).

        Returns:
            List of VectorMatch sorted by similarity descending.
        """
        qdrant_filter = self._build_filter(filter_category, filter_min_confidence)

        t0 = time.perf_counter()
        response = self._client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector.tolist(),
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=qdrant_filter,
            with_payload=True,
        )
        hits = response.points
        latency = (time.perf_counter() - t0) * 1000
        logger.debug(f"Vector search returned {len(hits)} hits in {latency:.1f}ms")

        return [
            VectorMatch(
                threat_id=str(hit.id),
                prompt_text=hit.payload.get("prompt_text", ""),
                similarity_score=hit.score,
                attack_category=AttackCategory(hit.payload["attack_category"]),
                severity=Severity(hit.payload["severity"]),
                confidence_score=hit.payload.get("confidence_score", 1.0),
                intent_tags=hit.payload.get("intent_tags", []),
                rank=rank + 1,
            )
            for rank, hit in enumerate(hits)
        ]

    def count(self) -> int:
        return self._client.count(collection_name=COLLECTION_NAME).count

    def delete(self, threat_id: str) -> None:
        self._client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=[threat_id],
        )

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _to_payload(threat: ThreatPrompt) -> dict:
        """Serialize a ThreatPrompt to a Qdrant payload dict."""
        return {
            "prompt_text":        threat.prompt_text,
            "prompt_hash":        threat.prompt_hash,
            "attack_category":    threat.attack_category.value,
            "attack_subcategory": threat.attack_subcategory,
            "severity":           threat.severity.value,
            "intent_tags":        threat.intent_tags,
            "target_surface":     [s.value for s in threat.target_surface],
            "confidence_score":   threat.confidence_score,
            "is_template":        threat.is_template,
            "obfuscation_type":   threat.obfuscation_type.value,
            "language":           threat.language,
            "source_id":          threat.source_id,
            "verified_by":        threat.verified_by,
        }

    @staticmethod
    def _build_filter(
        category: Optional[AttackCategory],
        min_confidence: float,
    ) -> Optional[Filter]:
        conditions = []

        if category:
            conditions.append(
                FieldCondition(
                    key="attack_category",
                    match=MatchValue(value=category.value),
                )
            )
        # Note: Qdrant Range filter for confidence_score could be added here
        # if needed (requires qdrant_client >= 1.7)

        if not conditions:
            return None
        return Filter(must=conditions)
