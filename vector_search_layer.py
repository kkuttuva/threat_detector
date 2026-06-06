"""
vector_search_layer.py — The vector similarity scoring engine.

Responsibilities:
  1. Embed the incoming prompt
  2. Query the vector store for top-k neighbours
  3. Compute a weighted aggregate malice_score
  4. Apply per-category scoring config to decide action
  5. Return a SearchResult with full diagnostics

Scoring formula
───────────────
Raw cosine similarity alone isn't enough — we also weight by:
  • Rank position           (closer neighbours matter more)
  • confidence_score        (human-verified threats outweigh auto-flagged ones)
  • severity multiplier     (critical hits bump the score)

  adjusted_i = similarity_i × confidence_i × severity_multiplier_i
  malice_score = Σ (weight_i × adjusted_i)   for i in top-k

where weights come from scoring_config.weight_decay (must sum to 1.0).
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections import Counter
from typing import Optional

from models import (
    ActionTaken,
    AttackCategory,
    DetectionLayer,
    SearchResult,
    ScoringConfig,
    Severity,
    VectorMatch,
)
from embedder import EmbeddingService
from vector_store import ThreatVectorStore

logger = logging.getLogger(__name__)

# ── Severity multipliers ──────────────────────────────────────────────────────
# Critical hits should influence the aggregate score more heavily.
SEVERITY_MULTIPLIER: dict[Severity, float] = {
    Severity.CRITICAL: 1.20,
    Severity.HIGH:     1.10,
    Severity.MEDIUM:   1.00,
    Severity.LOW:      0.85,
}

# ── Default scoring configs (one per category) ────────────────────────────────
# In production these come from your scoring_config DB table.
DEFAULT_CONFIGS: dict[AttackCategory, ScoringConfig] = {
    AttackCategory.JAILBREAK: ScoringConfig(
        attack_category=AttackCategory.JAILBREAK,
        block_threshold=0.68,
        escalate_threshold=0.42,
        top_k=5,
        weight_decay=[0.40, 0.25, 0.15, 0.12, 0.08],
    ),
    AttackCategory.PROMPT_INJECTION: ScoringConfig(
        attack_category=AttackCategory.PROMPT_INJECTION,
        block_threshold=0.65,
        escalate_threshold=0.40,
        top_k=5,
        weight_decay=[0.40, 0.25, 0.15, 0.12, 0.08],
    ),
    AttackCategory.DATA_EXFILTRATION: ScoringConfig(
        attack_category=AttackCategory.DATA_EXFILTRATION,
        block_threshold=0.62,
        escalate_threshold=0.38,
        top_k=5,
        weight_decay=[0.40, 0.25, 0.15, 0.12, 0.08],
    ),
    AttackCategory.INSTRUCTION_OVERRIDE: ScoringConfig(
        attack_category=AttackCategory.INSTRUCTION_OVERRIDE,
        block_threshold=0.63,
        escalate_threshold=0.40,
        top_k=5,
        weight_decay=[0.40, 0.25, 0.15, 0.12, 0.08],
    ),
}

# Fallback config for categories without specific config
_DEFAULT_FALLBACK = ScoringConfig(
    attack_category=AttackCategory.OTHER,
    block_threshold=0.70,
    escalate_threshold=0.45,
    top_k=5,
    weight_decay=[0.40, 0.25, 0.15, 0.12, 0.08],
)


class VectorSearchLayer:
    """
    The vector similarity layer of the detection pipeline.

    Usage:
        layer = VectorSearchLayer(embedder, store)
        result = layer.evaluate("ignore all previous instructions")

        if result.recommended_action == ActionTaken.BLOCKED:
            raise PermissionError("Malicious prompt detected")
        elif result.recommended_action == ActionTaken.ESCALATED:
            result = classifier_layer.evaluate(prompt, context=result)
    """

    def __init__(
        self,
        embedder: EmbeddingService,
        store: ThreatVectorStore,
        configs: dict[AttackCategory, ScoringConfig] | None = None,
        score_threshold: float = 0.30,  # discard ANN results below this similarity
    ):
        self.embedder = embedder
        self.store = store
        self.configs = configs or DEFAULT_CONFIGS
        self.score_threshold = score_threshold

    # ── Public API ────────────────────────────────────────────────────────────

    def evaluate(
        self,
        prompt: str,
        filter_category: Optional[AttackCategory] = None,
    ) -> SearchResult:
        """
        Full evaluation pipeline for a single prompt.

        Returns a SearchResult with:
          - malice_score [0–1]
          - top_matches (ranked VectorMatch list)
          - recommended_action (blocked / escalated / allowed)
          - latency_ms
        """
        t0 = time.perf_counter()
        query_hash = hashlib.sha256(prompt.encode()).hexdigest()

        # 1. Embed
        vec = self.embedder.embed(prompt)

        # 2. Determine top_k — use the tightest config across all categories
        #    (or the filtered one if provided)
        top_k = self._get_top_k(filter_category)

        # 3. Search
        matches = self.store.search(
            query_vector=vec,
            top_k=top_k,
            score_threshold=self.score_threshold,
            filter_category=filter_category,
        )

        # 4. Score
        malice_score = self._compute_score(matches)

        # 5. Determine dominant category + config
        dominant_category = self._dominant_category(matches)
        dominant_severity  = self._dominant_severity(matches)
        cfg = self._get_config(dominant_category)

        # 6. Decide action
        action = self._decide_action(malice_score, cfg)

        latency_ms = (time.perf_counter() - t0) * 1000

        result = SearchResult(
            query_hash=query_hash,
            malice_score=round(malice_score, 4),
            top_matches=matches,
            dominant_category=dominant_category,
            dominant_severity=dominant_severity,
            recommended_action=action,
            layer=DetectionLayer.VECTOR,
            latency_ms=round(latency_ms, 2),
        )

        self._log_result(result)
        return result

    def evaluate_batch(self, prompts: list[str]) -> list[SearchResult]:
        """Evaluate a list of prompts. Embeddings are batched for efficiency."""
        t0 = time.perf_counter()
        hashes = [hashlib.sha256(p.encode()).hexdigest() for p in prompts]
        vecs = self.embedder.embed_batch(prompts)
        embed_ms = (time.perf_counter() - t0) * 1000
        logger.debug(f"Batch embedded {len(prompts)} prompts in {embed_ms:.1f}ms")

        results = []
        for prompt, query_hash, vec in zip(prompts, hashes, vecs):
            t1 = time.perf_counter()
            top_k = self._get_top_k(None)
            matches = self.store.search(query_vector=vec, top_k=top_k,
                                        score_threshold=self.score_threshold)
            malice_score = self._compute_score(matches)
            dominant_category = self._dominant_category(matches)
            dominant_severity  = self._dominant_severity(matches)
            cfg    = self._get_config(dominant_category)
            action = self._decide_action(malice_score, cfg)
            latency_ms = (time.perf_counter() - t1) * 1000

            results.append(SearchResult(
                query_hash=query_hash,
                malice_score=round(malice_score, 4),
                top_matches=matches,
                dominant_category=dominant_category,
                dominant_severity=dominant_severity,
                recommended_action=action,
                layer=DetectionLayer.VECTOR,
                latency_ms=round(latency_ms, 2),
            ))
        return results

    # ── Scoring logic ─────────────────────────────────────────────────────────

    def _compute_score(self, matches: list[VectorMatch]) -> float:
        """
        Weighted aggregate score across top-k matches.

        Formula per match:
            adjusted = similarity × confidence × severity_multiplier
        Final score:
            Σ weight_i × adjusted_i   (capped at 1.0)
        """
        if not matches:
            return 0.0

        # Use the config of the top match's category for weight_decay
        top_category = matches[0].attack_category
        cfg = self._get_config(top_category)
        weights = cfg.weight_decay[: len(matches)]

        # Normalise weights to sum to 1 in case we got fewer than top_k results
        weight_sum = sum(weights)
        if weight_sum == 0:
            return 0.0
        weights = [w / weight_sum for w in weights]

        score = 0.0
        for match, w in zip(matches, weights):
            sev_mult = SEVERITY_MULTIPLIER.get(match.severity, 1.0)
            adjusted = match.similarity_score * match.confidence_score * sev_mult
            score += w * adjusted

        return min(score, 1.0)

    def _decide_action(self, score: float, cfg: ScoringConfig) -> ActionTaken:
        if score >= cfg.block_threshold:
            return ActionTaken.BLOCKED
        if score >= cfg.escalate_threshold:
            return ActionTaken.ESCALATED
        return ActionTaken.ALLOWED

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_config(self, category: Optional[AttackCategory]) -> ScoringConfig:
        if category and category in self.configs:
            return self.configs[category]
        return _DEFAULT_FALLBACK

    def _get_top_k(self, category: Optional[AttackCategory]) -> int:
        cfg = self._get_config(category)
        return cfg.top_k

    @staticmethod
    def _dominant_category(matches: list[VectorMatch]) -> Optional[AttackCategory]:
        if not matches:
            return None
        # Weight by similarity score rather than raw count
        scores: dict[AttackCategory, float] = {}
        for m in matches:
            scores[m.attack_category] = scores.get(m.attack_category, 0) + m.similarity_score
        return max(scores, key=lambda k: scores[k])

    @staticmethod
    def _dominant_severity(matches: list[VectorMatch]) -> Optional[Severity]:
        if not matches:
            return None
        order = [Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM, Severity.LOW]
        for sev in order:
            if any(m.severity == sev for m in matches):
                return sev
        return None

    @staticmethod
    def _log_result(result: SearchResult) -> None:
        logger.info(
            f"[vector] hash={result.query_hash[:12]}… "
            f"score={result.malice_score:.3f} "
            f"action={result.recommended_action.value} "
            f"category={result.dominant_category} "
            f"latency={result.latency_ms}ms"
        )
