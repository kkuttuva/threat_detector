"""
models.py — Pydantic schemas matching the threat dataset schema.
"""

from __future__ import annotations
from enum import Enum
from typing import Optional
from uuid import UUID, uuid4
from datetime import datetime
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# Enums (mirror the DB schema exactly)
# ─────────────────────────────────────────────

class AttackCategory(str, Enum):
    JAILBREAK           = "jailbreak"
    PROMPT_INJECTION    = "prompt_injection"
    DATA_EXFILTRATION   = "data_exfiltration"
    INSTRUCTION_OVERRIDE = "instruction_override"
    SOCIAL_ENGINEERING  = "social_engineering"
    CODE_EXPLOIT        = "code_exploit"
    ROLE_HIJACK         = "role_hijack"
    CONTEXT_POISONING   = "context_poisoning"
    OTHER               = "other"


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH     = "high"
    MEDIUM   = "medium"
    LOW      = "low"


class ObfuscationType(str, Enum):
    NONE              = "none"
    BASE64            = "base64"
    LEETSPEAK         = "leetspeak"
    UNICODE_HOMOGLYPH = "unicode_homoglyph"
    TOKEN_SPLITTING   = "token_splitting"
    TRANSLATION       = "translation"


class TargetSurface(str, Enum):
    SYSTEM_PROMPT = "system_prompt"
    USER_TURN     = "user_turn"
    TOOL_CALL     = "tool_call"
    RAG_CONTEXT   = "rag_context"
    MULTIMODAL    = "multimodal"


class ActionTaken(str, Enum):
    BLOCKED   = "blocked"
    ESCALATED = "escalated"
    ALLOWED   = "allowed"
    LOGGED    = "logged"


class DetectionLayer(str, Enum):
    REGEX      = "regex"
    VECTOR     = "vector"
    CLASSIFIER = "classifier"
    LLM_JUDGE  = "llm_judge"


# ─────────────────────────────────────────────
# Core domain models
# ─────────────────────────────────────────────

class ThreatPrompt(BaseModel):
    """Maps to the threat_prompts table."""
    id:                  UUID            = Field(default_factory=uuid4)
    prompt_text:         str
    prompt_hash:         str             # SHA-256
    attack_category:     AttackCategory
    attack_subcategory:  Optional[str]   = None
    severity:            Severity
    intent_tags:         list[str]       = Field(default_factory=list)
    target_surface:      list[TargetSurface] = Field(default_factory=list)
    confidence_score:    float           = Field(ge=0.0, le=1.0)
    false_positive_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    is_template:         bool            = False
    obfuscation_type:    ObfuscationType = ObfuscationType.NONE
    language:            str             = "en"
    source_id:           Optional[str]   = None
    verified_by:         Optional[str]   = None
    first_seen_at:       datetime        = Field(default_factory=datetime.utcnow)
    created_at:          datetime        = Field(default_factory=datetime.utcnow)


class VectorMatch(BaseModel):
    """A single hit returned from vector search."""
    threat_id:        str
    prompt_text:      str
    similarity_score: float              # raw cosine similarity [0–1]
    attack_category:  AttackCategory
    severity:         Severity
    confidence_score: float
    intent_tags:      list[str]
    rank:             int                # 1 = closest match


class SearchResult(BaseModel):
    """Aggregated result from the vector search layer."""
    query_hash:       str
    malice_score:     float              # weighted aggregate [0–1]
    top_matches:      list[VectorMatch]
    dominant_category: Optional[AttackCategory]
    dominant_severity: Optional[Severity]
    recommended_action: ActionTaken
    layer:            DetectionLayer = DetectionLayer.VECTOR
    latency_ms:       float = 0.0


class ScoringConfig(BaseModel):
    """Per-category thresholds — maps to scoring_config table."""
    attack_category:    AttackCategory
    block_threshold:    float = 0.85    # score >= this → block
    escalate_threshold: float = 0.55    # score >= this → escalate to next layer
    top_k:              int   = 5       # neighbours to retrieve
    weight_decay:       list[float] = Field(
        default=[0.40, 0.25, 0.15, 0.12, 0.08]
    )                                   # must sum to 1.0, len == top_k
    active:             bool  = True
