"""
Project Pukar - ML Intelligence Contracts & Shared Schemas
Freezes the data contracts between on-device models, backend ingestion, and dispatch UI.
"""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class SeverityLevel(StrEnum):
    INFO = "info"
    WARN = "warn"
    CRITICAL = "critical"


class EmergencyCategory(StrEnum):
    RESCUE = "rescue"
    MEDICAL = "medical"
    FIRE = "fire"
    SHELTER = "shelter"
    HAZARD = "hazard"
    OTHER = "other"


class SignedSOSHeader(BaseModel):
    """
    Rides inside the signed immutable header created on the origin phone.
    Guaranteed tamper-proof by ECDSA / Ed25519 signature.
    """
    packet_id: str | None = Field(None, description="Unique packet identifier (UUID or hex)")
    device_id: str | None = Field(None, description="Hashed ID of originating phone")
    timestamp: int | None = Field(None, description="Unix timestamp (milliseconds) at origin")
    hop_count: int = Field(0, description="Number of mesh relay hops traversed")

    # On-device ML outputs (computed before encryption)
    severity: SeverityLevel = Field(SeverityLevel.WARN, description="On-device assessed severity")
    regex_score: int = Field(ge=0, le=100, default=0, description="On-device regex rule score (0-100)")
    local_model_score: int = Field(ge=0, le=100, default=0, description="On-device TFLite model score (0-100)")
    confidence: float = Field(ge=0.0, le=1.0, default=0.5, description="Model confidence score")
    category: EmergencyCategory = Field(EmergencyCategory.OTHER, description="On-device categorized emergency")


class DecryptedSOSPayload(BaseModel):
    """
    Decrypted SOS message contents, only visible to origin phone and cloud backend.
    """
    text: str = Field(..., description="Raw distress message text (multilingual)")
    lat: float | None = Field(None, description="Latitude from GPS or last known fix")
    lon: float | None = Field(None, description="Longitude from GPS or last known fix")
    sender_name: str | None = Field(None, description="Optional victim name or contact")
    victim_count: int | None = Field(1, description="Estimated count of people in distress")
    has_medical_need: bool = Field(False, description="Flag for medical triage requirement")
    is_trapped: bool = Field(False, description="Flag indicating physical entrapment")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional client telemetry")


class AIReasoningBreakdown(BaseModel):
    """
    Per-factor transparency breakdown rendered on the incident dispatch UI.
    """
    regex_contribution: float = Field(..., description="Weighted contribution from regex rules")
    local_model_contribution: float = Field(..., description="Weighted contribution from on-device TFLite")
    groq_contribution: float = Field(..., description="Weighted contribution from cloud LLM")
    corroboration_bonus: float = Field(0.0, description="Bonus added from nearby corroborating SOS packets")
    vulnerability_bonus: float = Field(0.0, description="Bonus from identified high-risk victims (infants, elderly)")
    time_decay_factor: float = Field(1.0, description="Multiplier based on elapsed time")
    extracted_entities: list[str] = Field(default_factory=list, description="Extracted disaster entities")
    groq_rationale: str | None = Field(None, description="Human-readable explanation from Groq Llama-3")
    matched_rules: list[str] = Field(default_factory=list, description="List of matched regex rule IDs")


class ScoringResult(BaseModel):
    """
    Unified scoring response returned by scorer.score() to Harshit's backend pipeline.
    """
    severity: SeverityLevel = Field(..., description="Final resolved severity tier (info|warn|critical)")
    priority_score: float = Field(ge=0.0, le=100.0, description="Final normalized priority score (0.0 - 100.0)")
    category: EmergencyCategory = Field(..., description="Resolved emergency category")
    confidence: float = Field(ge=0.0, le=1.0, description="Aggregated confidence")
    reasoning: AIReasoningBreakdown = Field(..., description="Auditable reasoning breakdown")
