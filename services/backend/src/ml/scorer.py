"""
Project Pukar - Master Scorer Interface & Ingestion Public Seam
==============================================================

Overview:
---------
Defines the primary public entry point `score(packet, decrypted_text)` invoked by Harshit's
backend ingestion pipeline immediately after verifying cryptographic packet signatures and
decrypting the distress message payload.

Architectural Contract & Trust Boundary:
----------------------------------------
1. Input Contract:
   - `packet`: Dict containing the signed immutable packet header (or SignedSOSHeader model).
     Contains on-device assessed signals: severity, regex_score, local_model_score, confidence,
     category, and language.
   - `decrypted_text`: Raw decrypted distress message string (or DecryptedSOSPayload model/dict).
2. Trusted-but-Reverified:
   - On-device telemetry in the packet header is trusted as the initial edge assessment, but
     immediately reverified server-side against deterministic regex rules and cloud Groq LLM triage.
3. Graceful Degradation SLA:
   - External dependencies (Groq cloud API, network timeouts, unparseable telemetry) NEVER raise
     exceptions into Harshit's ingestion pipeline. Any failure degrades smoothly to deterministic
     rule-based scoring.
4. Output Contract:
   - Returns a strictly-typed Pydantic `ScoreResult` containing:
     * severity: Severity enum ('info', 'warn', 'critical')
     * priority: int (0 to 100 calibrated dispatch priority)
     * category: Category enum ('rescue', 'medical', 'fire', 'shelter', 'other')
     * confidence: float (0.0 to 1.0)
     * reasoning: dict containing auditable multi-factor transparency breakdown
"""

from __future__ import annotations

import logging
from typing import Any

from .contracts import (
    Category,
    DecryptedSOSPayload,
    ScoreResult,
    Severity,
    SignedSOSHeader,
)
from .groq_client import GroqClient
from .priority_engine import PriorityEngine
from .regex_engine import RegexEngine

logger = logging.getLogger("pukar.scorer")


class Scorer:
    """
    Master triage scoring orchestrator fusing deterministic regex rules,
    on-device edge telemetry, and cloud Groq semantic intelligence.
    """

    def __init__(
        self,
        regex_engine: RegexEngine | None = None,
        groq_client: GroqClient | None = None,
        priority_engine: PriorityEngine | None = None,
    ):
        self.regex_engine = regex_engine or RegexEngine()
        self.groq_client = groq_client or GroqClient()
        self.priority_engine = priority_engine or PriorityEngine()

    def score(
        self,
        packet: dict[str, Any] | SignedSOSHeader,
        decrypted_text: str | dict[str, Any] | DecryptedSOSPayload,
        corroborating_reports_count: int = 0,
        hours_elapsed: float = 0.0,
        location_risk_modifier: float = 0.0,
        escalation_trend: float = 0.0,
        **kwargs: Any,
    ) -> ScoreResult:
        """
        Public triage scoring interface called by backend ingestion after signature verification.

        Args:
            packet: Signed immutable packet header from origin phone (dict or SignedSOSHeader).
            decrypted_text: Decrypted distress text string or DecryptedSOSPayload object.
            corroborating_reports_count: Number of nearby reports in the same geographical cluster.
            hours_elapsed: Time elapsed in hours since message generation at origin.
            location_risk_modifier: Spatial risk index from flood/geospatial layers (-10 to +10).
            escalation_trend: Cluster report velocity / acceleration trend rate (-10 to +10).

        Returns:
            ScoreResult with resolved severity, integer priority (0-100), category, confidence,
            and auditable multi-factor reasoning dictionary.
        """
        try:
            # 1. Parse & Normalize Header Input
            if isinstance(packet, SignedSOSHeader):
                header = packet
            elif isinstance(packet, dict):
                # Extract known header fields with safe defaults
                header = SignedSOSHeader(
                    packet_id=packet.get("packet_id"),
                    device_id=packet.get("device_id"),
                    timestamp=packet.get("timestamp"),
                    hop_count=packet.get("hop_count", 0),
                    severity=packet.get("severity", Severity.WARN),
                    regex_score=int(packet.get("regex_score", 0)),
                    local_model_score=int(packet.get("local_model_score", 0)),
                    confidence=float(packet.get("confidence", 0.5)),
                    category=packet.get("category", Category.OTHER),
                    language=packet.get("language", "en"),
                )
            else:
                header = SignedSOSHeader(severity=Severity.WARN, category=Category.OTHER)

            # 2. Parse & Normalize Payload Input
            if isinstance(decrypted_text, DecryptedSOSPayload):
                payload = decrypted_text
                raw_text = payload.text
            elif isinstance(decrypted_text, dict):
                raw_text = str(decrypted_text.get("text", "")).strip()
                payload = DecryptedSOSPayload(
                    text=raw_text,
                    lat=decrypted_text.get("lat"),
                    lon=decrypted_text.get("lon"),
                    sender_name=decrypted_text.get("sender_name"),
                    victim_count=decrypted_text.get("victim_count", 1),
                    has_medical_need=bool(decrypted_text.get("has_medical_need", False)),
                    is_trapped=bool(decrypted_text.get("is_trapped", False)),
                    metadata=decrypted_text.get("metadata", {}),
                )
            else:
                raw_text = str(decrypted_text).strip()
                payload = DecryptedSOSPayload(text=raw_text)

            # 3. Server-side Re-verification: Evaluate deterministic regex rules
            regex_eval = self.regex_engine.evaluate(raw_text)

            # 4. Semantic Cloud Triage: Evaluate Groq LLM with resilience and graceful degradation
            groq_cfg = self.priority_engine.config.get("groq", {}) if hasattr(self.priority_engine, "config") else {}
            groq_enabled = groq_cfg.get(
                "groq_enabled",
                self.priority_engine.config.get("groq_enabled", True) if hasattr(self.priority_engine, "config") else True
            )
            groq_timeout_ms = groq_cfg.get(
                "groq_timeout_ms",
                self.priority_engine.config.get("groq_timeout_ms", 2000) if hasattr(self.priority_engine, "config") else 2000
            )

            groq_eval: dict[str, Any] = {}
            if not groq_enabled:
                logger.info("Groq semantic triage is disabled by configuration (running in rules-only mode)")
                groq_eval = {
                    "available": False,
                    "groq": "unavailable — rules-only",
                    "groq_status": "unavailable — rules-only",
                    "rationale": "Groq disabled via configuration — fallback to deterministic rule scoring",
                }
            else:
                try:
                    if self.groq_client is not None:
                        if hasattr(self.groq_client, "timeout"):
                            self.groq_client.timeout = float(groq_timeout_ms) / 1000.0
                        raw_groq = self.groq_client.analyze_message(raw_text)
                        if (
                            raw_groq
                            and not str(raw_groq.get("rationale", "")).startswith("Groq API unavailable")
                            and not str(raw_groq.get("rationale", "")).startswith("Groq invocation failed")
                        ):
                            groq_eval = raw_groq
                            groq_eval["groq"] = "active"
                            groq_eval["groq_status"] = "active"
                        else:
                            groq_eval = {
                                "available": False,
                                "groq": "unavailable — rules-only",
                                "groq_status": "unavailable — rules-only",
                                "rationale": raw_groq.get("rationale") if raw_groq else "Groq unavailable — rules-only",
                            }
                except Exception as e:
                    logger.warning("Groq semantic triage encountered error (degrading gracefully to rules-only): %s", e)
                    groq_eval = {
                        "available": False,
                        "groq": "unavailable — rules-only",
                        "groq_status": "unavailable — rules-only",
                        "rationale": f"Groq failure ({e!s}) — rules-only",
                    }

            # 5. Multi-Signal Priority Fusion (Renormalizes to rules + local_model if Groq unavailable)
            fusion = self.priority_engine.calculate_priority(
                header=header,
                payload=payload,
                regex_eval=regex_eval,
                groq_eval=groq_eval,
                corroborating_reports_count=corroborating_reports_count,
                hours_elapsed=hours_elapsed,
                location_risk_modifier=location_risk_modifier,
                escalation_trend=escalation_trend,
                **kwargs,
            )


            # 6. Format Reasoning Breakdown
            reasoning_data = fusion.get("reasoning")
            if hasattr(reasoning_data, "model_dump"):
                reasoning_dict = reasoning_data.model_dump()
            elif isinstance(reasoning_data, dict):
                reasoning_dict = reasoning_data
            else:
                reasoning_dict = {
                    "regex_score": regex_eval.get("score", 0),
                    "matched_rules": regex_eval.get("matched_rules", []),
                    "groq_rationale": groq_eval.get("rationale", ""),
                    "groq": groq_eval.get("groq", "unavailable — rules-only"),
                }

            if not reasoning_dict.get("groq"):
                reasoning_dict["groq"] = groq_eval.get("groq", "unavailable — rules-only")

            # 7. Convert Priority to Integer (0-100)
            raw_priority = fusion.get("priority_score", 50.0)
            int_priority = max(0, min(100, int(round(float(raw_priority)))))


            return ScoreResult(
                severity=fusion["severity"],
                priority=int_priority,
                category=fusion["category"],
                confidence=round(float(fusion.get("confidence", 0.5)), 4),
                reasoning=reasoning_dict,
            )

        except Exception as e:
            # Fallback Safety Net: Ensure Harshit's pipeline is NEVER disrupted by unhandled exceptions
            logger.error("Unexpected error in scorer triage pipeline (applying safe fallback): %s", e, exc_info=True)
            fallback_regex = self.regex_engine.evaluate(str(decrypted_text)) if self.regex_engine else {"score": 50, "category": Category.OTHER, "matched_rules": []}
            fallback_score = int(fallback_regex.get("score", 50))
            fallback_sev = Severity.CRITICAL if fallback_score >= 75 else (Severity.WARN if fallback_score >= 35 else Severity.INFO)

            header_obj = locals().get("header")
            fallback_bullets = [
                f"Emergency triage calculated via safe fallback mode (error: {e!s})",
                f"Server deterministic regex score: {fallback_score}",
            ]
            return ScoreResult(
                severity=fallback_sev,
                priority=fallback_score,
                category=fallback_regex.get("category", Category.OTHER),
                confidence=0.5,
                reasoning={
                    "fallback_mode": True,
                    "error": str(e),
                    "matched_rules": fallback_regex.get("matched_rules", []),
                    "origin_severity": str(header_obj.severity) if header_obj else None,
                    "origin_regex_score": header_obj.regex_score if header_obj else None,
                    "origin_local_model_score": header_obj.local_model_score if header_obj else None,
                    "origin_confidence": header_obj.confidence if header_obj else None,
                    "origin_category": str(header_obj.category) if header_obj else None,
                    "server_regex_score": fallback_score,
                    "disagreement_detected": False,
                    "disagreement_reason": None,
                    "groq": "unavailable — rules-only",
                    "explanation_bullets": fallback_bullets,
                    "factors": {
                        "severity": 0.0,
                        "regex": float(fallback_score),
                        "local_model": 0.0,
                        "groq": 0.0,
                        "corroboration": 0.0,
                        "vulnerability": 0.0,
                        "location": 0.0,
                        "trend": 0.0,
                        "decay": 1.0,
                    },
                },
            )





# Global default instance
_default_scorer = Scorer()


def score(
    packet: dict[str, Any] | SignedSOSHeader,
    decrypted_text: str | dict[str, Any] | DecryptedSOSPayload,
    **kwargs: Any,
) -> ScoreResult:
    """
    Public seam entry point called by Harshit's ingestion pipeline.

    Example:
        >>> result = score(
        ...     packet={"severity": "critical", "regex_score": 90, "local_model_score": 85},
        ...     decrypted_text="Trapped in basement rising flood water please rescue!"
        ... )
        >>> print(result.severity, result.priority, result.category)
        Severity.CRITICAL, 88, Category.RESCUE
    """
    return _default_scorer.score(packet, decrypted_text, **kwargs)
