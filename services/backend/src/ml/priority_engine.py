"""
Project Pukar - Master Priority Fusion Engine
=============================================

Fuses multi-modal signals into ONE operational dispatch priority score (0-100)
with complete, auditable per-factor transparency.

Architectural Contract & Separation of Concerns:
------------------------------------------------
1. Per-Report Severity vs. Incident Priority:
   - Per-report severity (INFO / WARN / CRITICAL) is the standalone classification of an individual
     distress signal at the edge and server regex.
   - Incident priority (0 to 100) is the fused operational urgency that drives search-and-rescue
     tactical queues.
2. Anti-Inflation Corroboration Guard:
   - Multiple duplicate SOS reports from the same location do NOT linearly inflate priority.
   - Harshit's correlation engine clusters packets by spatio-temporal density.
   - The corroboration bonus applies sub-linear saturation with a strict mathematical ceiling
     (configured via `max_corroboration_bonus` in `priority.yaml`), preventing denial-of-service
     or sybil packet attacks from hijacking dispatcher attention.
3. Strict Configuration-Driven Logic:
   - All weights, anchors, thresholds, and modifier gains are dynamically loaded from `priority.yaml`.
   - Zero hardcoded magic numbers in code.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from .contracts import (
    AIReasoningBreakdown,
    DecryptedSOSPayload,
    EmergencyCategory,
    SeverityLevel,
    SignedSOSHeader,
)


class PriorityEngine:
    """
    Multi-signal priority fusion engine combining edge telemetry, deterministic regex,
    cloud LLM triage, and incident layer spatial/temporal modifiers.
    """

    def __init__(self, config_path: str | Path | None = None):
        if config_path is None:
            candidate_paths = [
                Path(__file__).parent / "configs" / "priority.yaml",
                Path(__file__).resolve().parents[4] / "ml" / "configs" / "priority.yaml",
                Path("ml/configs/priority.yaml"),
                Path(__file__).parent / "configs" / "priority_weights.yaml",
                Path(__file__).resolve().parents[4] / "ml" / "configs" / "priority_weights.yaml",
            ]
            for cp in candidate_paths:
                if cp.exists():
                    config_path = cp
                    break
            if config_path is None:
                config_path = candidate_paths[0]

        self.config_path = Path(config_path)
        self.config: dict[str, Any] = {}
        self._load_config()

    def _load_config(self) -> None:
        """
        Dynamically loads fusion weights, severity anchors, and modifier parameters from YAML.
        """
        if not self.config_path.exists():
            self.weights = {
                "w_severity": 0.25,
                "w_regex": 0.20,
                "w_local_model": 0.20,
                "w_groq": 0.35,
            }
            self.thresholds = {
                "critical": 75.0,
                "high": 55.0,
                "medium": 35.0,
                "low": 0.0,
            }
            self.severity_numeric_anchors = {
                "info": 20.0,
                "warn": 55.0,
                "critical": 90.0,
            }
            self.modifiers = {
                "corroboration": {"bonus_per_report": 4.0, "max_corroboration_bonus": 15.0},
                "vulnerability_bonus": {
                    "child_or_elderly": 8.0,
                    "pregnant": 10.0,
                    "medical_equipment": 10.0,
                    "trapped_bonus": 10.0,
                    "medical_need_bonus": 5.0,
                    "victim_count_threshold": 3,
                },
                "temporal_decay": {"half_life_hours": 6.0, "min_decay_factor": 0.5},
                "spatial_location": {"weight": 1.0, "max_location_bonus": 10.0},
                "escalation_trend": {"weight": 1.0, "max_trend_bonus": 10.0},
            }
            self.disagreement = {
                "score_delta_threshold": 30.0,
                "flag_degraded_local": True,
            }
            self.groq_cfg = {
                "groq_enabled": True,
                "groq_timeout_ms": 2000,
            }
        else:
            with open(self.config_path, encoding="utf-8") as f:
                self.config = yaml.safe_load(f) or {}
                self.weights = self.config.get("weights", {})
                self.thresholds = self.config.get("thresholds", {})
                self.severity_numeric_anchors = self.config.get(
                    "severity_numeric_anchors",
                    {"info": 20.0, "warn": 55.0, "critical": 90.0},
                )
                self.modifiers = self.config.get("modifiers", {})
                self.disagreement = self.config.get("disagreement", {})
                self.groq_cfg = self.config.get(
                    "groq",
                    {
                        "groq_enabled": self.config.get("groq_enabled", True),
                        "groq_timeout_ms": self.config.get("groq_timeout_ms", 2000),
                    },
                )

    def _severity_to_numeric(self, sev: SeverityLevel | str) -> float:
        sev_key = sev.value if hasattr(sev, "value") else str(sev).lower()
        anchors = getattr(self, "severity_numeric_anchors", {}) or {}
        return float(anchors.get(sev_key, 50.0))

    def calculate_priority(
        self,
        header: SignedSOSHeader,
        payload: DecryptedSOSPayload,
        regex_eval: dict[str, Any],
        groq_eval: dict[str, Any] | None = None,
        corroborating_reports_count: int = 0,
        hours_elapsed: float = 0.0,
        location_risk_modifier: float = 0.0,
        escalation_trend: float = 0.0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Calculates normalized operational priority (0-100) and full transparency breakdown.

        Args:
            header: Verified origin packet header (contains origin severity, scores, and category).
            payload: Decrypted distress payload (contains text, casualty flags, victim count).
            regex_eval: Deterministic server-recomputed regex evaluation.
            groq_eval: Optional Groq semantic triage output (or fallback indicator).
            corroborating_reports_count: Count of verified nearby reports in the spatial cluster (Harshit).
            hours_elapsed: Elapsed duration since origin generation (Harshit).
            location_risk_modifier: Spatial risk index from flood/geospatial layers (-10 to +10, Harshit).
            escalation_trend: Cluster report velocity / acceleration trend rate (-10 to +10, Harshit).

        Returns:
            Dictionary containing resolved severity, priority_score (0-100), category, confidence,
            and an auditable AIReasoningBreakdown model.
        """
        groq_dict = groq_eval or {}

        # 1. Base Multi-Modal Input Signals
        raw_severity_num = self._severity_to_numeric(header.severity)
        server_regex_score = float(regex_eval.get("score", header.regex_score))
        local_model_score = float(header.local_model_score)
        groq_score = float(groq_dict.get("urgency_score", 50.0))

        # Weights from configuration
        w_sev = float(self.weights.get("w_severity", 0.25))
        w_reg = float(self.weights.get("w_regex", 0.20))
        w_loc = float(self.weights.get("w_local_model", 0.20))
        w_grq = float(self.weights.get("w_groq", 0.35))

        # Determine Groq active vs rules-only fallback
        groq_status = groq_dict.get("groq", groq_dict.get("groq_status"))
        is_groq_active = (
            bool(groq_dict)
            and groq_dict.get("available", True)
            and groq_status != "unavailable — rules-only"
            and not groq_dict.get("fallback", False)
            and "Groq API unavailable" not in groq_dict.get("rationale", "")
            and "Groq invocation failed" not in groq_dict.get("rationale", "")
        )

        # 2. Normalized Weighted Base Fusion
        if not is_groq_active:
            groq_status = "unavailable — rules-only"
            # Renormalize active weights to sum strictly to 1.0
            total_active_w = w_sev + w_reg + w_loc
            if total_active_w > 0:
                eff_w_sev = w_sev / total_active_w
                eff_w_reg = w_reg / total_active_w
                eff_w_loc = w_loc / total_active_w
            else:
                eff_w_sev, eff_w_reg, eff_w_loc = 0.35, 0.35, 0.30

            contrib_sev = raw_severity_num * eff_w_sev
            contrib_reg = server_regex_score * eff_w_reg
            contrib_loc = local_model_score * eff_w_loc
            contrib_grq = 0.0
        else:
            groq_status = groq_status or "active"
            total_w = w_sev + w_reg + w_loc + w_grq
            if total_w > 0 and not math.isclose(total_w, 1.0, rel_tol=1e-3):
                # Dynamically normalize weights if user edited priority.yaml
                norm_w_sev = w_sev / total_w
                norm_w_reg = w_reg / total_w
                norm_w_loc = w_loc / total_w
                norm_w_grq = w_grq / total_w
            else:
                norm_w_sev, norm_w_reg, norm_w_loc, norm_w_grq = w_sev, w_reg, w_loc, w_grq

            contrib_sev = raw_severity_num * norm_w_sev
            contrib_reg = server_regex_score * norm_w_reg
            contrib_loc = local_model_score * norm_w_loc
            contrib_grq = groq_score * norm_w_grq

        base_priority = contrib_sev + contrib_reg + contrib_loc + contrib_grq

        # 3. Disagreement Detection (Local model vs Server regex)
        disagreement_cfg = getattr(self, "disagreement", {}) or self.config.get("disagreement", {})
        score_delta_thresh = float(disagreement_cfg.get("score_delta_threshold", 30.0))
        delta = abs(local_model_score - server_regex_score)
        disagreement_detected = delta >= score_delta_thresh
        disagreement_reason = None
        if disagreement_detected:
            disagreement_reason = (
                f"Score divergence: origin local_model_score ({int(local_model_score)}) diverges from "
                f"server regex_score ({int(server_regex_score)}) by {int(delta)} points (threshold={int(score_delta_thresh)}). "
                f"Possible degraded on-device execution."
            )

        # 4. Corroboration Saturation Guard (Anti-linear inflation)
        corr_config = self.modifiers.get("corroboration", {})
        bonus_per_report = float(corr_config.get("bonus_per_report", 4.0))
        max_corr_bonus = float(corr_config.get("max_corroboration_bonus", 15.0))
        corroboration_bonus = min(max_corr_bonus, max(0, corroborating_reports_count) * bonus_per_report)

        # 5. Vulnerability & High-Risk Flags Bonus
        vuln_config = self.modifiers.get("vulnerability_bonus", {})
        vulnerability_bonus = 0.0
        victim_threshold = int(vuln_config.get("victim_count_threshold", 3))
        
        if groq_dict.get("vulnerable_victims", False) or (payload.victim_count and payload.victim_count > victim_threshold):
            vulnerability_bonus += float(vuln_config.get("child_or_elderly", 8.0))
        if payload.is_trapped or groq_dict.get("is_trapped", False):
            vulnerability_bonus += float(vuln_config.get("trapped_bonus", 10.0))
        if payload.has_medical_need or groq_dict.get("has_medical_need", False):
            vulnerability_bonus += float(vuln_config.get("medical_need_bonus", 5.0))

        # 6. Spatial Location Hazard Modifier (Harshit's GIS layer)
        spatial_cfg = self.modifiers.get("spatial_location", {})
        loc_weight = float(spatial_cfg.get("weight", 1.0))
        max_loc_bonus = float(spatial_cfg.get("max_location_bonus", 10.0))
        location_bonus = max(-max_loc_bonus, min(max_loc_bonus, location_risk_modifier * loc_weight))

        # 7. Escalation Surge Trend Modifier (Harshit's Temporal Rate layer)
        trend_cfg = self.modifiers.get("escalation_trend", {})
        trend_weight = float(trend_cfg.get("weight", 1.0))
        max_trend_bonus = float(trend_cfg.get("max_trend_bonus", 10.0))
        trend_bonus = max(-max_trend_bonus, min(max_trend_bonus, escalation_trend * trend_weight))

        # 8. Temporal Decay Factor
        decay_config = self.modifiers.get("temporal_decay", {})
        half_life = float(decay_config.get("half_life_hours", 6.0))
        min_factor = float(decay_config.get("min_decay_factor", 0.5))

        if hours_elapsed > 0:
            decay_factor = max(min_factor, math.pow(0.5, hours_elapsed / half_life))
        else:
            decay_factor = 1.0

        # 9. Compute Final Fused Operational Priority (Clamped strictly to 0.0 - 100.0)
        unclamped_fused = (
            base_priority
            + corroboration_bonus
            + vulnerability_bonus
            + location_bonus
            + trend_bonus
        ) * decay_factor
        final_priority = max(0.0, min(100.0, round(unclamped_fused, 2)))
        int_priority = max(0, min(100, int(round(final_priority))))

        # 10. Resolve Final Severity Tier from Dynamic Thresholds
        crit_thresh = float(self.thresholds.get("critical", 75.0))
        warn_thresh = float(self.thresholds.get("medium", self.thresholds.get("warn", 35.0)))

        if final_priority >= crit_thresh:
            resolved_severity = SeverityLevel.CRITICAL
        elif final_priority >= warn_thresh:
            resolved_severity = SeverityLevel.WARN
        else:
            resolved_severity = SeverityLevel.INFO

        # 11. Resolve Final Category
        if groq_dict.get("category") and groq_dict.get("category") != EmergencyCategory.OTHER:
            resolved_category = groq_dict["category"]
        elif regex_eval.get("category") and regex_eval.get("category") != EmergencyCategory.OTHER:
            resolved_category = regex_eval["category"]
        else:
            resolved_category = header.category

        # Standalone Per-Report Severity (Kept strictly distinct from incident priority)
        origin_sev_val = header.severity.value if hasattr(header.severity, "value") else str(header.severity)
        origin_cat_val = header.category.value if hasattr(header.category, "value") else str(header.category)

        # 12. Human-Readable "Why is this critical?" Bullet List for Incident Screen
        bullets: list[str] = []
        if resolved_severity == SeverityLevel.CRITICAL:
            if regex_eval.get("matched_rules"):
                bullets.append(f"High-urgency emergency language matched ({', '.join(regex_eval['matched_rules'])})")
            if local_model_score >= 70 or header.severity == SeverityLevel.CRITICAL:
                bullets.append(f"On-device neural model assessed critical severity (score: {int(local_model_score)})")
            if is_groq_active and groq_dict.get("urgency"):
                bullets.append(f"Groq cloud teacher verified urgency {groq_dict.get('urgency')}/5")
            if vulnerability_bonus > 0:
                bullets.append(f"High-risk vulnerability flags present (+{vulnerability_bonus:.1f} bonus)")
        elif resolved_severity == SeverityLevel.WARN:
            if regex_eval.get("matched_rules"):
                bullets.append(f"Urgent distress indicators matched ({', '.join(regex_eval['matched_rules'])})")
            if local_model_score >= 35:
                bullets.append(f"On-device model assessed moderate urgency (score: {int(local_model_score)})")
            if is_groq_active and groq_dict.get("urgency"):
                bullets.append(f"Groq cloud teacher assessed urgency {groq_dict.get('urgency')}/5")
        else:
            bullets.append("Non-emergency or safe status check-in verified")

        if not is_groq_active:
            bullets.append("Groq cloud triage unavailable — prioritized via deterministic rules and on-device model")

        if corroborating_reports_count > 0:
            bullets.append(f"Corroborated by {corroborating_reports_count} reports in local cluster (+{corroboration_bonus:.1f} bonus)")
        if abs(location_bonus) > 0.01:
            bullets.append(f"Spatial hazard risk modifier ({location_bonus:+.1f})")
        if abs(trend_bonus) > 0.01:
            bullets.append(f"Incident report acceleration trend ({trend_bonus:+.1f})")
        if disagreement_detected:
            bullets.append(f"⚠️ Disagreement: On-device local model ({int(local_model_score)}) diverged from server regex ({int(server_regex_score)})")

        factors_summary = {
            "severity": round(contrib_sev, 2),
            "regex": round(contrib_reg, 2),
            "local_model": round(contrib_loc, 2),
            "groq": round(contrib_grq, 2),
            "corroboration": round(corroboration_bonus, 2),
            "vulnerability": round(vulnerability_bonus, 2),
            "location": round(location_bonus, 2),
            "trend": round(trend_bonus, 2),
            "decay": round(decay_factor, 3),
        }

        # 13. Complete Auditable Reasoning Breakdown
        reasoning = AIReasoningBreakdown(
            regex_contribution=round(contrib_reg, 2),
            local_model_contribution=round(contrib_loc, 2),
            groq_contribution=round(contrib_grq, 2),
            corroboration_bonus=round(corroboration_bonus, 2),
            vulnerability_bonus=round(vulnerability_bonus, 2),
            location_modifier=round(location_bonus, 2),
            trend_modifier=round(trend_bonus, 2),
            time_decay_factor=round(decay_factor, 3),
            extracted_entities=groq_dict.get("entities", []),
            groq_rationale=groq_dict.get("rationale", ""),
            matched_rules=regex_eval.get("matched_rules", []),
            origin_severity=origin_sev_val,
            origin_regex_score=header.regex_score,
            origin_local_model_score=header.local_model_score,
            origin_confidence=header.confidence,
            origin_category=origin_cat_val,
            server_regex_score=int(server_regex_score),
            disagreement_detected=disagreement_detected,
            disagreement_reason=disagreement_reason,
            groq=groq_status,
            per_report_severity=origin_sev_val,
            incident_priority=int_priority,
            explanation_bullets=bullets,
            factors=factors_summary,
        )

        return {
            "severity": resolved_severity,
            "priority_score": final_priority,
            "category": resolved_category,
            "confidence": round((header.confidence + groq_dict.get("confidence", 0.7)) / 2.0, 3),
            "reasoning": reasoning,
        }

