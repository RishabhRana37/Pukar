import pytest
import yaml

from services.backend.src.ml.contracts import (
    AIReasoningBreakdown,
    DecryptedSOSPayload,
    EmergencyCategory,
    SeverityLevel,
    SignedSOSHeader,
)
from services.backend.src.ml.priority_engine import PriorityEngine


@pytest.fixture
def priority_engine():
    return PriorityEngine()


@pytest.fixture
def sample_header():
    return SignedSOSHeader(
        severity=SeverityLevel.CRITICAL,
        regex_score=90,
        local_model_score=85,
        confidence=0.9,
        category=EmergencyCategory.RESCUE,
    )


@pytest.fixture
def sample_payload():
    return DecryptedSOSPayload(
        text="Roof collapsed in flood, 4 people trapped under concrete rubble!",
        is_trapped=True,
        has_medical_need=True,
        victim_count=4,
    )


@pytest.fixture
def sample_regex_eval():
    return {
        "score": 90,
        "severity": SeverityLevel.CRITICAL,
        "category": EmergencyCategory.RESCUE,
        "matched_rules": ["crit_trapped_immediate", "crit_flood_level"],
    }


@pytest.fixture
def sample_groq_eval():
    return {
        "severity": SeverityLevel.CRITICAL,
        "urgency_score": 95,
        "category": EmergencyCategory.RESCUE,
        "confidence": 0.95,
        "is_trapped": True,
        "has_medical_need": True,
        "vulnerable_victims": True,
        "entities": ["Roof collapse", "4 victims", "flood"],
        "rationale": "Severe structural collapse with 4 victims trapped and injured.",
        "groq_status": "active",
    }


def test_priority_calculation_auditable_breakdown(
    priority_engine, sample_header, sample_payload, sample_regex_eval, sample_groq_eval
):
    """Verifies normalized 0-100 priority calculation with full per-factor transparency breakdown."""
    result = priority_engine.calculate_priority(
        header=sample_header,
        payload=sample_payload,
        regex_eval=sample_regex_eval,
        groq_eval=sample_groq_eval,
        corroborating_reports_count=3,
        hours_elapsed=0.5,
        location_risk_modifier=5.0,
        escalation_trend=3.0,
    )

    assert result["severity"] == SeverityLevel.CRITICAL
    assert 0 <= result["priority_score"] <= 100
    assert result["priority_score"] >= 80.0
    assert result["needs_human_review"] is False

    reasoning = result["reasoning"]
    assert isinstance(reasoning, AIReasoningBreakdown)
    
    # Audit each individual factor's contribution
    assert reasoning.regex_contribution > 0.0
    assert reasoning.local_model_contribution > 0.0
    assert reasoning.groq_contribution > 0.0
    assert reasoning.corroboration_bonus > 0.0
    assert reasoning.vulnerability_bonus > 0.0
    assert reasoning.location_modifier == 5.0
    assert reasoning.trend_modifier == 3.0
    assert 0.0 < reasoning.time_decay_factor <= 1.0
    assert len(reasoning.matched_rules) == 2
    assert reasoning.groq == "active"
    assert reasoning.per_report_severity == "critical"
    assert isinstance(reasoning.incident_priority, int)
    assert reasoning.needs_human_review is False
    assert "server_regex" in reasoning.source_confidences


def test_confidence_aware_dynamic_weighting(priority_engine):
    """
    Verifies that a high-confidence source dynamically overrides a low-confidence source
    instead of using static constants.
    """
    # Header has very low confidence (e.g. 0.15) and says low score 20
    low_conf_header = SignedSOSHeader(
        severity=SeverityLevel.INFO,
        regex_score=20,
        local_model_score=20,
        confidence=0.15,
        category=EmergencyCategory.OTHER,
    )
    payload = DecryptedSOSPayload(text="Building collapsed, multiple casualties")
    # Server regex matches critical rules with high confidence 0.95 and score 95
    high_conf_regex = {
        "score": 95,
        "category": EmergencyCategory.RESCUE,
        "matched_rules": ["crit_structural_collapse"],
    }
    # Groq active with high urgency 90 and high confidence 0.95
    high_conf_groq = {
        "urgency_score": 90,
        "confidence": 0.95,
        "category": EmergencyCategory.RESCUE,
        "groq_status": "active",
    }

    result = priority_engine.calculate_priority(
        header=low_conf_header,
        payload=payload,
        regex_eval=high_conf_regex,
        groq_eval=high_conf_groq,
    )

    reasoning = result["reasoning"]
    # High-confidence regex and groq should dominate the local low-confidence source
    assert reasoning.regex_contribution > reasoning.local_model_contribution * 3
    assert result["priority_score"] >= 75.0
    assert result["severity"] == SeverityLevel.CRITICAL


def test_disagreement_resolution_safer_side_life_safety_policy(priority_engine):
    """
    When sources conflict beyond the disagreement threshold (e.g. edge model degraded
    reporting 15, but regex detects critical collapse 90):
    - Disagreement must be detected and logged in reasoning.
    - Life-safety policy must bias toward SAFER (higher) severity.
    """
    conflicted_header = SignedSOSHeader(
        severity=SeverityLevel.INFO,
        regex_score=15,
        local_model_score=15,  # Edge model degraded
        confidence=0.75,
        category=EmergencyCategory.OTHER,
    )
    payload = DecryptedSOSPayload(text="Building collapsed, 4 trapped inside")
    critical_regex = {
        "score": 90,
        "category": EmergencyCategory.RESCUE,
        "matched_rules": ["crit_collapse"],
    }
    groq_eval = {
        "urgency_score": 85,
        "confidence": 0.85,
        "category": EmergencyCategory.RESCUE,
        "groq_status": "active",
    }

    result = priority_engine.calculate_priority(
        header=conflicted_header,
        payload=payload,
        regex_eval=critical_regex,
        groq_eval=groq_eval,
    )

    reasoning = result["reasoning"]
    assert reasoning.disagreement_detected is True
    assert reasoning.disagreement_reason is not None
    assert "SAFER_SIDE_ESCALATION" in str(reasoning.disagreement_policy_applied)
    # Life-safety policy guarantees priority is elevated to at least the critical anchor
    assert result["priority_score"] >= 75.0
    assert result["severity"] == SeverityLevel.CRITICAL


def test_abstention_low_aggregate_confidence_flags_human_review(priority_engine):
    """
    When aggregate confidence drops below the configured safety threshold (0.65),
    needs_human_review must be set to True so command centers surface it immediately.
    """
    low_conf_header = SignedSOSHeader(
        severity=SeverityLevel.WARN,
        regex_score=40,
        local_model_score=40,
        confidence=0.30,  # Very low edge confidence
        category=EmergencyCategory.OTHER,
    )
    payload = DecryptedSOSPayload(text="Vague noise heard outside")
    no_match_regex = {"score": 30, "category": EmergencyCategory.OTHER, "matched_rules": []}
    # Groq unavailable / low confidence
    groq_eval = {"available": False, "groq": "unavailable — rules-only"}

    result = priority_engine.calculate_priority(
        header=low_conf_header,
        payload=payload,
        regex_eval=no_match_regex,
        groq_eval=groq_eval,
    )

    assert result["needs_human_review"] is True
    reasoning = result["reasoning"]
    assert reasoning.needs_human_review is True
    assert reasoning.abstention_reason is not None
    assert any("human review" in b.lower() for b in reasoning.explanation_bullets)


def test_agreeing_sources_confident_priority_no_human_review(priority_engine, sample_header, sample_payload, sample_regex_eval, sample_groq_eval):
    """
    Agreeing high-confidence sources result in confident priority and needs_human_review=False.
    """
    result = priority_engine.calculate_priority(
        header=sample_header,
        payload=sample_payload,
        regex_eval=sample_regex_eval,
        groq_eval=sample_groq_eval,
    )

    assert result["needs_human_review"] is False
    assert result["confidence"] >= 0.85
    assert result["severity"] == SeverityLevel.CRITICAL


def test_anti_inflation_corroboration_saturation(
    priority_engine, sample_header, sample_payload, sample_regex_eval, sample_groq_eval
):
    """
    CRITICAL: Verifies that duplicate/multiple reports do NOT linearly inflate priority beyond
    the configured hard saturation cap (max_corroboration_bonus).
    """
    max_cap = priority_engine.modifiers.get("corroboration", {}).get("max_corroboration_bonus", 15.0)

    # 3 reports vs 50 duplicate reports
    res_small = priority_engine.calculate_priority(
        header=sample_header,
        payload=sample_payload,
        regex_eval=sample_regex_eval,
        groq_eval=sample_groq_eval,
        corroborating_reports_count=3,
    )
    res_spam = priority_engine.calculate_priority(
        header=sample_header,
        payload=sample_payload,
        regex_eval=sample_regex_eval,
        groq_eval=sample_groq_eval,
        corroborating_reports_count=50,  # Flooding/duplicate attack
    )

    # Corroboration bonus must NOT exceed max_cap
    assert res_spam["reasoning"].corroboration_bonus == max_cap
    assert res_spam["reasoning"].corroboration_bonus >= res_small["reasoning"].corroboration_bonus
    assert res_spam["priority_score"] <= 100.0


def test_per_report_severity_distinct_from_incident_priority(priority_engine):
    """
    Verifies that per-report severity (e.g. INFO status report) remains distinct from
    incident priority (e.g. elevated by spatial risk and corroborating cluster context).
    """
    info_header = SignedSOSHeader(
        severity=SeverityLevel.INFO,
        regex_score=15,
        local_model_score=15,
        confidence=0.9,
        category=EmergencyCategory.OTHER,
    )
    info_payload = DecryptedSOSPayload(text="We reached high ground, currently safe.")
    info_regex = {"score": 15, "severity": SeverityLevel.INFO, "category": EmergencyCategory.OTHER, "matched_rules": []}
    info_groq = {"urgency_score": 20, "confidence": 0.9, "category": EmergencyCategory.OTHER, "rationale": "Safe checkin"}

    result = priority_engine.calculate_priority(
        header=info_header,
        payload=info_payload,
        regex_eval=info_regex,
        groq_eval=info_groq,
        corroborating_reports_count=2,
        location_risk_modifier=4.0,
    )

    reasoning = result["reasoning"]
    # Per-report severity is INFO
    assert reasoning.per_report_severity == "info"
    # Standalone incident priority is calibrated independently
    assert reasoning.incident_priority < 40


def test_priority_yaml_config_change_visibly_modifies_output(tmp_path):
    """
    Verifies that weights come strictly from configuration, and modifying priority.yaml
    visibly and deterministically alters the fusion output.
    """
    config_1 = {
        "weights": {"w_severity": 0.10, "w_regex": 0.80, "w_local_model": 0.05, "w_groq": 0.05},
        "thresholds": {"critical": 75.0, "medium": 35.0, "low": 0.0},
        "confidence_fusion": {"enabled": False},
        "disagreement": {"safe_side_bias_enabled": False},
        "modifiers": {"corroboration": {"bonus_per_report": 0.0, "max_corroboration_bonus": 0.0}},
    }
    config_2 = {
        "weights": {"w_severity": 0.80, "w_regex": 0.10, "w_local_model": 0.05, "w_groq": 0.05},
        "thresholds": {"critical": 75.0, "medium": 35.0, "low": 0.0},
        "confidence_fusion": {"enabled": False},
        "disagreement": {"safe_side_bias_enabled": False},
        "modifiers": {"corroboration": {"bonus_per_report": 0.0, "max_corroboration_bonus": 0.0}},
    }

    file1 = tmp_path / "priority1.yaml"
    file2 = tmp_path / "priority2.yaml"
    file1.write_text(yaml.dump(config_1))
    file2.write_text(yaml.dump(config_2))

    engine_regex_heavy = PriorityEngine(config_path=str(file1))
    engine_severity_heavy = PriorityEngine(config_path=str(file2))

    header = SignedSOSHeader(
        severity=SeverityLevel.INFO,  # 20.0
        regex_score=100,              # 100.0
        local_model_score=50,
        category=EmergencyCategory.OTHER,
    )
    payload = DecryptedSOSPayload(text="Test message")
    regex_eval = {"score": 100, "category": EmergencyCategory.OTHER, "matched_rules": []}
    groq_eval = {"urgency_score": 50, "category": EmergencyCategory.OTHER}

    res1 = engine_regex_heavy.calculate_priority(header=header, payload=payload, regex_eval=regex_eval, groq_eval=groq_eval)
    res2 = engine_severity_heavy.calculate_priority(header=header, payload=payload, regex_eval=regex_eval, groq_eval=groq_eval)

    # Engine 1 weights regex (100) heavily -> much higher score
    # Engine 2 weights severity (20) heavily -> much lower score
    assert res1["priority_score"] > res2["priority_score"] + 40.0
    assert res1["reasoning"].regex_contribution > res2["reasoning"].regex_contribution
