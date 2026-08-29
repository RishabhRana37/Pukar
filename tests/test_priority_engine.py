import pytest

from services.backend.src.ml.contracts import (
    DecryptedSOSPayload,
    EmergencyCategory,
    SeverityLevel,
    SignedSOSHeader,
)
from services.backend.src.ml.priority_engine import PriorityEngine


@pytest.fixture
def priority_engine():
    return PriorityEngine()


def test_priority_calculation_auditable_breakdown(priority_engine):
    header = SignedSOSHeader(
        severity=SeverityLevel.CRITICAL,
        regex_score=90,
        local_model_score=85,
        confidence=0.9,
        category=EmergencyCategory.RESCUE,
    )
    payload = DecryptedSOSPayload(
        text="Roof collapsed, people trapped inside!",
        is_trapped=True,
        victim_count=4,
    )
    regex_eval = {
        "score": 90,
        "severity": SeverityLevel.CRITICAL,
        "category": EmergencyCategory.RESCUE,
        "matched_rules": ["crit_trapped_immediate"],
    }
    groq_eval = {
        "severity": SeverityLevel.CRITICAL,
        "urgency_score": 95,
        "category": EmergencyCategory.RESCUE,
        "confidence": 0.95,
        "is_trapped": True,
        "has_medical_need": False,
        "vulnerable_victims": True,
        "entities": ["Roof collapse", "4 victims"],
        "rationale": "High risk of life threat due to entrapment",
    }

    result = priority_engine.calculate_priority(
        header=header,
        payload=payload,
        regex_eval=regex_eval,
        groq_eval=groq_eval,
        corroborating_reports_count=3,
        hours_elapsed=0.5,
    )

    assert result["severity"] == SeverityLevel.CRITICAL
    assert result["priority_score"] >= 80.0
    reasoning = result["reasoning"]
    assert reasoning.corroboration_bonus > 0.0
    assert reasoning.vulnerability_bonus > 0.0
    assert len(reasoning.matched_rules) > 0
