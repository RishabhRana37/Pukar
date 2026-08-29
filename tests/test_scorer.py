from services.backend.src.ml.contracts import (
    SeverityLevel,
)
from services.backend.src.ml.scorer import score


def test_scorer_end_to_end_graceful():
    packet = {
        "severity": "critical",
        "regex_score": 95,
        "local_model_score": 90,
        "confidence": 0.88,
        "category": "rescue",
    }
    payload = {
        "text": "3 log fase hain munder par, flood badh raha hai jaldi aao",
        "victim_count": 3,
        "is_trapped": True,
    }

    res = score(packet, payload)
    assert res.severity == SeverityLevel.CRITICAL
    assert res.priority_score > 70.0
    assert res.reasoning is not None
    assert res.reasoning.regex_contribution > 0


def test_scorer_info_message():
    packet = {
        "severity": "info",
        "regex_score": 10,
        "local_model_score": 15,
        "confidence": 0.9,
        "category": "other",
    }
    payload = {
        "text": "We are safe here, water receded",
        "victim_count": 1,
    }

    res = score(packet, payload)
    assert res.severity in [SeverityLevel.INFO, SeverityLevel.WARN]
    assert res.priority_score < 50.0
