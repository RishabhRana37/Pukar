import time
from unittest.mock import MagicMock
import pytest

from services.backend.src.ml.contracts import (
    Category,
    ScoreResult,
    Severity,
)
from services.backend.src.ml.scorer import Scorer, score


# ==========================================
# Comprehensive Golden Test Dataset Matrix
# ==========================================

GOLDEN_TRIAGE_SAMPLES = [
    # --- English Golden Vectors ---
    {
        "id": "en_critical_entrapment",
        "lang": "en",
        "expected_severity": Severity.CRITICAL,
        "priority_min": 75,
        "priority_max": 100,
        "expected_category": Category.RESCUE,
        "packet": {
            "severity": "critical",
            "regex_score": 95,
            "local_model_score": 90,
            "confidence": 0.92,
            "category": "rescue",
            "language": "en",
        },
        "text": "Roof collapsed in flood, 4 people trapped under heavy concrete rubble!",
        "kwargs": {"corroborating_reports_count": 2, "location_risk_modifier": 4.0},
    },
    {
        "id": "en_warn_ration_shortage",
        "lang": "en",
        "expected_severity": Severity.WARN,
        "priority_min": 35,
        "priority_max": 74,
        "expected_category": Category.SHELTER,
        "packet": {
            "severity": "warn",
            "regex_score": 55,
            "local_model_score": 50,
            "confidence": 0.85,
            "category": "shelter",
            "language": "en",
        },
        "text": "Out of drinking water and food rations completely exhausted for 10 people.",
        "kwargs": {"corroborating_reports_count": 1},
    },
    {
        "id": "en_info_safe_checkin",
        "lang": "en",
        "expected_severity": Severity.INFO,
        "priority_min": 0,
        "priority_max": 34,
        "expected_category": Category.OTHER,
        "packet": {
            "severity": "info",
            "regex_score": 15,
            "local_model_score": 10,
            "confidence": 0.95,
            "category": "other",
            "language": "en",
        },
        "text": "We have reached the municipal relief camp, family is safe all okay.",
        "kwargs": {},
    },

    # --- Hindi Golden Vectors (Devanagari) ---
    {
        "id": "hi_critical_fire_blast",
        "lang": "hi",
        "expected_severity": Severity.CRITICAL,
        "priority_min": 75,
        "priority_max": 100,
        "expected_category": Category.FIRE,
        "packet": {
            "severity": "critical",
            "regex_score": 90,
            "local_model_score": 88,
            "confidence": 0.90,
            "category": "fire",
            "language": "hi",
        },
        "text": "मकान में भीषण आग लग गई है तुरंत मदद भेजो",
        "kwargs": {"corroborating_reports_count": 3, "escalation_trend": 2.0},
    },
    {
        "id": "hi_warn_water_ingress",
        "lang": "hi",
        "expected_severity": Severity.WARN,
        "priority_min": 35,
        "priority_max": 74,
        "expected_category": Category.RESCUE,
        "packet": {
            "severity": "warn",
            "regex_score": 65,
            "local_model_score": 60,
            "confidence": 0.80,
            "category": "rescue",
            "language": "hi",
        },
        "text": "पानी घर में आ रहा है जलभराव बढ़ रहा है",
        "kwargs": {"hours_elapsed": 1.0},
    },
    {
        "id": "hi_info_safe_camp",
        "lang": "hi",
        "expected_severity": Severity.INFO,
        "priority_min": 0,
        "priority_max": 34,
        "expected_category": Category.OTHER,
        "packet": {
            "severity": "info",
            "regex_score": 15,
            "local_model_score": 15,
            "confidence": 0.93,
            "category": "other",
            "language": "hi",
        },
        "text": "हम सब सुरक्षित हैं कैम्प पहुंच गए हैं सब ठीक है",
        "kwargs": {},
    },

    # --- Hinglish Golden Vectors (Romanized Hindi) ---
    {
        "id": "hinglish_critical_drowning",
        "lang": "hinglish",
        "expected_severity": Severity.CRITICAL,
        "priority_min": 75,
        "priority_max": 100,
        "expected_category": Category.RESCUE,
        "packet": {
            "severity": "critical",
            "regex_score": 92,
            "local_model_score": 85,
            "confidence": 0.91,
            "category": "rescue",
            "language": "hinglish",
        },
        "text": "Pani bohot badh gaya hum doob rahe hain jaldi boat bhejo please!",
        "kwargs": {"corroborating_reports_count": 2},
    },
    {
        "id": "hinglish_warn_shelter_blankets",
        "lang": "hinglish",
        "expected_severity": Severity.WARN,
        "priority_min": 35,
        "priority_max": 74,
        "expected_category": Category.SHELTER,
        "packet": {
            "severity": "warn",
            "regex_score": 50,
            "local_model_score": 45,
            "confidence": 0.82,
            "category": "shelter",
            "language": "hinglish",
        },
        "text": "Shelter chahiye aur kambal chahiye light nahi hai 24h se.",
        "kwargs": {},
    },
    {
        "id": "hinglish_info_status",
        "lang": "hinglish",
        "expected_severity": Severity.INFO,
        "priority_min": 0,
        "priority_max": 34,
        "expected_category": Category.OTHER,
        "packet": {
            "severity": "info",
            "regex_score": 15,
            "local_model_score": 15,
            "confidence": 0.90,
            "category": "other",
            "language": "hinglish",
        },
        "text": "Hum log safe hain family surakshit hai sab theek",
        "kwargs": {},
    },
]


REQUIRED_REASONING_KEYS = [
    "regex_contribution",
    "local_model_contribution",
    "groq_contribution",
    "corroboration_bonus",
    "vulnerability_bonus",
    "location_modifier",
    "trend_modifier",
    "time_decay_factor",
    "origin_severity",
    "origin_regex_score",
    "origin_local_model_score",
    "origin_confidence",
    "origin_category",
    "server_regex_score",
    "disagreement_detected",
    "groq",
    "explanation_bullets",
    "factors",
]


# ==========================================
# Golden Test Execution
# ==========================================

@pytest.mark.parametrize("vector", GOLDEN_TRIAGE_SAMPLES, ids=[v["id"] for v in GOLDEN_TRIAGE_SAMPLES])
def test_golden_triage_matrix(vector):
    """
    Validates golden test vectors across English, Hindi, and Hinglish for all severity tiers.
    Asserts severity matches, priority score falls in the calibrated target range,
    and all required reasoning keys are present in the transparency payload.
    """
    res = score(
        packet=vector["packet"],
        decrypted_text=vector["text"],
        **vector.get("kwargs", {}),
    )

    assert isinstance(res, ScoreResult)
    assert res.severity == vector["expected_severity"], f"Failed severity check for {vector['id']}"
    assert vector["priority_min"] <= res.priority <= vector["priority_max"], (
        f"Priority {res.priority} out of bounds [{vector['priority_min']}, {vector['priority_max']}] for {vector['id']}"
    )
    assert res.category == vector["expected_category"], f"Failed category check for {vector['id']}"
    assert 0.0 <= res.confidence <= 1.0

    # Verify Reasoning Transparency Payload
    reasoning = res.reasoning
    assert isinstance(reasoning, dict)
    for key in REQUIRED_REASONING_KEYS:
        assert key in reasoning, f"Missing required reasoning key '{key}' in {vector['id']}"

    # Verify Human-Readable Explanation Bullets
    assert isinstance(reasoning["explanation_bullets"], list)
    assert len(reasoning["explanation_bullets"]) > 0, f"Empty explanation bullets for {vector['id']}"

    # Verify Consolidated Factors Breakdown
    assert isinstance(reasoning["factors"], dict)
    assert "regex" in reasoning["factors"]
    assert "local_model" in reasoning["factors"]


def test_golden_groq_down_resilience_path():
    """
    Golden test simulating complete Groq cloud outage / timeout.
    Asserts score() runs rapidly (<100ms), outputs a valid ScoreResult,
    preserves correct severity/priority, and annotates reasoning['groq'] = 'unavailable — rules-only'.
    """
    mock_groq = MagicMock()
    mock_groq.analyze_message.side_effect = TimeoutError("Groq 2.0s deadline exceeded")

    scorer = Scorer(groq_client=mock_groq)

    packet = {
        "severity": "critical",
        "regex_score": 95,
        "local_model_score": 90,
        "confidence": 0.95,
        "category": "rescue",
    }
    text = "Building collapsed in flood waters, 4 trapped victims need boat urgently!"

    t0 = time.perf_counter()
    res = scorer.score(packet=packet, decrypted_text=text, corroborating_reports_count=2)
    latency = time.perf_counter() - t0

    assert latency < 0.1, "Groq failure must execute fallback within milliseconds without hanging"
    assert isinstance(res, ScoreResult)
    assert res.severity == Severity.CRITICAL
    assert res.priority >= 75
    assert res.category == Category.RESCUE
    assert res.reasoning["groq"] == "unavailable — rules-only"
    assert any("unavailable" in b.lower() for b in res.reasoning["explanation_bullets"])


def test_score_never_raises_on_corrupted_or_malformed_inputs():
    """
    CRITICAL SLA: Ensures score() NEVER raises unhandled exceptions into Harshit's pipeline
    even with corrupted, garbage, or None inputs.
    """
    corrupted_inputs = [
        (None, None),
        ({}, ""),
        ({"corrupted_key": object()}, 12345),
        ("not_a_dict", ["not_a_string"]),
        ({"severity": "invalid_value", "regex_score": "not_an_int"}, None),
    ]

    for pkt, txt in corrupted_inputs:
        try:
            res = score(packet=pkt, decrypted_text=txt)
            assert isinstance(res, ScoreResult)
            assert res.severity in [Severity.INFO, Severity.WARN, Severity.CRITICAL]
            assert 0 <= res.priority <= 100
            assert isinstance(res.reasoning, dict)
        except Exception as exc:
            pytest.fail(f"score() raised unhandled exception {exc} for input ({pkt}, {txt})")
