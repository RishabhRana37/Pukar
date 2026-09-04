import time
from unittest.mock import MagicMock
import pytest

from services.backend.src.ml.contracts import (
    Category,
    ScoreResult,
    Severity,
)
from services.backend.src.ml.priority_engine import PriorityEngine
from services.backend.src.ml.regex_engine import RegexEngine
from services.backend.src.ml.scorer import Scorer, score


# ==========================================
# Multilingual Test Fixtures (EN / HI / Hinglish)
# ==========================================

@pytest.fixture
def en_critical_fixture():
    """English critical flood distress with high origin local model score (Agreement)."""
    return {
        "packet": {
            "severity": "critical",
            "regex_score": 95,
            "local_model_score": 90,
            "confidence": 0.92,
            "category": "rescue",
            "language": "en",
        },
        "text": "Roof collapsed in flood 4 people trapped under concrete rubble!",
    }


@pytest.fixture
def en_disagreement_fixture():
    """English critical distress where origin local model degraded (Score 15 vs Server Regex 95)."""
    return {
        "packet": {
            "severity": "info",
            "regex_score": 20,
            "local_model_score": 15,  # Degraded on-device inference
            "confidence": 0.45,
            "category": "other",
            "language": "en",
        },
        "text": "Severe bleeding from head injury victim unconscious need doctor urgently!",
    }


@pytest.fixture
def hi_critical_fixture():
    """Hindi critical distress with high origin scores in Devanagari script (Agreement)."""
    return {
        "packet": {
            "severity": "critical",
            "regex_score": 90,
            "local_model_score": 88,
            "confidence": 0.89,
            "category": "rescue",
            "language": "hi",
        },
        "text": "मकान की छत गिर गई है 4 लोग मलबे में दबे हैं तुरंत मदद भेजो!",
    }


@pytest.fixture
def hi_disagreement_fixture():
    """Hindi critical distress where origin local model degraded (Score 20 vs Server Regex 90)."""
    return {
        "packet": {
            "severity": "warn",
            "regex_score": 30,
            "local_model_score": 20,  # Degraded on-device inference
            "confidence": 0.40,
            "category": "fire",
            "language": "hi",
        },
        "text": "मकान में भीषण आग लग गई है तुरंत मदद भेजो",
    }


@pytest.fixture
def hinglish_critical_fixture():
    """Hinglish critical distress with high origin scores (Agreement)."""
    return {
        "packet": {
            "severity": "critical",
            "regex_score": 95,
            "local_model_score": 92,
            "confidence": 0.94,
            "category": "rescue",
            "language": "hinglish",
        },
        "text": "Building gir gaya 3 log fase hue hain jaldi rescue team bhejo!",
    }


@pytest.fixture
def hinglish_disagreement_fixture():
    """Hinglish critical distress where origin local model scored low (Score 10 vs Server Regex 95)."""
    return {
        "packet": {
            "severity": "info",
            "regex_score": 15,
            "local_model_score": 10,  # Degraded on-device inference
            "confidence": 0.35,
            "category": "other",
            "language": "hinglish",
        },
        "text": "Pani bohot badh gaya hum doob rahe hain jaldi boat bhejo please!",
    }


# ==========================================
# Core Scorer Unit Tests
# ==========================================

def test_scorer_recomputes_regex_server_side(en_critical_fixture):
    """Verifies that the backend recomputes regex_score from decrypted_text server-side."""
    regex_engine = RegexEngine()
    expected_regex = regex_engine.evaluate(en_critical_fixture["text"])

    res = score(
        packet=en_critical_fixture["packet"],
        decrypted_text=en_critical_fixture["text"],
    )

    assert isinstance(res, ScoreResult)
    assert res.reasoning["server_regex_score"] == expected_regex["score"]
    assert res.reasoning["server_regex_score"] >= 90
    assert len(res.reasoning["matched_rules"]) > 0


def test_scorer_ingests_packet_origin_features(en_critical_fixture):
    """Verifies that origin-provided severity, scores, and category are ingested and exposed in reasoning."""
    packet = en_critical_fixture["packet"]
    res = score(packet=packet, decrypted_text=en_critical_fixture["text"])

    assert res.reasoning["origin_severity"] == packet["severity"]
    assert res.reasoning["origin_regex_score"] == packet["regex_score"]
    assert res.reasoning["origin_local_model_score"] == packet["local_model_score"]
    assert res.reasoning["origin_confidence"] == packet["confidence"]
    assert res.reasoning["origin_category"] == packet["category"]
    assert res.reasoning["server_regex_score"] is not None


@pytest.mark.parametrize(
    "fixture_name",
    ["en_disagreement_fixture", "hi_disagreement_fixture", "hinglish_disagreement_fixture"],
)
def test_scorer_flags_disagreements_multilingual(fixture_name, request):
    """
    Verifies that when origin local_model_score diverges significantly from server regex,
    disagreement_detected is True and diagnostic notes are provided in reasoning across EN/HI/Hinglish.
    """
    fixture_data = request.getfixturevalue(fixture_name)
    res = score(
        packet=fixture_data["packet"],
        decrypted_text=fixture_data["text"],
    )

    assert isinstance(res, ScoreResult)
    assert res.reasoning["disagreement_detected"] is True
    assert res.reasoning["disagreement_reason"] is not None
    assert "Score divergence" in res.reasoning["disagreement_reason"]
    assert "Possible degraded on-device" in res.reasoning["disagreement_reason"]


@pytest.mark.parametrize(
    "fixture_name",
    ["en_critical_fixture", "hi_critical_fixture", "hinglish_critical_fixture"],
)
def test_scorer_agreement_multilingual(fixture_name, request):
    """Verifies that agreeing packets do NOT trigger disagreement flags."""
    fixture_data = request.getfixturevalue(fixture_name)
    res = score(
        packet=fixture_data["packet"],
        decrypted_text=fixture_data["text"],
    )

    assert isinstance(res, ScoreResult)
    assert res.severity == Severity.CRITICAL
    assert res.priority >= 70
    assert res.reasoning["disagreement_detected"] is False
    assert res.reasoning["disagreement_reason"] is None


def test_scorer_info_message():
    """Verifies standard info-tier message scoring."""
    packet = {
        "severity": "info",
        "regex_score": 10,
        "local_model_score": 15,
        "confidence": 0.9,
        "category": "other",
    }
    text = "We are safe here, water receded"

    res = score(packet=packet, decrypted_text=text)

    assert isinstance(res, ScoreResult)
    assert res.severity in [Severity.INFO, Severity.WARN]
    assert isinstance(res.priority, int)
    assert res.priority < 50
    assert res.reasoning["disagreement_detected"] is False


def test_scorer_graceful_degradation_on_groq_failure():
    """Verifies that Groq failures degrade smoothly, return fast sensible scores, and record fallback in reasoning."""
    mock_groq = MagicMock()
    mock_groq.analyze_message.side_effect = RuntimeError("Groq API rate-limited or 503 outage")

    scorer = Scorer(groq_client=mock_groq)

    packet = {
        "severity": "critical",
        "regex_score": 90,
        "local_model_score": 85,
        "category": "rescue",
    }
    text = "Trapped in flood waters please send boat urgently!"

    t0 = time.perf_counter()
    res = scorer.score(packet=packet, decrypted_text=text)
    latency = time.perf_counter() - t0

    assert latency < 0.1, "Fallback execution should complete in milliseconds without hanging"
    assert isinstance(res, ScoreResult)
    assert res.severity == Severity.CRITICAL
    assert isinstance(res.priority, int)
    assert res.priority >= 75
    assert res.category == Category.RESCUE
    assert res.reasoning["groq"] == "unavailable — rules-only"


def test_scorer_with_groq_disabled_in_config():
    """Verifies that when groq_enabled is False, Groq is bypassed and rules-only fusion runs."""
    mock_groq = MagicMock()
    
    priority_engine = PriorityEngine()
    priority_engine.config["groq_enabled"] = False
    priority_engine.config["groq"] = {"groq_enabled": False}

    scorer = Scorer(groq_client=mock_groq, priority_engine=priority_engine)

    packet = {
        "severity": "critical",
        "regex_score": 95,
        "local_model_score": 90,
        "category": "rescue",
    }
    text = "Building collapsed, 4 people buried under concrete rubble!"

    res = scorer.score(packet=packet, decrypted_text=text)

    # Groq must not even be called when disabled
    mock_groq.analyze_message.assert_not_called()
    assert isinstance(res, ScoreResult)
    assert res.severity == Severity.CRITICAL
    assert res.priority >= 80
    assert res.reasoning["groq"] == "unavailable — rules-only"
