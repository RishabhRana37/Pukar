"""
Unit tests for Project Pukar - Content-Based False Alarm & Mock Drill Scorer (false_alarm.py)
Verifies test/drill detection, multilingual patterns, contradictory disclaimers,
empty/garbage handling, and non-suppression safety policy.
"""

from pathlib import Path
import pytest
import yaml

from services.backend.src.ml.contracts import (
    Entities,
    FalseAlarmResult,
    NeedCategory,
    ScoreResult,
    Severity,
)
from services.backend.src.ml.false_alarm import (
    DEFAULT_CONFIG,
    false_alarm,
    load_false_alarm_config,
)
from services.backend.src.ml.scorer import score


def test_obvious_test_messages_score_high_likelihood():
    """Verifies that clear test, check, and drill messages yield high false alarm likelihood and reasons."""
    test_cases = [
        "This is a test message please ignore",
        "Testing 123 mic check radio network test",
        "Mock drill for earthquake evacuation simulation",
        "Bas test kar rahe hain app connection",
        "Yeh ek parikshan hai kripya dhyan na de",
        "Accidental press, false alarm, no help needed",
    ]

    for msg in test_cases:
        res = false_alarm(msg)
        assert isinstance(res, FalseAlarmResult)
        assert res.false_alarm_likelihood >= 0.65, f"Expected high likelihood for '{msg}', got {res.false_alarm_likelihood}"
        assert res.is_likely_drill is True
        assert len(res.reasons) > 0

        # Dict subscript and to_dict access
        assert res["false_alarm_likelihood"] >= 0.65
        assert isinstance(res.to_dict(), dict)


def test_genuine_emergency_messages_score_low_likelihood():
    """Verifies that genuine crisis and distress messages yield 0.0 or near-zero false alarm likelihood."""
    genuine_cases = [
        "Building collapsed after earthquake, 3 people trapped under heavy debris please send ambulance!",
        "Severe flooding in basement, water level rising rapidly, 2 elderly people need immediate rescue",
        "House fire on 2nd floor, thick smoke everywhere, child inside send fire truck urgently",
        "Ghar gir gaya hai, 2 log dab gaye hain jaldi madad bhejo",
        "Bridge toot gaya hai car gir gayi log fase hue hain",
    ]

    for msg in genuine_cases:
        entities = Entities(
            people_count=3,
            injuries=["trauma"],
            hazards=["structural_collapse"],
            needs=[NeedCategory.RESCUE, NeedCategory.MEDICAL],
            mobility="trapped",
        )
        res = false_alarm(msg, entities=entities)
        assert isinstance(res, FalseAlarmResult)
        assert res.false_alarm_likelihood <= 0.10, f"Expected low likelihood for genuine SOS '{msg}', got {res.false_alarm_likelihood}"
        assert res.is_likely_drill is False
        assert len(res.reasons) == 0


def test_empty_and_garbage_payloads_flagged():
    """Verifies that empty strings, whitespace, and repetitive keyboard smash are flagged as false alarms."""
    garbage_cases = [
        "",
        "   ",
        "aaaaaaa",
        "asdfasdfasdf",
        ".......",
    ]

    for garbage in garbage_cases:
        res = false_alarm(garbage)
        assert isinstance(res, FalseAlarmResult)
        assert res.false_alarm_likelihood >= 0.70
        assert res.is_likely_drill is True
        assert len(res.reasons) > 0


def test_trigger_type_test_context():
    """Verifies that diagnostic or test trigger_type metadata elevates false alarm likelihood."""
    res = false_alarm(
        canonical_en="Casual check-in from node 4",
        trigger_type="manual_test",
    )
    assert res.false_alarm_likelihood >= 0.65
    assert any("trigger type" in r.lower() for r in res.reasons)


def test_contradictory_disclaimer_with_entities():
    """Verifies that messages mixing real disaster keywords with explicit drill disclaimers are flagged with contradiction reasons."""
    entities = Entities(
        people_count=5,
        hazards=["fire"],
        needs=[NeedCategory.FIRE],
    )
    res = false_alarm(
        canonical_en="Active fire drill in sector 4, 5 people simulating evacuation, please ignore",
        entities=entities,
    )
    assert res.false_alarm_likelihood >= 0.75
    assert res.is_likely_drill is True
    assert any("drill" in r.lower() or "ignore" in r.lower() for r in res.reasons)


def test_never_auto_suppress_packet_in_scorer():
    """
    Verifies the non-suppression safety guarantee:
    Even when false_alarm_likelihood is high, score() NEVER drops the packet or blanks severity.
    It returns valid ScoreResult containing false_alarm_likelihood and false_alarm_reasons.
    """
    test_packet = {
        "severity": "info",
        "regex_score": 10,
        "local_model_score": 15,
        "confidence": 0.90,
        "category": "other",
    }
    test_text = "This is a routine system test message, please ignore."

    res: ScoreResult = score(packet=test_packet, decrypted_text=test_text)

    # Must return a valid ScoreResult without throwing or dropping
    assert isinstance(res, ScoreResult)
    assert res.severity in [Severity.INFO, Severity.WARN, Severity.CRITICAL]
    assert res.priority >= 0
    assert res.false_alarm_likelihood >= 0.65
    assert len(res.false_alarm_reasons) > 0
    assert res.reasoning["false_alarm_likelihood"] >= 0.65
    assert len(res.reasoning["false_alarm_reasons"]) > 0


def test_false_alarm_yaml_config_modifies_behavior(tmp_path):
    """Verifies that changing thresholds and weights in false_alarm.yaml alters scoring dynamically."""
    custom_cfg = {
        "thresholds": {"drill_threshold": 0.40},
        "rule_weights": {
            "explicit_test_phrase": 0.95,
            "casual_check_phrase": 0.85,
        },
        "patterns": {
            "test_phrases": [r"\bcustom_test_word\b"],
            "drill_phrases": [],
            "ignore_phrases": [],
            "garbage_patterns": [],
        },
        "test_trigger_types": [],
    }

    cfg_file = tmp_path / "custom_false_alarm.yaml"
    cfg_file.write_text(yaml.dump(custom_cfg))

    # Under default config, "custom_test_word" is not a keyword
    res_default = false_alarm("custom_test_word in text", config_path=None)
    # Under custom config, "custom_test_word" is a high-confidence test keyword
    res_custom = false_alarm("custom_test_word in text", config_path=str(cfg_file))

    assert res_custom.false_alarm_likelihood > res_default.false_alarm_likelihood
    assert res_custom.is_likely_drill is True
