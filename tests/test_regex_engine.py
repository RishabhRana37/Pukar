import pytest

from services.backend.src.ml.contracts import EmergencyCategory, SeverityLevel
from services.backend.src.ml.regex_engine import RegexEngine


@pytest.fixture
def regex_engine():
    return RegexEngine()


def test_critical_trapped_english(regex_engine):
    res = regex_engine.evaluate("4 family members are trapped under rubble after collapse!")
    assert res["severity"] == SeverityLevel.CRITICAL
    assert res["score"] >= 80
    assert "crit_trapped_immediate" in res["matched_rules"]


def test_critical_hindi_fire(regex_engine):
    res = regex_engine.evaluate("सिलेंडर ब्लास्ट हुआ है और आग लगी है")
    assert res["severity"] == SeverityLevel.CRITICAL
    assert res["score"] >= 80
    assert res["category"] == EmergencyCategory.FIRE


def test_critical_hinglish_drowning(regex_engine):
    res = regex_engine.evaluate("Pani bohot badh gaya hai hum doob rahe hain bachao")
    assert res["severity"] == SeverityLevel.CRITICAL
    assert res["score"] >= 80


def test_warn_shelter_food(regex_engine):
    res = regex_engine.evaluate("We have no drinking water and rationing food")
    assert res["severity"] == SeverityLevel.WARN
    assert 35 <= res["score"] <= 74


def test_info_safe_status(regex_engine):
    res = regex_engine.evaluate("We are safe at government school shelter")
    assert res["severity"] == SeverityLevel.INFO
    assert res["score"] <= 35
