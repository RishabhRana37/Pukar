import json
from unittest.mock import MagicMock, patch

import pytest

from services.backend.src.ml.contracts import (
    Category,
    GroqTriageResult,
    Severity,
)
from services.backend.src.ml.groq_client import GroqClient


# ==========================================
# Fixtures & Mocks
# ==========================================

@pytest.fixture
def mock_groq_sdk():
    with patch("groq.Groq") as mock_class:
        mock_instance = MagicMock()
        mock_class.return_value = mock_instance
        yield mock_instance


def _create_mock_response(content_dict: dict, prompt_tokens: int = 45, completion_tokens: int = 55):
    mock_choice = MagicMock()
    mock_choice.message.content = json.dumps(content_dict)

    mock_usage = MagicMock()
    mock_usage.prompt_tokens = prompt_tokens
    mock_usage.completion_tokens = completion_tokens
    mock_usage.total_tokens = prompt_tokens + completion_tokens

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_response.usage = mock_usage
    return mock_response


# ==========================================
# Unit Tests
# ==========================================

def test_groq_client_externalized_prompt_loaded():
    client = GroqClient(api_key="gsk_test_key")
    assert client.system_prompt is not None
    assert "Crisis Intelligence Triage Engine" in client.system_prompt
    assert "SEVERITY RUBRIC" in client.system_prompt
    assert "DO NOT HEDGE" in client.system_prompt


def test_groq_client_valid_english_triage(mock_groq_sdk):
    mock_payload = {
        "severity": "critical",
        "category": "rescue",
        "urgency": 5,
        "entities": ["3 trapped", "floodwater", "roof collapse"],
        "rationale": "Immediate structural collapse with active flood immersion.",
        "confidence": 0.95,
    }
    mock_groq_sdk.chat.completions.create.return_value = _create_mock_response(mock_payload)

    client = GroqClient(api_key="gsk_test", timeout=2.0, max_retries=2)
    result = client.triage("Roof collapsed in flood, 3 people trapped under heavy slab!")

    assert isinstance(result, GroqTriageResult)
    assert result.severity == Severity.CRITICAL
    assert result.category == Category.RESCUE
    assert result.urgency == 5
    assert result.urgency_score == 100
    assert "3 trapped" in result.entities
    assert result.confidence == 0.95
    assert "Immediate structural collapse" in result.rationale


def test_groq_client_valid_hindi_triage(mock_groq_sdk):
    mock_payload = {
        "severity": "critical",
        "category": "fire",
        "urgency": 5,
        "entities": ["सिलेंडर ब्लास्ट", "भीषण आग", "4 लोग फंसे"],
        "rationale": "LPG cylinder blast with active structural fire and trapped occupants.",
        "confidence": 0.92,
    }
    mock_groq_sdk.chat.completions.create.return_value = _create_mock_response(mock_payload)

    client = GroqClient(api_key="gsk_test")
    result = client.triage("मकान में सिलेंडर ब्लास्ट हुआ है और भीषण आग लग गई है 4 लोग फंसे हैं!")

    assert isinstance(result, GroqTriageResult)
    assert result.severity == Severity.CRITICAL
    assert result.category == Category.FIRE
    assert result.urgency == 5
    assert len(result.entities) == 3


def test_groq_client_valid_hinglish_triage(mock_groq_sdk):
    mock_payload = {
        "severity": "warn",
        "category": "shelter",
        "urgency": 3,
        "entities": ["food shortage", "potable water", "2 days"],
        "rationale": "Exhaustion of potable water and dry rations for multiple families.",
        "confidence": 0.88,
    }
    mock_groq_sdk.chat.completions.create.return_value = _create_mock_response(mock_payload)

    client = GroqClient(api_key="gsk_test")
    result = client.triage("Peene ka pani aur khana khatam ho gaya hai 2 din se, please ration bhejo.")

    assert isinstance(result, GroqTriageResult)
    assert result.severity == Severity.WARN
    assert result.category == Category.SHELTER
    assert result.urgency == 3
    assert result.urgency_score == 60


def test_groq_client_repairs_fenced_markdown_json(mock_groq_sdk):
    # LLM returned code block with markdown fences
    fenced_raw = """```json
    {
      "severity": "critical",
      "category": "medical",
      "urgency": 4,
      "entities": ["arterial bleeding", "head injury"],
      "rationale": "Severe hemorrhage requiring rapid tourniquet application.",
      "confidence": 0.91
    }
    ```"""
    mock_choice = MagicMock()
    mock_choice.message.content = fenced_raw
    mock_response = MagicMock(choices=[mock_choice], usage=MagicMock(prompt_tokens=30, completion_tokens=40, total_tokens=70))
    mock_groq_sdk.chat.completions.create.return_value = mock_response

    client = GroqClient(api_key="gsk_test")
    result = client.triage("Victim unconscious, severe head trauma with arterial bleeding!")

    assert isinstance(result, GroqTriageResult)
    assert result.severity == Severity.CRITICAL
    assert result.category == Category.MEDICAL
    assert result.urgency == 4


def test_groq_client_coerces_nonstandard_enums_and_repairs_syntax(mock_groq_sdk):
    # LLM returned synonyms like "high" / "injury" and a trailing comma
    imperfect_raw = """
    Here is the response:
    {
      "severity": "HIGH",
      "category": "injury",
      "urgency": 5,
      "entities": ["burns", "smoke inhalation",],
      "rationale": "High burn casualty count.",
      "confidence": 0.85
    }
    """
    mock_choice = MagicMock()
    mock_choice.message.content = imperfect_raw
    mock_response = MagicMock(choices=[mock_choice], usage=None)
    mock_groq_sdk.chat.completions.create.return_value = mock_response

    client = GroqClient(api_key="gsk_test")
    result = client.triage("Multiple burn injuries from gas flare!")

    assert isinstance(result, GroqTriageResult)
    assert result.severity == Severity.CRITICAL
    assert result.category == Category.MEDICAL
    assert result.urgency == 5


def test_groq_client_retries_and_exponential_backoff(mock_groq_sdk):
    # Fail once with timeout, then succeed
    mock_payload = {
        "severity": "info",
        "category": "other",
        "urgency": 1,
        "entities": ["shelter reached"],
        "rationale": "Safe evacuation checkin.",
        "confidence": 0.99,
    }
    mock_groq_sdk.chat.completions.create.side_effect = [
        TimeoutError("Connection timeout (2.0s exceeded)"),
        _create_mock_response(mock_payload),
    ]

    client = GroqClient(api_key="gsk_test", max_retries=2, timeout=2.0)
    result = client.triage("We are safe at camp.")

    assert isinstance(result, GroqTriageResult)
    assert result.severity == Severity.INFO
    assert result.category == Category.OTHER
    assert result.urgency == 1
    assert mock_groq_sdk.chat.completions.create.call_count == 2


def test_groq_client_graceful_fallback_when_unconfigured():
    client = GroqClient(api_key=None)
    res = client.analyze_message("Some emergency message")

    assert res["severity"] == Severity.WARN
    assert res["urgency"] == 3
    assert res["category"] == Category.OTHER
    assert "Groq API unavailable" in res["rationale"]


def test_groq_client_graceful_fallback_on_total_failure(mock_groq_sdk):
    mock_groq_sdk.chat.completions.create.side_effect = RuntimeError("Service Unavailable 503")

    client = GroqClient(api_key="gsk_test", max_retries=1)
    res = client.analyze_message("Urgent help needed")

    assert res["severity"] == Severity.WARN
    assert res["category"] == Category.OTHER
    assert "Groq invocation failed" in res["rationale"]
