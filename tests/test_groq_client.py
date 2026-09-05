import json
from unittest.mock import MagicMock, patch

import pytest

from services.backend.src.ml.contracts import (
    Category,
    EmergencyCategory,
    GroqTriageResult,
    Severity,
    SeverityLevel,
)
from services.backend.src.ml.groq_client import (
    GroqClient,
    GroqErrorCode,
    GroqExecutionError,
)


# ==========================================
# Fixtures & Mocks
# ==========================================

@pytest.fixture
def mock_groq_sdk():
    with patch("groq.Groq") as mock_class:
        mock_instance = MagicMock()
        mock_class.return_value = mock_instance
        yield mock_instance


def _create_mock_response(content_dict: dict | str, prompt_tokens: int = 45, completion_tokens: int = 55):
    mock_choice = MagicMock()
    mock_choice.message.content = json.dumps(content_dict) if isinstance(content_dict, dict) else str(content_dict)

    mock_usage = MagicMock()
    mock_usage.prompt_tokens = prompt_tokens
    mock_usage.completion_tokens = completion_tokens
    mock_usage.total_tokens = prompt_tokens + completion_tokens

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_response.usage = mock_usage
    return mock_response


# ==========================================
# Unit & Robustness Tests
# ==========================================

def test_groq_client_externalized_prompt_loaded():
    client = GroqClient(api_key="gsk_test_key")
    assert client.system_prompt is not None
    assert "Crisis Intelligence Triage Engine" in client.system_prompt
    assert "SEVERITY RUBRIC" in client.system_prompt
    assert "DO NOT HEDGE" in client.system_prompt


def test_groq_client_single_shot_for_clear_cut_case(mock_groq_sdk):
    """
    Clear-cut critical case (high urgency 5, confidence 0.95) must remain single-shot (N=1)
    to minimize cost and latency.
    """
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
    result = client.analyze_message("Roof collapsed in flood, 3 people trapped under heavy slab!")

    # Verify only 1 API call made (single-shot)
    assert mock_groq_sdk.chat.completions.create.call_count == 1
    assert result["self_consistency_used"] is False
    assert result["sample_count"] == 1
    assert result["severity"] == SeverityLevel.CRITICAL
    assert result["urgency"] == 5


def test_groq_client_self_consistency_majority_voting_for_borderline_case(mock_groq_sdk):
    """
    Borderline case (e.g. urgency=3 or warn severity on boundary) must trigger N=3
    majority voting sampling at low temperature.
    """
    # First sample is borderline (urgency=3, warn)
    sample_1 = {
        "severity": "warn",
        "category": "rescue",
        "urgency": 3,
        "entities": ["rising water"],
        "rationale": "Water entering first floor.",
        "confidence": 0.70,
    }
    # Additional sample 2 votes critical
    sample_2 = {
        "severity": "critical",
        "category": "rescue",
        "urgency": 5,
        "entities": ["rising water", "elderly trapped"],
        "rationale": "Water rising rapidly with trapped elderly.",
        "confidence": 0.88,
    }
    # Additional sample 3 votes critical
    sample_3 = {
        "severity": "critical",
        "category": "rescue",
        "urgency": 4,
        "entities": ["rising water", "elderly trapped"],
        "rationale": "Critical inundation risk.",
        "confidence": 0.85,
    }

    mock_groq_sdk.chat.completions.create.side_effect = [
        _create_mock_response(sample_1),
        _create_mock_response(sample_2),
        _create_mock_response(sample_3),
    ]

    client = GroqClient(api_key="gsk_test")
    result = client.analyze_message("Water entering house, elderly grandmother inside unable to walk.")

    # Must have executed 3 API calls (1 initial + 2 additional samples)
    assert mock_groq_sdk.chat.completions.create.call_count == 3
    assert result["self_consistency_used"] is True
    assert result["sample_count"] == 3
    # Majority vote resolved: 2 critical vs 1 warn -> CRITICAL
    assert result["severity"] == SeverityLevel.CRITICAL
    assert result["sample_votes"] == ["warn", "critical", "critical"]
    assert "elderly trapped" in result["entities"]


def test_groq_client_corrective_reprompt_on_malformed_json(mock_groq_sdk):
    """
    When the model returns malformed/unparseable JSON on first attempt,
    the client issues one corrective re-prompt before falling back.
    """
    # 1. First response is broken non-JSON text
    broken_output = "I cannot determine the JSON right now because there is text missing."
    # 2. Corrective response returns valid structured JSON
    repaired_payload = {
        "severity": "critical",
        "category": "medical",
        "urgency": 5,
        "entities": ["head trauma", "arterial bleeding"],
        "rationale": "Severe hemorrhage requiring rapid intervention.",
        "confidence": 0.92,
    }

    mock_groq_sdk.chat.completions.create.side_effect = [
        _create_mock_response(broken_output),
        _create_mock_response(repaired_payload),
    ]

    client = GroqClient(api_key="gsk_test")
    result = client.triage("Severe head trauma with arterial bleeding!")

    # Must have attempted corrective re-prompt (call count = 2)
    assert mock_groq_sdk.chat.completions.create.call_count == 2
    assert isinstance(result, GroqTriageResult)
    assert result.severity == Severity.CRITICAL
    assert result.category == Category.MEDICAL
    assert result.urgency == 5


def test_groq_client_corrective_reprompt_failure_degrades_gracefully(mock_groq_sdk):
    """
    If both the initial call and corrective re-prompt return broken text,
    the client degrades gracefully without crashing.
    """
    mock_groq_sdk.chat.completions.create.side_effect = [
        _create_mock_response("Totally broken response 1"),
        _create_mock_response("Still broken response 2"),
    ]

    client = GroqClient(api_key="gsk_test")
    res = client.analyze_message("Distress message with broken LLM output")

    # Degrades gracefully to safe fallback
    assert res["severity"] == SeverityLevel.WARN
    assert res["category"] == EmergencyCategory.OTHER
    assert res["urgency"] == 3


def test_groq_client_error_taxonomy_classification():
    """Verify structured error classification and retryability determination."""
    client = GroqClient(api_key="gsk_test")

    code, retryable = client.classify_error(Exception("Error 429: Rate limit reached, quota exceeded"))
    assert code == GroqErrorCode.RATE_LIMIT_ERROR
    assert retryable is True

    code, retryable = client.classify_error(Exception("401 Unauthorized: Invalid API key provided"))
    assert code == GroqErrorCode.AUTHENTICATION_ERROR
    assert retryable is False

    code, retryable = client.classify_error(TimeoutError("Request timed out after 2.0s"))
    assert code == GroqErrorCode.TIMEOUT_ERROR
    assert retryable is True

    code, retryable = client.classify_error(Exception("503 Service Unavailable: Server overloaded"))
    assert code == GroqErrorCode.SERVER_ERROR
    assert retryable is True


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


def test_groq_client_repairs_fenced_markdown_json(mock_groq_sdk):
    fenced_raw = """```json
    {
      "severity": "critical",
      "category": "medical",
      "urgency": 5,
      "entities": ["arterial bleeding", "head injury"],
      "rationale": "Severe hemorrhage requiring rapid tourniquet application.",
      "confidence": 0.91
    }
    ```"""
    mock_groq_sdk.chat.completions.create.return_value = _create_mock_response(fenced_raw)

    client = GroqClient(api_key="gsk_test")
    result = client.triage("Victim unconscious, severe head trauma with arterial bleeding!")

    assert isinstance(result, GroqTriageResult)
    assert result.severity == Severity.CRITICAL
    assert result.category == Category.MEDICAL
    assert result.urgency == 5


def test_groq_client_retries_and_exponential_backoff(mock_groq_sdk):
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
