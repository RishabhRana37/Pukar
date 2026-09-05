import json
from unittest.mock import MagicMock, patch

import pytest

from services.backend.src.ml.contracts import (
    Entities,
    ExtractedEntities,
    MobilityStatus,
    NeedCategory,
    ScoreResult,
)
from services.backend.src.ml.extract import (
    RuleBasedEntityExtractor,
    extract,
)
from services.backend.src.ml.groq_client import GroqClient
from services.backend.src.ml.scorer import score


# ==========================================
# 1. Deterministic Rule-Based Extraction Tests
# ==========================================

def test_extract_headline_hinglish_sample_without_groq():
    """
    Done when: a message like 'building gir gaya, 3 log fase, ek bacche ko chot'
    yields {people_count:3, vulnerable:[child], injuries:[...], needs:[rescue,medical], hazards:[structural_collapse]},
    with regex fallback proven by forcing Groq off.
    """
    raw_text = "building gir gaya, 3 log fase, ek bacche ko chot"
    canonical_en = "building collapsed, 3 people trapped, one child injured"

    entities: Entities = extract(canonical_en=canonical_en, original=raw_text, groq_client=None)

    assert isinstance(entities, Entities)
    assert entities.people_count == 3
    assert "child" in entities.vulnerable
    assert len(entities.injuries) > 0
    assert NeedCategory.RESCUE in entities.needs
    assert NeedCategory.MEDICAL in entities.needs
    assert "structural_collapse" in entities.hazards
    assert entities.mobility == MobilityStatus.TRAPPED


def test_extract_multilingual_flood_sample_without_groq():
    raw_text = "chhat par 5 log hain, paani 4 feet badh gaya hai, jaldi boat bhejo, dadaji behosh hain"
    canonical_en = "5 people on roof, flood water 4 feet deep, send boat quickly, grandfather is unconscious"

    entities = extract(canonical_en=canonical_en, original=raw_text, groq_client=None)

    assert entities.people_count == 5
    assert "elderly" in entities.vulnerable
    assert "unconscious" in entities.injuries
    assert "flood" in entities.hazards
    assert NeedCategory.RESCUE in entities.needs
    assert "roof" in entities.landmarks
    assert entities.mobility == MobilityStatus.TRAPPED


def test_extract_english_fire_sample_without_groq():
    raw_text = "Fire on second floor, heavy smoke, 2 elderly trapped, need fire truck and ambulance"
    canonical_en = raw_text

    entities = extract(canonical_en=canonical_en, original=raw_text, groq_client=None)

    assert entities.people_count == 2
    assert "elderly" in entities.vulnerable
    assert "fire" in entities.hazards
    assert "asphyxiation" in entities.injuries
    assert NeedCategory.FIRE in entities.needs
    assert NeedCategory.MEDICAL in entities.needs
    assert entities.mobility == MobilityStatus.TRAPPED


def test_extract_anti_fabrication_on_benign_text():
    """Ensure no hallucinations or guesses when info is absent."""
    raw_text = "Testing connection, all clear here."
    canonical_en = raw_text

    entities = extract(canonical_en=canonical_en, original=raw_text, groq_client=None)

    assert entities.people_count is None
    assert entities.injuries == []
    assert entities.hazards == []
    assert entities.needs == []
    assert entities.landmarks == []
    assert entities.mobility == MobilityStatus.UNKNOWN
    assert entities.vulnerable == []


# ==========================================
# 2. Groq-Powered Extraction & Per-Field Degradation
# ==========================================

def test_extract_with_groq_success():
    mock_client = MagicMock(spec=GroqClient)
    mock_client.is_available.return_value = True
    mock_client.model = "llama-3.3-70b-versatile"
    mock_client._client = MagicMock()

    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps({
                    "people_count": 4,
                    "injuries": ["bleeding", "fracture"],
                    "hazards": ["structural_collapse", "gas_leak"],
                    "needs": ["rescue", "medical"],
                    "landmarks": ["near city hospital", "basement"],
                    "mobility": "trapped",
                    "vulnerable": ["child", "pregnant"]
                })
            )
        )
    ]
    mock_client._client.chat.completions.create.return_value = mock_response

    raw_text = "4 log basement me fase hain gas smell aa rahi hai"
    canonical_en = "4 people trapped in basement gas leak detected"

    entities = extract(canonical_en=canonical_en, original=raw_text, groq_client=mock_client)

    assert entities.people_count == 4
    assert "bleeding" in entities.injuries
    assert "fracture" in entities.injuries
    assert "structural_collapse" in entities.hazards
    assert "gas_leak" in entities.hazards
    assert NeedCategory.RESCUE in entities.needs
    assert NeedCategory.MEDICAL in entities.needs
    assert "basement" in entities.landmarks
    assert entities.mobility == MobilityStatus.TRAPPED
    assert "child" in entities.vulnerable
    assert "pregnant" in entities.vulnerable


def test_extract_per_field_degradation_when_groq_returns_partial_failure():
    """
    If Groq returns corrupted/null fields, verify that specific field degrades
    to deterministic regex extraction rather than discarding everything.
    """
    mock_client = MagicMock(spec=GroqClient)
    mock_client.is_available.return_value = True
    mock_client.model = "llama-3.3-70b-versatile"
    mock_client._client = MagicMock()

    # Groq returns corrupted people_count and empty hazards
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps({
                    "people_count": "invalid_not_a_number",
                    "injuries": ["burns"],
                    "hazards": [], # Empty from Groq, regex should recover "fire"
                    "needs": ["fire"],
                    "landmarks": [],
                    "mobility": "unknown",
                    "vulnerable": []
                })
            )
        )
    ]
    mock_client._client.chat.completions.create.return_value = mock_response

    raw_text = "ghar me aag lag gayi hai, 3 log fase hain, jal gaya"
    canonical_en = "house caught fire, 3 people trapped, burned"

    entities = extract(canonical_en=canonical_en, original=raw_text, groq_client=mock_client)

    # People count recovered via regex fallback
    assert entities.people_count == 3
    # Hazards recovered via regex fallback
    assert "fire" in entities.hazards
    # Injuries from Groq + regex
    assert "burns" in entities.injuries
    # Mobility recovered via regex fallback
    assert entities.mobility == MobilityStatus.TRAPPED


def test_extract_graceful_fallback_when_groq_throws_exception():
    mock_client = MagicMock(spec=GroqClient)
    mock_client.is_available.return_value = True
    mock_client.model = "llama-3.3-70b-versatile"
    mock_client._client = MagicMock()
    mock_client._client.chat.completions.create.side_effect = TimeoutError("Groq 2s timeout")

    raw_text = "building collapse, 6 people under debris, need rescue"
    canonical_en = raw_text

    entities = extract(canonical_en=canonical_en, original=raw_text, groq_client=mock_client)

    assert entities.people_count == 6
    assert "structural_collapse" in entities.hazards
    assert NeedCategory.RESCUE in entities.needs
    assert entities.mobility == MobilityStatus.TRAPPED


# ==========================================
# 3. Scorer Integration Verification
# ==========================================

def test_scorer_integrates_entities_in_score_result():
    packet = {
        "severity": "critical",
        "regex_score": 90,
        "local_model_score": 85,
        "category": "rescue",
    }
    text = "building gir gaya, 3 log fase, ek bacche ko chot"

    result: ScoreResult = score(packet=packet, decrypted_text=text)

    assert result.entities is not None
    assert isinstance(result.entities, Entities)
    assert result.entities.people_count == 3
    assert "child" in result.entities.vulnerable
    assert NeedCategory.RESCUE in result.entities.needs
    assert NeedCategory.MEDICAL in result.entities.needs
    assert "structural_collapse" in result.entities.hazards
    
    # Check reasoning dictionary contains extracted_entities_detail
    assert "extracted_entities_detail" in result.reasoning
    assert result.reasoning["extracted_entities_detail"]["people_count"] == 3
