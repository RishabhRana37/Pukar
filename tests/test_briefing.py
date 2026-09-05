import json
from unittest.mock import MagicMock

import pytest

from services.backend.src.ml.briefing import (
    brief,
    derive_recommended_resources,
    generate_templated_headline,
)
from services.backend.src.ml.contracts import (
    Briefing,
    Entities,
    MobilityStatus,
    NeedCategory,
    ResourceCategory,
    ScoreResult,
    Severity,
)
from services.backend.src.ml.groq_client import GroqClient
from services.backend.src.ml.scorer import score


# ==========================================
# 1. Deterministic Resource Derivation Tests
# ==========================================

def test_derive_resources_for_structural_collapse_and_medical():
    entities = Entities(
        people_count=3,
        injuries=["general_trauma", "head_injury"],
        hazards=["structural_collapse"],
        needs=[NeedCategory.RESCUE, NeedCategory.MEDICAL],
        mobility=MobilityStatus.TRAPPED,
        vulnerable=["child"],
    )

    resources = derive_recommended_resources(entities, severity=Severity.CRITICAL, priority=90)

    assert ResourceCategory.AMBULANCE in resources
    assert ResourceCategory.RESCUE_TEAM in resources
    assert ResourceCategory.MEDICAL_SUPPLIES in resources


def test_derive_resources_for_fire_incident():
    entities = Entities(
        people_count=2,
        injuries=["burns"],
        hazards=["fire"],
        needs=[NeedCategory.FIRE, NeedCategory.MEDICAL],
        mobility=MobilityStatus.TRAPPED,
        vulnerable=["elderly"],
    )

    resources = derive_recommended_resources(entities, severity=Severity.CRITICAL, priority=85)

    assert ResourceCategory.FIRE_TRUCK in resources
    assert ResourceCategory.AMBULANCE in resources
    assert ResourceCategory.RESCUE_TEAM in resources


def test_derive_resources_for_flood_and_evacuation():
    entities = Entities(
        people_count=8,
        injuries=[],
        hazards=["flood"],
        needs=[NeedCategory.RESCUE, NeedCategory.EVACUATION],
        landmarks=["roof"],
        mobility=MobilityStatus.TRAPPED,
        vulnerable=[],
    )

    resources = derive_recommended_resources(entities, severity=Severity.WARN, priority=70)

    assert ResourceCategory.RESCUE_TEAM in resources
    assert ResourceCategory.EVACUATION in resources


# ==========================================
# 2. Templated Headline Generator Tests
# ==========================================

def test_templated_headline_structural_collapse_under_18_words():
    entities = Entities(
        people_count=3,
        injuries=["general_trauma"],
        hazards=["structural_collapse"],
        needs=[NeedCategory.RESCUE, NeedCategory.MEDICAL],
        mobility=MobilityStatus.TRAPPED,
        vulnerable=["child"],
    )

    headline = generate_templated_headline(
        entities=entities,
        severity=Severity.CRITICAL,
        priority=88,
        canonical_en="building collapsed, 3 trapped incl. child",
    )

    assert len(headline.split()) <= 18
    assert "Structural collapse" in headline
    assert "3 trapped" in headline
    assert "child" in headline


def test_templated_headline_never_blanks_on_empty_entities():
    empty_entities = Entities()

    headline = generate_templated_headline(
        entities=empty_entities,
        severity=Severity.INFO,
        priority=20,
        canonical_en="routine status update",
    )

    assert len(headline.strip()) > 0
    assert len(headline.split()) <= 18


# ==========================================
# 3. Groq-Powered & Resilient Fallback Briefing
# ==========================================

def test_brief_with_mock_groq_success():
    mock_client = MagicMock(spec=GroqClient)
    mock_client.is_available.return_value = True
    mock_client.model = "llama-3.3-70b-versatile"
    mock_client._client = MagicMock()

    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps({
                    "headline": "Structural collapse, 3 trapped incl. child — dispatch rescue team + ambulance urgent"
                })
            )
        )
    ]
    mock_client._client.chat.completions.create.return_value = mock_response

    entities = Entities(
        people_count=3,
        injuries=["general_trauma"],
        hazards=["structural_collapse"],
        needs=[NeedCategory.RESCUE, NeedCategory.MEDICAL],
        mobility=MobilityStatus.TRAPPED,
        vulnerable=["child"],
    )

    briefing: Briefing = brief(
        entities=entities,
        severity=Severity.CRITICAL,
        priority=92,
        canonical_en="building collapse 3 people trapped including a child",
        groq_client=mock_client,
    )

    assert isinstance(briefing, Briefing)
    assert len(briefing.headline.split()) <= 18
    assert "Structural collapse" in briefing.headline
    assert ResourceCategory.RESCUE_TEAM in briefing.recommended_resources
    assert ResourceCategory.AMBULANCE in briefing.recommended_resources
    assert briefing.confidence >= 0.85


def test_brief_graceful_fallback_when_groq_offline():
    unconfigured_client = GroqClient(api_key=None)

    entities = Entities(
        people_count=4,
        injuries=["burns"],
        hazards=["fire"],
        needs=[NeedCategory.FIRE, NeedCategory.MEDICAL],
        mobility=MobilityStatus.TRAPPED,
        vulnerable=["elderly"],
    )

    briefing = brief(
        entities=entities,
        severity=Severity.CRITICAL,
        priority=85,
        canonical_en="fire in apartment 4 elderly people trapped",
        groq_client=unconfigured_client,
    )

    assert isinstance(briefing, Briefing)
    assert len(briefing.headline.split()) <= 18
    assert "Active fire" in briefing.headline
    assert ResourceCategory.FIRE_TRUCK in briefing.recommended_resources
    assert ResourceCategory.AMBULANCE in briefing.recommended_resources


# ==========================================
# 4. Scorer Integration Verification
# ==========================================

def test_scorer_populates_briefing_in_score_result():
    packet = {
        "severity": "critical",
        "regex_score": 90,
        "local_model_score": 85,
        "category": "rescue",
    }
    text = "building gir gaya, 3 log fase, ek bacche ko chot"

    result: ScoreResult = score(packet=packet, decrypted_text=text)

    assert result.briefing is not None
    assert isinstance(result.briefing, Briefing)
    assert len(result.briefing.headline.split()) <= 18
    assert len(result.briefing.recommended_resources) > 0
    assert ResourceCategory.RESCUE_TEAM in result.briefing.recommended_resources
    assert ResourceCategory.AMBULANCE in result.briefing.recommended_resources
    
    # Check reasoning dictionary contains briefing dict
    assert "briefing" in result.reasoning
    assert "headline" in result.reasoning["briefing"]
    assert "recommended_resources" in result.reasoning["briefing"]
