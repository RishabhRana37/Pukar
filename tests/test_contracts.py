from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from services.backend.src.ml.contracts import (
    Category,
    Language,
    Severity,
    SeverityAssessment,
    SignedSOSHeader,
)


def test_contracts_valid_assessment():
    assessment = SeverityAssessment(
        severity=Severity.CRITICAL,
        regex_score=95,
        local_model_score=90,
        confidence=0.88,
        category=Category.RESCUE,
        language=Language.HINGLISH,
    )
    assert assessment.severity == Severity.CRITICAL
    assert assessment.regex_score == 95
    assert assessment.local_model_score == 90
    assert assessment.confidence == 0.88
    assert assessment.category == Category.RESCUE
    assert assessment.language == Language.HINGLISH


def test_contracts_str_coercion_and_compatibility():
    assessment = SeverityAssessment(
        severity="warn",
        regex_score=50,
        local_model_score=60,
        confidence=0.75,
        category="medical",
        language="hi",
    )
    assert assessment.severity == Severity.WARN
    assert assessment.category == Category.MEDICAL
    assert assessment.language == Language.HI


@pytest.mark.parametrize("invalid_score", [-1, 101, 200, -50])
def test_contracts_rejects_invalid_regex_score(invalid_score):
    with pytest.raises(ValidationError):
        SeverityAssessment(
            severity=Severity.CRITICAL,
            regex_score=invalid_score,
            local_model_score=90,
            confidence=0.9,
            category=Category.RESCUE,
            language=Language.EN,
        )


@pytest.mark.parametrize("invalid_score", [-1, 101, 150])
def test_contracts_rejects_invalid_local_model_score(invalid_score):
    with pytest.raises(ValidationError):
        SeverityAssessment(
            severity=Severity.CRITICAL,
            regex_score=90,
            local_model_score=invalid_score,
            confidence=0.9,
            category=Category.RESCUE,
            language=Language.EN,
        )


@pytest.mark.parametrize("invalid_conf", [-0.1, 1.01, 2.0, -1.0])
def test_contracts_rejects_invalid_confidence(invalid_conf):
    with pytest.raises(ValidationError):
        SeverityAssessment(
            severity=Severity.CRITICAL,
            regex_score=90,
            local_model_score=90,
            confidence=invalid_conf,
            category=Category.RESCUE,
            language=Language.EN,
        )


def test_contracts_rejects_invalid_enums():
    with pytest.raises(ValidationError):
        SeverityAssessment(
            severity="extreme_danger",
            regex_score=90,
            local_model_score=90,
            confidence=0.9,
            category=Category.RESCUE,
            language=Language.EN,
        )

    with pytest.raises(ValidationError):
        SeverityAssessment(
            severity=Severity.WARN,
            regex_score=50,
            local_model_score=50,
            confidence=0.5,
            category="alien_invasion",
            language=Language.EN,
        )

    with pytest.raises(ValidationError):
        SeverityAssessment(
            severity=Severity.WARN,
            regex_score=50,
            local_model_score=50,
            confidence=0.5,
            category=Category.OTHER,
            language="french",
        )


def test_labels_yaml_mirrors_contracts_exactly():
    labels_file = Path("ml/configs/labels.yaml")
    assert labels_file.exists(), "ml/configs/labels.yaml must exist"

    with open(labels_file, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # 1. Verify Severity enum matches
    yaml_severities = {item["id"] for item in data["severity"]}
    enum_severities = {s.value for s in Severity}
    assert yaml_severities == enum_severities, f"Mismatch in severity: {yaml_severities} vs {enum_severities}"

    # 2. Verify Category enum matches
    yaml_categories = {item["id"] for item in data["category"]}
    enum_categories = {c.value for c in Category}
    assert yaml_categories == enum_categories, f"Mismatch in category: {yaml_categories} vs {enum_categories}"

    # 3. Verify Language enum matches
    yaml_languages = {item["id"] for item in data["language"]}
    enum_languages = {lang.value for lang in Language}
    assert yaml_languages == enum_languages, f"Mismatch in language: {yaml_languages} vs {enum_languages}"


def test_signed_sos_header_to_assessment():
    header = SignedSOSHeader(
        severity=Severity.CRITICAL,
        regex_score=92,
        local_model_score=88,
        confidence=0.95,
        category=Category.FIRE,
        language=Language.HI,
    )
    assessment = header.to_assessment()
    assert isinstance(assessment, SeverityAssessment)
    assert assessment.severity == Severity.CRITICAL
    assert assessment.category == Category.FIRE
    assert assessment.language == Language.HI
