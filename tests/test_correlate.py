import math
import numpy as np
import pytest

from services.backend.src.ml.contracts import CorrelationVerdict
from services.backend.src.ml.correlate import (
    IncidentCorrelator,
    correlate,
    embed,
)


# ==========================================
# 1. Embedding Generator Tests
# ==========================================

def test_embed_returns_normalized_vector():
    text = "Building collapse on 5th avenue, 3 trapped"
    vector = embed(text)

    assert isinstance(vector, list)
    assert len(vector) == 384
    assert all(isinstance(x, float) for x in vector)

    # Assert L2 normalized: ||v||_2 ~= 1.0
    norm = math.sqrt(sum(x * x for x in vector))
    assert abs(norm - 1.0) < 1e-3


def test_embed_batch_returns_multiple_vectors():
    texts = [
        "Flash flood in basement",
        "House fire on 2nd floor",
        "Severe head injury after fall",
    ]
    vectors = embed(texts)

    assert isinstance(vectors, list)
    assert len(vectors) == 3
    for vec in vectors:
        assert len(vec) == 384
        norm = math.sqrt(sum(x * x for x in vec))
        assert abs(norm - 1.0) < 1e-3


# ==========================================
# 2. Semantic Correlation & Deduplication Tests
# ==========================================

def test_correlate_detects_multilingual_duplicates():
    """
    Done when: two differently-worded reports of the same event
    ('building collapsed' / 'imarat gir gayi, log andar' -> canonical_en) return high similarity + is_duplicate=True.
    """
    candidate_canonical = "Commercial building collapsed, multiple people trapped under debris"
    candidate_emb = embed(candidate_canonical)

    candidates = [
        {
            "id": "inc-collapse-881",
            "embedding": candidate_emb,
            "category": "rescue",
            "cluster_hint": "Structural Entrapment Cluster",
        }
    ]

    # Incoming report canonical English working copy (from normalize)
    incoming_canonical = "Building collapsed, people trapped inside under debris, send rescue team"
    incoming_emb = embed(incoming_canonical)

    verdict: CorrelationVerdict = correlate(incoming_emb, candidates, threshold=0.70)

    assert isinstance(verdict, CorrelationVerdict)
    assert verdict.is_duplicate is True
    assert verdict.match_id == "inc-collapse-881"
    assert verdict.similarity >= 0.70
    assert verdict.cluster_hint == "Structural Entrapment Cluster"


def test_correlate_detects_hindi_devanagari_duplicates():
    candidate_canonical = "Commercial building collapsed, multiple people trapped under debris"
    candidate_emb = embed(candidate_canonical)

    candidates = [
        {
            "id": "inc-collapse-881",
            "embedding": candidate_emb,
            "category": "rescue",
            "cluster_hint": "Structural Entrapment Cluster",
        }
    ]

    # Direct Devanagari Hindi input
    hindi_text = "इमारत गिर गई है, लोग मलबे में दबे हुए हैं"
    hindi_emb = embed(hindi_text)

    verdict: CorrelationVerdict = correlate(hindi_emb, candidates, threshold=0.70)

    assert isinstance(verdict, CorrelationVerdict)
    assert verdict.is_duplicate is True
    assert verdict.match_id == "inc-collapse-881"
    assert verdict.similarity >= 0.70


def test_correlate_rejects_unrelated_reports():
    candidate_text = "Flash flood, water rising to 4 feet in residential area"
    candidate_emb = embed(candidate_text)

    candidates = [
        {
            "id": "inc-flood-042",
            "embedding": candidate_emb,
            "category": "rescue",
        }
    ]

    # Unrelated report about minor medical need
    unrelated_text = "Cat stuck in tree, please assist"
    unrelated_emb = embed(unrelated_text)

    verdict = correlate(unrelated_emb, candidates, threshold=0.70)

    assert verdict.is_duplicate is False
    assert verdict.match_id is None
    assert verdict.similarity < 0.70


def test_correlate_picks_highest_similarity_among_multiple_candidates():
    emb_fire = embed("Apartment fire on top floor, smoke spreading")
    emb_flood = embed("Heavy floodwaters entered the hospital ground floor")
    emb_medical = embed("Elderly patient having acute chest pain and cardiac arrest")

    candidates = [
        {"id": "inc-fire-101", "embedding": emb_fire},
        {"id": "inc-flood-102", "embedding": emb_flood},
        {"id": "inc-med-103", "embedding": emb_medical},
    ]

    new_report_canonical = "Residential house caught fire, heavy smoke spreading"
    new_emb = embed(new_report_canonical)

    verdict = correlate(new_emb, candidates, threshold=0.70)

    assert verdict.is_duplicate is True
    assert verdict.match_id == "inc-fire-101"


def test_correlate_empty_candidates_returns_no_match():
    new_emb = embed("Emergency SOS test")
    verdict = correlate(new_emb, [])

    assert verdict.is_duplicate is False
    assert verdict.match_id is None
    assert verdict.similarity == 0.0
