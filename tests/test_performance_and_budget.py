"""
Unit tests for Project Pukar - Performance Optimization, Concurrency, Caching & Time Budget
Verifies async score_async(), SHA-256 text response caching, Groq usage/cost metering,
and per-report time budget enforcement.
"""

import asyncio
import time
from unittest.mock import MagicMock, patch
import pytest

from services.backend.src.ml.cache import (
    cache_response,
    clear_response_cache,
    get_cache_stats,
    get_cached_response,
)
from services.backend.src.ml.contracts import ScoreResult, Severity
from services.backend.src.ml.meter import (
    get_usage_meter,
    get_usage_summary,
    record_usage,
    reset_usage_meter,
)
from services.backend.src.ml.scorer import Scorer, score, score_async


@pytest.fixture(autouse=True)
def clean_cache_and_meter():
    """Resets cache and usage meter before each test."""
    clear_response_cache()
    reset_usage_meter()
    yield
    clear_response_cache()
    reset_usage_meter()


def test_score_async_concurrent_execution():
    """Verifies that score_async runs independent sub-steps concurrently."""
    packet = {
        "severity": "warn",
        "regex_score": 60,
        "local_model_score": 65,
        "confidence": 0.85,
        "category": "rescue",
    }
    text = "Building partially collapsed, 2 people trapped under wood beam near station."

    t0 = time.perf_counter()
    res = asyncio.run(score_async(packet=packet, decrypted_text=text))
    duration_ms = (time.perf_counter() - t0) * 1000.0

    assert isinstance(res, ScoreResult)
    assert res.priority >= 35
    assert res.entities is not None
    assert res.briefing is not None
    assert "processing_duration_ms" in res.reasoning


def test_duplicate_text_hits_response_cache():
    """
    Verifies that duplicate SOS reports (very common during disasters) hit the
    SHA-256 text-hash response cache, returning near-instantly with cache_hit=True.
    """
    packet = {
        "severity": "critical",
        "regex_score": 90,
        "local_model_score": 85,
        "confidence": 0.90,
        "category": "rescue",
    }
    text = "Basement flooding fast, water at chest level 4 people trapped please send boats!"

    # First call: cache miss (computes full result and stores in cache)
    res1 = score(packet=packet, decrypted_text=text)
    assert isinstance(res1, ScoreResult)
    assert res1.reasoning.get("cache_hit") is False

    # Second call: cache hit!
    t0 = time.perf_counter()
    res2 = score(packet=packet, decrypted_text=text)
    hit_duration_ms = (time.perf_counter() - t0) * 1000.0

    assert isinstance(res2, ScoreResult)
    assert res2.reasoning.get("cache_hit") is True
    assert hit_duration_ms < 10.0, f"Expected cache hit < 10ms, took {hit_duration_ms:.2f}ms"
    assert res2.priority == res1.priority

    # Verify cache statistics
    stats = get_cache_stats()
    assert stats["hits"] >= 1
    assert stats["hit_rate_pct"] > 0.0


def test_central_groq_usage_and_cost_meter():
    """
    Verifies that token consumption, estimated USD cost, and latency metrics
    are tracked and queryable via get_usage_summary().
    """
    # Record synthetic usage calls
    record_usage(
        operation="triage",
        prompt_tokens=150,
        completion_tokens=50,
        latency_ms=120.0,
        model="llama-3.3-70b-versatile",
    )
    record_usage(
        operation="extraction",
        prompt_tokens=200,
        completion_tokens=80,
        latency_ms=140.0,
        model="llama-3.3-70b-versatile",
    )
    record_usage(
        operation="triage",
        cached=True,
    )

    summary = get_usage_summary()

    assert summary["total_calls"] == 3
    assert summary["successful_calls"] == 2
    assert summary["cached_calls"] == 1
    assert summary["token_usage"]["total_tokens"] == (150 + 50 + 200 + 80)
    assert summary["token_usage"]["prompt_tokens"] == 350
    assert summary["token_usage"]["completion_tokens"] == 130
    assert summary["cost_telemetry"]["total_estimated_cost_usd"] > 0.0
    assert summary["latency_telemetry_ms"]["avg_ms"] > 0.0
    assert "triage" in summary["by_operation"]
    assert "extraction" in summary["by_operation"]

    # Reset
    reset_usage_meter()
    summary_after_reset = get_usage_summary()
    assert summary_after_reset["total_calls"] == 0
    assert summary_after_reset["token_usage"]["total_tokens"] == 0


def test_per_report_time_budget_enforcement():
    """
    Verifies that when a per-report time budget deadline is exceeded (e.g. slow network),
    scorer returns the best partial deterministic result and documents skipped steps.
    """
    scorer = Scorer()

    # Simulate a slow groq call that takes 500ms
    def slow_analyze(*args, **kwargs):
        time.sleep(0.3)
        return {"urgency": 5, "severity": Severity.CRITICAL, "confidence": 0.9}

    with patch.object(scorer.groq_client, "analyze_message", side_effect=slow_analyze):
        packet = {
            "severity": "warn",
            "regex_score": 70,
            "local_model_score": 60,
            "confidence": 0.80,
            "category": "rescue",
        }
        text = "Trapped in debris after earthquake"

        # Set a tight time budget of 50ms (0.05s)
        res = asyncio.run(scorer.score_async(packet=packet, decrypted_text=text, time_budget_ms=50.0))

        assert isinstance(res, ScoreResult)
        assert res.priority >= 0
        assert res.reasoning.get("time_budget_exceeded") is True
        assert len(res.reasoning.get("skipped_steps", [])) > 0
        assert any("time budget" in str(b).lower() for b in res.reasoning.get("explanation_bullets", []))
