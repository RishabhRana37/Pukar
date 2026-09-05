"""
Unit tests for Project Pukar - Intelligence Layer Structured Observability & Health Engine
Verifies per-stage structured tracing, correlation ID tracking, secret redaction,
and real-time intelligence_health() summary analytics.
"""

import json
import time
from unittest.mock import patch
import pytest

from services.backend.src.ml import (
    ReportTrace,
    ScoreResult,
    clear_response_cache,
    get_recent_traces,
    intelligence_health,
    record_report_trace,
    redact_secrets,
    reset_observability_metrics,
    reset_usage_meter,
    score,
    score_async,
)


@pytest.fixture(autouse=True)
def clean_observability_state():
    """Resets observability metrics, usage meters, and caches before each test."""
    clear_response_cache()
    reset_usage_meter()
    reset_observability_metrics()
    yield
    clear_response_cache()
    reset_usage_meter()
    reset_observability_metrics()


def test_report_trace_generated_with_correlation_id():
    """
    Verifies that scored reports generate a structured trace containing a unique correlation ID,
    per-stage latencies, and triage metadata.
    """
    packet = {
        "severity": "critical",
        "regex_score": 85,
        "local_model_score": 80,
        "confidence": 0.90,
        "category": "rescue",
    }
    text = "Building collapsed near market, 3 people trapped under concrete beam."

    custom_corr_id = "corr_emergency_delhi_9912"
    result = score(packet=packet, decrypted_text=text, correlation_id=custom_corr_id)

    assert isinstance(result, ScoreResult)
    assert result.reasoning.get("correlation_id") == custom_corr_id
    assert "stage_latencies_ms" in result.reasoning
    assert "processing_duration_ms" in result.reasoning

    # Verify trace recorded in observability manager
    traces = get_recent_traces(limit=10)
    assert len(traces) >= 1
    trace = traces[0]
    assert trace["correlation_id"] == custom_corr_id
    assert trace["severity"] in ["critical", "warn", "info"]
    assert "stage_latencies_ms" in trace
    assert "guard_ms" in trace["stage_latencies_ms"]
    assert "regex_ms" in trace["stage_latencies_ms"]
    assert "fusion_ms" in trace["stage_latencies_ms"]
    assert "briefing_ms" in trace["stage_latencies_ms"]


def test_intelligence_health_live_aggregations():
    """
    Verifies that intelligence_health() returns live aggregated telemetry including
    p50/p95 stage latencies, Groq availability %, cache hit rate, cost/hour, and abstention rate.
    """
    # Score a few synthetic reports
    for i in range(5):
        packet = {
            "severity": "critical" if i % 2 == 0 else "warn",
            "regex_score": 80 if i % 2 == 0 else 50,
            "local_model_score": 75,
            "confidence": 0.85,
            "category": "rescue" if i % 2 == 0 else "shelter",
        }
        text = f"Test incident report {i}: water rising fast in neighborhood block."
        score(packet=packet, decrypted_text=text)

    # Trigger a cache hit on the last report
    score(packet=packet, decrypted_text=text)

    health = intelligence_health()

    assert health["status"] in ["healthy", "degraded", "down"]
    assert health["total_reports_processed"] == 6
    assert "latency_telemetry_ms" in health
    assert health["latency_telemetry_ms"]["p50_total_ms"] >= 0.0
    assert health["latency_telemetry_ms"]["p95_total_ms"] >= 0.0
    assert "stages" in health["latency_telemetry_ms"]

    # Groq Health
    assert "groq_health" in health
    assert health["groq_health"]["availability_pct"] >= 0.0
    assert "estimated_cost_per_hour_usd" in health["groq_health"]

    # Cache Health
    assert "cache_health" in health
    assert health["cache_health"]["hits"] >= 1
    assert health["cache_health"]["hit_rate_pct"] > 0.0

    # Triage Metrics
    assert "triage_metrics" in health
    assert "abstention_rate_pct" in health["triage_metrics"]
    assert "injection_rate_pct" in health["triage_metrics"]
    assert "false_alarm_rate_pct" in health["triage_metrics"]
    assert "severity_distribution" in health["triage_metrics"]
    assert "category_distribution" in health["triage_metrics"]


def test_secret_redaction_scrubs_keys():
    """
    Verifies that secret redaction recursively masks API keys, bearer tokens,
    and passwords with [REDACTED].
    """
    dirty_payload = {
        "correlation_id": "corr_123",
        "api_key": "gsk_test_secret_1234567890",
        "groq_api_key": "gsk_live_key_abcdef",
        "auth_token": "Bearer eyJhbGciOi...",
        "user": {
            "name": "Dispatcher",
            "password": "super_secret_password",
            "nested_config": {
                "secret": "top_secret_salt",
                "normal_field": "public_data",
            },
        },
        "safe_list": ["item1", {"private_key": "MIIEvgIBADANBg..."}],
    }

    clean_payload = redact_secrets(dirty_payload)

    assert clean_payload["api_key"] == "[REDACTED]"
    assert clean_payload["groq_api_key"] == "[REDACTED]"
    assert clean_payload["auth_token"] == "[REDACTED]"
    assert clean_payload["user"]["password"] == "[REDACTED]"
    assert clean_payload["user"]["nested_config"]["secret"] == "[REDACTED]"
    assert clean_payload["user"]["nested_config"]["normal_field"] == "public_data"
    assert clean_payload["safe_list"][1]["private_key"] == "[REDACTED]"


def test_intelligence_health_json_serializable():
    """
    Verifies that intelligence_health() is strictly JSON-serializable so Harshit
    can expose it directly over an HTTP GET /health/intelligence endpoint.
    """
    # Score one report
    score(
        packet={"severity": "info", "regex_score": 10, "local_model_score": 15, "confidence": 0.9},
        decrypted_text="All family members safe at community center.",
    )

    health = intelligence_health()
    json_str = json.dumps(health, indent=2)

    assert isinstance(json_str, str)
    assert len(json_str) > 100
    parsed = json.loads(json_str)
    assert parsed["status"] in ["healthy", "degraded", "down"]
    assert parsed["total_reports_processed"] == 1
