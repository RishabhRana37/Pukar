"""
Unit tests for Project Pukar - Zone Escalation & Trend Analysis Module (trend.py)
Verifies sliding-window arrival rate, acceleration dynamics, burst detection,
and YAML configuration responsiveness.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import pytest
import yaml

from services.backend.src.ml.contracts import EscalationResult, EscalationState
from services.backend.src.ml.trend import (
    DEFAULT_CONFIG,
    _parse_timestamp,
    escalation,
    load_trend_config,
)


def test_trend_empty_and_single_report():
    """Verifies that empty and single report sequences return safe baseline outputs."""
    # Empty
    res_empty = escalation([])
    assert isinstance(res_empty, EscalationResult)
    assert res_empty.rate_per_min == 0.0
    assert res_empty.acceleration == 0.0
    assert res_empty.escalation_signal == 0.0
    assert res_empty.state_hint == EscalationState.QUIET.value
    assert res_empty.report_count == 0

    # Dict subscript access
    assert res_empty["rate_per_min"] == 0.0
    assert res_empty["escalation_signal"] == 0.0
    assert isinstance(res_empty.to_dict(), dict)

    # Single report
    now = 1700000000.0
    res_single = escalation([now], reference_time=now)
    assert res_single.report_count == 1
    assert res_single.rate_per_min > 0.0
    assert res_single.acceleration == 0.0
    assert res_single.escalation_signal < 0.20
    assert res_single.state_hint in [EscalationState.QUIET.value, EscalationState.STEADY.value]


def test_steady_trickle_stays_low_signal():
    """
    Verifies that a steady, spaced-out trickle of reports (e.g. 1 report every 4 minutes)
    yields a low escalation signal and steady/quiet state hint.
    """
    base_time = 1700000000.0
    # 5 reports spread across 20 minutes (1 report every 4 mins = 240s)
    timestamps = [base_time - (4 - i) * 240.0 for i in range(5)]
    ref_time = base_time

    res = escalation(timestamps, reference_time=ref_time)

    assert isinstance(res, EscalationResult)
    # Rate in recent 5 min window (at most 2 reports) is ~0.4/min
    assert res.rate_per_min <= 0.6
    # Acceleration is low or near zero because arrival spacing was uniform
    assert res.acceleration <= 0.3
    # Escalation signal should remain low
    assert res.escalation_signal < 0.30
    assert res.state_hint in [EscalationState.QUIET.value, EscalationState.STEADY.value]


def test_accelerating_burst_yields_high_escalation_signal():
    """
    Verifies the 'zone ignites' demo beat:
    A quiet baseline followed by a sudden accelerating burst of reports in the recent window
    triggers high rate, positive acceleration, burst bonus, and 'ignited' / 'surging' state.
    """
    base_time = 1700000000.0
    # 1 report 12 minutes ago (prior window baseline)
    prior_reports = [base_time - 720.0]
    # Sudden concentrated burst: 10 reports within the last 120 seconds (recent window)
    recent_burst = [base_time - 120.0 + (i * 12.0) for i in range(10)]
    all_reports = prior_reports + recent_burst

    res = escalation(all_reports, reference_time=base_time)

    assert isinstance(res, EscalationResult)
    # 10 reports in 5 mins -> rate = 2.0 reports/min
    assert res.rate_per_min >= 1.8
    # Prior window had only 1 report in 10 mins (0.1/min), so acceleration is strong
    assert res.acceleration >= 1.5
    # Signal should be high (>= 0.70)
    assert res.escalation_signal >= 0.70
    # State hint should indicate surging or ignited
    assert res.state_hint in [EscalationState.IGNITED.value, EscalationState.SURGING.value]


def test_decelerating_traffic_cools_down():
    """
    Verifies that when a flurry occurred earlier (in prior window) but stopped in the recent window,
    acceleration is negative and escalation signal drops.
    """
    base_time = 1700000000.0
    # 8 reports between 14 and 8 minutes ago (prior baseline window)
    prior_flurry = [base_time - 840.0 + (i * 40.0) for i in range(8)]
    # Only 1 report in the recent 5 minutes
    recent_quiet = [base_time - 60.0]
    all_reports = prior_flurry + recent_quiet

    res = escalation(all_reports, reference_time=base_time)

    # Prior rate was 8 / 10 = 0.8/min, recent rate is 1 / 5 = 0.2/min
    assert res.acceleration < 0.0
    # Signal should be damped due to negative acceleration
    assert res.escalation_signal < 0.25
    assert res.state_hint in [EscalationState.QUIET.value, EscalationState.STEADY.value]


def test_flexible_timestamp_formats():
    """
    Verifies that ISO strings, datetime objects (naive and timezone-aware),
    millisecond epoch integers, and standard float timestamps are all accepted and parsed.
    """
    dt_now = datetime(2026, 9, 5, 12, 0, 0, tzinfo=timezone.utc)
    ts_now = dt_now.timestamp()

    mixed_inputs = [
        dt_now - timedelta(minutes=10),                 # datetime object
        (ts_now - 480) * 1000,                          # millisecond integer
        "2026-09-05T11:55:00Z",                         # ISO 8601 UTC string
        (ts_now - 120),                                 # float epoch seconds
        "2026-09-05T11:59:30+00:00",                    # ISO 8601 offset string
        "invalid_timestamp_junk",                       # unparseable string (should be skipped)
        None,                                           # None (should be skipped)
    ]

    res = escalation(mixed_inputs, reference_time=dt_now)
    assert isinstance(res, EscalationResult)
    assert res.report_count == 5
    assert res.recent_count >= 2


def test_timestamp_parser_helper():
    """Directly tests the _parse_timestamp helper utility for edge cases."""
    assert _parse_timestamp(None) is None
    assert _parse_timestamp("not a date") is None
    assert _parse_timestamp(1700000000) == 1700000000.0
    # Millisecond timestamp (> 1e11)
    assert _parse_timestamp(1700000000000) == 1700000000.0
    # ISO string
    assert _parse_timestamp("2026-01-01T00:00:00Z") is not None
    # Datetime
    dt = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert _parse_timestamp(dt) == dt.timestamp()


def test_trend_yaml_config_modifies_behavior(tmp_path):
    """
    Verifies that changing thresholds and weights in trend.yaml
    visibly and deterministically alters rate scaling and state hints.
    """
    # Custom config with very low saturation rate (so even 2 reports/min is full saturation)
    custom_cfg = {
        "sliding_windows": {
            "recent_window_seconds": 300.0,
            "prior_window_seconds": 900.0,
            "min_reports_for_acceleration": 1,
        },
        "rate_scaling": {
            "saturation_rate_per_min": 1.0,
            "rate_weight": 0.90,
            "acceleration_weight": 0.10,
        },
        "acceleration_scaling": {
            "saturation_acceleration": 1.0,
            "deceleration_damping": 0.50,
        },
        "burst_detection": {
            "burst_interval_seconds": 30.0,
            "min_burst_cluster_size": 2,
            "burst_signal_bonus": 0.20,
        },
        "state_thresholds": {
            "ignited": 0.60,
            "surging": 0.40,
            "escalating": 0.20,
            "steady": 0.05,
            "quiet": 0.0,
        },
    }

    cfg_file = tmp_path / "custom_trend.yaml"
    cfg_file.write_text(yaml.dump(custom_cfg))

    base_time = 1700000000.0
    # 5 reports in 5 minutes -> 1.0 report/min
    timestamps = [base_time - (4 - i) * 60.0 for i in range(5)]

    res_default = escalation(timestamps, reference_time=base_time)
    res_custom = escalation(timestamps, reference_time=base_time, config_path=str(cfg_file))

    # Under custom config with low saturation, signal is higher and triggers ignited sooner
    assert res_custom.escalation_signal > res_default.escalation_signal
    assert res_custom.state_hint in [EscalationState.IGNITED.value, EscalationState.SURGING.value]
