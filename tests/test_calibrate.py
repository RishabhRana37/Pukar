from pathlib import Path

import numpy as np
import pytest

from ml.model.calibrate import (
    apply_temperature,
    compute_ece,
    compute_nll,
    fit_temperature_calibration,
    load_calibration_temperature,
)


def test_apply_temperature_prob():
    probs = np.array([0.7, 0.2, 0.1])

    # T = 1.0
    p1 = apply_temperature(probs, temperature=1.0)
    np.testing.assert_allclose(p1, probs, rtol=1e-4)

    # T = 2.0 -> Softened
    p2 = apply_temperature(probs, temperature=2.0)
    assert p2[0] < p1[0]  # Max prob decreased
    assert p2[2] > p1[2]  # Min prob increased
    assert np.isclose(np.sum(p2), 1.0)

    # T = 0.5 -> Sharpened
    p_sharp = apply_temperature(probs, temperature=0.5)
    assert p_sharp[0] > p1[0]
    assert np.isclose(np.sum(p_sharp), 1.0)

    # Invalid temperature
    with pytest.raises(ValueError):
        apply_temperature(probs, temperature=-1.0)


def test_apply_temperature_batch_and_logits():
    logits = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
    cal_p = apply_temperature(logits, temperature=1.5, is_logits=True)

    assert cal_p.shape == (2, 3)
    np.testing.assert_allclose(np.sum(cal_p, axis=-1), np.ones(2), rtol=1e-5)


def test_compute_nll():
    probs = np.array([[0.9, 0.1, 0.0], [0.1, 0.8, 0.1]])
    labels_int = np.array([0, 1])
    labels_one_hot = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    nll_int = compute_nll(probs, labels_int)
    nll_oh = compute_nll(probs, labels_one_hot)

    assert np.isclose(nll_int, nll_oh, atol=1e-5)
    assert nll_int > 0.0


def test_compute_ece():
    # Perfectly calibrated synthetic sample
    probs = np.array([[0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.8, 0.2]])
    labels = np.array([0, 0, 0, 0, 1])  # 4 out of 5 correct = 80% accuracy, matching 80% confidence
    ece, stats = compute_ece(probs, labels, num_bins=5)
    assert np.isclose(ece, 0.0, atol=1e-4)

    # Overconfident sample with high error
    bad_probs = np.array([[0.99, 0.01], [0.99, 0.01], [0.99, 0.01]])
    bad_labels = np.array([1, 1, 1])  # 0% accuracy vs 99% confidence
    bad_ece, _ = compute_ece(bad_probs, bad_labels, num_bins=5)
    assert bad_ece > 0.90


def test_fit_temperature_calibration_pipeline(tmp_path: Path):
    out_cal_file = tmp_path / "calibration.json"
    result = fit_temperature_calibration(
        output_calibration_path=out_cal_file,
        num_bins=5,
    )

    assert out_cal_file.exists()
    assert "temperature" in result
    assert result["temperature"] > 0.0
    assert result["ece"]["after"] <= result["ece"]["before"]
    assert result["nll"]["after"] <= result["nll"]["before"]

    # Test load helper
    loaded_t = load_calibration_temperature(out_cal_file)
    assert loaded_t == result["temperature"]
