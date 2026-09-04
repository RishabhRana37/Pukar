from pathlib import Path

from ml.eval.evaluate import (
    compute_task_metrics,
    drop_vowels,
    inject_typos,
    run_evaluation,
    truncate_text,
)


def test_robustness_perturbations():
    sample_text = "Ghar me 4 feet paani hai jaldi boat bhejo"

    # 1. Typo injection
    typo_text = inject_typos(sample_text, typo_rate=0.8, seed=42)
    assert isinstance(typo_text, str)
    assert len(typo_text) > 0

    # 2. Vowel dropping
    condensed = drop_vowels(sample_text, seed=42)
    assert isinstance(condensed, str)
    assert len(condensed) <= len(sample_text)
    # Check that words retain first character
    assert condensed.startswith("G")

    # 3. Truncation
    truncated = truncate_text(sample_text, ratio=0.5)
    assert len(truncated.split()) < len(sample_text.split())
    assert truncated == " ".join(sample_text.split()[:4])


def test_compute_task_metrics():
    y_true = ["info", "warn", "critical", "info"]
    y_pred = ["info", "warn", "warn", "info"]
    classes = ["info", "warn", "critical"]

    metrics = compute_task_metrics(y_true, y_pred, classes)

    assert "macro_f1" in metrics
    assert "accuracy" in metrics
    assert "per_class" in metrics
    assert "confusion_matrix" in metrics

    assert metrics["accuracy"] == 0.75
    assert metrics["per_class"]["info"]["precision"] == 1.0
    assert metrics["per_class"]["info"]["recall"] == 1.0
    assert metrics["per_class"]["critical"]["recall"] == 0.0
    assert len(metrics["confusion_matrix"]) == 3


def test_run_evaluation_smoke(tmp_path: Path):
    rep_file = tmp_path / "EVAL_REPORT.md"
    err_file = tmp_path / "errors.csv"

    res = run_evaluation(
        report_path=rep_file,
        errors_path=err_file,
    )

    assert rep_file.exists()
    assert err_file.exists()
    assert "severity" in res
    assert "category" in res
    assert "language_slices" in res
    assert "robustness" in res
    assert res["num_test_samples"] > 0
