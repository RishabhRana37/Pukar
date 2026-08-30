from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.model.teacher import (
    GroqTeacher,
    TransformerTeacher,
    apply_temperature,
    generate_soft_labels,
)


def test_apply_temperature():
    raw_probs = [0.8, 0.15, 0.05]

    # T = 1.0 -> same relative probabilities
    p1 = apply_temperature(raw_probs, temperature=1.0)
    assert len(p1) == 3
    assert np.isclose(sum(p1), 1.0, atol=1e-4)
    assert p1[0] > p1[1] > p1[2]

    # T = 2.0 -> softened distribution (higher entropy)
    p2 = apply_temperature(raw_probs, temperature=2.0)
    assert len(p2) == 3
    assert np.isclose(sum(p2), 1.0, atol=1e-4)
    assert p2[0] < p1[0]  # Max prob decreased
    assert p2[2] > p1[2]  # Min prob increased

    # Invalid temperature
    with pytest.raises(ValueError):
        apply_temperature(raw_probs, temperature=-1.0)


def test_groq_teacher_cached(tmp_path: Path):
    cache_data = {
        "text": ["Trapped in flood waters", "Safe in relief camp"],
        "severity": ["critical", "info"],
        "category": ["rescue", "other"],
        "language": ["en", "en"],
        "prob_info": [0.05, 0.80],
        "prob_warn": [0.15, 0.15],
        "prob_critical": [0.80, 0.05],
        "prob_rescue": [0.70, 0.05],
        "prob_medical": [0.10, 0.05],
        "prob_fire": [0.05, 0.05],
        "prob_shelter": [0.10, 0.15],
        "prob_other": [0.05, 0.70],
    }
    cache_file = tmp_path / "cache.parquet"
    pd.DataFrame(cache_data).to_parquet(cache_file, index=False)

    teacher = GroqTeacher(cache_path=cache_file, temperature=1.0)
    sev_probs, cat_probs = teacher.get_soft_labels("Trapped in flood waters")

    assert len(sev_probs) == 3
    assert len(cat_probs) == 5
    assert np.isclose(sum(sev_probs), 1.0, atol=1e-4)
    assert np.isclose(sum(cat_probs), 1.0, atol=1e-4)
    assert sev_probs[2] == 0.8  # prob_critical


def test_groq_teacher_missing_text_fallback(tmp_path: Path):
    teacher = GroqTeacher(cache_path=None, temperature=2.0)
    sev_probs, cat_probs = teacher.get_soft_labels("Some novel emergency text without cache")

    assert len(sev_probs) == 3
    assert len(cat_probs) == 5
    assert np.isclose(sum(sev_probs), 1.0, atol=1e-4)
    assert np.isclose(sum(cat_probs), 1.0, atol=1e-4)


def test_generate_soft_labels_mode_a(tmp_path: Path):
    train_data = {
        "text": [
            "Ghar me 4 feet pani hai jaldi boat bhejo",
            "Suffering from severe bleeding need tourniquet",
            "Safe at school camp all good",
        ],
        "severity": ["critical", "critical", "info"],
        "category": ["rescue", "medical", "other"],
        "language": ["hinglish", "en", "en"],
        "source": ["groq_gen", "groq_gen", "groq_gen"],
    }
    train_file = tmp_path / "train.parquet"
    pd.DataFrame(train_data).to_parquet(train_file, index=False)

    out_file = tmp_path / "train_soft.parquet"
    df_soft = generate_soft_labels(
        input_path=train_file,
        output_path=out_file,
        mode="groq",
        temperature=2.0,
    )

    assert out_file.exists()
    assert len(df_soft) == 3
    assert "soft_severity" in df_soft.columns
    assert "soft_category" in df_soft.columns

    for row in df_soft.itertuples():
        assert len(row.soft_severity) == 3
        assert len(row.soft_category) == 5
        assert np.isclose(sum(row.soft_severity), 1.0, atol=1e-4)
        assert np.isclose(sum(row.soft_category), 1.0, atol=1e-4)


def test_transformer_teacher_guarded_dependency():
    # If torch or transformers is not installed, verify it raises ImportError with helpful message
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        # If installed, verify it instantiates
        teacher = TransformerTeacher()
        assert teacher is not None
    except ImportError:
        with pytest.raises(ImportError) as exc_info:
            TransformerTeacher()
        assert "pip install torch transformers" in str(exc_info.value)
