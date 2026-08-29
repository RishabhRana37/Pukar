import pandas as pd

from ml.data_gen.autolabel import (
    AutoLabelOracle,
    auto_label_corpus,
    compute_text_hash,
    normalize_text_for_dedup,
)
from services.backend.src.ml.contracts import Category, Severity


def test_deduplication_hashing():
    t1 = "  Roof collapsed in flood, 4 people trapped!  "
    t2 = "roof collapsed in flood 4 people trapped"
    t3 = "Pani badh gaya hai ghar me"

    assert normalize_text_for_dedup(t1) == normalize_text_for_dedup(t2)
    assert compute_text_hash(t1) == compute_text_hash(t2)
    assert compute_text_hash(t1) != compute_text_hash(t3)


def test_oracle_soft_probabilities_normalization():
    oracle = AutoLabelOracle()
    text = "Building collapsed 2 people trapped under debris bleeding profusely"
    res = oracle.query_teacher(text)

    assert res["severity"] in [s.value for s in Severity]
    assert res["category"] in [c.value for c in Category]

    # Validate soft probability distributions
    sev_probs = res["severity_probs"]
    assert set(sev_probs.keys()) == {"info", "warn", "critical"}
    assert abs(sum(sev_probs.values()) - 1.0) < 0.01

    cat_probs = res["category_probs"]
    assert set(cat_probs.keys()) == {"rescue", "medical", "fire", "shelter", "other"}
    assert abs(sum(cat_probs.values()) - 1.0) < 0.01


def test_weak_supervision_polar_disagreement():
    oracle = AutoLabelOracle()
    # Mock a text where Regex evaluates as critical (trapped keywords)
    text = "Roof collapsed 4 people trapped under concrete rubble!"
    
    # Teacher says info (polar disagreement)
    teacher_polar_info = {
        "severity": "info",
        "category": "other",
        "language": "en",
        "confidence": 0.9,
        "rationale": "Mock test",
        "severity_probs": {"info": 0.9, "warn": 0.1, "critical": 0.0},
        "category_probs": {"rescue": 0.0, "medical": 0.0, "fire": 0.0, "shelter": 0.0, "other": 1.0},
    }

    agreed, reason, r_eval = oracle.check_weak_supervision_agreement(text, teacher_polar_info)
    assert not agreed
    assert "POLAR_SEVERITY_DISAGREEMENT" in reason
    assert r_eval["severity"] == Severity.CRITICAL


def test_autolabel_corpus_end_to_end(tmp_path):
    sample_texts = [
        "Roof collapsed in flood 4 people trapped under rubble!",
        "Roof collapsed in flood, 4 people trapped under rubble!",  # Near-duplicate
        "We reached relief shelter safely all okay",
        "Drinking water and rations completely exhausted need food",
        "मकान की छत गिर गई है 3 लोग मलबे में दबे हैं",
        "Pani ghar me aa gaya hai boat bhejo",
    ]

    out_labeled = tmp_path / "processed" / "corpus_autolabeled.parquet"
    out_review = tmp_path / "processed" / "review_queue.parquet"

    labeled_df, review_df = auto_label_corpus(
        input_data=sample_texts,
        output_path=str(out_labeled),
        review_queue_path=str(out_review),
        delay_sec=0.0,
    )

    assert out_labeled.exists()
    assert out_review.exists()

    # Deduplicated 6 samples -> 5 unique texts
    assert len(labeled_df) + len(review_df) == 5

    # Check required schema and soft label columns in labeled_df
    required_cols = [
        "text", "severity", "category", "language", "confidence", "rationale",
        "prob_info", "prob_warn", "prob_critical", "prob_rescue", "prob_medical", "prob_fire", "prob_shelter", "prob_other", "source"
    ]
    for col in required_cols:
        assert col in labeled_df.columns

    # Verify probability bounds
    assert (labeled_df["prob_critical"] >= 0.0).all() and (labeled_df["prob_critical"] <= 1.0).all()
    assert (labeled_df["prob_rescue"] >= 0.0).all() and (labeled_df["prob_rescue"] <= 1.0).all()

    # Read back parquet
    read_labeled = pd.read_parquet(out_labeled)
    assert len(read_labeled) == len(labeled_df)
