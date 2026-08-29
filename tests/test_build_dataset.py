import pandas as pd

from ml.datasets.build_dataset import (
    build_final_dataset,
    compute_and_save_class_weights,
    sanitize_text,
    stratified_split,
)
from services.backend.src.ml.contracts import Category, Language, Severity


def test_sanitize_text_strips_pii():
    text_with_pii = (
        "Call me at +91-9876543210 or 9123456789 or email test@crisis.org immediately! "
        "Aadhaar: 1234 5678 9012. Check https://emergency.gov for updates. 4 people trapped."
    )
    sanitized = sanitize_text(text_with_pii)

    assert "+91" not in sanitized
    assert "9876543210" not in sanitized
    assert "9123456789" not in sanitized
    assert "test@crisis.org" not in sanitized
    assert "1234 5678 9012" not in sanitized
    assert "https://" not in sanitized
    assert "4 people trapped." in sanitized


def test_compute_class_weights(tmp_path):
    train_data = pd.DataFrame([
        {"severity": "critical", "category": "rescue", "language": "en"},
        {"severity": "critical", "category": "rescue", "language": "hi"},
        {"severity": "warn", "category": "shelter", "language": "hinglish"},
        {"severity": "info", "category": "other", "language": "en"},
        {"severity": "info", "category": "medical", "language": "hi"},
        {"severity": "info", "category": "fire", "language": "hinglish"},
    ])
    out_yaml = tmp_path / "class_weights.yaml"
    res = compute_and_save_class_weights(train_data, output_path=str(out_yaml))

    assert out_yaml.exists()
    assert "severity_weights" in res
    assert "category_weights" in res
    assert res["severity_weights"]["critical"] > 0
    assert res["category_weights"]["rescue"] > 0


def test_stratified_split_joint_coverage():
    rows = []
    # Create balanced synthetic distribution across all 45 cells (2 samples per cell = 90 rows)
    for s in Severity:
        for c in Category:
            for lang in Language:
                for i in range(2):
                    rows.append({
                        "text": f"Emergency sample {s.value} {c.value} {lang.value} index {i}",
                        "severity": s.value,
                        "category": c.value,
                        "language": lang.value,
                        "source": "test_src",
                    })
    df = pd.DataFrame(rows)

    train_df, val_df, test_df = stratified_split(df, train_ratio=0.80, val_ratio=0.10, test_ratio=0.10)

    # Check split sizes
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert len(train_df) == 72
    assert len(val_df) == 9
    assert len(test_df) == 9

    # Verify all languages exist in every split
    for split_df, name in [(train_df, "train"), (val_df, "val"), (test_df, "test")]:
        assert set(split_df["language"].unique()) == {lang_enum.value for lang_enum in Language}, f"Missing language in {name}"
        assert set(split_df["severity"].unique()) == {s.value for s in Severity}, f"Missing severity in {name}"


def test_build_final_dataset_end_to_end(tmp_path):
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True)

    # Create mock corpus_public.parquet
    pub_data = pd.DataFrame([
        {"text": "Trapped on roof in flood 4 people need boat", "severity": "critical", "category": "rescue", "language": "en", "source": "public_corpus"},
        {"text": "Water entered ground floor need shelter", "severity": "warn", "category": "shelter", "language": "en", "source": "public_corpus"},
        {"text": "Safe at school camp all good", "severity": "info", "category": "other", "language": "en", "source": "public_corpus"},
    ])
    pub_data.to_parquet(proc_dir / "corpus_public.parquet", index=False)

    # Create mock corpus_synth.parquet
    synth_rows = []
    for s in Severity:
        for c in Category:
            for lang in Language:
                for i in range(3):
                    synth_rows.append({
                        "text": f"Disaster SOS text {s.value} {c.value} {lang.value} sample {i}!",
                        "severity": s.value,
                        "category": c.value,
                        "language": lang.value,
                        "source": "groq_synth",
                    })
    pd.DataFrame(synth_rows).to_parquet(proc_dir / "corpus_synth.parquet", index=False)

    out_weights = tmp_path / "class_weights.yaml"
    out_card = tmp_path / "DATASET_CARD.md"

    train_df, val_df, test_df = build_final_dataset(
        processed_dir=str(proc_dir),
        output_dir=str(proc_dir),
        config_weights_path=str(out_weights),
        dataset_card_path=str(out_card),
    )

    # Check parquet splits exist
    assert (proc_dir / "train.parquet").exists()
    assert (proc_dir / "val.parquet").exists()
    assert (proc_dir / "test.parquet").exists()
    assert out_weights.exists()
    assert out_card.exists()

    # Verify dataset card content
    card_text = out_card.read_text(encoding="utf-8")
    assert "Dataset Summary & Split Sizes" in card_text
    assert "Language Distribution" in card_text
    assert "Computed Loss Weight" in card_text
    assert "Quality Controls & Known Limitations" in card_text
