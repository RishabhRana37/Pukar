from pathlib import Path

import pandas as pd
import yaml

from ml.data_gen.generate import SyntheticCrisisGenerator, generate
from services.backend.src.ml.contracts import Category, Language, Severity


def test_data_gen_config_loading():
    config_file = Path("ml/configs/data_gen.yaml")
    assert config_file.exists(), "ml/configs/data_gen.yaml must exist"

    with open(config_file, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert "generation" in cfg
    assert "grid" in cfg
    assert set(cfg["grid"]["severities"]) == {s.value for s in Severity}
    assert set(cfg["grid"]["categories"]) == {c.value for c in Category}
    assert set(cfg["grid"]["languages"]) == {lang.value for lang in Language}


def test_prompt_builder_multilingual():
    gen = SyntheticCrisisGenerator()
    
    # English prompt test
    sys_p, usr_p = gen._build_prompt(Severity.CRITICAL, Category.RESCUE, Language.EN, 3)
    assert "English" in usr_p
    assert "CRITICAL" in usr_p
    assert "RESCUE" in usr_p

    # Hindi prompt test
    sys_p, usr_p = gen._build_prompt(Severity.WARN, Category.MEDICAL, Language.HI, 3)
    assert "Hindi in Devanagari" in usr_p
    assert "WARN" in usr_p
    assert "MEDICAL" in usr_p

    # Hinglish prompt test
    sys_p, usr_p = gen._build_prompt(Severity.INFO, Category.OTHER, Language.HINGLISH, 3)
    assert "Hinglish" in usr_p
    assert "INFO" in usr_p
    assert "OTHER" in usr_p


def test_generate_full_grid_execution(tmp_path):
    out_parquet = tmp_path / "processed" / "corpus_synth.parquet"
    
    # Custom config for fast test execution (samples_per_cell=2)
    test_config = tmp_path / "test_data_gen.yaml"
    cfg_data = {
        "generation": {
            "model": "llama-3.1-8b-instant",
            "samples_per_cell": 2,
            "temperature": 0.8,
            "max_retries": 2,
            "backoff_factor": 1.5,
            "delay_between_calls_sec": 0.0,
        },
        "output": {
            "parquet_path": str(out_parquet),
            "append_mode": False,
        },
        "pricing": {
            "cost_per_1m_prompt_tokens": 0.05,
            "cost_per_1m_completion_tokens": 0.08,
        },
        "grid": {
            "severities": ["info", "warn", "critical"],
            "categories": ["rescue", "medical", "fire", "shelter", "other"],
            "languages": ["en", "hi", "hinglish"],
        }
    }
    with open(test_config, "w", encoding="utf-8") as f:
        yaml.dump(cfg_data, f)

    df = generate(config_path=str(test_config))

    assert out_parquet.exists()
    # 3 severities * 5 categories * 3 languages * 2 samples = 90 rows
    assert len(df) == 90
    assert list(df.columns) == ["text", "severity", "category", "language", "source"]
    assert (df["source"] == "groq_gen").all()

    # Verify all enum values
    valid_severities = {s.value for s in Severity}
    assert set(df["severity"].unique()).issubset(valid_severities)

    valid_categories = {c.value for c in Category}
    assert set(df["category"].unique()).issubset(valid_categories)

    valid_languages = {lang.value for lang in Language}
    assert set(df["language"].unique()).issubset(valid_languages)

    # Verify non-empty texts
    assert (df["text"].str.len() > 5).all()

    # Read back parquet directly to ensure serialization integrity
    read_df = pd.read_parquet(out_parquet)
    assert len(read_df) == 90
