import json
from pathlib import Path

import pytest
import yaml

from ml.export.bundle import (
    assemble_handoff_bundle,
    assert_label_consistency,
    generate_tokenizer_test_vectors,
)
from ml.tokenizer.tokenizer import CrisisTokenizer


def test_assert_label_consistency_valid():
    labels_path = "services/backend/src/ml/configs/labels.yaml"
    # Should pass without raising
    assert_label_consistency(labels_path)


def test_assert_label_consistency_invalid(tmp_path: Path):
    bad_labels_file = tmp_path / "bad_labels.yaml"
    bad_data = {
        "severity": [
            {"id": "critical", "index": 0},  # Wrong order (should be info: 0)
            {"id": "warn", "index": 1},
            {"id": "info", "index": 2},
        ],
        "category": [
            {"id": "rescue", "index": 0},
            {"id": "medical", "index": 1},
            {"id": "fire", "index": 2},
            {"id": "shelter", "index": 3},
            {"id": "other", "index": 4},
        ],
        "language": [
            {"id": "en"},
            {"id": "hi"},
            {"id": "hinglish"},
        ],
    }
    with open(bad_labels_file, "w", encoding="utf-8") as f:
        yaml.dump(bad_data, f)

    with pytest.raises(AssertionError):
        assert_label_consistency(bad_labels_file)


def test_generate_tokenizer_test_vectors(tmp_path: Path):
    out_file = tmp_path / "tokenizer_test_vectors.json"
    tokenizer = CrisisTokenizer()
    tokenizer.load_vocab("ml/tokenizer/vocab.json")

    generate_tokenizer_test_vectors(tokenizer, out_file)
    assert out_file.exists()

    with open(out_file, encoding="utf-8") as f:
        data = json.load(f)
    assert "test_vectors" in data
    assert len(data["test_vectors"]) > 0
    assert data["max_seq_len"] == 64


def test_assemble_handoff_bundle_smoke(tmp_path: Path):
    handoff_out = tmp_path / "handoff"
    res = assemble_handoff_bundle(handoff_dir=handoff_out)

    assert handoff_out.exists()
    assert len(res["files"]) == 10

    expected_files = [
        "pukar_severity_int8.tflite",
        "vocab.json",
        "PREPROCESSING_SPEC.md",
        "tokenizer_test_vectors.json",
        "regex_rules.yaml",
        "regex_test_vectors.json",
        "labels.yaml",
        "inference_test_vectors.json",
        "INTEGRATION_README.md",
        "MODEL_CARD.md",
    ]

    for fname in expected_files:
        assert (handoff_out / fname).exists()
