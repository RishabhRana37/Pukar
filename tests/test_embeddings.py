import json
from pathlib import Path

import numpy as np
import pytest

from ml.model.embeddings import (
    build_and_save_embeddings,
    build_embedding_matrix,
    load_embedding_matrix,
    load_glove_vectors,
    save_embedding_matrix,
)


@pytest.fixture
def mock_vocab_path(tmp_path: Path) -> Path:
    vocab_data = {
        "vocab_size": 10,
        "max_seq_len": 64,
        "pad_token": "<PAD>",
        "unk_token": "<UNK>",
        "vocab": {
            "<PAD>": 0,
            "<UNK>": 1,
            "water": 2,
            "flood": 3,
            "पानी": 4,
            "मकान": 5,
            "fase": 6,
            "help": 7,
            "fire": 8,
            "rescue": 9,
        },
    }
    vocab_file = tmp_path / "vocab.json"
    with open(vocab_file, "w", encoding="utf-8") as f:
        json.dump(vocab_data, f, ensure_ascii=False)
    return vocab_file


@pytest.fixture
def mock_glove_25d_path(tmp_path: Path) -> Path:
    # 25-dimensional dummy GloVe file with 4 matching words
    glove_lines = [
        "water " + " ".join([f"{0.1 * i:.4f}" for i in range(25)]),
        "flood " + " ".join([f"{0.2 * i:.4f}" for i in range(25)]),
        "fire " + " ".join([f"{0.3 * i:.4f}" for i in range(25)]),
        "rescue " + " ".join([f"{0.4 * i:.4f}" for i in range(25)]),
        # Malformed / mismatch dimension line (should be skipped)
        "badword 0.1 0.2 0.3",
    ]
    glove_file = tmp_path / "glove.twitter.27B.25d.txt"
    with open(glove_file, "w", encoding="utf-8") as f:
        f.write("\n".join(glove_lines))
    return glove_file


def test_load_glove_vectors(mock_glove_25d_path: Path):
    vectors = load_glove_vectors(mock_glove_25d_path, expected_dim=25)
    assert len(vectors) == 4
    assert "water" in vectors
    assert "flood" in vectors
    assert "fire" in vectors
    assert "rescue" in vectors
    assert "badword" not in vectors
    assert vectors["water"].shape == (25,)


def test_load_glove_vectors_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_glove_vectors("non_existent_glove_path.txt", expected_dim=25)


def test_build_embedding_matrix_with_glove(mock_vocab_path: Path, mock_glove_25d_path: Path):
    matrix, stats = build_embedding_matrix(
        vocab_path=mock_vocab_path,
        glove_path=mock_glove_25d_path,
        embedding_dim=25,
        random_variance=0.05,
        seed=42,
    )

    # 1. Shape check
    assert matrix.shape == (10, 25)
    assert matrix.dtype == np.float32

    # 2. <PAD> token (index 0) must be exactly zeros
    assert np.all(matrix[0] == 0.0)

    # 3. Matched pretrained tokens should match GloVe vectors
    glove_vectors = load_glove_vectors(mock_glove_25d_path, expected_dim=25)
    np.testing.assert_allclose(matrix[2], glove_vectors["water"], rtol=1e-5)
    np.testing.assert_allclose(matrix[3], glove_vectors["flood"], rtol=1e-5)
    np.testing.assert_allclose(matrix[8], glove_vectors["fire"], rtol=1e-5)
    np.testing.assert_allclose(matrix[9], glove_vectors["rescue"], rtol=1e-5)

    # 4. Hindi & Hinglish OOV tokens (indices 4, 5, 6) must have random initialization
    assert not np.all(matrix[4] == 0.0)
    assert not np.all(matrix[5] == 0.0)
    assert not np.all(matrix[6] == 0.0)
    # Variance should be small (< 0.2)
    assert np.std(matrix[4]) < 0.2
    assert np.std(matrix[5]) < 0.2

    # 5. Coverage stats check
    assert stats["vocab_size"] == 10
    assert stats["embedding_dim"] == 25
    assert stats["pretrained_matched_count"] == 4
    assert stats["oov_or_hindi_count"] == 4
    assert stats["special_tokens_count"] == 2
    assert stats["coverage_percentage"] == 50.0


def test_build_embedding_matrix_50d(mock_vocab_path: Path, tmp_path: Path):
    glove_lines = [
        "water " + " ".join([f"{0.05 * i:.4f}" for i in range(50)]),
    ]
    glove_file = tmp_path / "glove.twitter.50d.txt"
    with open(glove_file, "w", encoding="utf-8") as f:
        f.write("\n".join(glove_lines))

    matrix, stats = build_embedding_matrix(
        vocab_path=mock_vocab_path,
        glove_path=glove_file,
        embedding_dim=50,
    )
    assert matrix.shape == (10, 50)
    assert stats["embedding_dim"] == 50
    assert stats["pretrained_matched_count"] == 1


def test_save_and_load_embedding_matrix(tmp_path: Path):
    test_matrix = np.random.randn(50, 25).astype(np.float32)
    out_file = tmp_path / "test_embeddings.npy"

    saved_path = save_embedding_matrix(test_matrix, out_file)
    assert saved_path.exists()

    loaded = load_embedding_matrix(out_file)
    np.testing.assert_array_almost_equal(test_matrix, loaded)


def test_build_and_save_embeddings_integration(mock_vocab_path: Path, tmp_path: Path):
    out_npy = tmp_path / "embedding_matrix.npy"
    matrix, stats = build_and_save_embeddings(
        vocab_path=mock_vocab_path,
        output_path=out_npy,
        embedding_dim=25,
    )
    assert out_npy.exists()
    assert matrix.shape == (10, 25)
    assert stats["vocab_size"] == 10
