from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from ml.model.train import (
    compute_kl_divergence_kd,
    compute_weighted_categorical_crossentropy,
    load_class_weights,
    prepare_dataset_arrays,
    train_student_model,
)
from ml.tokenizer.tokenizer import CrisisTokenizer
from services.backend.src.ml.regex_engine import RegexEngine


def test_load_class_weights():
    weights_path = "ml/configs/class_weights.yaml"
    sev_weights, cat_weights = load_class_weights(weights_path)
    assert len(sev_weights) == 3
    assert len(cat_weights) == 5
    assert all(w > 0 for w in sev_weights)
    assert all(w > 0 for w in cat_weights)


def test_prepare_dataset_arrays():
    tokenizer = CrisisTokenizer()
    tokenizer.load_vocab("ml/tokenizer/vocab.json")
    regex_engine = RegexEngine()

    sample_df = pd.DataFrame(
        {
            "text": ["Flooding in basement please rescue", "मकान की छत गिर गई है"],
            "severity": ["critical", "critical"],
            "category": ["rescue", "rescue"],
            "language": ["en", "hi"],
            "soft_severity": [[0.1, 0.2, 0.7], [0.05, 0.15, 0.8]],
            "soft_category": [
                [0.6, 0.1, 0.1, 0.1, 0.1],
                [0.7, 0.1, 0.05, 0.05, 0.1],
            ],
        }
    )

    data = prepare_dataset_arrays(sample_df, tokenizer, regex_engine)

    assert data["token_ids"].shape == (2, 64)
    assert data["aux_features"].shape == (2, 2)
    assert data["y_sev_hard"].shape == (2, 3)
    assert data["y_cat_hard"].shape == (2, 5)
    assert data["y_sev_soft"].shape == (2, 3)
    assert data["y_cat_soft"].shape == (2, 5)
    assert len(data["languages"]) == 2


def test_distillation_losses():
    y_true_hard = tf.constant([[0.0, 1.0, 0.0]], dtype=tf.float32)
    y_pred_probs = tf.constant([[0.1, 0.7, 0.2]], dtype=tf.float32)
    class_weights = tf.constant([1.0, 1.0, 1.0], dtype=tf.float32)
    teacher_soft = tf.constant([[0.15, 0.70, 0.15]], dtype=tf.float32)

    hard_loss = compute_weighted_categorical_crossentropy(y_true_hard, y_pred_probs, class_weights)
    soft_loss = compute_kl_divergence_kd(teacher_soft, y_pred_probs, temperature=2.0)

    assert float(hard_loss.numpy()) > 0.0
    assert float(soft_loss.numpy()) >= 0.0
    assert not np.isnan(float(hard_loss.numpy()))
    assert not np.isnan(float(soft_loss.numpy()))


def test_train_smoke_run(tmp_path: Path):
    model, res = train_student_model(
        override_epochs=2,
        override_batch_size=8,
        override_lr=0.005,
    )
    assert model is not None
    assert "best_epoch" in res
    assert "final_metrics" in res
    assert Path(res["save_path"]).exists()
