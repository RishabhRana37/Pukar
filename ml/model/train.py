"""
Project Pukar - On-Device Student Model Training Pipeline
Trains the multi-task crisis classifier on synthesized and labeled multilingual datasets.
"""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from ml.model.architecture import build_crisis_classifier
from ml.tokenizer.tokenizer import CrisisTokenizer

SEVERITY_MAP = {"info": 0, "warn": 1, "critical": 2}
INV_SEVERITY_MAP = {0: "info", 1: "warn", 2: "critical"}

CATEGORY_MAP = {"rescue": 0, "medical": 1, "fire": 2, "shelter": 3, "other": 4}
INV_CATEGORY_MAP = {v: k for k, v in CATEGORY_MAP.items()}


def train_model(
    data_path: str = "ml/datasets/crisis_train.jsonl",
    vocab_path: str = "ml/tokenizer/vocab.json",
    saved_model_dir: str = "ml/model/saved_model",
    epochs: int = 15,
    batch_size: int = 8,
) -> tf.keras.Model:
    data_file = Path(data_path)
    if not data_file.exists():
        print("[Train] Data file not found. Generating default training dataset...")
        from ml.data_gen.generate_data import generate_dataset
        generate_dataset(str(data_file))

    texts, severities, categories, scores = [], [], [], []
    with open(data_file, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            texts.append(item["text"])
            severities.append(SEVERITY_MAP.get(item.get("severity", "warn"), 1))
            cat = item.get("category", "other")
            if cat not in CATEGORY_MAP:
                cat = "other"
            categories.append(CATEGORY_MAP[cat])
            scores.append(float(item.get("local_score", 50.0)))

    # Fit and save tokenizer
    tokenizer = CrisisTokenizer(vocab_size=3000, max_seq_len=64)
    tokenizer.fit_on_texts(texts)
    tokenizer.save_vocab(vocab_path)
    print(f"[Train] Fitted tokenizer with {len(tokenizer.vocab)} tokens. Saved to {vocab_path}")

    # Encode inputs
    X = np.array([tokenizer.encode(t) for t in texts], dtype=np.int32)
    y_sev = tf.keras.utils.to_categorical(severities, num_classes=3)
    y_cat = tf.keras.utils.to_categorical(categories, num_classes=5)
    y_score = np.array(scores, dtype=np.float32)

    # Build model
    model = build_crisis_classifier(
        vocab_size=len(tokenizer.vocab),
        embedding_dim=48,
        max_seq_len=64,
        num_severity_classes=3,
        num_category_classes=5,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.003),
        loss={
            "severity": "categorical_crossentropy",
            "category": "categorical_crossentropy",
            "score": "mse",
        },
        loss_weights={
            "severity": 1.0,
            "category": 0.8,
            "score": 0.02,
        },
        metrics={
            "severity": "accuracy",
            "category": "accuracy",
            "score": "mae",
        },
    )

    print(f"[Train] Training on {len(texts)} multilingual crisis samples...")
    model.fit(
        X,
        {"severity": y_sev, "category": y_cat, "score": y_score},
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )

    save_path = Path(saved_model_dir)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save both native .keras format and exported SavedModel
    keras_path = save_path.parent / "pukar_model.keras"
    model.save(str(keras_path))
    model.export(str(save_path))
    print(f"[Train] Saved Keras model to {keras_path} and exported SavedModel to {save_path}")

    return model


if __name__ == "__main__":
    train_model()
