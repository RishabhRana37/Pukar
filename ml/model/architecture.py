"""
Project Pukar - On-Device Lightweight Multi-Task Neural Classifier
Designed to fit under 5 MB quantized (int8/fp16) and infer in under 30 ms on low-end edge phones.
Outputs:
1. Severity Tier: (info, warn, critical) -> Softmax (3 classes)
2. Category: (rescue, medical, fire, shelter, hazard, other) -> Softmax (6 classes)
3. Severity Regression Score: (0.0 to 100.0) -> Sigmoid * 100
"""

import tensorflow as tf
from tensorflow.keras import Model, layers


class ScaleLayer(layers.Layer):
    def __init__(self, scale_factor: float = 100.0, **kwargs):
        super().__init__(**kwargs)
        self.scale_factor = scale_factor

    def call(self, inputs):
        return inputs * self.scale_factor

    def get_config(self):
        config = super().get_config()
        config.update({"scale_factor": self.scale_factor})
        return config


def build_crisis_classifier(
    vocab_size: int = 5000,
    embedding_dim: int = 64,
    max_seq_len: int = 64,
    num_severity_classes: int = 3,
    num_category_classes: int = 6,
) -> Model:
    """
    Builds a lightweight 1D-CNN + Global Pooling architecture for crisis message scoring.
    Extremely fast inference on mobile CPUs with minimal memory allocation footprint.
    """
    inputs = layers.Input(shape=(max_seq_len,), dtype=tf.int32, name="token_ids")

    # Embedding layer
    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        mask_zero=False,
        name="embedding"
    )(inputs)

    # Multi-scale 1D convolutions for n-gram feature extraction
    conv3 = layers.Conv1D(filters=32, kernel_size=3, padding="same", activation="relu")(x)
    conv5 = layers.Conv1D(filters=32, kernel_size=5, padding="same", activation="relu")(x)
    merged = layers.concatenate([conv3, conv5], axis=-1)

    # Global Max Pooling for position-invariant disaster keyword detection
    pooled = layers.GlobalMaxPooling1D()(merged)
    
    # Dense bottleneck representation
    dense = layers.Dense(48, activation="relu", name="shared_features")(pooled)
    dense = layers.Dropout(0.2)(dense)

    # Task 1: Severity classification head (info, warn, critical)
    severity_out = layers.Dense(
        num_severity_classes,
        activation="softmax",
        name="severity"
    )(dense)

    # Task 2: Category classification head (rescue, medical, fire, shelter, hazard, other)
    category_out = layers.Dense(
        num_category_classes,
        activation="softmax",
        name="category"
    )(dense)

    # Task 3: Continuous severity score regression (0 to 100)
    score_sigmoid = layers.Dense(1, activation="sigmoid", name="score_raw")(dense)
    score_out = ScaleLayer(scale_factor=100.0, name="score")(score_sigmoid)

    model = Model(
        inputs=inputs,
        outputs=[severity_out, category_out, score_out],
        name="pukar_ondevice_classifier"
    )

    return model
