import numpy as np

from ml.model.architecture import (
    build_crisis_classifier,
    build_model,
    estimate_model_size,
    load_model_config,
)


def test_load_model_config():
    cfg = load_model_config()
    assert "model" in cfg
    assert "encoder" in cfg
    assert "auxiliary" in cfg
    assert "heads" in cfg
    assert cfg["model"]["embedding_dim"] == 25
    assert cfg["encoder"]["kernel_sizes"] == [3, 4, 5]


def test_build_model_default():
    model = build_model(compile_model=True, print_summary=False)

    # Validate inputs
    assert len(model.inputs) == 2
    input_names = [inp.name for inp in model.inputs]
    assert any("token_ids" in name for name in input_names)
    assert any("aux_features" in name for name in input_names)

    # Validate outputs
    output_names = list(model.output_names)
    assert "severity" in output_names
    assert "category" in output_names

    # Check loss setup
    assert model.compiled_loss is not None


def test_model_param_budget():
    model = build_model(compile_model=False, print_summary=False)
    stats = estimate_model_size(model)

    assert stats["total_params"] < 400_000
    assert stats["within_param_budget"] is True
    assert stats["estimated_size_int8_mb"] < 2.0  # Budget < 2-3 MB


def test_model_forward_pass():
    model = build_model(compile_model=True, print_summary=False)

    batch_size = 4
    token_ids = np.random.randint(0, 500, size=(batch_size, 64), dtype=np.int32)
    aux_features = np.array(
        [[85.0, 1.0], [15.0, 0.0], [50.0, 2.0], [90.0, 1.0]], dtype=np.float32
    )

    outputs = model({"token_ids": token_ids, "aux_features": aux_features})

    sev_probs = outputs["severity"].numpy()
    cat_probs = outputs["category"].numpy()

    assert sev_probs.shape == (batch_size, 3)
    assert cat_probs.shape == (batch_size, 5)

    # Softmax probabilities should sum to 1.0 per row
    np.testing.assert_allclose(np.sum(sev_probs, axis=-1), np.ones(batch_size), rtol=1e-5)
    np.testing.assert_allclose(np.sum(cat_probs, axis=-1), np.ones(batch_size), rtol=1e-5)


def test_custom_config_build(tmp_path):
    custom_cfg = {
        "model": {
            "name": "custom_test_net",
            "vocab_size": 200,
            "embedding_dim": 16,
            "max_seq_len": 32,
            "trainable_embeddings": True,
        },
        "encoder": {
            "conv_filters": 16,
            "kernel_sizes": [3, 5],
            "shared_dense_units": 32,
            "dropout_rate": 0.1,
            "activation": "relu",
        },
        "auxiliary": {
            "feature_dim": 2,
        },
        "heads": {
            "severity": {"name": "severity", "num_classes": 3, "loss_weight": 1.0},
            "category": {"name": "category", "num_classes": 5, "loss_weight": 1.0},
        },
    }

    model = build_model(config=custom_cfg, compile_model=True, print_summary=False)
    assert model.name == "custom_test_net"

    token_ids = np.zeros((2, 32), dtype=np.int32)
    aux = np.zeros((2, 2), dtype=np.float32)
    res = model([token_ids, aux])
    assert res["severity"].shape == (2, 3)
    assert res["category"].shape == (2, 5)


def test_custom_embedding_matrix_injection():
    vocab_size = 100
    emb_dim = 25
    custom_mat = np.random.normal(0.0, 0.05, size=(vocab_size, emb_dim)).astype(np.float32)
    custom_mat[0] = 0.0

    model = build_model(
        config={"model": {"vocab_size": vocab_size, "embedding_dim": emb_dim}},
        embedding_matrix=custom_mat,
        compile_model=False,
        print_summary=False,
    )

    emb_layer = model.get_layer("embedding")
    weights = emb_layer.get_weights()[0]
    np.testing.assert_allclose(weights, custom_mat, rtol=1e-5)


def test_backward_compatible_build_crisis_classifier():
    model = build_crisis_classifier(
        vocab_size=300,
        embedding_dim=25,
        max_seq_len=64,
        num_severity_classes=3,
        num_category_classes=5,
    )
    assert model is not None
    assert "severity" in model.output_names
    assert "category" in model.output_names
