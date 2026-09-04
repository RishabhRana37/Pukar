from pathlib import Path

from ml.export.to_tflite import (
    TFLiteMultiTaskRunner,
    export_calibrated_int8_tflite,
    fold_temperature_into_model,
)
from ml.model.architecture import build_model


def test_fold_temperature_into_model():
    model = build_model(compile_model=False, print_summary=False)
    temp = 2.0

    orig_weights = model.get_layer("severity").get_weights()
    calibrated_model = fold_temperature_into_model(model, temperature=temp)
    cal_weights = calibrated_model.get_layer("severity").get_weights()

    assert len(orig_weights) == 2
    assert len(cal_weights) == 2
    # Verify kernel and bias were divided by temp
    assert (cal_weights[0] == orig_weights[0] / temp).all()
    assert (cal_weights[1] == orig_weights[1] / temp).all()


def test_export_calibrated_int8_tflite_smoke(tmp_path: Path):
    out_tflite = tmp_path / "model_int8.tflite"
    out_dir = tmp_path / "artifacts"

    manifest = export_calibrated_int8_tflite(
        output_tflite_path=out_tflite,
        output_dir=out_dir,
    )

    assert out_tflite.exists()
    assert manifest["size_gate_passed"] is True
    assert manifest["size_mb"] < 5.0
    assert manifest["parity"]["severity_top1_agreement"] >= 0.99

    # Verify TFLite runner can load and execute inference
    runner = TFLiteMultiTaskRunner(out_tflite)
    import numpy as np

    sample_tokens = np.zeros((1, 64), dtype=np.int32)
    sample_aux = np.array([[0.5, 0.0]], dtype=np.float32)
    sev_p, cat_p = runner.predict(sample_tokens, sample_aux)

    assert sev_p.shape == (1, 3)
    assert cat_p.shape == (1, 5)
    assert np.isclose(np.sum(sev_p), 1.0, atol=1e-2)
    assert np.isclose(np.sum(cat_p), 1.0, atol=1e-2)
