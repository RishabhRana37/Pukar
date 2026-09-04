import json
from pathlib import Path

from ml.eval.benchmark import run_benchmark


def test_run_benchmark_smoke(tmp_path: Path):
    out_json = tmp_path / "bench.json"
    res = run_benchmark(
        num_runs=50,
        warmup_runs=5,
        output_json_path=out_json,
    )

    assert out_json.exists()
    assert "size" in res
    assert "latency_ms" in res
    assert res["size"]["gate_passed"] is True
    assert res["latency_ms"]["gate_passed"] is True
    assert res["latency_ms"]["p50"] > 0.0

    with open(out_json, encoding="utf-8") as f:
        data = json.load(f)
    assert data["model_name"] == "pukar_severity_int8.tflite"
