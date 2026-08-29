import json

from services.backend.src.ml.contracts import Category, Severity
from services.backend.src.ml.regex_engine import RegexEngine, produce_test_vectors


def test_regex_rules_loaded_from_yaml():
    engine = RegexEngine()
    assert len(engine.rules) > 0
    assert len(engine.compiled_rules) == len(engine.rules)
    
    # Check rule schema
    for r in engine.rules:
        assert "id" in r
        assert "pattern" in r
        assert "score" in r
        assert "severity" in r
        assert "category" in r
        assert r["severity"] in [s.value for s in Severity]
        assert r["category"] in [c.value for c in Category]


def test_critical_trapped_english():
    engine = RegexEngine()
    res = engine.evaluate("We are trapped under the collapsed roof!")
    assert res["score"] >= 75
    assert res["severity"] == Severity.CRITICAL
    assert res["category"] == Category.RESCUE
    assert "crit_entrapment_structural" in res["matched_rules"]


def test_critical_hindi_fire():
    engine = RegexEngine()
    res = engine.evaluate("मकान में भीषण आग लग गई है तुरंत मदद भेजो")
    assert res["score"] >= 75
    assert res["severity"] == Severity.CRITICAL
    assert res["category"] == Category.FIRE
    assert "crit_active_fire_blast" in res["matched_rules"]


def test_critical_hinglish_drowning():
    engine = RegexEngine()
    res = engine.evaluate("Pani bohot zyada hai hum doob rahe hain boat bhejo")
    assert res["score"] >= 75
    assert res["severity"] == Severity.CRITICAL
    assert res["category"] == Category.RESCUE
    assert "crit_drowning_flood_peril" in res["matched_rules"]


def test_critical_hinglish_entrapment():
    engine = RegexEngine()
    res = engine.evaluate("Building gir gaya 3 log fase hue hain jaldi aao")
    assert res["score"] >= 75
    assert res["severity"] == Severity.CRITICAL
    assert res["category"] == Category.RESCUE
    assert "crit_entrapment_structural" in res["matched_rules"]


def test_critical_medical_bleeding():
    engine = RegexEngine()
    res = engine.evaluate("Head injury khoon beh raha hai victim behosh hai")
    assert res["score"] >= 75
    assert res["severity"] == Severity.CRITICAL
    assert res["category"] == Category.MEDICAL
    assert "crit_medical_life_threat" in res["matched_rules"]


def test_warn_shelter_food():
    engine = RegexEngine()
    res = engine.evaluate("No drinking water or food left for 2 days")
    assert 35 <= res["score"] < 75
    assert res["severity"] == Severity.WARN
    assert res["category"] == Category.SHELTER


def test_warn_hindi_water_ingress():
    engine = RegexEngine()
    res = engine.evaluate("पानी घर में आ रहा है जलभराव बढ़ रहा है")
    assert 35 <= res["score"] < 75
    assert res["severity"] == Severity.WARN
    assert res["category"] == Category.RESCUE


def test_info_safe_status():
    engine = RegexEngine()
    res = engine.evaluate("We have reached the shelter, all okay")
    assert res["score"] < 35
    assert res["severity"] == Severity.INFO
    assert res["category"] == Category.OTHER


def test_info_hinglish_safe():
    engine = RegexEngine()
    res = engine.evaluate("Hum log safe hain family surakshit hai sab theek")
    assert res["score"] < 35
    assert res["severity"] == Severity.INFO
    assert res["category"] == Category.OTHER


def test_unmatched_baseline_behavior():
    engine = RegexEngine()
    res = engine.evaluate("Just random non-emergency conversation about yesterday's movie")
    assert res["score"] == 15
    assert res["severity"] == Severity.INFO
    assert res["category"] == Category.OTHER
    assert res["matched_rules"] == []


def test_produce_test_vectors_verification(tmp_path):
    out_json = tmp_path / "regex_test_vectors.json"
    vectors = produce_test_vectors(output_path=str(out_json))

    assert out_json.exists()
    assert len(vectors) >= 30

    engine = RegexEngine()
    # Verify every exported test vector executes deterministically
    with open(out_json, encoding="utf-8") as f:
        data = json.load(f)

    for item in data["vectors"]:
        res = engine.evaluate(item["input_text"])
        assert res["score"] == item["expected_score"]
        assert res["severity"].value == item["expected_severity"]
        assert res["category"].value == item["expected_category"]
        assert res["matched_rules"] == item["expected_matched_rules"]
