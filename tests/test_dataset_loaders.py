import pandas as pd

from ml.datasets.loaders import (
    CrisisNLPLoader,
    HumAIDLoader,
    KaggleDisasterTweetsLoader,
    detect_language,
)
from ml.datasets.normalize import normalize_all_datasets
from services.backend.src.ml.contracts import Category, Language, Severity


def test_language_detection():
    assert detect_language("4 people trapped under concrete rubble") == Language.EN.value
    assert detect_language("मकान की छत गिर गई है 4 लोग मलबे में दबे हैं") == Language.HI.value
    assert detect_language("Pani bohot badh gaya hai hum fase hain bachao") == Language.HINGLISH.value


def test_humaid_loader_with_mock_data(tmp_path):
    raw_dir = tmp_path / "raw_humaid"
    raw_dir.mkdir(parents=True)
    tsv_file = raw_dir / "sample_events.tsv"
    
    tsv_content = (
        "tweet_id\ttweet_text\tclass_label\n"
        "101\tImmediate rescue needed 3 people trapped in building collapse\trequests_or_urgent_needs\n"
        "102\t20 people injured in earthquake taken to general hospital\tinjured_or_dead_people\n"
        "103\tEvacuation shelters opened at elementary school\tdisplaced_people_and_evacuations\n"
        "104\tPraying for everyone affected by the cyclone\tsympathy_and_support\n"
    )
    tsv_file.write_text(tsv_content, encoding="utf-8")

    loader = HumAIDLoader(raw_dir=str(raw_dir))
    df = loader.load()

    assert len(df) == 4
    assert list(df.columns) == ["text", "severity", "category", "language", "source"]
    
    # 101 -> critical rescue
    assert df.iloc[0]["severity"] == Severity.CRITICAL.value
    assert df.iloc[0]["category"] == Category.RESCUE.value

    # 102 -> critical medical
    assert df.iloc[1]["severity"] == Severity.CRITICAL.value
    assert df.iloc[1]["category"] == Category.MEDICAL.value

    # 103 -> warn shelter
    assert df.iloc[2]["severity"] == Severity.WARN.value
    assert df.iloc[2]["category"] == Category.SHELTER.value

    # 104 -> info other
    assert df.iloc[3]["severity"] == Severity.INFO.value
    assert df.iloc[3]["category"] == Category.OTHER.value


def test_crisisnlp_loader_with_mock_data(tmp_path):
    raw_dir = tmp_path / "raw_crisisnlp"
    raw_dir.mkdir(parents=True)
    csv_file = raw_dir / "sample_crisislex.csv"

    csv_content = (
        "tweet,label\n"
        "\"Floods trapped dozens of residents on rooftops\",affected_individuals\n"
        "\"Power line collapsed on highway 42 blocked road\",infrastructure_and_utilities_damage\n"
        "\"Donation drive for flood relief ongoing at city hall\",donations_and_volunteering\n"
    )
    csv_file.write_text(csv_content, encoding="utf-8")

    loader = CrisisNLPLoader(raw_dir=str(raw_dir))
    df = loader.load()

    assert len(df) == 3
    assert df.iloc[0]["severity"] == Severity.CRITICAL.value
    assert df.iloc[0]["category"] == Category.RESCUE.value
    assert df.iloc[1]["severity"] == Severity.WARN.value
    assert df.iloc[2]["severity"] == Severity.INFO.value


def test_kaggle_loader_with_mock_data(tmp_path):
    raw_dir = tmp_path / "raw_kaggle"
    raw_dir.mkdir(parents=True)
    csv_file = raw_dir / "train.csv"

    csv_content = (
        "id,keyword,location,text,target\n"
        "1,trapped,City,\"People trapped in basement after flash flood\",1\n"
        "2,wildfire,State,\"Huge wildfire burning near residential homes\",1\n"
        "3,shelter,Town,\"Evacuated families arriving at emergency shelter\",1\n"
        "4,,,\"Having a lovely sunny morning coffee\",0\n"
    )
    csv_file.write_text(csv_content, encoding="utf-8")

    loader = KaggleDisasterTweetsLoader(raw_dir=str(raw_dir))
    df = loader.load()

    assert len(df) == 4
    # Row 0: trapped -> critical rescue
    assert df.iloc[0]["severity"] == Severity.CRITICAL.value
    assert df.iloc[0]["category"] == Category.RESCUE.value

    # Row 1: wildfire -> critical fire
    assert df.iloc[1]["severity"] == Severity.CRITICAL.value
    assert df.iloc[1]["category"] == Category.FIRE.value

    # Row 2: shelter -> warn shelter
    assert df.iloc[2]["severity"] == Severity.WARN.value
    assert df.iloc[2]["category"] == Category.SHELTER.value

    # Row 3: target 0 -> info other
    assert df.iloc[3]["severity"] == Severity.INFO.value
    assert df.iloc[3]["category"] == Category.OTHER.value


def test_normalize_all_datasets_end_to_end(tmp_path):
    out_parquet = tmp_path / "processed" / "corpus_public.parquet"
    df = normalize_all_datasets(output_path=str(out_parquet))

    assert out_parquet.exists()
    assert len(df) > 0
    assert list(df.columns) == ["text", "severity", "category", "language", "source"]

    # Verify all severities are valid
    valid_severities = {s.value for s in Severity}
    assert set(df["severity"].unique()).issubset(valid_severities)

    # Verify all categories are valid
    valid_categories = {c.value for c in Category}
    assert set(df["category"].unique()).issubset(valid_categories)

    # Read back parquet to verify integrity
    read_df = pd.read_parquet(out_parquet)
    assert len(read_df) == len(df)
    assert list(read_df.columns) == ["text", "severity", "category", "language", "source"]
