import json
from unittest.mock import MagicMock, patch

import pytest

from services.backend.src.ml.contracts import Language, NormalizedText
from services.backend.src.ml.groq_client import GroqClient
from services.backend.src.ml.normalize import (
    TextNormalizer,
    clear_cache,
    detect_language,
    get_cache_size,
    get_text_hash,
    normalize,
)


@pytest.fixture(autouse=True)
def reset_normalizer_cache():
    """Ensure clean cache before and after every test."""
    clear_cache()
    yield
    clear_cache()


# ==========================================
# 1. Deterministic Language Detection Tests
# ==========================================

@pytest.mark.parametrize(
    "text,expected_lang",
    [
        # English samples
        ("Trapped on roof with 3 family members, water rising fast!", Language.EN),
        ("Need medical assistance, severe bleeding from head injury.", Language.EN),
        ("Fire on 3rd floor of apartment building, heavy smoke.", Language.EN),
        ("Looking for emergency shelter and clean drinking water.", Language.EN),
        
        # Hindi (Devanagari) samples
        ("मदद चाहिए, पानी बहुत तेजी से बढ़ रहा है।", Language.HI),
        ("घर में आग लग गई है, कृपया दमकल भेजिए।", Language.HI),
        ("तीन लोग मलबे में दबे हुए हैं, तुरंत बचाव दल भेजो।", Language.HI),
        ("ऑक्सीजन सिलेंडर खत्म हो गया है, मरीज की हालत गंभीर है।", Language.HI),
        
        # Hinglish samples
        ("log fase hue hain", Language.HINGLISH),
        ("chhat par pani aa gaya hai jaldi boat bhejo", Language.HINGLISH),
        ("bachao hume bahut dard ho raha hai doctor bhejo", Language.HINGLISH),
        ("ghar me 4 feet pani hai aur light chali gayi hai", Language.HINGLISH),
        ("mummy ko tez bukhar hai aur dawa nahi hai yahan", Language.HINGLISH),
        ("raste band hain aur koi sahayata nahi mil rahi", Language.HINGLISH),
        ("pani chhat tak aa gaya hai bachao", Language.HINGLISH),
    ],
)
def test_detect_language_deterministic(text, expected_lang):
    detected = detect_language(text)
    assert detected == expected_lang


def test_detect_language_empty_and_blank():
    assert detect_language("") == Language.EN
    assert detect_language("   ") == Language.EN
    assert detect_language(None) == Language.EN


# ==========================================
# 2. Text Normalization & Canonicalization
# ==========================================

def test_normalize_english_preserves_verbatim_and_canonical():
    text = "Severe flash flood in basement, 2 people trapped!"
    res = normalize(text)

    assert isinstance(res, NormalizedText)
    assert res.original == text
    assert res.canonical_en == text
    assert res.language == Language.EN
    
    # Check dict-like subscript access
    assert res["original"] == text
    assert res["canonical_en"] == text
    assert res["language"] == Language.EN


def test_normalize_hinglish_with_groq_translation():
    mock_client = MagicMock(spec=GroqClient)
    mock_client.is_available.return_value = True
    mock_client.model = "llama-3.3-70b-versatile"
    mock_client._client = MagicMock()

    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps({
                    "canonical_en": "People are trapped in the house, please send help urgently.",
                    "language": "hinglish"
                })
            )
        )
    ]
    mock_client._client.chat.completions.create.return_value = mock_response

    raw_hinglish = "ghar me log fase hue hain, jaldi madad bhejo"
    res = normalize(raw_hinglish, groq_client=mock_client)

    assert res.original == raw_hinglish
    assert res.canonical_en == "People are trapped in the house, please send help urgently."
    assert res.language == Language.HINGLISH
    assert res.to_dict() == {
        "original": raw_hinglish,
        "canonical_en": "People are trapped in the house, please send help urgently.",
        "language": "hinglish",
    }


def test_normalize_hindi_devanagari_with_groq_translation():
    mock_client = MagicMock(spec=GroqClient)
    mock_client.is_available.return_value = True
    mock_client.model = "llama-3.3-70b-versatile"
    mock_client._client = MagicMock()

    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps({
                    "canonical_en": "Floodwater has entered the house, need a rescue boat immediately.",
                    "language": "hi"
                })
            )
        )
    ]
    mock_client._client.chat.completions.create.return_value = mock_response

    raw_hindi = "घर में पानी घुस गया है, तुरंत बोट भेजो।"
    res = normalize(raw_hindi, groq_client=mock_client)

    assert res.original == raw_hindi
    assert res.canonical_en == "Floodwater has entered the house, need a rescue boat immediately."
    assert res.language == Language.HI


# ==========================================
# 3. Hash-Based Caching Tests
# ==========================================

def test_normalize_caches_by_text_hash():
    mock_client = MagicMock(spec=GroqClient)
    mock_client.is_available.return_value = True
    mock_client.model = "llama-3.3-70b-versatile"
    mock_client._client = MagicMock()

    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps({
                    "canonical_en": "People are trapped on the roof.",
                    "language": "hinglish"
                })
            )
        )
    ]
    mock_client._client.chat.completions.create.return_value = mock_response

    text = "chhat par log fase hain"
    res1 = normalize(text, groq_client=mock_client)
    assert get_cache_size() == 1
    assert mock_client._client.chat.completions.create.call_count == 1

    # Second call with same text should hit cache without calling Groq again
    res2 = normalize(text, groq_client=mock_client)
    assert get_cache_size() == 1
    assert mock_client._client.chat.completions.create.call_count == 1
    assert res2.canonical_en == "People are trapped on the roof."
    assert res2.original == text


# ==========================================
# 4. Graceful Fallback (Groq Down / Timeout)
# ==========================================

def test_normalize_fallback_when_groq_unavailable():
    unconfigured_client = GroqClient(api_key=None)
    assert not unconfigured_client.is_available()

    raw_hinglish = "log fase hue hain jaldi aao"
    res = normalize(raw_hinglish, groq_client=unconfigured_client)

    # When Groq is down: canonical_en = original, language from deterministic detector
    assert res.original == raw_hinglish
    assert res.canonical_en == raw_hinglish
    assert res.language == Language.HINGLISH


def test_normalize_fallback_when_groq_raises_exception():
    mock_client = MagicMock(spec=GroqClient)
    mock_client.is_available.return_value = True
    mock_client.model = "llama-3.3-70b-versatile"
    mock_client._client = MagicMock()
    mock_client._client.chat.completions.create.side_effect = TimeoutError("Request timed out after 2.0s")

    raw_hindi = "मदद चाहिए यहां आग लग गई है"
    res = normalize(raw_hindi, groq_client=mock_client)

    # Must not raise; must return original verbatim as canonical_en
    assert res.original == raw_hindi
    assert res.canonical_en == raw_hindi
    assert res.language == Language.HI


# ==========================================
# 5. TextNormalizer Class Tests
# ==========================================

def test_text_normalizer_class_interface():
    normalizer = TextNormalizer()
    assert normalizer.detect_language("pani bhar gaya hai") == Language.HINGLISH
    assert normalizer.detect_language("मदद करो") == Language.HI
    assert normalizer.detect_language("Need food and clean water") == Language.EN

    res = normalizer.normalize("Need food and clean water")
    assert res.original == "Need food and clean water"
    assert res.canonical_en == "Need food and clean water"
    assert res.language == Language.EN
