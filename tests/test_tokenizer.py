from ml.tokenizer.tokenizer import CrisisTokenizer


def test_tokenizer_normalization():
    tokenizer = CrisisTokenizer()
    normalized = tokenizer.normalize("  मकान की छत गिर गई!   PLEASE HELP!  ")
    assert "मकान" in normalized
    assert "please help" in normalized


def test_tokenizer_encode_fixed_length():
    tokenizer = CrisisTokenizer(max_seq_len=32)
    corpus = [
        "Trapped in flood waters",
        "मलबे के नीचे दबे हुए हैं",
        "Pani ghar me aa gaya hai",
    ]
    tokenizer.fit_on_texts(corpus)
    encoded = tokenizer.encode("Trapped in flood")
    assert len(encoded) == 32
    assert encoded[0] != 0
