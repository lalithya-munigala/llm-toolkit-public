from hermes.chunks import split_message


def test_short_text_is_one_part():
    parts = split_message("hello there")
    assert len(parts) == 1
    assert "hello there" in parts[0]


def test_long_text_is_split_within_limit():
    text = "This is a sentence. " * 520  # 10,400 characters
    parts = split_message(text)
    assert len(parts) >= 3
    assert all(len(p) <= 4000 for p in parts)