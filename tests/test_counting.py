from collections import Counter

import pytest

from counting import count_range, count_text, next_boundary, split_ranges
from tests.reference import serial_count


@pytest.mark.parametrize(("text", "expected"), [
    ("Hello, HELLO! world...goodbye", {"hello": 2, "world": 1, "goodbye": 1}),
    ("'Don't' don’t students’ rock''roll rock’n’roll",
     {"don't": 2, "students": 1, "rock": 1, "roll": 1, "rock'n'roll": 1}),
    ("state-of-the-art re—use a_b 42 3.5 A2",
     {"state": 1, "of": 1, "the": 1, "art": 1, "re": 1, "use": 1,
      "a": 1, "b": 1, "42": 1, "3": 1, "5": 1, "a2": 1}),
    ("CAFÉ cafe\u0301 Straße STRASSE ὈΔΥΣΣΕΎΣ",
     {"café": 2, "strasse": 2, "ὀδυσσεύσ": 1}),
    ("\ufeff東京\u2003東京\t🐈", {"東京": 2}),
    ("\n—__'''…", {}),
])
def test_normalization(text, expected):
    assert count_text(text) == expected


def test_every_byte_offset_preserves_the_serial_count():
    text = "𐐀x—cafe\u0301\u2003a’s…'東京' 🦊end"
    data = text.encode()
    expected = serial_count(text)
    for target in range(len(data) + 1):
        cut = next_boundary(data, target, len(data))
        assert target <= cut <= len(data)
        left = data[:cut].decode()
        right = data[cut:].decode()
        assert serial_count(left) + serial_count(right) == expected


@pytest.mark.parametrize("ranks", [1, 2, 4, 8, 31])
@pytest.mark.parametrize("text", [
    "", "é", " \t\r\n ", "alpha-beta,alpha\r\nBETA",
    "Don’t 東京\u00a0cafe\u0301—last_word", "word\u2003" * 101 + "final",
])
def test_streamed_ranks_match_serial(tmp_path, text, ranks):
    path = tmp_path / "input.txt"
    data = text.encode()
    path.write_bytes(data)
    ranges = split_ranges(path, ranks)
    assert len(ranges) == ranks
    cursor = 0
    total = Counter()
    for start, end in ranges:
        assert cursor == start <= end
        total.update(count_range(path, start, end, block_bytes=3))
        cursor = end
    assert cursor == len(data)
    assert total == serial_count(text)


def test_long_line_has_balanced_ranges(tmp_path):
    path = tmp_path / "one-line.txt"
    path.write_bytes(b"alpha beta " * 10_003)
    ideal = path.stat().st_size / 8
    ranges = split_ranges(path, 8)
    assert all(abs(end - start - ideal) <= 6 for start, end in ranges)


def test_word_longer_than_multiple_probes(tmp_path):
    path = tmp_path / "long-word.txt"
    word = "é" * 5001 + "'s"
    path.write_text("first " + word + " last", encoding="utf-8")
    ranges = split_ranges(path, 8)
    assert any(start == end for start, end in ranges)
    total = Counter()
    for start, end in ranges:
        total.update(count_range(path, start, end, block_bytes=2))
    assert total == {"first": 1, word: 1, "last": 1}


def test_invalid_utf8_is_reported(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_bytes(b"good \xff")
    with pytest.raises(UnicodeDecodeError):
        count_range(path, 0, path.stat().st_size)
