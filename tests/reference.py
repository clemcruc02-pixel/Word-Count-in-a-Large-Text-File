"""Small, independent serial oracle for test fixtures that fit in memory."""

from collections import Counter
import unicodedata


def serial_count(text: str) -> Counter[str]:
    # Scan characters instead of using the production regex or byte ranges.
    text = unicodedata.normalize("NFC", text).replace("’", "'")
    result: Counter[str] = Counter()
    word: list[str] = []
    for index, char in enumerate(text):
        internal_quote = (
            char == "'" and 0 < index < len(text) - 1
            and text[index - 1].isalnum() and text[index + 1].isalnum()
        )
        if char.isalnum() or internal_quote:
            word.append(char)
        elif word:
            result["".join(word).casefold()] += 1
            word.clear()
    if word:
        result["".join(word).casefold()] += 1
    return result
