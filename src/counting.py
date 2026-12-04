"""UTF-8 byte ranges and word counts, independent of the MPI runtime."""

import mmap
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


BLOCK_BYTES = 1024 * 1024
PROBE_BYTES = 4096
ByteSource = mmap.mmap | bytes

# Python's Unicode \w includes the underscore. Here it separates words.
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
# Reserve both apostrophes and combining marks when choosing where to cut.
SEPARATOR = re.compile(r"[^\w'’]|_")


@contextmanager
def mapped_input(path: Path) -> Iterator[ByteSource]:
    """Map a file read-only. An empty file has no pages to map."""
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size == 0:
            yield b""
        else:
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
                yield data


def character_start(data: ByteSource, offset: int) -> int:
    """Back up to the first byte of the UTF-8 character containing offset."""
    # A valid UTF-8 character has at most three continuation bytes (10xxxxxx).
    earliest = max(0, offset - 3)
    while offset > earliest and data[offset] & 0xC0 == 0x80:
        offset -= 1
    return offset


def next_boundary(data: ByteSource, target: int, limit: int) -> int:
    """Return a safe exclusive end at or after target, capped at limit."""
    if target == 0 or target >= limit:
        return min(target, limit)

    # The preceding character may itself be a separator ending at target.
    start = character_start(data, target - 1)
    while start < limit:
        end = min(start + PROBE_BYTES, limit)
        if end < limit:
            end = character_start(data, end)
        probe = data[start:end].decode("utf-8")
        for match in SEPARATOR.finditer(probe):
            if not unicodedata.category(match[0]).startswith("M"):
                # Regex indices count characters. MPI ranges count bytes.
                return start + len(probe[:match.end()].encode("utf-8"))
        start = end
    return limit


def split_ranges(path: Path, ranks: int) -> list[tuple[int, int]]:
    """Partition all bytes into contiguous, word-aligned half-open ranges."""
    if ranks < 1:
        raise ValueError("ranks must be positive")
    with mapped_input(path) as data:
        size = len(data)
        cuts = [0]
        for index in range(1, ranks):
            target = size * index // ranks
            # A long word may span several ideal cuts. Scan its tail only once.
            cut = cuts[-1]
            if target > cut:
                cut = next_boundary(data, target, size)
            cuts.append(cut)
        cuts.append(size)
    return list(zip(cuts, cuts[1:]))


def count_text(text: str) -> Counter[str]:
    """Count NFC-normalized words with internal apostrophes and Unicode case folding."""
    text = unicodedata.normalize("NFC", text).replace("’", "'")
    return Counter(map(str.casefold, WORD.findall(text)))


def count_range(
    path: Path, start: int, end: int, *, block_bytes: int = BLOCK_BYTES
) -> Counter[str]:
    """Read a rank's range in word-aligned blocks, including an unterminated last word."""
    if block_bytes < 1:
        raise ValueError("block_bytes must be positive")
    counts: Counter[str] = Counter()
    with mapped_input(path) as data:
        if not 0 <= start <= end <= len(data):
            raise ValueError("byte range is outside the input file")
        while start < end:
            stop = next_boundary(data, start + block_bytes, end)
            counts.update(count_text(data[start:stop].decode("utf-8")))
            start = stop
    return counts
