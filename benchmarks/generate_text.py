"""Generate a reproducible UTF-8 corpus of an exact size."""

import argparse
import random
from pathlib import Path


SENTENCES = (
    "MPI ranks share the work. Each rank counts words in its own block.\n",
    "The quick brown fox jumps over the lazy dog; the fox runs on.\n",
    "Students compare one process, two processes, and eight processes.\n",
    "Don't double-count a word when a byte range ends mid-word.\n",
    "CAFÉ, café and Straße appear beside STRASSE and nai\u0308ve.\n",
    "A rank’s local counter sees data-driven examples, tabs\tand 42 numbers.\n",
    "Map the file, count the words, reduce the counts, then write the table.\n",
    "東京 and Αθήνα share a line\u2003with an em space and an em—dash.\n",
)


def generate(path: Path, size_bytes: int, seed: int) -> None:
    # Reusing a modest, seeded block keeps generation fast and memory bounded.
    rng = random.Random(seed)
    block = "".join(rng.choices(SENTENCES, k=4096)).encode("utf-8")
    copies, remainder = divmod(size_bytes, len(block))
    tail = block[:remainder]
    last_line_end = tail.rfind(b"\n") + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        for _ in range(copies):
            stream.write(block)
        stream.write(tail[:last_line_end])
        # A few spaces fill the final partial line without cutting a UTF-8 word.
        stream.write(b" " * (remainder - last_line_end))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size-mib", type=int, default=100, help="size in MiB (default 100)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.size_mib < 1:
        parser.error("--size-mib must be positive")
    generate(args.output, args.size_mib * 1024**2, args.seed)
    print(f"Wrote {args.size_mib} MiB to {args.output} (seed {args.seed})")


if __name__ == "__main__":
    main()
