"""Count a shared UTF-8 text file using MPI.COMM_WORLD."""

import argparse
import json
import sys
from operator import add
from pathlib import Path
from tempfile import NamedTemporaryFile

from counting import count_range, split_ranges


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return number


def write_table(path: Path, rows: list[tuple[str, int]]) -> None:
    """Replace the destination only after writing the entire UTF-8 table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    )
    try:
        with temp:
            temp.write("word\tcount\n")
            for word, count in rows:
                temp.write(f"{word}\t{count}\n")
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="shared UTF-8 text file")
    parser.add_argument("--output", required=True, type=Path, help="full sorted TSV table")
    parser.add_argument(
        "--top-n", type=nonnegative_int, default=10,
        help="number of rows to print (default 10, zero hides the preview)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        from mpi4py import MPI
    except (ImportError, RuntimeError) as exc:
        print(f"Cannot load MPI. See the setup in README.md.\n{exc}", file=sys.stderr)
        return 1

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    ranks = comm.Get_size()
    comm.Barrier()
    started = MPI.Wtime()

    ranges = None
    error = None
    if rank == 0:
        try:
            if args.output.exists() and args.input.samefile(args.output):
                raise ValueError("input and output must be different files")
            ranges = split_ranges(args.input, ranks)
        except (OSError, ValueError) as exc:
            error = str(exc)
    error = comm.bcast(error, root=0)
    if error is not None:
        if rank == 0:
            print(f"Cannot plan input ranges: {error}", file=sys.stderr)
        return 1

    start, end = comm.scatter(ranges, root=0)
    comm.Barrier()
    distributed = MPI.Wtime()
    try:
        local_counts = count_range(args.input, start, end)
    except (OSError, ValueError) as exc:
        error = f"Rank {rank}, bytes [{start}, {end}): {exc}"

    # Every rank must reach the same collectives, including after a read error.
    errors = comm.allgather(error)
    if any(errors):
        if rank == 0:
            print("\n".join(message for message in errors if message), file=sys.stderr)
        return 1
    counted = MPI.Wtime()
    # Counter addition sums the per-word frequencies. mpi4py pickles the counters.
    totals = comm.reduce(local_counts, op=add, root=0)

    status = 0
    if rank == 0:
        reduced = MPI.Wtime()
        try:
            rows = sorted(totals.items(), key=lambda row: (-row[1], row[0]))
            write_table(args.output, rows)
            finished = MPI.Wtime()
            sys.stdout.reconfigure(encoding="utf-8")
            if args.top_n:
                print(f"Top {min(args.top_n, len(rows))} words")
                print("word\tcount")
                for word, count in rows[:args.top_n]:
                    print(f"{word}\t{count}")
            print(f"{totals.total()} words, {len(rows)} distinct, {ranks} MPI rank(s)")
            timings = {
                "ranks": ranks,
                "distribution_s": distributed - started,
                "local_count_s": counted - distributed,
                "reduction_s": reduced - counted,
                "output_s": finished - reduced,
                "wall_s": finished - started,
            }
            print("TIMING " + json.dumps(timings))
        except (OSError, ValueError) as exc:
            print(f"Cannot write results: {exc}", file=sys.stderr)
            status = 1
    return comm.bcast(status, root=0)


if __name__ == "__main__":
    raise SystemExit(main())
