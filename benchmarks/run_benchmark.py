"""Measure strong scaling on the same input at 1, 2, 4 and 8 MPI ranks."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


COUNTER = Path(__file__).resolve().parents[1] / "src" / "mpi_wordcount.py"
RANKS = (1, 2, 4, 8)
PHASES = ("distribution_s", "local_count_s", "reduction_s", "output_s", "wall_s")


def run_trial(
    launcher: str, options: list[str], ranks: int, source: Path, table: Path
) -> tuple[dict[str, float], bytes]:
    command = [
        launcher, *options, "-n", str(ranks), sys.executable, str(COUNTER),
        "--input", str(source), "--output", str(table), "--top-n", "0",
    ]
    result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"{ranks}-rank run failed\n{result.stdout}{result.stderr}")
    records = [
        line.removeprefix("TIMING ") for line in result.stdout.splitlines()
        if line.startswith("TIMING ")
    ]
    if len(records) != 1:
        raise RuntimeError(f"Expected one timing record from rank 0\n{result.stdout}{result.stderr}")
    timing = json.loads(records[0])
    if timing["ranks"] != ranks:
        raise RuntimeError(f"Requested {ranks} MPI ranks, observed {timing['ranks']}")
    with table.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").digest()
    return timing, digest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3, help="trials per rank count (default 3)")
    parser.add_argument("--launcher", help="path or name of mpiexec/mpirun")
    parser.add_argument(
        "--launcher-arg", action="append", default=[],
        help="extra launcher option, e.g. --launcher-arg=--oversubscribe",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    launcher = args.launcher or shutil.which("mpiexec") or shutil.which("mpirun")
    if not launcher:
        parser.error("could not find mpiexec or mpirun. Activate an MPI runtime or use --launcher")
    source = args.input.resolve()
    if not source.is_file():
        parser.error(f"input file does not exist: {source}")

    print(f"{source.stat().st_size:,} input bytes, median of {args.repeats} trial(s)")
    print("ranks   split(s)   count(s)  reduce(s)  output(s)    wall(s)   speedup", flush=True)
    reference_digest = None
    try:
        with TemporaryDirectory(prefix="mpi-wordcount-") as directory:
            for ranks in RANKS:
                trials = []
                for repeat in range(args.repeats):
                    table = Path(directory) / f"{ranks}-{repeat}.tsv"
                    timing, digest = run_trial(launcher, args.launcher_arg, ranks, source, table)
                    if reference_digest is None:
                        reference_digest = digest
                    elif digest != reference_digest:
                        raise RuntimeError(f"{ranks}-rank table differs from the one-rank baseline")
                    trials.append(timing)
                    table.unlink()
                times = [median(trial[phase] for trial in trials) for phase in PHASES]
                wall = times[-1]
                if ranks == 1:
                    baseline_wall = wall
                speedup = baseline_wall / wall
                columns = " ".join(f"{seconds:10.4f}" for seconds in times)
                print(f"{ranks:5d} {columns} {speedup:8.2f}x", flush=True)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1
    print("All full output tables matched the one-rank baseline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
