import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tests.reference import serial_count


pytestmark = pytest.mark.mpi
CLI = Path(__file__).resolve().parents[1] / "src" / "mpi_wordcount.py"


@pytest.fixture(scope="module")
def launcher():
    if importlib.util.find_spec("mpi4py") is None:
        pytest.skip("mpi4py is unavailable")
    program = shutil.which("mpiexec") or shutil.which("mpirun")
    if not program:
        pytest.skip("no MPI launcher on PATH")
    return program


def run_mpi(launcher, ranks, source, table, top=3):
    command = [launcher, "-n", str(ranks), sys.executable, str(CLI),
               "--input", str(source), "--output", str(table), "--top-n", str(top)]
    return subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=90)


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_output_matches_independent_serial_count(tmp_path, launcher, ranks):
    source, table = tmp_path / "input text.txt", tmp_path / "counts.tsv"
    text = ("Alpha beta gamma! BETA alpha; gamma. don't don’t — CAFÉ cafe\u0301. 東京\r\n"
            * 127 + "last-word")
    source.write_bytes(text.encode())
    ordered = sorted(serial_count(text).items(), key=lambda row: (-row[1], row[0]))
    expected_rows = [f"{word}\t{count}" for word, count in ordered]
    result = run_mpi(launcher, ranks, source, table)
    assert result.returncode == 0, result.stdout + result.stderr
    assert table.read_bytes().decode() == "\n".join(["word\tcount", *expected_rows, ""])
    lines = result.stdout.splitlines()
    assert lines[:5] == ["Top 3 words", "word\tcount", *expected_rows[:3]]
    records = [json.loads(line[7:]) for line in lines if line.startswith("TIMING ")]
    timing, = records
    assert timing["ranks"] == ranks
    phases = [timing[key] for key in ("distribution_s", "local_count_s", "reduction_s", "output_s")]
    assert min(phases) >= 0
    assert timing["wall_s"] == pytest.approx(sum(phases))


def test_more_ranks_than_bytes(tmp_path, launcher):
    source, table = tmp_path / "tiny.txt", tmp_path / "table.tsv"
    source.write_bytes(b"X")
    result = run_mpi(launcher, 2, source, table, top=0)
    assert result.returncode == 0, result.stdout + result.stderr
    assert table.read_bytes() == b"word\tcount\nx\t1\n"
    assert "Top " not in result.stdout


@pytest.mark.parametrize("failure", ["missing", "invalid-utf8", "same-file", "output-directory"])
def test_collective_failure_returns_without_hanging(tmp_path, launcher, failure):
    source, table = tmp_path / "input", tmp_path / "output"
    if failure != "missing":
        source.write_bytes(b"ok " * 8000)
    if failure == "invalid-utf8":
        with source.open("ab") as stream:
            stream.write(b"\xff")
    if failure == "same-file":
        table = source
    if failure == "output-directory":
        table.mkdir()
    result = run_mpi(launcher, 2, source, table)
    assert result.returncode != 0
    assert "TIMING " not in result.stdout
    if failure == "same-file":
        assert source.read_bytes() == b"ok " * 8000
    elif failure != "output-directory":
        assert not table.exists()
