import sys

import pytest

from benchmarks import run_benchmark


@pytest.mark.parametrize("different_table", [False, True])
def test_benchmark_medians_and_verification(tmp_path, monkeypatch, capsys, different_table):
    # Controlled trial times exercise the report independently of launcher availability.
    source = tmp_path / "input.txt"
    source.write_bytes(b"some words")
    monkeypatch.setattr(sys, "argv", ["benchmark", "--input", str(source), "--launcher", "test"])
    typical = {1: 8.0, 2: 5.0, 4: 2.0, 8: 10.0}
    factors = {ranks: iter([20.0, 1.0, 0.5]) for ranks in typical}

    def trial(launcher, options, ranks, source, table):
        seconds = typical[ranks] * next(factors[ranks])
        timing = {phase: seconds / 4 for phase in run_benchmark.PHASES}
        timing["wall_s"] = seconds
        table.write_bytes(b"")
        digest = b"different" if different_table and ranks == 4 else b"same"
        return timing, digest

    monkeypatch.setattr(run_benchmark, "run_trial", trial)
    status = run_benchmark.main()
    stdout, stderr = capsys.readouterr()
    if different_table:
        assert status == 1
        assert "4-rank table differs" in stderr
    else:
        assert status == 0
        rows = [line.split() for line in stdout.splitlines() if line.endswith("x")]
        assert [(row[0], row[-1]) for row in rows] == [
            ("1", "1.00x"), ("2", "1.60x"), ("4", "4.00x"), ("8", "0.80x")
        ]
