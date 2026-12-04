from pathlib import Path
import subprocess
import sys


GENERATOR = Path(__file__).resolve().parents[1] / "benchmarks" / "generate_text.py"


def test_generator_is_exact_reproducible_utf8(tmp_path):
    outputs = []
    for name in ("first", "second"):
        path = tmp_path / name / "test.txt"
        subprocess.run([sys.executable, str(GENERATOR), "--output", str(path),
                        "--size-mib", "1", "--seed", "7"], check=True)
        outputs.append(path.read_bytes())
    assert outputs[0] == outputs[1]
    assert len(outputs[0]) == 1024**2
    assert "café" in outputs[0].decode("utf-8")
