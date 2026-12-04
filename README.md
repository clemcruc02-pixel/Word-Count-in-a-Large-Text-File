# MPI word count

Count every word in a shared UTF-8 file with Python and `mpi4py`. Rank 0 writes a complete, sorted frequency table and prints the requested number of leading rows. Each worker reads its own byte range directly from the file.

## Install

Use 64-bit Python 3.11 or newer. Run the commands from the project root. The launcher and the MPI library loaded by Python must come from compatible installations. On a cluster with an MPI module, load that module and install `requirements.txt` in your Python environment. For a personal machine, the following commands install an MPI runtime in the virtual environment. [mpi4py installation guide](https://mpi4py.readthedocs.io/en/stable/install.html)

**Windows x64, PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt impi-rt
$env:Path = "$env:VIRTUAL_ENV\Library\bin;$env:Path"
```

**Linux or macOS, Bash or Zsh**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt mpich
```

## Run

Generate a 50 MiB corpus, then count it with four ranks. The generator and counter create the output directories as needed.

```console
python benchmarks/generate_text.py --size-mib 50 --output runs/input.txt
mpiexec -n 4 python src/mpi_wordcount.py --input runs/input.txt --output runs/counts.tsv --top-n 10
```

With the default seed of 42, this 50 MiB file contains **9,345,568 words and 69 distinct entries**.

For an installation with `mpirun`, the equivalent command is

```console
mpirun -np 4 python src/mpi_wordcount.py --input runs/input.txt --output runs/counts.tsv --top-n 10
```

Supply your own text file with `--input`. Across multiple hosts, all ranks need the same input contents and a working path to the Python script. Keep the input file fixed during a run. Use `--top-n 0` to suppress the preview. Every run writes all vocabulary entries to the UTF-8 TSV, with a header, in descending count order. Ties use ascending Unicode code-point order.

For example, the input `Go go! Don’t re-count. GO.` gives this full table. With `--top-n 2`, the preview contains `go` and `count`.

```text
word	count
go	3
count	1
don't	1
re	1
```

## What counts as a word

| Input | Counted tokens |
| --- | --- |
| `Don't`, `don’t`, `'DON’T'` | `don't` three times |
| `rock’n’roll`, `students’`, `rock''roll` | `rock'n'roll`, `students`, `rock`, `roll` |
| `state-of-the-art`, `re—use`, `a_b` | `state`, `of`, `the`, `art`, `re`, `use`, `a`, `b` |
| `42`, `3.5`, `A2` | `42`, `3`, `5`, `a2` |
| `Straße STRASSE` | `strasse` twice |

Text is normalized to Unicode NFC, so precomposed and decomposed spellings of `café` match. A word consists of Unicode alphanumeric runs, optionally joined by single internal straight or right-curly apostrophes. Punctuation, underscores, whitespace, and any combining marks left outside that definition separate words. Each complete word undergoes Unicode case folding. Invalid UTF-8 produces an error.

## How the work is divided

1. Rank 0 opens a read-only memory map. For each ideal cut at `file_size * rank // ranks`, it finds the next safe separator boundary. It checks the entire UTF-8 character touching the offset and keeps apostrophes and combining marks attached until a safe cut. The result is one half-open range `[start, end)` per rank. Adjacent ranges meet exactly.
2. `COMM_WORLD.scatter` sends each rank its two offsets. Every rank, including rank 0, maps the file read-only and counts its range in blocks of about 1 MiB. Blocks use the same boundary rule. One word can span several ideal cuts, in which case some ranks receive empty ranges.
3. Each rank builds a `collections.Counter`. The object collective `COMM_WORLD.reduce` pickles the counters and combines them with addition. For example, partial counts of 3 and 5 for the same word become 8 at the root. [mpi4py tutorial](https://mpi4py.readthedocs.io/en/stable/tutorial.html)
4. Rank 0 sorts the global vocabulary once, writes the TSV via a temporary file, and uses the same ordering for the terminal preview. An empty input produces a header-only TSV.

Mapping reserves virtual address space. Only pages touched by a rank need to be read. The Python working set depends on the block, the longest span without a safe separator, and the vocabulary. A single exceptionally long word can exceed the block size and limit load balance. For a vocabulary of size `V`, the final table needs `O(V)` entries on rank 0, and sorting takes `O(V log V)` comparisons.

## Benchmark

Run the driver directly from the activated environment. It starts separate MPI jobs at **1, 2, 4 and 8 ranks** using the same input and interpreter.

```console
python benchmarks/run_benchmark.py --input runs/input.txt --repeats 3
```

The driver prints median seconds for each phase and **speedup = median one-rank wall time / median P-rank wall time**. A value of 2.0 means the same workload finished in half the time. Each trial's full TSV must match the SHA-256 digest of the first one-rank TSV. Verification runs outside the timed interval.

| Column | Interval measured on rank 0 with `MPI.Wtime()` |
| --- | --- |
| `split(s)` | Map, find boundaries, scatter offsets, and synchronize |
| `count(s)` | Read and count local ranges through the collective completion check, including the slowest worker |
| `reduce(s)` | Combine the counters through receipt of the final map |
| `output(s)` | Sort the rows and write the complete TSV |
| `wall(s)` | From the initial synchronized start through the completed TSV |

Launcher startup, terminal printing, and MPI shutdown fall outside the reported wall time. Each individual run emits one machine-readable `TIMING` JSON line. Keeping the input size fixed measures strong scaling. File caching, available CPU cores, storage bandwidth, and vocabulary size all affect speedup. The generator repeats a seeded block of sentences with a small vocabulary. Set `--size-mib 200` for a larger corpus or `--seed 7` for another repeatable sequence.

Choose another launcher with `--launcher mpirun`. For a functional check on an Open MPI machine with fewer than eight available slots, use `--launcher-arg=--oversubscribe`. Use eight available cores for an eight-rank performance comparison.

## Tests

```console
python -m pytest -q -ra
```

The unit tests compare streamed chunks with an independent character-by-character serial counter. They exercise every possible cut in a short Unicode fixture, combining accents, long words, single-line files, empty input, and more ranks than bytes. Integration tests launch the actual MPI CLI, verify all rows and their order, check the preview and timers, and exercise coordinated error exits. Pytest reports the MPI tests as skipped if the Python binding or launcher is missing. Use `python -m pytest -m mpi -v` to run just those tests.

## Project files

```text
src/counting.py              UTF-8 boundaries, tokenization, and block counting
src/mpi_wordcount.py         MPI collectives, CLI, timing, and output
benchmarks/generate_text.py  Exact-size, seeded corpus generator
benchmarks/run_benchmark.py  1/2/4/8-rank scaling and output verification
tests/                      Serial reference, unit tests, and MPI integration tests
pytest.ini                  Test discovery and MPI marker
requirements.txt            Python dependencies
```
