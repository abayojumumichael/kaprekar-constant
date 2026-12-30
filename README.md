# Kaprekar's Constant

[![CI](https://github.com/abayojumumichael/kaprekar-constant/actions/workflows/ci.yml/badge.svg)](https://github.com/abayojumumichael/kaprekar-constant/actions/workflows/ci.yml)

A computational investigation of convergence to 6174 and efficient
batch transition counting in Python.

## Overview

This project determines how many transitions every eligible four-digit
integer requires to reach Kaprekar's constant, 6174. It then uses mathematical
structure, shared convergence paths and NumPy to compute the complete
population's transition counts more efficiently.

## Results at a Glance

| Investigation | Result |
|---|---|
| Complete-population analysis | **8,991 eligible starting integers**, covering 1000–9999 except the nine integers containing four identical digits. |
| Mathematical reduction | **54 digit-difference pairs** determine the successor: $K(n)=999(a-d)+90(b-c)$ for sorted digits $a\ge b\ge c\ge d$, enabling a compact lookup table. |
| Batch performance | **84.97× speedup (98.82% runtime reduction)** using warm NumPy lookup, reducing mean execution time from **19.37ms → 0.228 ms** per complete batch. |
| Correctness | **58 tests**, including exhaustive equivalence checks across all 8,991 eligible starts for every optimised counter and benchmark-export checks. |

![Speedups for all eight iteration-count workloads, distinguishing cold and warm memoised, lookup and vectorised implementations. Warm vectorised lookup achieves 84.97 times the reference speed.](docs/images/iteration-count-speedups.png)

The figure uses the [saved benchmark results](benchmarks/results/iteration_counts.csv).
Warm workloads reuse prepared state. Input-array construction is outside timing;
validation and output conversion to Python lists are included. These are
workload-specific results; timing boundaries and historical metadata limitations
are explained in the [performance investigation](notebooks/optimisation.ipynb).

Explore the [convergence analysis](notebooks/analysis.ipynb),
[optimisation investigation](notebooks/optimisation.ipynb) and
[implementation tests](tests/test_implementations.py).

## Investigation Coverage

- Implementation of Kaprekar's routine
- Exhaustive generation of 8,991 valid starting values
- Descriptive statistical analysis of iteration counts
- Probability distribution and moment calculations
- Visualisation of probability mass and cumulative
  distribution functions
- Arithmetic single-step optimisation with exhaustive equivalence tests
- Memoised iteration counts with an explicit cache contract
- A 54-entry digit-difference lookup table with exhaustive equivalence checks
- NumPy-vectorised batch validation and lookup
- Comparative iteration-count benchmarks using a string-based reference baseline
- A performance investigation using exported results, with cold/warm comparisons,
  runtime variability, speedup visualisations and explicit measurement limitations
- Benchmark exports retaining individual repeats, environment details and Git provenance

## Convergence Statistics

- Mean iteration count: 4.679
- Median iteration count: 5
- Maximum iteration count: 7

## Technologies

- Python 3.12 and 3.15 (tested on 3.12.16 and 3.15.2)
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NetworkX
- Jupyter Notebook

## Project Structure

```text
kaprekar-constant/
├── .github/
│   └── workflows/
│       └── ci.yml
├── kaprekar/
│   ├── __init__.py
│   ├── reference.py
│   ├── arithmetic.py
│   ├── memoised.py
│   ├── lookup.py
│   └── vectorised.py
├── tests/
│   ├── test_kaprekar.py
│   ├── test_implementations.py
│   └── test_benchmarks.py
├── benchmarks/
│   ├── __init__.py
│   ├── benchmark.py
│   └── results/
│       └── iteration_counts.csv
├── docs/
│   └── images/
│       └── iteration-count-speedups.png
├── notebooks/
│   ├── analysis.ipynb
│   └── optimisation.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

`kaprekar/reference.py` contains the reference routine and exhaustive dataset
generator. Its `kaprekar_iterations_reference()` counter uses the original
string-based step without constructing a sequence or memoising counts. The
existing sequence-based helpers remain available for the analysis notebook.
`notebooks/analysis.ipynb` imports these functions and presents the
statistical analysis and visualisations. Core algorithm and dataset regression
tests live in `tests/test_kaprekar.py`; analysis-specific assertions remain in
the analysis notebook. `kaprekar/arithmetic.py` implements the arithmetic
single-step variant, and `tests/test_implementations.py` checks equivalence
with the reference across all 10,000 four-digit states, including leading
zeros. Its shared `digit_differences()` helper supplies the outer and inner
sorted-digit differences used by both arithmetic steps and lookup queries.
The tests also check reference, arithmetic, memoised, lookup and vectorised
iteration counts across all 8,991 eligible starts. `kaprekar/memoised.py` caches
the remaining count for each visited state, while `kaprekar/lookup.py` groups
starts by their digit differences. `kaprekar/vectorised.py` applies digit
extraction, sorting and dense-array lookup to complete NumPy batches.

The [optimisation notebook](notebooks/optimisation.ipynb) explains the motivation,
mathematical reasoning, measured performance and trade-offs of each approach.
It validates and analyses the saved benchmark CSV, with separate cold and warm
results, runtime error bars and reference-relative speedups. It references
the package implementations and executes independently of the benchmark suite.

## Memoised Iteration Counts

The caller creates and owns the cache, then reuses it across starting values:

```python
from kaprekar.memoised import kaprekar_iterations_remaining
from kaprekar.reference import KAPREKARS_CONSTANT

cache = {KAPREKARS_CONSTANT: 0}
count = kaprekar_iterations_remaining(3524, cache)  # 3
```

The fixed-point entry `{6174: 0}` is required. The seed must be an integer zero,
including NumPy integer zero, but excluding booleans and floating-point zero.
Missing or invalid seeds raise `ValueError` rather than being silently repaired.
Invalid starting values or seeds leave the cache unchanged, even when the
requested starting value is already cached.

The function stores new counts and intermediate states in the same dictionary.
Existing cached counts are trusted to be correct; checking the seed does not
validate the entire cache. Starting from the seed alone, visiting all eligible
starts produces 8,992 entries: the 8,991 starting integers plus intermediate
state `0999`. The fixed point itself requires zero transitions.

Explicit initialisation makes cache preparation a caller responsibility and
exposes setup mistakes. A correctly seeded cache is not necessarily warm;
warmth depends on which additional states have already been computed.

## Digit-Difference Lookup

For sorted digits $a \ge b \ge c \ge d$, define the outer difference
$u=a-d$ and inner difference $v=b-c$. The next state is

$$
K(n)=999u+90v.
$$

The admissible pairs satisfy $1\le u\le9$ and $0\le v\le u$, giving
$\sum_{u=1}^{9}(u+1)=54$ entries. Each entry stores one transition to the
successor plus the remaining transitions from that successor. Table construction
uses a shared memoised cache; queries extract the pair and retrieve its count.

Build the table once and reuse it:

```python
from kaprekar.lookup import build_lookup_table, kaprekar_iterations_lookup

table = build_lookup_table()
count = kaprekar_iterations_lookup(3524, table)  # 3
```

The initial fixed point is an explicit exception: the entry for `(6, 2)` is 1,
as required by starts such as 7641 and 6200, but starting at 6174 returns 0.
Starting values use the same validation as the reference implementation.

Queries do not modify the table and trust its stored counts to be correct.
Use a complete, unmodified table from `build_lookup_table()`; a missing required
pair raises `KeyError`. The fixed-point case returns zero without consulting
the table. Four-digit zero padding is preserved by `digit_differences()`,
including for intermediate `0999` during table construction.

## Vectorised Batch Processing

Compute transition counts for a NumPy array of starting integers:

```python
import numpy as np

from kaprekar.vectorised import (
    build_lookup_array,
    kaprekar_iterations_vectorised,
)

numbers = np.array([3524, 7641, 6174])
table = build_lookup_array()

counts = kaprekar_iterations_vectorised(numbers, table)

print(counts)  # [3 1 0]
```

Build the lookup array once and reuse it across batches to avoid repeated
table preparation. Queries preserve the input order and do not modify the
lookup array.

## Installation

### Python Compatibility

The project was developed using **Python 3.15.2**. The 52 algorithm tests have
passed on both verified versions below. The full suite now includes six
benchmark measurement/export tests, verified locally on Python 3.15.2.

| Supported Python line | Verified version | Role |
|---|---|---|
| 3.12 | 3.12.16 | Algorithm tests verified; CI targets this line |
| 3.15 | 3.15.2 | Development environment; full 58-test suite verified |

The [CI workflow](.github/workflows/ci.yml) selects Python 3.12 without pinning
a patch release. The exact 3.12 patch used by CI can therefore differ from
the locally verified 3.12.16. Python 3.15.2 is the development version, rather
than a requirement for running the project.

### Environment Setup

From the project root, create and activate a virtual environment. These
examples use Python 3.12; use `python3.15` or `py -3.15` for the supported
3.15 line instead.

On macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Confirm that `python --version` reports the intended supported interpreter,
then install the dependencies and register the environment as a notebook kernel:

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name kaprekar --display-name "Kaprekar"
```

## Running the Notebooks

With the virtual environment activated, launch the
[analysis notebook](notebooks/analysis.ipynb) from the project root:

```bash
python -m notebook notebooks/analysis.ipynb
```

Running its cells regenerates the convergence dataset, checks the analysis
assertions and produces the statistical and graph visualisations.

To reproduce the performance analysis from the saved measurements, open
the [optimisation notebook](notebooks/optimisation.ipynb):

```bash
python -m notebook notebooks/optimisation.ipynb
```

Keep `benchmarks/results/iteration_counts.csv` in its documented location.
The notebook loads this file, checks its internal consistency and derives
comparison tables, figures and summary calculations from it. Running the
benchmark suite is not required to reproduce its tables and figures.

In either notebook, select **Kaprekar** as the kernel, then
restart the kernel and run all cells from top to bottom. Save after execution
to retain the outputs for viewing on GitHub.

The setup cells support kernels started in either the project root or the
`notebooks/` directory. The optimisation investigation covers methodology,
correctness, arithmetic, memoisation, difference-pair lookup, NumPy
vectorisation, comparative performance and engineering limitations.

To stop the notebook server, press `Ctrl+C` in the terminal. Run
`deactivate` when finished to leave the virtual environment.

## Running the Tests

With the virtual environment activated, run the test suite from the
project root:

```bash
python -m unittest discover -s tests -v
```

The suite covers input validation, known sequences, leading-zero handling,
transition counts, and exhaustive coverage of all 8,991 eligible starts.
It also checks the established iteration-frequency distribution and:

- Arithmetic iteration counts against reference sequence lengths.
- Memoised counts with fresh caches, shared caches and reverse input order.
- Rejection of invalid seeds and starting values without cache mutation.
- Acceptance of Python and NumPy integer-zero seeds.
- The complete cache's keys and transition-count recurrence, including `0999`.
- Repeated cache hits without further arithmetic-step evaluation.
- Known cases, including `6174 → 0` and `7641 → 1` transitions.
- Lookup equivalence for all eligible starts without changing the table.
- All 54 reachable difference pairs and their reference-derived counts.
- Lookup fixed-point handling, leading zeros, worst cases and NumPy inputs.
- Lookup input rejection and missing-entry errors without table mutation.
- Non-memoised reference counts against the original sequence-based calculation.
- Exhaustive agreement and consistent validation across all count implementations.
- Use of the original string-based step without sequence construction or caching
  in the reference counter.
- Vectorised batch counts, zero-step handling, integer dtype, one-dimensional
  shape, four-digit bounds and repeated-digit rejection.

All tests use Python's standard-library `unittest` module; no additional testing
dependency is required. The current suite contains 58 tests: 52 algorithm
tests and six benchmark tests. The latter check repeat normalisation,
summary reconstruction, exported settings and file hashes, unavailable Git
metadata, and a small end-to-end run covering all eight count workloads.

The [GitHub Actions workflow](.github/workflows/ci.yml) is configured to run
the same test command on an Ubuntu runner with Python 3.12 for every push
and pull request.

## Benchmark Entry Point

To collect new measurements, run the benchmark module from the project root
so package imports resolve:

```bash
python -m benchmarks.benchmark
```

The runner prints three comparisons to the terminal:

- **Single step:** input 1234, with 1,000,000 calls per repeat; times are
  reported in nanoseconds per step.
- **Batch:** one step for each of the 8,991 eligible starting integers,
  with 100 batches per repeat; times are reported in milliseconds per batch.
  This includes iterating over the inputs and constructing an output list.
- **Iteration counts:** one transition count for each of the 8,991 eligible
  starts, with 100 population batches per repeat; times are reported in
  milliseconds per batch. This compares Reference, Arithmetic, Memoised (cold),
  Memoised (warm), Lookup (cold), Lookup (warm), Vectorised (cold), and
  Vectorised (warm). Reference uses the string-based, non-memoised counter;
  none of the count workloads constructs convergence sequences.

All workloads use seven repeats. Each table names its speedup baseline:
**Reference** for all three comparisons. Speedup is the reference mean divided
by the implementation mean; values greater than `1.00x` indicate faster execution.

Tables report the mean and sample standard deviation of the per-operation
repeat averages to four decimal places, with speedups to two decimal places.
Since each timed duration is divided by the number of calls,
batch times describe one population batch, not the complete block of 100.
The standard deviation is not a confidence interval.

For the memoised comparison:

- **Cold:** a fresh `{6174: 0}` cache is created for every batch and shared
  across the starting integers within that batch. Cache creation and population
  are timed; it is not a separate fresh cache for every starting integer.
- **Warm:** a cache is populated with all 8,992 states before timing and reused
  across all timed batches. Cache population occurs outside the timed workload and is performed independently of assertions. Timings
  still include starting-value and seed validation, so they are not pure
  dictionary-lookup timings.

For lookup, **cold** includes building a fresh 54-entry table for every population
batch; **warm** reuses one table constructed before timing. Both include input
validation, digit-difference extraction, dictionary access and the output list.
These labels distinguish setup and reuse costs, not hardware cache states.

Vectorised **cold** includes constructing the dense lookup array per batch;
**warm** reuses one prebuilt array. Validation and result conversion with
`.tolist()` are timed, so every count workload returns the same Python-list
representation. The Python input list and its NumPy `int64` array are both
prepared before timing; their construction is excluded.

Before timing, every count workload is compared with the reference counts.
This preflight also populates the warm memoised cache unconditionally and checks
its 8,992 states. Preparation and checks execute independently of assertions,
including under `python -O`. Callable overhead is included, and `timeit` disables
garbage collection during timing. Count-only workloads exclude DataFrame
creation, statistical analysis and plotting.

Implementations are measured sequentially in their listed order. Python and
system details are printed alongside the results. Compare repeated runs on the
same machine under similar load; a single run does not establish a universal
speedup.

### Exported Iteration-Count Results

After printing its summaries, the runner writes three files under
`benchmarks/results/`, creating the directory if needed and **overwriting
the previous files**:

- `iteration_counts.csv`: the eight iteration-count summaries, preserving
  the existing schema used by the optimisation notebook.
- `iteration_counts_repeats.csv`: one row per implementation and repeat
  (56 rows with the default eight workloads and seven repeats).
- `iteration_counts_metadata.json`: the environment, run configuration,
  UTC start/completion timestamps and Git provenance for that run.

Only the iteration-count comparison is exported; the single-step and
one-step batch comparisons remain terminal output.

The [summary CSV](benchmarks/results/iteration_counts.csv) retains its columns:

| Column | Description |
|---|---|
| `implementation` | Algorithm name: Reference, Arithmetic, Memoised, Lookup or Vectorised |
| `cache_state` | `cold`, `warm` or `not applicable` |
| `batch_size` | Number of starting integers per batch; currently 8,991 |
| `mean_ms` | Mean execution time per batch, in milliseconds |
| `std_ms` | Sample standard deviation across per-batch repeat averages, in milliseconds |
| `speedup` | Reference mean divided by the implementation mean |

The CSV retains numeric precision rather than terminal display rounding.
The [optimisation notebook](notebooks/optimisation.ipynb) reads these results
and keeps cold and warm workloads distinct. Runtime error bars show one
sample standard deviation; they are not confidence intervals.

The repeat CSV records:

| Column | Description |
|---|---|
| `implementation`, `cache_state`, `batch_size` | Match the corresponding summary row |
| `repeat_index` | One-based repeat number within the workload |
| `batches_per_repeat` | Number of complete population batches timed in that repeat |
| `elapsed_s` | Raw elapsed seconds for the entire repeat |
| `ms_per_batch` | `elapsed_s / batches_per_repeat * 1000` |

The mean and sample SD can be recomputed from each workload's `ms_per_batch`
values. Repeats with the same index across different implementations are
measured sequentially; their indices do not imply paired or randomised trials.

The metadata JSON retains Python implementation/version, NumPy version,
operating-system details, processor, architecture, logical CPU count and
physical RAM where available. Unavailable details are `null`. It also records
the full Git commit SHA and whether the working tree was dirty before timing;
a dirty run's SHA identifies its base commit, not a complete snapshot of
uncommitted changes. Git fields are `null` when Git information is unavailable.

Run settings include the actual repeat count, batches per repeat, population
size, implementation order, reference baseline, timer and timing boundaries.
Metadata collection and file writing occur outside the timed workloads.
SHA-256 hashes bind the two CSVs to their metadata so mismatched files can be
detected. Keep all three files together when retaining a new benchmark run.

The historical CSV used by the current notebook outputs and README figure
predates these sidecars. Its original repeats and environment cannot be
recovered; new metadata is recorded only when collecting new timings.
No historical metadata, speedup uncertainty intervals or application memory
measurements are inferred from that snapshot. Recorded physical RAM describes
the machine, rather than memory consumed by an implementation.

## Status

Convergence analysis and the fixed-population performance investigation are
complete. Batch-size scaling and crossover analysis are deferred to a later
stage.
