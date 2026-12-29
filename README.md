# Kaprekar's Constant

A computational and statistical exploration of
Kaprekar's constant (6174) using Python.

## Overview

This project investigates the convergence behaviour
of Kaprekar's routine across all valid four-digit
integers.

## Current Progress

- Implementation of Kaprekar's routine
- Exhaustive generation of 8,991 valid starting values
- Descriptive statistical analysis of iteration counts
- Probability distribution and moment calculations
- Visualisation of probability mass and cumulative
  distribution functions
- Arithmetic single-step optimisation with exhaustive equivalence tests
- Memoised iteration counts with an explicit cache contract
- Arithmetic and memoised cold/warm iteration-count benchmarks

## Key Findings

- Mean iteration count: 4.679
- Median iteration count: 5
- Maximum iteration count: 7

## Technologies

- Python 3.15.2
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NetworkX
- Jupyter Notebook

## Project Structure

```text
kaprekar-constant/
├── kaprekar/
│   ├── __init__.py
│   ├── reference.py
│   ├── arithmetic.py
│   └── memoised.py
├── tests/
│   ├── test_kaprekar.py
│   └── test_implementations.py
├── benchmarks/
│   ├── __init__.py
│   └── benchmark.py
├── notebooks/
│   ├── analysis.ipynb
│   └── optimisation.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

`kaprekar/reference.py` contains the reference routine and exhaustive dataset
generator. `notebooks/analysis.ipynb` imports these functions and presents the
statistical analysis and visualisations. Core algorithm and dataset regression
tests live in `tests/test_kaprekar.py`; analysis-specific assertions remain in
the analysis notebook. `kaprekar/arithmetic.py` implements the arithmetic
single-step variant, and `tests/test_implementations.py` checks equivalence
with the reference across all 10,000 four-digit states, including leading
zeros. It also checks arithmetic and memoised iteration counts across all
8,991 eligible starting integers. `kaprekar/memoised.py` caches the remaining
transition count for each visited state. The optimisation notebook is available
for recording further analysis.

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

## Installation

This project is developed using **Python 3.15.2**. Install that
version before setting up the environment.

From the project root, create and activate a virtual environment.

On macOS or Linux:

```bash
python3.15 -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Confirm that `python --version` reports `Python 3.15.2`, then install
the dependencies and register the environment as a notebook kernel:

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name kaprekar --display-name "Kaprekar (Python 3.15.2)"
```

## Running the Notebook

With the virtual environment activated, launch the notebook from
the project root:

```bash
python -m notebook notebooks/analysis.ipynb
```

In Jupyter, select **Kaprekar (Python 3.15.2)** as the kernel.
Restart the kernel and run all cells from top to bottom to regenerate
the dataset, execute the analysis assertions, and display the analysis
and figures. Save the notebook after execution to retain its outputs.

The setup cells support kernels started in either the project root or the
`notebooks/` directory. `notebooks/optimisation.ipynb` provides a separate
workspace for the upcoming benchmarking and optimisation stage.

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

All tests use Python's standard-library `unittest` module; no additional testing
dependency is required. The current suite contains 33 tests.

## Benchmark Entry Point

Run the benchmark module from the project root so package imports resolve:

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
  milliseconds per batch. This compares Arithmetic, Memoised (cold), and
  Memoised (warm), including validation, iteration and output-list construction.

All workloads use seven repeats. Each table names its speedup baseline:
**Reference** for the two single-step comparisons and **Arithmetic** for the
iteration-count comparison. Speedup is the baseline mean divided by the
implementation mean; values greater than `1.00x` indicate faster execution.

Tables report the mean and sample standard deviation of the per-operation
repeat averages. Since each timed duration is divided by the number of calls,
batch times describe one population batch, not the complete block of 100.
The standard deviation is not a confidence interval.

For the memoised comparison:

- **Cold:** a fresh `{6174: 0}` cache is created for every batch and shared
  across the starting integers within that batch. Cache creation and population
  are timed; it is not a separate fresh cache for every starting integer.
- **Warm:** a cache is populated with all 8,992 states before timing and reused
  across all timed batches. Preparation occurs outside the assertion. Timings
  still include starting-value and seed validation, so they are not pure
  dictionary-lookup timings.

Input generation and pre-timing correctness checks are outside the timed
region; callable overhead is included, and `timeit` disables garbage collection
during timing. Count-only workloads do not construct complete sequences or
include DataFrame creation, statistical analysis or plotting.

Implementations are measured sequentially in their listed order. Python and
system details are printed alongside the results. Compare repeated runs on the
same machine under similar load; a single run does not establish a universal
speedup. The current runner prints summaries and does not export result files.

## Status

Work in progress.
