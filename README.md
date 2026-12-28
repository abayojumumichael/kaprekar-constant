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
│   └── arithmetic.py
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
zeros. The optimisation notebook is available for recording further analysis.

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
It also checks the complete iteration-frequency distribution against the
established results. Tests use Python's standard-library `unittest` module;
no additional testing dependency is required.

## Benchmark Entry Point

Run the benchmark module from the project root so package imports resolve:

```bash
python -m benchmarks.benchmark
```

The runner compares reference and arithmetic single-step implementations:

- **Single step:** input 1234, with 1,000,000 calls per repeat; times are
  reported in nanoseconds per step.
- **Batch:** one step for each of the 8,991 eligible starting integers,
  with 100 batches per repeat; times are reported in milliseconds per batch.
  This includes iterating over the inputs and constructing an output list.

Both workloads use seven repeats. Tables report the mean and sample standard
deviation of the per-operation repeat averages, plus speedup relative to the
reference mean. The standard deviation is not a confidence interval. Input
generation is outside the timed region; callable overhead is included, and
`timeit` disables garbage collection during timing. These benchmarks measure
single-step performance, not complete convergence sequences or notebook runtime.

Python and system details are printed with the results. Compare timings on the
same machine under similar load; avoid treating one run as a universal speedup.

## Status

Work in progress.
