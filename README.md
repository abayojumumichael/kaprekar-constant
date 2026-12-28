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
├── main.ipynb
├── kaprekar.py
├── tests/
│   └── test_kaprekar.py
├── requirements.txt
├── README.md
└── .gitignore
```

`kaprekar.py` contains the core routine and exhaustive dataset generator.
`main.ipynb` imports these functions and presents the statistical analysis
and visualisations. Core algorithm and dataset regression tests live in
`tests/test_kaprekar.py`; analysis-specific assertions remain in the notebook.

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
python -m notebook main.ipynb
```

In Jupyter, select **Kaprekar (Python 3.15.2)** as the kernel.
Restart the kernel and run all cells from top to bottom to regenerate
the dataset, execute the analysis assertions, and display the analysis
and figures. Save the notebook after execution to retain its outputs.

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

## Status

Work in progress.
