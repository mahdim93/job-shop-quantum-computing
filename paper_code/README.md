# Code used for the paper's experiments

This is the authors' original research code, kept as the record of how the results were produced.
To solve problems, use the `jobshop_profit` package in the main folder instead.

| File | What it does |
|---|---|
| `main.ipynb` | Generates the problems and runs the experiments |
| `python_modules/utilities.py` | ATC/Dual, CP_WT/Dual, CP_MC, MIP, set partitioning and QUBO models |
| `python_modules/job_shop_scheduler.py`, `job_shop_experiment.py`, `utils.py` | Third-party job-shop code used to generate problems (D-Wave; Carugno et al. 2022) |
| `c_modules/` | PSP propagation, conflict checking and reductions, in C (includes the cJSON library) |

Running it needs IBM CPLEX Studio (CPLEX and CP Optimizer), a D-Wave Leap account, and a C compiler:

1. Build the C library: `make -C c_modules`. The Python code looks for it in `./c_modules`, so run everything from this folder.
2. Install the Python packages: `pip install -r requirements.txt`.
3. In `solvingJJSbyCP` (`python_modules/utilities.py`), set `execfile` to your CP Optimizer program.
4. The notebook reads `instances.xlsx`. Copy `../jobshop_profit/data/paper_instances.xlsx` here under that name.
5. In the notebook, uncomment the methods to run and set the due-date multiple (`1.1` or `1.5`).

The NGQ solver is proprietary and is not included.
