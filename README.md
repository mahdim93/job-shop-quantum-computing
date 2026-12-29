# Job-shop scheduling for profit

Code and data for the paper **"Digital and Quantum Steps toward Profit in Job-Shop Scheduling"**.

It schedules a job shop for the least *marginal cost*: the cost of holding work in process plus the cost of late deliveries. The least marginal cost gives the most short-term profit. The main method is **propagated set partitioning (PSP)**, which turns the job shop into a small set-partitioning problem that digital, quantum-inspired or quantum solvers can handle.

No commercial licence, C compiler or quantum account is needed to get started.

## Install

You need Python 3.10 or newer.

```bash
git clone https://github.com/mahdim93/job-shop-quantum-computing
cd job-shop-quantum-computing
pip install ".[plot,qubo]"
```

## Try it

```bash
python -m jobshop_profit                                    # the small example in the supplement
python -m jobshop_profit --paper 100 --gantt schedule.png   # one of the paper's problems, with a chart
python -m jobshop_profit --random 4 4 --due-multiple 1.1    # a random 4x4 problem
python -m jobshop_profit --help
```

The first run takes a few extra seconds while the code compiles itself.

In Python:

```python
from jobshop_profit import load_paper_instance, solve

result = solve(load_paper_instance(100, due_multiple=1.5))
print(result)          # cost, times and the full schedule
result.start           # start time of each operation
```

[`examples/quickstart.ipynb`](examples/quickstart.ipynb) goes through each step, including charts and QUBOs.

## Solve your own problem

Rows are jobs. Columns are operations in the order they are done, and each job visits each machine once.

```python
from jobshop_profit import Instance, solve

shop = Instance(
    routing=[[1, 2, 3], [2, 1, 3]],               # machine of each operation
    p=[[2, 1, 2], [1, 2, 1]],                     # processing times, whole periods
    due=[6, 5],                                   # due dates
    tardy_cost=[4, 2],                            # cost per period late
    early_cost=[[.2, .3, .1], [.4, .1, .2]],      # value added by each operation, charged per period held
)
print(solve(shop))
```

You can also use an Excel file laid out like [`instance_10x10.xlsx`](jobshop_profit/data/instance_10x10.xlsx): `load_table("my_shop.xlsx")`, or `--file my_shop.xlsx` on the command line.

**Problem size:** PSP is meant for problems up to about 5 jobs and 5 machines. The number of paths grows quickly with size and slack. For larger shops, use the heuristic `cp_wt_dual(problem)`, which handles 10x10.

## Methods and solvers

| Paper | Here | Needs |
|---|---|---|
| PSP, exact | `solve(problem)` or `solver="highs"` | nothing extra |
| PSP/CPLEX | `solver="cplex"` | `pip install ".[cplex]"` and a CPLEX licence for large problems |
| PSP/QA Hybrid | `solver="dwave-hybrid"` | `pip install ".[dwave]"` and a D-Wave Leap account |
| PSP on the quantum processor | `solver="dwave-qpu"` | same |
| PSP/NGQ | not included (proprietary) | `build_qubo(paths)` gives the QUBO for any other solver |
| PSP, simulated annealing (for testing) | `solver="sa"` | `pip install ".[qubo]"` |
| CP_WT/Dual | `cp_wt_dual(problem)` | nothing extra |
| CP_MC | `cp_mc(problem)` | nothing extra |

`cp_wt_dual` and `cp_mc` use Google OR-Tools instead of IBM CP Optimizer. When several schedules have the same weighted tardiness, the two may choose different ones, so the CP_WT/Dual cost can differ from the paper's.

## Data

In [`jobshop_profit/data`](jobshop_profit/data):

- `paper_instances.xlsx`: the 180 base problems (30 each of 3x3, 4x4 and 5x5 with processing times up to 2 or 3). With due-date multiples of 1.5 and 1.1, they give the paper's 360 problems.
- `instance_10x10.xlsx`: a 10x10 problem with earliness costs.

## Licence

Apache 2.0 (see [LICENSE](LICENSE)). `paper_code` includes third-party code: cJSON (MIT) and D-Wave's job-shop scheduler (Apache 2.0).
