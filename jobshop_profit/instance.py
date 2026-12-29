"""Problem instances: the data class, the paper's 360 problems, Excel input and random problems."""
import ast
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


@dataclass
class Instance:
    """A job shop in which every job visits every machine once.

    Rows are jobs. Columns are operations in routing order (not machine order).

    routing    machine of each operation, numbered from 1
    p          processing time of each operation (whole periods)
    due        due date of each job
    tardy_cost cost per period that a job is late
    early_cost value added by each operation, charged per period that it is held early
    """
    routing: np.ndarray
    p: np.ndarray
    due: np.ndarray
    tardy_cost: np.ndarray
    early_cost: np.ndarray
    name: str = ""

    def __post_init__(self):
        self.routing = np.asarray(self.routing, dtype=np.int64)
        self.p = np.asarray(self.p, dtype=np.int64)
        self.due = np.asarray(self.due, dtype=np.int64)
        self.tardy_cost = np.asarray(self.tardy_cost, dtype=float)
        self.early_cost = np.asarray(self.early_cost, dtype=float)
        n, m = self.routing.shape
        if self.p.shape != (n, m) or self.early_cost.shape != (n, m):
            raise ValueError("routing, p and early_cost must have the same shape (jobs x operations)")
        if self.due.shape != (n,) or self.tardy_cost.shape != (n,):
            raise ValueError("due and tardy_cost must have one value per job")
        if any(sorted(r) != list(range(1, m + 1)) for r in self.routing.tolist()):
            raise ValueError("every job must visit each machine 1..m exactly once")
        if (self.p < 1).any():
            raise ValueError("processing times must be whole numbers of at least 1")
        if (self.early_cost < 0).any() or (self.tardy_cost <= 0).any():
            raise ValueError("early_cost must be >= 0 and tardy_cost must be > 0")

    @property
    def num_jobs(self):
        return self.routing.shape[0]

    @property
    def num_machines(self):
        return self.routing.shape[1]

    @property
    def slack_cost(self):
        """Cost per period of slack after each operation: the value added so far."""
        return np.cumsum(self.early_cost, axis=1)


def example():
    """The 2-job, 3-machine example of the paper's supplement (SF.1). Its optimal cost is 0."""
    return Instance(routing=[[1, 2, 3], [3, 1, 2]], p=[[4, 4, 4], [2, 3, 5]], due=[12, 14],
                    tardy_cost=[5, 2], early_cost=[[1, .5, 1.5], [.6, 1, .9]], name="SF.1 example")


@lru_cache(maxsize=2)
def _paper_rows(path):
    from openpyxl import load_workbook
    rows = list(load_workbook(path, read_only=True).worksheets[0].iter_rows(values_only=True))
    return rows[1:]


def load_paper_instance(index, due_multiple=1.5, path=DATA / "paper_instances.xlsx"):
    """One of the paper's 360 problems: index 0-179 and a due-date multiple of 1.5 or 1.1.

    Indices 0-59 are 3x3, 60-119 are 4x4 and 120-179 are 5x5. Within each size, the first 30
    have processing times of 1-2 periods and the last 30 have 1-3 periods.
    Costs are rounded to three decimals, as in the paper's experiments.
    """
    rows = _paper_rows(str(path))
    if not 0 <= index < len(rows):
        raise IndexError(f"index must be from 0 to {len(rows) - 1}")
    q = ast.literal_eval(rows[index][6])
    n, seq = q["num_jobs"], q["sequence"]
    jobs = range(1, n + 1)
    p = [[q["p"][j, m] for m in seq[j]] for j in jobs]
    cumulative = np.round([[q["aggE"][j, m] for m in seq[j]] for j in jobs], 3)
    return Instance(routing=[seq[j] for j in jobs], p=p,
                    due=[round(sum(row) * due_multiple) for row in p],
                    tardy_cost=[q["w"][j] for j in jobs],
                    early_cost=np.diff(cumulative, axis=1, prepend=0),
                    name=f"paper {index} (due-date multiple {due_multiple})")


def load_table(path):
    """Read a problem from Excel, one row per operation, in routing order within each job.

    Needed columns: 'Job j', 'dj' (due date), 'Wj' (tardiness cost per period),
    'Eij' (earliness cost per period), 'Machine' and 'Proc Time'.
    See jobshop_profit/data/instance_10x10.xlsx for an example.
    """
    from openpyxl import load_workbook
    rows = list(load_workbook(path, data_only=True).worksheets[0].iter_rows(values_only=True))
    col = {str(h).strip(): i for i, h in enumerate(rows[0]) if h is not None}
    missing = [c for c in ("Job j", "dj", "Wj", "Eij", "Machine", "Proc Time") if c not in col]
    if missing:
        raise ValueError(f"{path} has no column named {', '.join(missing)}")
    jobs = {}
    for r in rows[1:]:
        if r[col["Job j"]] is not None:
            jobs.setdefault(int(r[col["Job j"]]), []).append(r)
    ordered = [jobs[j] for j in sorted(jobs)]
    pick = lambda c: [[r[col[c]] for r in job] for job in ordered]
    return Instance(routing=pick("Machine"), p=pick("Proc Time"),
                    due=[job[0][col["dj"]] for job in ordered],
                    tardy_cost=[job[0][col["Wj"]] for job in ordered],
                    early_cost=pick("Eij"), name=Path(path).stem)


def random_instance(jobs=3, machines=3, max_time=2, due_multiple=1.5, seed=None):
    """A random problem with the paper's cost settings.

    Processing times are uniform on 1..max_time, earliness costs uniform on [0, 2/machines], and
    tardiness costs are 4 for the first 20% of the jobs, 2 for the next 60% and 1 for the rest
    (with at least one job at 4). Routings are random permutations, so this does not regenerate
    the paper's own problems; use load_paper_instance for those.
    """
    rng = np.random.default_rng(seed)
    p = rng.integers(1, max_time + 1, size=(jobs, machines))
    share = np.arange(1, jobs + 1) / jobs
    weight = np.where(share <= .2, 4, np.where(share <= .8, 2, 1))
    weight[0] = 4
    return Instance(routing=[rng.permutation(machines) + 1 for _ in range(jobs)], p=p,
                    due=[round(int(s) * due_multiple) for s in p.sum(axis=1)], tardy_cost=weight,
                    early_cost=rng.uniform(0, 2 / machines, size=(jobs, machines)).round(3),
                    name=f"random {jobs}x{machines} (seed {seed})")
