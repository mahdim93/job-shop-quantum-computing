"""Step 5 of PSP: solve the set-partitioning problem, as an integer program or as a QUBO."""
import time
from dataclasses import dataclass, field

import numpy as np

from .heuristic import cp_wt_dual, marginal_cost
from .psp import PathSet, propagate


@dataclass
class Result:
    solver: str
    cost: float | None             # marginal cost, or None if no feasible schedule was returned
    start: np.ndarray | None       # start times (jobs x operations, in routing order)
    optimal: bool                  # True only if the solver proved optimality
    problem: PathSet
    solve_seconds: float
    info: dict = field(default_factory=dict)

    @property
    def feasible(self):
        return self.cost is not None

    @property
    def instance(self):
        return self.problem.instance

    def __str__(self):
        q, s = self.problem, self.instance
        lines = [f"{s.name or 'instance'}: {s.num_jobs} jobs, {s.num_machines} machines",
                 f"solver           {self.solver}",
                 f"paths            {q.paths_before} -> {len(q)} after reductions",
                 f"conflicts        {q.conflicts_before} -> {int(q.conflict.sum()) // 2}",
                 f"time (seconds)   transformation {q.seconds:.3f}, set partitioning {self.solve_seconds:.3f}"]
        if not self.feasible:
            return "\n".join(lines + ["no feasible schedule was returned"])
        lines.append(f"marginal cost    {self.cost:.3f}{' (optimal)' if self.optimal else ''}")
        for j in range(s.num_jobs):
            ops = "  ".join(f"M{s.routing[j, k]}: {self.start[j, k]}-{self.start[j, k] + s.p[j, k]}"
                            for k in range(s.num_machines))
            lines.append(f"  job {j + 1} (due {s.due[j]})  {ops}")
        return "\n".join(lines)


def _rows(q):
    """Constraints (7), one path per job, and (4b), one aggregated conflict row per path."""
    once = [np.flatnonzero(q.job == j) for j in range(q.instance.num_jobs)]
    side = [(i, np.flatnonzero(q.conflict[i])) for i in range(len(q)) if q.conflict[i].any()]
    return once, side


def _highs(q, time_limit, **_):
    import highspy
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("time_limit", float(time_limit))
    for c in q.cost:
        h.addVariable(0, 1, float(c), type=highspy.HighsVarType.kInteger)
    once, side = _rows(q)
    for ix in once:
        h.addRow(1, 1, len(ix), ix.astype(np.int32), np.ones(len(ix)))
    for i, ix in side:
        h.addRow(-highspy.kHighsInf, len(ix), len(ix) + 1,
                 np.append(ix, i).astype(np.int32), np.append(np.ones(len(ix)), len(ix)))
    h.run()
    x = np.array(h.getSolution().col_value)
    return np.flatnonzero(x > .5), h.getModelStatus() == highspy.HighsModelStatus.kOptimal, {}


def _cplex(q, time_limit, **_):
    from docplex.mp.model import Model
    with Model() as model:
        x = model.binary_var_list(len(q))
        once, side = _rows(q)
        for ix in once:
            model.add_constraint(model.sum(x[i] for i in ix) == 1)
        for i, ix in side:
            model.add_constraint(len(ix) * x[i] + model.sum(x[k] for k in ix) <= len(ix))
        model.minimize(model.sum(float(c) * v for c, v in zip(q.cost, x)))
        model.parameters.timelimit = time_limit
        model.parameters.mip.tolerances.mipgap = 0
        found = model.solve()
        chosen = np.array([i for i, v in enumerate(x) if found and v.solution_value > .5], dtype=int)
        return chosen, "optimal" in model.solve_details.status, {}


def build_qubo(problem, penalty=None):
    """The QUBO (1d) as {(i, k): coefficient}, plus the constant to add to its energy.

    For a feasible selection of paths, energy + constant is its marginal cost.
    The default penalty is the upper bound, as in the paper.
    """
    q = problem
    v = float(penalty if penalty is not None else max(q.upper_bound, .1))
    qubo = {(i, i): float(c) - v for i, c in enumerate(q.cost)}
    same = q.job[:, None] == q.job[None, :]
    for i, k in np.argwhere(np.triu(same | q.conflict, 1)).tolist():
        qubo[i, k] = 2 * v
    return qubo, v * q.instance.num_jobs


def _annealer(kind):
    def run(q, penalty=None, num_reads=1000, seed=None, device=None, **_):
        qubo, constant = build_qubo(q, penalty)
        info = {"constant": constant, "num_reads": num_reads}
        if kind == "sa":
            from dwave.samplers import SimulatedAnnealingSampler
            answer = SimulatedAnnealingSampler().sample_qubo(qubo, num_reads=num_reads, seed=seed)
        elif kind == "dwave-hybrid":
            from dwave.system import LeapHybridSampler
            answer = LeapHybridSampler().sample_qubo(qubo)
            info.pop("num_reads")
        else:
            from dwave.system import DWaveSampler, EmbeddingComposite
            sampler = EmbeddingComposite(DWaveSampler(solver=device) if device else DWaveSampler())
            answer = sampler.sample_qubo(qubo, num_reads=num_reads)
        best = answer.first
        info.update(energy=float(best.energy), solver_info=dict(answer.info))
        return np.array(sorted(i for i, on in best.sample.items() if on), dtype=int), False, info
    return run


SOLVERS = {"highs": _highs, "cplex": _cplex, "sa": _annealer("sa"),
           "dwave-hybrid": _annealer("dwave-hybrid"), "dwave-qpu": _annealer("dwave-qpu")}


def solve(problem, solver="highs", upper_bound=None, margin=0.1, time_limit=300, **options):
    """Solve an Instance (or a PathSet from propagate) and return a Result.

    solver       'highs' (free, exact), 'cplex' (exact), 'sa' (simulated annealing on this
                 computer), 'dwave-hybrid' or 'dwave-qpu' (need a D-Wave Leap account)
    upper_bound  cost of a known schedule; by default cp_wt_dual finds one
    margin       added to the upper bound so that the known schedule itself stays feasible
    options      num_reads, penalty and seed for the QUBO solvers; device for 'dwave-qpu'
    """
    if solver not in SOLVERS:
        raise ValueError(f"unknown solver {solver!r}; choose from {', '.join(SOLVERS)}")
    if not isinstance(problem, PathSet):
        if upper_bound is None:
            upper_bound = cp_wt_dual(problem, time_limit).cost
        problem = propagate(problem, upper_bound + margin)
    missing = set(range(problem.instance.num_jobs)) - set(problem.job.tolist())
    if missing:
        raise ValueError("no schedule exists within the upper bound; use a larger upper_bound")
    clock = time.perf_counter()
    chosen, optimal, info = SOLVERS[solver](problem, time_limit=time_limit, **options)
    seconds = time.perf_counter() - clock
    # Check the answer instead of trusting it: annealers can return infeasible selections.
    ok = (sorted(problem.job[chosen].tolist()) == list(range(problem.instance.num_jobs))
          and not problem.conflict[np.ix_(chosen, chosen)].any())
    if not ok:
        return Result(solver, None, None, False, problem, seconds, info)
    start = problem.start[chosen[np.argsort(problem.job[chosen])]]
    return Result(solver, marginal_cost(problem.instance, start), start, optimal, problem, seconds, info)
