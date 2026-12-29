"""The CP_WT/Dual two-stage heuristic and the CP_MC model, with free solvers.

The paper used IBM CP Optimizer. This module uses Google OR-Tools (CP-SAT) and HiGHS, so no
licence is needed. A problem can have several schedules with the least weighted tardiness; the two
solvers may pick different ones, so the heuristic's cost can differ from the paper's.
"""
import time
from dataclasses import dataclass

import numpy as np

from .instance import Instance

SCALE = 10_000  # CP-SAT needs whole-number costs


@dataclass
class Schedule:
    instance: Instance
    start: np.ndarray      # start time of each operation (jobs x operations, in routing order)
    cost: float            # marginal cost
    seconds: float = 0.0
    optimal: bool = False  # proven optimal for marginal cost


def marginal_cost(instance, start):
    """Marginal cost of a schedule (expression 1b): slack after each operation plus tardiness."""
    q, start = instance, np.asarray(start, dtype=float)
    end = start + q.p
    slack = np.empty_like(start)
    slack[:, :-1] = start[:, 1:] - end[:, :-1]
    slack[:, -1] = np.maximum(q.due - end[:, -1], 0)
    return float((slack * q.slack_cost).sum() + (np.maximum(end[:, -1] - q.due, 0) * q.tardy_cost).sum())


def _cp(instance, earliness, time_limit, workers, seed):
    from ortools.sat.python import cp_model
    q, model = instance, cp_model.CpModel()
    n, m = q.num_jobs, q.num_machines
    horizon = int(q.due.max() + q.p.sum())
    s = [[model.new_int_var(0, horizon, "") for _ in range(m)] for _ in range(n)]
    on_machine, terms = {}, []
    rate = np.rint(q.slack_cost * SCALE).astype(int)
    for j in range(n):
        for k in range(m):
            on_machine.setdefault(int(q.routing[j, k]), []).append(
                model.new_fixed_size_interval_var(s[j][k], int(q.p[j, k]), ""))
            if k < m - 1:
                model.add(s[j][k + 1] >= s[j][k] + int(q.p[j, k]))
                if earliness:
                    terms.append(int(rate[j, k]) * (s[j][k + 1] - s[j][k] - int(q.p[j, k])))
        late, early = model.new_int_var(0, horizon, ""), model.new_int_var(0, horizon, "")
        model.add(late - early == s[j][-1] + int(q.p[j, -1]) - int(q.due[j]))
        terms.append(int(round(q.tardy_cost[j] * SCALE)) * late)
        if earliness:
            terms.append(int(rate[j, -1]) * early)
    for intervals in on_machine.values():
        model.add_no_overlap(intervals)
    model.minimize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.random_seed = seed
    if workers:
        solver.parameters.num_workers = workers
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"no schedule found within {time_limit} seconds")
    return np.array([[solver.value(v) for v in row] for row in s]), status == cp_model.OPTIMAL


def _retime(instance, start):
    """Second stage: keep the machine sequences and find the cheapest timing (linear program)."""
    import highspy
    q, h = instance, highspy.Highs()
    h.silent()
    n, m, inf = q.num_jobs, q.num_machines, highspy.kHighsInf
    s = [[h.addVariable(0, inf) for _ in range(m)] for _ in range(n)]
    cost = 0
    for j in range(n):
        for k in range(m - 1):
            gap = h.addVariable(0, inf)
            h.addConstr(s[j][k + 1] - s[j][k] - gap == int(q.p[j, k]))
            cost += float(q.slack_cost[j, k]) * gap
        late, early = h.addVariable(0, inf), h.addVariable(0, inf)
        h.addConstr(s[j][-1] - late + early == int(q.due[j] - q.p[j, -1]))
        cost += float(q.tardy_cost[j]) * late + float(q.slack_cost[j, -1]) * early
    for machine in range(1, m + 1):
        ops = sorted((int(start[j, k]), j, k) for j, k in np.argwhere(q.routing == machine))
        for (_, j, k), (_, g, l) in zip(ops, ops[1:]):
            h.addConstr(s[g][l] - s[j][k] >= int(q.p[j, k]))
    h.minimize(cost)
    x = h.getSolution().col_value
    return np.rint([[x[v.index] for v in row] for row in s]).astype(int)


def cp_wt_dual(instance, time_limit=300, workers=None, seed=1):
    """CP_WT/Dual: sequence by least weighted tardiness, then retime for least marginal cost."""
    clock = time.perf_counter()
    start, _ = _cp(instance, False, time_limit, workers, seed)
    start = _retime(instance, start)
    return Schedule(instance, start, marginal_cost(instance, start), time.perf_counter() - clock)


def cp_mc(instance, time_limit=300, workers=None, seed=1):
    """CP_MC: minimize marginal cost directly with constraint programming."""
    clock = time.perf_counter()
    start, optimal = _cp(instance, True, time_limit, workers, seed)
    return Schedule(instance, start, marginal_cost(instance, start), time.perf_counter() - clock, optimal)
