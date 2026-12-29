"""Propagated set partitioning (PSP): turn a job shop into a small set-partitioning problem.

A *path* is one complete timing of one job. Choosing one path per job, with no two chosen paths
in conflict, gives a schedule. The numbered steps are those of the paper's Section 5.2.
"""
import time
from dataclasses import dataclass

import numpy as np
from numba import njit

from .instance import Instance

TOL = 0.01  # tolerance on the upper bound, as in the original C code


@dataclass
class PathSet:
    """The reduced set-partitioning problem."""
    instance: Instance
    upper_bound: float
    job: np.ndarray        # job of each path, numbered from 0
    start: np.ndarray      # start time of each operation, in routing order
    cost: np.ndarray       # marginal cost of each path
    conflict: np.ndarray   # conflict[i, k] is True if paths i and k cannot be chosen together
    paths_before: int      # paths and conflicts before the reductions of Steps 3 and 4
    conflicts_before: int
    seconds: float

    def __len__(self):
        return len(self.job)


@njit(cache=True)
def _enumerate(p, slack, due, tardy, ub, horizon):
    """Step 1: every timing of one job whose cost does not exceed the upper bound."""
    m = len(p)
    size, count = 1024, 0
    starts, costs = np.empty((size, m), np.int64), np.empty(size)
    s = np.zeros(m, np.int64)
    before = np.zeros(m + 1)           # before[k]: slack cost ahead of operation k
    k = 0
    while k >= 0:
        ready = 0 if k == 0 else s[k - 1] + p[k - 1]
        c = 0.0 if k == 0 else before[k - 1] + slack[k - 1] * (s[k] - ready)
        end = s[k] + p[k]
        if c > ub or end + p[k + 1:].sum() > horizon:
            k -= 1                     # starting later can only cost more: go back one operation
            if k >= 0:
                s[k] += 1
            continue
        if k < m - 1:
            before[k] = c
            k += 1
            s[k] = end
            continue
        total = c + slack[k] * max(due - end, 0) + tardy * max(end - due, 0)
        if total <= ub:
            if count == size:
                size *= 2
                bigger, more = np.empty((size, m), np.int64), np.empty(size)
                bigger[:count], more[:count] = starts[:count], costs[:count]
                starts, costs = bigger, more
            starts[count], costs[count] = s, total
            count += 1
        s[k] += 1
    return starts[:count].copy(), costs[:count].copy()


@njit(cache=True)
def _conflicts(job, begin, p, cost, ub, pair_bounding):
    """Step 2: paths of different jobs conflict if they overlap on a machine. One bit per pair."""
    n, m = begin.shape
    bits = np.zeros((n, (n + 63) // 64), np.uint64)
    one, pairs = np.uint64(1), 0
    for i in range(n):
        for k in range(i + 1, n):
            if job[i] == job[k]:
                continue
            hit = pair_bounding and cost[i] + cost[k] > ub
            if not hit:
                for h in range(m):
                    if begin[i, h] < begin[k, h] + p[job[k], h] and begin[k, h] < begin[i, h] + p[job[i], h]:
                        hit = True
                        break
            if hit:
                bits[i, k >> 6] |= one << np.uint64(k & 63)
                bits[k, i >> 6] |= one << np.uint64(i & 63)
                pairs += 1
    return bits, pairs


@njit(cache=True)
def _bound(bits, cost, first, alive, ub):
    """Step 3: drop paths that cannot be part of a schedule within the bound. Repeat until stable."""
    jobs, one = len(first) - 1, np.uint64(1)
    changed = True
    while changed:
        changed = False
        for j in range(jobs):
            for i in range(first[j], first[j + 1]):
                if not alive[i]:
                    continue
                total = cost[i]
                for g in range(jobs):
                    if g == j:
                        continue
                    best = np.inf      # paths of a job are sorted by cost: take the first that fits
                    for k in range(first[g], first[g + 1]):
                        if alive[k] and not (bits[i, k >> 6] >> np.uint64(k & 63)) & one:
                            best = cost[k]
                            break
                    total += best
                    if total > ub:
                        break
                if total > ub:
                    alive[i] = False
                    changed = True


@njit(cache=True)
def _dominate(bits, first, alive):
    """Step 4: drop a path if a path of the same job costs no more and has no extra conflicts."""
    for j in range(len(first) - 1):
        for i in range(first[j], first[j + 1]):
            if not alive[i]:
                continue
            for k in range(first[j], i):
                if not alive[k]:
                    continue
                subset = True
                for b in range(bits.shape[1]):
                    if bits[k, b] & ~bits[i, b]:
                        subset = False
                        break
                if subset:
                    alive[i] = False
                    break


@njit(cache=True)
def _unpack(bits, keep):
    n, one = len(keep), np.uint64(1)
    out = np.zeros((n, n), np.bool_)
    for a in range(n):
        for b in range(n):
            k = keep[b]
            out[a, b] = (bits[keep[a], k >> 6] >> np.uint64(k & 63)) & one
    return out


def propagate(instance, upper_bound, pair_bounding=False, reduce=True):
    """Steps 1-4 of PSP. Returns the reduced set-partitioning problem as a PathSet.

    upper_bound must be at least the optimal cost; use the cost of any feasible schedule
    (such as cp_wt_dual) plus a small margin.
    pair_bounding=True also marks two paths as conflicting when their joint cost exceeds the
    bound (Step 2a). The optimum is the same either way.
    reduce=False skips Steps 3 and 4.
    """
    clock = time.perf_counter()
    ub, q, slack = float(upper_bound), instance, instance.slack_cost
    horizon = int(q.due.max() + q.p.sum())
    starts, costs, job = [], [], []
    for j in range(q.num_jobs):
        s, c = _enumerate(q.p[j], slack[j], q.due[j], q.tardy_cost[j], ub, horizon)
        order = np.argsort(c, kind="stable")
        starts.append(s[order]); costs.append(c[order]); job.append(np.full(len(c), j))
    start, cost, job = np.concatenate(starts), np.concatenate(costs), np.concatenate(job)
    first = np.concatenate([[0], np.cumsum([len(c) for c in costs])])
    machine = q.routing - 1
    begin, p = np.empty_like(start), np.empty_like(q.p)
    np.put_along_axis(begin, machine[job], start, axis=1)       # reorder from operation to machine
    np.put_along_axis(p, machine, q.p, axis=1)
    bits, pairs = _conflicts(job, begin, p, cost, ub, pair_bounding)
    alive = np.ones(len(job), dtype=bool)
    if reduce:
        _bound(bits, cost, first, alive, ub + TOL)
        _dominate(bits, first, alive)
        _bound(bits, cost, first, alive, ub + TOL)
    keep = np.flatnonzero(alive)
    return PathSet(q, ub, job[keep], start[keep], cost[keep], _unpack(bits, keep),
                   len(job), int(pairs), time.perf_counter() - clock)
