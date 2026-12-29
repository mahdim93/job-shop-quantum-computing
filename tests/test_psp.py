import numpy as np
import pytest

from jobshop_profit import (Instance, build_qubo, cp_mc, cp_wt_dual, example, load_paper_instance,
                            load_table, marginal_cost, propagate, random_instance, solve)
from jobshop_profit.instance import DATA


def assert_valid(q, start):
    end = start + q.p
    assert (start >= 0).all() and (start[:, 1:] >= end[:, :-1]).all()
    for m in range(1, q.num_machines + 1):
        ops = sorted((start[i], end[i]) for i in map(tuple, np.argwhere(q.routing == m)))
        assert all(a[1] <= b[0] for a, b in zip(ops, ops[1:]))


def test_example():
    r = solve(example())
    assert r.optimal and r.cost == 0
    # non-optimal schedule 1 of the supplement (Table T.3) costs 45.8
    assert marginal_cost(example(), [[5, 9, 13], [0, 2, 13]]) == pytest.approx(45.8)


@pytest.mark.parametrize("index", [0, 17, 45, 61, 80, 100])
@pytest.mark.parametrize("multiple", [1.5, 1.1])
def test_paper_optimum(index, multiple):
    q = load_paper_instance(index, multiple)
    r = solve(q)
    direct = cp_mc(q)
    assert r.optimal and direct.optimal and r.cost == pytest.approx(direct.cost, abs=1e-3)
    assert_valid(q, r.start)


@pytest.mark.parametrize("seed", range(6))
def test_agrees_with_constraint_programming(seed):
    q = random_instance(3, 4, 3, 1.2, seed)
    direct, bound = cp_mc(q), cp_wt_dual(q)
    assert direct.optimal and bound.cost >= direct.cost - 1e-6
    assert_valid(q, bound.start)
    for options in ({}, {"pair_bounding": True}, {"reduce": False}):
        assert solve(propagate(q, bound.cost + .1, **options)).cost == pytest.approx(direct.cost, abs=1e-3)


def test_qubo_energy_is_marginal_cost():
    pytest.importorskip("dwave.samplers")
    q = load_paper_instance(20, 1.1)
    paths = propagate(q, cp_wt_dual(q).cost + .1)
    r = solve(paths, "sa", num_reads=500, seed=1)
    assert r.feasible and not r.optimal
    assert r.info["energy"] + build_qubo(paths)[1] == pytest.approx(r.cost, abs=1e-6)
    assert r.cost == pytest.approx(solve(paths).cost, abs=1e-3)


def test_excel_input():
    q = load_table(DATA / "instance_10x10.xlsx")
    assert (q.num_jobs, q.num_machines, q.p[0, 0]) == (10, 10, 72)


def test_bad_input():
    with pytest.raises(ValueError, match="exactly once"):
        Instance([[1, 1]], [[1, 1]], [3], [1], [[0, 0]])
    with pytest.raises(ValueError, match="larger upper_bound"):
        solve(load_paper_instance(0, 1.5), upper_bound=0)
