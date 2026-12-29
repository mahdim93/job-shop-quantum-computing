"""Command line: python -m jobshop_profit --help"""
import argparse

from . import SOLVERS, example, load_paper_instance, load_table, random_instance, solve


def main(argv=None):
    a = argparse.ArgumentParser(prog="jobshop-profit", description="Schedule a job shop for least marginal cost (most profit).")
    which = a.add_mutually_exclusive_group()
    which.add_argument("--paper", type=int, metavar="INDEX", help="one of the paper's problems, 0-179")
    which.add_argument("--file", help="an Excel file laid out like jobshop_profit/data/instance_10x10.xlsx")
    which.add_argument("--random", type=int, nargs=2, metavar=("JOBS", "MACHINES"), help="a random problem")
    a.add_argument("--due-multiple", type=float, default=1.5, help="due-date multiple for --paper and --random (default 1.5; the paper also uses 1.1)")
    a.add_argument("--max-time", type=int, default=2, help="longest processing time for --random (default 2)")
    a.add_argument("--seed", type=int, default=1, help="seed for --random and for --solver sa (default 1)")
    a.add_argument("--solver", choices=SOLVERS, default="highs")
    a.add_argument("--time-limit", type=float, default=300, help="seconds (default 300)")
    a.add_argument("--gantt", metavar="FILE", help="save a Gantt chart, for example schedule.png")
    o = a.parse_args(argv)
    if o.paper is not None:
        problem = load_paper_instance(o.paper, o.due_multiple)
    elif o.file:
        problem = load_table(o.file)
    elif o.random:
        problem = random_instance(*o.random, o.max_time, o.due_multiple, o.seed)
    else:
        problem = example()
    result = solve(problem, o.solver, time_limit=o.time_limit, seed=o.seed)
    print(result)
    if o.gantt and result.feasible:
        from .plot import gantt
        gantt(result, o.gantt)
        print(f"Gantt chart saved to {o.gantt}")
    return 0 if result.feasible else 1
