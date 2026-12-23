#!/usr/bin/env python3
"""Do the collective channels fall behind independent decay when the loss is weak?

Independent decay, equal phases and opposite phases at gamma = 1/64 with the scaled amplitude eta = 1/8, with the
protocol of the capacity table (stage budget_replay of run_clock.py): every output step replays its last tau_90 inputs
from |00000>, at budgets of 10^8, 10^9 and 10^10 reservoir steps per output step. Eight reservoirs. The input
dependence of a step is interpolated at 7 instead of 10 nodes, which is enough at this amplitude. The analysis compares
independent decay with the values stored in results/clock/budget_replay.jsonl.

Run with:  python experiments/run_weak_loss.py [--workers 3]   (resumes; about half an hour)
           python experiments/run_weak_loss.py --analyse
"""
import argparse
import time

import exact_capacity as ec  # sets the BLAS threads from --threads
import run_clock as rc
import run_dark_projection as rdp
import run_final_scaling as rfs

rdp.NODES = 7
OUT = ec.HERE.parent / "results" / "weak_loss" / "budget.jsonl"
GAMMA = 1 / 64


def case(task):
    t0 = time.time()
    record = rc.budget_replay_case((*task, GAMMA, "gentle_weak"))
    return {**record, "seconds": round(time.time() - t0, 1)}


def analyse():
    rows = ec.rows(OUT)
    for name in ("separate", "shared", "signed"):
        use = [r for r in rows if r["design"] == name]
        if use:
            print(f"{name}: exact {ec.summary([r['exact'] for r in use])}, tau_90 {ec.summary([r['tau90'] for r in use])}")
            for k, budget in enumerate(rc.REPLAY_BUDGETS):
                print(f"   budget {budget:.0e}: {ec.summary([r['memory'][k] for r in use])}")
    stored = {r["seed"]: r for r in ec.rows(rc.OUT / "budget_replay.jsonl")
              if (r["design"], r["gamma"], r["rule"]) == ("separate", GAMMA, "gentle_weak")}
    pairs = [(r, stored[r["seed"]]) for r in rows if r["design"] == "separate" and r["seed"] in stored]
    if pairs:                            # the last digits of the probabilities change the random draws of the shots
        print("independent decay, largest difference from the stored table: exact %.0e units, with shots %.2f units" % (
            max(abs(r["exact"] - s["exact"]) for r, s in pairs),
            max(abs(x - y) for r, s in pairs for x, y in zip(r["memory"], s["memory"]))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--analyse", action="store_true")
    a = p.parse_args()
    if not a.analyse:
        tasks = [(s, n) for n in ("shared", "signed", "separate") for s in rfs.deterministic_seeds(8)]
        ec.resume(OUT, tasks, case, ("seed", "design"), a.workers)
    analyse()
