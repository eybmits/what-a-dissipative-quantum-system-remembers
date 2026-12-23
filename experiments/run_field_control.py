#!/usr/bin/env python3
"""Which part of the transverse field decides over the capacity with equal phases, the constant one or the input?

Equal-phase channel at gamma = 64 and the fixed amplitude eta = 1. The constant part and the input part of the field are
each uniform (mode-matched to the channel) or reversed on spins 4 and 5 (not mode-matched). With both parts reversed this
is the opposite-phase channel, up to the signs of the couplings between the two groups. Exact covariances, all delays,
eight reservoirs, and the same with 10^6 shots per step and setting.

Run with:  python experiments/run_field_control.py [--workers 2] [--threads 1]   (resumes; about ten minutes on an idle machine)
           python experiments/run_field_control.py --analyse
"""
import argparse
import time

import exact_capacity as ec  # sets the BLAS threads from --threads
import run_final_scaling as rfs

OUT = ec.HERE.parent / "results" / "field_control" / "control.jsonl"
GAMMA = 64.0
SIGNS = {"uniform": (1, 1, 1, 1, 1), "reversed": (1, 1, 1, -1, -1)}
SHOTS = 10 ** 6


def case(task):
    seed, constant, inputs = task
    t0 = time.time()
    G, X1 = ec.fields(seed, SIGNS[constant], SIGNS[inputs])
    c = ec.Covariances(G + GAMMA * ec.psim.blocks()["shared"], X1, 1.0)
    exact, sampled = c.capacity((None, SHOTS))
    return {"seed": seed, "constant": constant, "input": inputs, "gamma": GAMMA, "eta": 1.0, "exact": exact,
            "shots_1000000": sampled, "residual": c.residual, "converged": c.converged,
            "seconds": round(time.time() - t0, 1)}


def analyse():
    rows = ec.rows(OUT)
    print("not converged:", sum(not r["converged"] for r in rows), " largest residual: %.1e" % max(r["residual"] for r in rows))
    for constant in SIGNS:
        for inputs in SIGNS:
            use = [r for r in rows if (r["constant"], r["input"]) == (constant, inputs)]
            for field in ("exact", "shots_1000000"):
                print(f"constant part {constant:8s} input part {inputs:8s} {field:13s} {ec.summary([r[field] for r in use])}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--analyse", action="store_true")
    a = p.parse_args()
    if not a.analyse:
        tasks = [(s, c, i) for s in rfs.deterministic_seeds(8) for c in SIGNS for i in SIGNS]
        ec.resume(OUT, tasks, case, ("seed", "constant", "input"), a.workers)
    analyse()
