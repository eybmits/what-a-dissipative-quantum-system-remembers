#!/usr/bin/env python3
"""The best ratio nu of mixing to leak at a given number of shots, from exact covariances with shot noise.

Opposite phases at gamma = 256 and 4096 (eta = sqrt(nu / gamma)) and independent decay at gamma = 1/64 and 1/4096
(eta = sqrt(nu gamma)), with 10^6 and 10^8 shots per step and setting, four reservoirs. The capacity is summed over all
delays. A coarse grid in log2(nu) is refined around each maximum with steps of 1 and 1/2. The best nu is the vertex of the
parabola in log2(nu) through the highest point and its two neighbours at half a step.

The capacity without shot noise is stored as well. For opposite phases at gamma = 4096 some combinations of the features
are fainter than the cutoff 10^-12 of its inversion, so there it is a lower bound. The values with shots are not affected.

Run with:  python experiments/run_shot_noise.py [--workers 3]   (resumes; about an hour)
           python experiments/run_shot_noise.py --analyse
"""
import argparse
import time

import exact_capacity as ec  # sets the BLAS threads from --threads
import numpy as np
import run_final_scaling as rfs

OUT = ec.HERE.parent / "results" / "shot_noise" / "best_nu.jsonl"
SHOTS = (10 ** 6, 10 ** 8)
POINTS = (("signed", 256.0), ("signed", 4096.0), ("separate", 1 / 64), ("separate", 1 / 4096))
GRID = {"signed": range(-2, 7), "separate": range(-6, 5, 2)}    # log2(nu)


def case(task):
    seed, name, gamma = task
    t0 = time.time()
    leak = 1 / gamma if name == "signed" else gamma
    G, X1 = ec.fields(seed)
    G = G + gamma * ec.psim.blocks()[name]
    found, worst = {}, 0.0

    def capacity(k):
        nonlocal worst
        if k not in found and 2.0 ** k * leak <= 1:              # the amplitude is at most one
            c = ec.Covariances(G, X1, (2.0 ** k * leak) ** 0.5, nodes=5, tol=1e-7)
            found[k] = c.capacity((None, *SHOTS))
            worst = max(worst, c.residual if c.converged else np.inf)
        return found.get(k)

    for k in GRID[name]:
        capacity(k)
    out = {"seed": seed, "design": name, "gamma": gamma}
    for j, n in enumerate(SHOTS, 1):
        for step in (1.0, 0.5):
            top, last = max(found, key=lambda k: found[k][j]), None
            while top != last:                                   # until both neighbours of the maximum are lower
                near = capacity(top - step), capacity(top + step)
                top, last = max(found, key=lambda k: found[k][j]), top
        if None in near:
            best = None                                          # the maximum lies at the largest amplitude
        else:
            y0, y1, y2 = near[0][j], found[top][j], near[1][j]
            best = float(2.0 ** (top + 0.25 * (y0 - y2) / (y0 - 2 * y1 + y2)))
        out[f"best_nu_{n}"], out[f"capacity_{n}"] = best, found[top][j]
    order = sorted(found)
    return {**out, "log2_nu": order, "exact": [found[k][0] for k in order],
            **{f"shots_{n}": [found[k][j] for k in order] for j, n in enumerate(SHOTS, 1)},
            "largest_residual": worst, "seconds": round(time.time() - t0, 1)}


def analyse():
    rows = ec.rows(OUT)
    for n in SHOTS:
        for name, gamma in POINTS:
            use = [r for r in rows if (r["design"], r["gamma"]) == (name, gamma)]
            best = [r[f"best_nu_{n}"] for r in use]
            if use and None not in best:
                print(f"{n:.0e} shots, {name} gamma {gamma:g}: best nu {ec.summary(best)}, capacity there "
                      f"{ec.summary([r[f'capacity_{n}'] for r in use])}")
            elif use:
                print(f"{n:.0e} shots, {name} gamma {gamma:g}: maximum at the edge for some reservoirs", best)
        for name in ("signed", "separate"):
            pair = [g for d, g in POINTS if d == name]
            nu = {(r["seed"], r["gamma"]): r[f"best_nu_{n}"] for r in rows if r["design"] == name}
            change = [nu[s, pair[1]] / nu[s, pair[0]] for s in rfs.deterministic_seeds(4)
                      if nu.get((s, pair[0])) and nu.get((s, pair[1]))]
            if change:
                print(f"{n:.0e} shots, {name}: best nu at the longer lifetime over that at the shorter one "
                      f"{ec.summary(change)}")
    print("largest residual of the covariance equation: %.1e" % max(r["largest_residual"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--analyse", action="store_true")
    a = p.parse_args()
    if not a.analyse:
        ec.resume(OUT, [(s, *point) for point in POINTS for s in rfs.deterministic_seeds(4)], case,
                  ("seed", "design", "gamma"), a.workers)
    analyse()
