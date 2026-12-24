#!/usr/bin/env python3
"""Does a stronger input make the memory of the equal-phase channel readable at strong loss?

Linear memory capacity over 300 delays with exact features and with 10^4 to 10^8 shots per setting, for equal phases
("shared"), opposite phases ("signed") and independent decay ("separate") at the loss rates and amplitudes of GRID. Protocol of
run_amplitude_map.py on all eight reservoirs. The mean field stays the same at every amplitude, so the input part of the
field runs from -eta h / 2 to eta h / 2 around it.

At strong loss one step maps every state close to a space of far fewer than 1024 dimensions. The evolution runs inside
that space, which drops contributions below 10^-7. The memory of independent decay at gamma = 64 has this size, so its
exact capacity is good to about 0.02 only. `--check` compares with stored results of the full evolution.

Run with:  python experiments/run_equal_phase_input.py [--workers 5]   (resumes)
           python experiments/run_equal_phase_input.py --check | --analyse
"""
import argparse
import json
import time

import exact_capacity as ec  # sets the BLAS threads from --threads
import numpy as np
import run_clock as rc
import run_dark_projection as rdp
import run_final_scaling as rfs

psim = ec.psim
OUT = ec.HERE.parent / "results" / "equal_phase_input"
SHOTS = tuple(10 ** k for k in range(4, 9))
SEEDS = rfs.deterministic_seeds(8)
GRID = {("shared", 16.0): (1.0, 2.0, 4.0, 8.0, 16.0), ("shared", 64.0): (1.0, 2.0, 4.0, 8.0, 16.0, 32.0),
        ("shared", 256.0): (16.0, 32.0), ("signed", 16.0): (0.5, 1.0, 2.0, 4.0), ("signed", 64.0): (0.5, 1.0, 2.0, 4.0),
        ("separate", 16.0): (1.0, 4.0, 16.0), ("separate", 64.0): (1.0, 4.0, 16.0)}
TASKS = [(s, n, g, e) for s in SEEDS for (n, g), etas in GRID.items() for e in etas]


def nodes(eta):
    return int(10 + 3 * max(eta - 1, 0)) if eta <= 4 else int(16 + 3 * eta)


def case(task, cut=1e-14, more=1):
    seed, name, gamma, eta = task
    t0 = time.time()
    wash = rdp.washout(gamma)
    J, inputs = psim.couplings_and_inputs(seed, wash + rdp.TRAIN + rdp.VALIDATION + rdp.TEST)
    H0, H1 = rdp.hamiltonian(J, rc.drive(eta))
    p = psim.Propagator(H0 + gamma * psim.blocks()[name], H1, nodes=more * nodes(eta))
    w, V = np.linalg.eigh(sum(q @ q.T for q in p.P))
    U = V[:, w > cut * w[-1]]
    Q = np.stack([U.T @ q @ U for q in p.P])
    y, rows = U.T @ p.step(psim.initial_vector(), float(inputs[0])), []
    for k, value in enumerate(inputs[1:], 1):
        y = p.weights(float(value)) @ (Q @ y)
        if k >= wash:
            rows.append(y)
    P = np.clip(psim.probabilities(np.array(rows) @ U.T), 0.0, None)
    out = rc.scores(P / P.sum(axis=2, keepdims=True), inputs[wash:], seed, shots=SHOTS)
    return {"seed": seed, "design": name, "gamma": gamma, "eta": eta, "exact": out["exact"],
            **{f"shots_{n}": out[f"shots_{n}"] for n in SHOTS}, "dimension": U.shape[1], "seconds": round(time.time() - t0, 1)}


def check():
    """Against run_amplitude_map.py at amplitude one, and at a strong input against twice the nodes and a finer cut.

    Sampled values draw other random numbers and agree within the shot noise.
    """
    for label, options in (("as used", {}), ("finer", {"cut": 1e-18, "more": 2})):
        a = case((SEEDS[0], "shared", 64.0, 16.0), **options)
        print(label, a["dimension"], *(f"{k}: {a[k]:.4f}" for k in ("exact", "shots_1000000", "shots_100000000")), flush=True)
    ref = {(r["seed"], r["gamma"]): r for r in ec.rows(ec.HERE.parent / "results" / "amplitude_map" / "map.jsonl")
           if r["design"] == "signed" and r["eta"] == 1.0}
    for gamma in (16.0, 64.0):
        a, b = case((SEEDS[0], "signed", gamma, 1.0)), ref[SEEDS[0], gamma]
        print(gamma, "dimension", a["dimension"], "seconds", a["seconds"],
              *(f"{k}: {a[k]:.4f} stored {b[k]:.4f}" for k in ("exact", "shots_1000000", "shots_100000000")), flush=True)


def analyse():
    rows = ec.rows(OUT / "capacity.jsonl")
    for (name, gamma), etas in GRID.items():
        print(f"\n{name} gamma {gamma:g}, mean and standard deviation over the reservoirs")
        for eta in etas:
            use = [r for r in rows if (r["design"], r["gamma"], r["eta"]) == (name, gamma, eta)]
            if len(use) > 1:
                cells = [(k, [r[k] for r in use]) for k in ("exact", *(f"shots_{n}" for n in SHOTS))]
                print(f"  eta {eta:4g} n={len(use)}  " + "  ".join(f"{k} {np.mean(v):.1f}({np.std(v, ddof=1):.1f})" for k, v in cells))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--check", action="store_true")
    p.add_argument("--analyse", action="store_true")
    a = p.parse_args()
    if a.check:
        check()
    elif a.analyse:
        analyse()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        ec.resume(OUT / "capacity.jsonl", TASKS, case, ("seed", "design", "gamma", "eta"), a.workers)
