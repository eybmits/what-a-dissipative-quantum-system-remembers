#!/usr/bin/env python3
"""Residual independent decay on top of a collective channel, eight reservoirs.

coefficients  the mean decay rate of the 99 dark modes, a / gamma + b gamma_ind at strong loss: a from the leak through
              the bright states, b from added independent decay. Both are traces of the effective generator of the dark
              states at the mean input. The best loss rate at a fixed ratio r = gamma / gamma_ind is gamma = sqrt(a r / b),
              the relaxation time is then sqrt(r / (a b)) steps of length 1/2, and r = a b t_rel^2.
relaxation    the relaxation time from the spectrum of the full master equation (the 99 slowest modes at the mean
              input): without residual decay for equal phases at gamma = 64 and 256 and opposite phases at 64, and near
              the best loss rate at the ratios 100, 1000 and 10^4 for both channels, against the formula
shots         linear memory capacity over 300 delays with 10^6 shots per step and setting and the protocol of the
              amplitude map (run_amplitude_map.py): opposite phases at eta = 4 / sqrt(gamma) without residual decay
              (gamma = 128) and at the ratios 1000 (gamma = 64) and 100 (gamma = 32), and independent decay alone at
              gamma = 16 and the fixed amplitude, and at the two residual rates 0.064 and 0.32 with the amplitudes of
              the ratios 1000 and 100

Run with:  python experiments/run_residual_decay.py STAGE [--workers 3]   (resumes; up to half an hour each)
           python experiments/run_residual_decay.py --analyse
"""
import argparse
import time

import exact_capacity as ec  # sets the BLAS threads from --threads
import numpy as np
import run_clock as rc
import run_dark_projection as rdp
import run_final_scaling as rfs

psim = ec.psim
OUT = ec.HERE.parent / "results" / "residual_decay"
CHANNELS = ("shared", "signed")
DARK = 99
RATIOS = (100.0, 1000.0, 10000.0)
FACTORS = (0.5, 1.0, 2.0)                                       # loss rate over the best one
BEST = {"shared": (2.945, 1.414), "signed": (6.310, 1.414)}     # only to place the loss rates of the spectra
SHOTS = 10 ** 6
CASES = (("signed", 128.0, 0.0, 4 / 128 ** 0.5), ("signed", 64.0, 1e-3, 0.5), ("signed", 32.0, 1e-2, 4 / 32 ** 0.5),
         ("separate", 16.0, 0.0, 1.0), ("separate", 0.32, 0.0, 4 / 32 ** 0.5), ("separate", 0.064, 0.0, 0.5))


def coefficients_case(task):
    seed, name = task
    D, G = psim.blocks()[name], ec.fields(seed)[0]
    u, s, vt = np.linalg.svd(D)
    R, L = vt[s < 1e-9].T, u[:, s < 1e-9]
    L = L @ np.linalg.inv(R.T @ L)
    S = np.linalg.inv(D + R @ L.T) - R @ L.T                     # inverse of the dissipator on the decaying operators
    assert R.shape[1] == DARK + 1
    return {"seed": seed, "design": name, "a": float(np.trace(L.T @ G @ S @ G @ R) / DARK),
            "b": float(-np.trace(L.T @ psim.blocks()["separate"] @ R) / DARK)}


def relaxation_case(task):
    seed, name, gamma, ratio = task
    b = psim.blocks()
    G = ec.fields(seed)[0] + gamma * b[name] + (gamma / ratio if ratio else 0.0) * b["separate"]
    rates = np.sort(-np.linalg.eigvals(G[1:, 1:]).real)
    return {"seed": seed, "design": name, "gamma": gamma, "ratio": ratio,
            "relaxation": float(1 / (psim.DT * rates[:DARK].mean())), "next_rate": float(rates[DARK] / rates[DARK - 1])}


def shots_case(task):
    seed, name, gamma, q, eta = task
    t0 = time.time()
    wash = rdp.washout(gamma)
    J, inputs = psim.couplings_and_inputs(seed, wash + rdp.TRAIN + rdp.VALIDATION + rdp.TEST)
    H0, H1 = rdp.hamiltonian(J, rc.drive(eta))
    b = psim.blocks()
    p = psim.Propagator(H0 + gamma * b[name] + gamma * q * b["separate"], H1, nodes=rdp.NODES)
    r, rows = psim.initial_vector(), []
    for k, value in enumerate(inputs):
        r = p.step(r, float(value))
        if k >= wash:
            rows.append(r)
    P = np.clip(psim.probabilities(np.array(rows)), 0.0, None)
    out = rc.scores(P / P.sum(axis=2, keepdims=True), inputs[wash:], seed, shots=(SHOTS,))
    return {"seed": seed, "design": name, "gamma": gamma, "residual": q, "eta": eta, "exact": out["exact"],
            f"shots_{SHOTS}": out[f"shots_{SHOTS}"], "seconds": round(time.time() - t0, 1)}


def best_gamma(name, ratio, factor=1.0):
    a, b = BEST[name]
    return round(factor * float(np.sqrt(a * ratio / b)), 2)


SEEDS = rfs.deterministic_seeds(8)
STAGES = {
    "coefficients": (coefficients_case, [(s, n) for n in CHANNELS for s in SEEDS], ("seed", "design")),
    "relaxation": (relaxation_case,
                   [(s, n, g, None) for n, g in (("shared", 64.0), ("shared", 256.0), ("signed", 64.0)) for s in SEEDS]
                   + [(s, n, best_gamma(n, r, f), r) for f in (1.0, 0.5, 2.0) for n in CHANNELS for r in RATIOS for s in SEEDS],
                   ("seed", "design", "gamma", "ratio")),
    "shots": (shots_case, [(s, *c) for s in SEEDS for c in CASES], ("seed", "design", "gamma", "residual", "eta"))}


def analyse():
    coefs = {(r["seed"], r["design"]): (r["a"], r["b"]) for r in ec.rows(OUT / "coefficients.jsonl")}
    for name in CHANNELS:
        a, b = (np.array([coefs[s, name][k] for s in SEEDS if (s, name) in coefs]) for k in (0, 1))
        print(f"{name}: a {ec.summary(a)}, b {ec.summary(b)}\n   needed ratio {a.mean() * b.mean():.2f} t_rel^2, "
              "relaxation time at the best loss rate " + ", ".join(
                  f"{np.sqrt(r / (a.mean() * b.mean())):.1f} at {r:g}" for r in RATIOS))
    rows = ec.rows(OUT / "relaxation.jsonl")
    for name, gamma, ratio in sorted({(r["design"], r["gamma"], r["ratio"]) for r in rows}, key=lambda k: (k[0], k[2] or 0, k[1])):
        use = [r for r in rows if (r["design"], r["gamma"], r["ratio"]) == (name, gamma, ratio)]
        print(f"{name} gamma {gamma:g} ratio {ratio}: relaxation time {ec.summary([r['relaxation'] for r in use])}")
        a, b = np.array([coefs[r["seed"], name] for r in use]).T
        formula = 1 / (psim.DT * (a / gamma + (b * gamma / ratio if ratio else 0.0)))
        quotient = np.array([r["relaxation"] for r in use]) / formula
        print(f"      full equation over formula, each reservoir with its own a and b: {ec.summary(quotient)}")
    rows = ec.rows(OUT / "shots.jsonl")
    for case in CASES:
        use = [r for r in rows if (r["design"], r["gamma"], r["residual"], r["eta"]) == case]
        for label, sel in (("all", use), ("first four reservoirs", [r for r in use if r["seed"] in SEEDS[:4]])):
            if sel:
                print(f"{case[0]} gamma {case[1]:g} residual {case[2]:g} eta {case[3]:.3f} {label}: 10^6 shots "
                      f"{ec.summary([r[f'shots_{SHOTS}'] for r in sel])}, exact {ec.summary([r['exact'] for r in sel])}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", nargs="?", choices=tuple(STAGES))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--analyse", action="store_true")
    a = p.parse_args()
    if a.stage:
        case, tasks, key = STAGES[a.stage]
        ec.resume(OUT / f"{a.stage}.jsonl", tasks, case, key, a.workers)
    if a.analyse:
        analyse()
