#!/usr/bin/env python3
"""Memory lifetime, mixing fraction, mean order and linear capacity of the five-spin reservoirs from exact moments.

The covariance Sigma of the state obeys Sigma = T Sigma + V. One step keeps T X = E[A X A^T] and the new input adds V.
With F X = E[(A - Abar) X (A - Abar)^T] this script computes, for opposite phases (signed) and independent decay
(separate), at the fixed amplitude eta = 1 and at the scaled amplitude eta = gamma^(-1/2) or gamma^(1/2):

  t_mem, s       1 / t_mem = Tr V / Tr Sigma and s = Tr(F Sigma) / Tr Sigma, traces over the full state;
                 law = s t_mem is the mean order that the mixing law predicts;
                 t_mem_dark uses the traces over the part of the state on the dark states (opposite phases)
  dark_share_V   share of Tr V in this dark part
  mean_order     mean order D of the total capacity of the 45 features, from S'(1) = (1 - T)^(-1) (V + F Sigma)
  single         share of single inputs in the total capacity, the current input included; single_past: past inputs only
  memory300      linear memory capacity over the delays 1 to 300; memory: over all delays (closed form)
  tau90          the delay below which 90 percent of the linear memory capacity lies
  resolved       number of independent feature combinations found, 45 if all are resolved; corr_sv, corr_sv2: the two
                 smallest singular values of the features at unit variance; total: their capacity recomputed, a check
  residual       |Sigma - T Sigma - V| / |V| from the finished solution; residual_order: the same for S'(1)

Both equations are solved by preconditioned GMRES in the eigenmodes of Abar, corrected with the exact residual. The
features are scaled to unit variance. Their covariance is never formed: a square root of it is built from one exact
step, so that combinations that respond only as 1/gamma^2 are resolved as well. Quadrature, grid and the first four
reservoirs are those of run_five_spin_orders.py.

Run with:  python experiments/run_lifetime.py grid|far|summary [--workers 2] [--threads 2]   (resumes)
  grid      the loss rates of five_spin_orders/orders.jsonl, eight reservoirs   -> results/lifetime/lifetime.jsonl
  far       longer lifetimes at the fixed amplitude, two reservoirs             -> results/lifetime/far.jsonl
  summary   averages over the reservoirs and the comparison with orders.jsonl   -> results/lifetime/summary.json
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _paths  # noqa: F401,E402
import run_five_spin_orders as rfo  # noqa: E402   sets the BLAS threads from --threads, so it comes before numpy
import numpy as np  # noqa: E402
import scipy.linalg as la  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg  # noqa: F401,E402

import run_dark_projection as rdp  # noqa: E402
import run_final_scaling as rfs  # noqa: E402

OUT = HERE.parent / "results" / "lifetime"
OLD = HERE.parent / "results" / "five_spin_orders" / "orders.jsonl"
FAR = [("signed", 16384.0), ("signed", 65536.0), ("separate", 1 / 4096), ("separate", 1 / 16384)]
TOL, CYCLES = 1e-8, 12                      # residual of the solutions, and corrections allowed to reach it
INNER, KRYLOV, DROP, PAIRS = 2e-5, 120, 1e-7, 1500     # one rough solution: residual, iterations, fluctuations, pairs
CUT = 1e-12                                 # relative cutoff on the singular values of the scaled features


@lru_cache(maxsize=1)
def dark_projector():
    """lim exp(t D) for opposite phases, on the traceless coordinates."""
    P = la.expm(400.0 * rdp.dissipator("signed"))[1:, 1:]
    assert np.allclose(P @ P, P, atol=1e-9)
    return P


class Moments:
    def __init__(self, seed, name, gamma, eta):
        self.u, self.w, self.A, b = rfo.step_maps(seed, name, gamma, eta)
        self.Abar = sum(q * a for q, a in zip(self.w, self.A))
        self.n = n = len(self.Abar)
        self.m = la.solve(np.eye(n) - self.Abar, sum(q * x for q, x in zip(self.w, b)))
        self.xi = [a @ self.m + x - self.m for a, x in zip(self.A, b)]      # what one input adds to the state
        self.V = sum(q * np.outer(x, x) for q, x in zip(self.w, self.xi))
        # eigenmodes of Abar: their real and imaginary parts are the columns of Q, and the modes are Q U with a sparse U
        l, P = np.linalg.eig(self.Abar)
        a = np.flatnonzero(l.imag > 0)                                      # each is followed by its conjugate
        self.Q = P.real.copy()
        self.Q[:, a + 1] = P[:, a].imag
        self.Qi = np.linalg.inv(self.Q)
        assert np.allclose(self.Q @ self.Qi, np.eye(n), atol=1e-8)
        U = sp.lil_matrix(sp.identity(n, dtype=complex))
        U[a, a + 1], U[a + 1, a], U[a + 1, a + 1] = 1, 1j, -1j
        U, Ui = U.tocsr(), sp.linalg.inv(U.tocsc()).tocsr()
        self.U, self.Ui, self.D = U, Ui, 1 - np.outer(l, l.conj())
        # for the rough solution in single precision: the leading fluctuations A - Abar in the basis Q, and 1 - T among
        # the pairs of modes whose product changes least in one step without F
        M = np.array([np.sqrt(q) * (a - self.Abar).ravel() for q, a in zip(self.w, self.A)])
        lam, O = la.eigh(M @ M.T)
        E = [self.Qi @ (O[:, k] @ M).reshape(n, n) @ self.Q
             for k in range(len(lam)) if lam[k] > DROP * np.sum(self.Abar ** 2)]
        size = np.abs(self.D)
        i, j = self.slow = np.nonzero(size < (1 - 1e-6) * np.partition(size.ravel(), PAIRS)[PAIRS])
        K = np.diag(self.D[i, j])
        for e in E:
            e = Ui @ e @ U
            K -= e[np.ix_(i, i)] * e[np.ix_(j, j)].conj()
        self.K = la.lu_factor(K.astype(np.complex64))
        self.single = [e.astype(np.float32) for e in E], *(x.astype(np.complex64) for x in (U, Ui, self.D))

    def F(self, X):
        return sum(q * (a - self.Abar) @ X @ (a - self.Abar).T for q, a in zip(self.w, self.A))

    def no_F(self, C):
        """X - Abar X Abar^T = C."""
        Y = self.Ui @ (self.Qi @ C @ self.Qi.T) @ self.Ui.conj().T / self.D
        return self.Q @ (self.U @ Y @ self.U.conj().T).real @ self.Q.T

    def rough(self, C):
        """(1 - T) X = C to about four digits, by GMRES in single precision, preconditioned from the right by the
        solution without F, corrected among the slow pairs of modes. Returns X and the number of iterations."""
        E, U, Ui, D = self.single
        n, (i, j) = self.n, self.slow

        def split(c):                                                      # X and X - Abar X Abar^T
            c = Ui @ c.reshape(n, n) @ Ui.conj().T
            y, d = c / D, la.lu_solve(self.K, c[i, j])
            y[i, j], c[i, j] = d, d * D[i, j]
            return [(U @ z @ U.conj().T).real for z in (y, c)]

        c = (self.Qi @ C @ self.Qi.T).ravel()
        beta = np.linalg.norm(c)
        B, H = np.empty((KRYLOV + 1, n * n), np.float32), np.zeros((KRYLOV + 1, KRYLOV))
        B[0] = c / beta
        for k in range(KRYLOV):
            x, z = split(B[k])
            z = (z - sum(e @ x @ e.T for e in E)).ravel()
            for _ in range(2):
                h = B[:k + 1] @ z
                H[:k + 1, k] += h
                z -= h @ B[:k + 1]
            H[k + 1, k] = np.linalg.norm(z)
            B[k + 1] = z / H[k + 1, k]
            e1 = np.eye(k + 2)[0]
            y = np.linalg.lstsq(H[:k + 2, :k + 1], e1, rcond=None)[0]
            if np.linalg.norm(H[:k + 2, :k + 1] @ y - e1) < INNER:
                break
        x = split(y.astype(np.float32) @ B[:k + 1])[0]
        return beta * self.Q @ x.astype(float) @ self.Q.T, k + 1

    def solve(self, C):
        """(1 - T) X = C: rough solutions, corrected with the exact residual in double precision until it is small.
        Returns X, |C - (1 - T) X| / |C| and the number of iterations."""
        X, R, best, its = np.zeros_like(C), C, np.inf, 0
        for _ in range(CYCLES):
            dX, k = self.rough(R)
            its += k
            trial = X + (dX + dX.T) / 2
            Rt = C - trial + sum(q * a @ trial @ a.T for q, a in zip(self.w, self.A))
            size = float(np.linalg.norm(Rt) / np.linalg.norm(C))
            if size >= best:
                break
            X, R, best = trial, Rt, size
            if best < TOL:
                break
        return X, best, its


def case(task):
    seed, name, gamma, eta = task
    t0 = time.time()
    p = Moments(seed, name, gamma, eta)
    Sigma, res, its = p.solve(p.V)
    FS = p.F(Sigma)
    S1, res1, its1 = p.solve(p.V + FS)                                     # sum over k of k times order k
    trV, trS = np.trace(p.V), np.trace(Sigma)

    # features y = r[FEAT] at unit variance: a square root of their covariance from one step, and its inverse W
    f, ws = rfo.FEAT, np.sqrt(p.w)
    lam, U = la.eigh(Sigma)
    root = U * np.sqrt(np.clip(lam, 0, None))
    B = np.hstack([q * (a[f] @ root) for q, a in zip(ws, p.A)] + [(q * x[f])[:, None] for q, x in zip(ws, p.xi)])
    scale = 1 / np.linalg.norm(B, axis=1)
    left, sv, _ = la.svd(B * scale[:, None], full_matrices=False)
    keep = sv > CUT * sv[0]
    W = (left[:, keep] / sv[keep]).T * scale
    rank = int(keep.sum())
    C, Cbar = [W @ a[f] for a in p.A], W @ p.Abar[f]                       # one step, then the whitened features
    power = lambda M, X: float(np.sum((M @ X) * M))
    now = sum(q * np.sum((W @ x[f]) ** 2) for q, x in zip(p.w, p.xi))      # the current input alone
    total = sum(q * power(c, Sigma) for q, c in zip(p.w, C)) + now         # equals the number resolved
    order = sum(q * (power(c, S1) + power(c - Cbar, Sigma)) for q, c in zip(p.w, C)) + now
    past = power(Cbar, p.no_F(p.V))

    # linear recall: covariance of the features with the input j steps back
    g = sum(q * x * (u - 0.5) for q, u, x in zip(p.w, p.u, p.xi)) / np.sqrt(rfo.VAR_U)
    memory = power(Cbar, p.no_F(np.outer(g, g)))
    curve, vec, acc = [], g, 0.0
    while len(curve) < rfo.DELAYS or (acc < 0.9 * memory and len(curve) < 10 ** 6):
        curve.append(float(np.sum((Cbar @ vec) ** 2)))
        acc += curve[-1]
        vec = p.Abar @ vec
    cum = np.cumsum(curve)

    out = {"seed": seed, "design": name, "gamma": gamma, "eta": eta, "nodes": rfo.NODES, "t_mem": trS / trV,
           "s": np.trace(FS) / trS, "mean_order": order / total, "single": (past + now) / total,
           "single_past": past / total, "memory300": cum[rfo.DELAYS - 1], "memory": memory,
           "tau90": int(np.searchsorted(cum, 0.9 * memory) + 1), "resolved": rank, "total": total,
           "corr_sv": sv[-1] / sv[0], "corr_sv2": sv[-2] / sv[0]}
    out["law"] = out["s"] * out["t_mem"]
    if name == "signed":
        P = dark_projector()
        dV = power(P, p.V)
        out.update(dark_share_V=dV / trV, t_mem_dark=power(P, Sigma) / dV)
    out.update(residual=res, residual_order=res1, iterations=its,
               iterations_order=its1, seconds=round(time.time() - t0, 1))
    return {k: float(v) if isinstance(v, np.floating) else v for k, v in out.items()}


def key(r):
    return r["seed"], r["design"], r["gamma"], r["eta"]


def jobs(stage, seeds):
    if stage == "far":
        return [(s, name, g, 1.0) for s in seeds[:2] for name, g in FAR]
    grid = {(r["design"], r["gamma"], r["eta"]) for r in map(json.loads, OLD.open())}
    weak = lambda name, g: g if name == "separate" else 1 / g
    return [(s, *c) for s in seeds for c in sorted(grid, key=lambda c: (c[2] == 1.0, -weak(*c[:2]), c[0]))]


def run(stage, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("lifetime.jsonl" if stage == "grid" else "far.jsonl")
    done = {key(r) for r in map(json.loads, path.open())} if path.exists() else set()
    tasks = [t for t in jobs(stage, rfs.deterministic_seeds(8)) if t not in done]
    print(f"{len(tasks)} tasks left", flush=True)
    with get_context("spawn").Pool(workers) as pool, path.open("a") as handle:
        for i, r in enumerate(pool.imap_unordered(case, tasks), 1):
            handle.write(json.dumps(r) + "\n")
            handle.flush()
            print(f"{i}/{len(tasks)} {r['design']} {r['gamma']:g} eta {r['eta']:g} t_mem {r['t_mem']:.1f} "
                  f"law {r['law']:.3f} order {r['mean_order']:.3f} memory {r['memory']:.2f} resolved {r['resolved']} "
                  f"residual {r['residual']:.0e} {r['residual_order']:.0e} ({r['seconds']} s)", flush=True)


KEYS = ("t_mem", "s", "law", "mean_order", "single", "single_past", "memory300", "memory", "tau90", "dark_share_V",
        "t_mem_dark")


def average(path):
    """One entry per channel, amplitude and loss rate: number of reservoirs, means and standard deviations (n - 1)."""
    groups, out = defaultdict(list), []
    for r in map(json.loads, path.open()):
        order = r["gamma"] if r["design"] == "signed" else -r["gamma"]          # from short to long lifetimes
        groups[r["design"], r["eta"] != 1.0, order, r["gamma"], r["eta"]].append(r)
    for (name, _, _, g, eta), rows in sorted(groups.items()):
        e = {"design": name, "gamma": g, "eta": eta, "reservoirs": len(rows),
             "resolved": min(r["resolved"] for r in rows),
             "residual_max": max(max(r["residual"], r["residual_order"]) for r in rows)}
        for k in KEYS:
            if k in rows[0]:
                x = [r[k] for r in rows]
                e[k], e[k + "_sd"] = float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else None
        x = [r["mean_order"] - r["law"] for r in rows]
        q = [r["mean_order"] / r["law"] for r in rows]
        e.update(deviation=float(np.mean(x)), deviation_single=float(max(x, key=abs)), ratio=float(np.mean(q)),
                 ratio_range=[min(q), max(q)])
        out.append(e)
    return out


def summary():
    out = {k: average(OUT / f) for k, f in (("grid", "lifetime.jsonl"), ("far", "far.jsonl")) if (OUT / f).exists()}
    single = [json.loads(line) for line in (OUT / "lifetime.jsonl").open()]
    where = lambda e: {k: e[k] for k in ("gamma", "eta", "t_mem", "s", "law", "mean_order", "memory", "memory_sd")}
    for name in ("signed", "separate"):
        for fixed in (True, False):
            E = [e for e in out["grid"] if e["design"] == name and (e["eta"] == 1.0) == fixed]
            R = [r for r in single if r["design"] == name and (r["eta"] == 1.0) == fixed]
            long, dev = [r["s"] for r in R if r["t_mem"] > 10], lambda r: r["mean_order"] - r["law"]
            out[name + (" fixed" if fixed else " scaled")] = {
                "peak": where(max(E, key=lambda e: e["memory"])), "longest": where(max(E, key=lambda e: e["t_mem"])),
                "deviation_means": [min(e["deviation"] for e in E), max(e["deviation"] for e in E)],
                "deviation_reservoirs": [min(map(dev, R)), max(map(dev, R))],
                "s_beyond_ten_steps_reservoirs": [min(long), max(long)],
                "s_beyond_ten_steps_means": [f([e["s"] for e in E if e["t_mem"] > 10]) for f in (min, max)],
                "law_beyond_100_steps_max": max(r["law"] for r in R if r["t_mem"] > 100)}
    new = {key(r): r for r in single}
    old = [(new[key(r)], r) for r in map(json.loads, OLD.open()) if key(r) in new]
    pair = {"mean_order": "mean_order", "single_past": "single", "memory300": "memory300", "memory": "memory",
            "tau90": "tau90"}
    out["check"] = {"cases": len(old)}
    for label, rows in (("all 45 resolved before", [(a, b) for a, b in old if b["rank"] > 44.5]),
                        ("fewer resolved before", [(a, b) for a, b in old if b["rank"] <= 44.5])):
        out["check"][label] = {"cases": len(rows), **{k: max((abs(a[k] - b[q]) for a, b in rows), default=None)
                                                       for k, q in pair.items()}}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for e in out["grid"] + out.get("far", []):
        print(f"{e['design']:8s} gamma {e['gamma']:<11g} eta {e['eta']:<9g} n {e['reservoirs']} t_mem {e['t_mem']:8.2f} "
              f"s {e['s']:.2e} law {e['law']:7.3f} order {e['mean_order']:7.3f} M300 {e['memory300']:6.2f} "
              f"M {e['memory']:6.2f} single {e['single']:.3f} past {e['single_past']:.3f} dev {e['deviation']:+.2f} "
              f"({e['deviation_single']:+.2f}) ratio {e['ratio']:.3f} tau90 {e['tau90']:.0f} resolved {e['resolved']} "
              f"residual {e['residual_max']:.0e}")
    print(json.dumps({k: v for k, v in out.items() if k not in ("grid", "far")}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("grid", "far", "summary"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2, help="BLAS threads per worker")
    args = parser.parse_args()
    summary() if args.stage == "summary" else run(args.stage, args.workers)


if __name__ == "__main__":
    main()
