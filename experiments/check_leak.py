#!/usr/bin/env python3
"""Does the leak remove and the input write? (condition (3) of Theorem 1)

One step acts on the d coordinates that the inputs can reach as A(u) = O(u) + epsilon A1(u) and b(u) = epsilon b1(u). The
coordinates are the 99 of the ten dark states for a collective channel, where epsilon = 1/gamma and the leak is the
second-order generator of Eq. (A2), or all 1023 for weak independent decay, where epsilon = gamma. To leading order
    Tr[(1 - T) I] = g d epsilon     with  g d = -2 E Tr[O^T A1],
    Tr V          = v epsilon^2     with  v = E |O m1 + b1 - m1|^2  and  (1 - E[O]) m1 = E[b1].
Condition (3) needs g > 0 and v > 0. Input amplitude eta = 1, eight reservoirs. check_input_rotations.py covers
conditions (1) and (2).

Run with:  python experiments/check_leak.py            (about two minutes)
           python experiments/check_leak.py --analyse
"""
import json
import sys

import check_input_rotations as cir
import exact_capacity as ec
import numpy as np
import run_final_scaling as rfs
import scipy.linalg as la

OUT = ec.HERE.parent / "results" / "input_rotations" / "leak.jsonl"
N, DT = cir.N, cir.DT


def basis(n):
    """Orthonormal Hermitian matrices as rows, the identity first."""
    return np.vstack([np.eye(n).ravel() / np.sqrt(n), cir.traceless_basis(n)])


def real(M, left, right):
    out = left.conj() @ M @ right.T
    assert abs(out.imag).max() < 1e-9
    return out.real


def commutator(H):
    eye = np.eye(len(H))
    return -1j * (np.kron(H, eye) - np.kron(eye, H.T))                      # rho stored row by row


def dissipator(L):
    eye, LL = np.eye(len(L)), L.conj().T @ L
    return np.kron(L, L.conj()) - 0.5 * np.kron(LL, eye) - 0.5 * np.kron(eye, LL.T)


def coefficients(turns, leaks, weights, n):
    """g and v from the generators K(u) of the rotation and G(u) of the leak, in real coordinates."""
    k, d = n * n, n * n - 1
    O, A1, b1 = [], [], []
    for K, G in zip(turns, leaks):
        E = la.expm(DT * np.block([[K, G], [np.zeros((k, k)), K]]))
        O.append(E[1:k, 1:k])
        A1.append(E[1:k, k + 1:])
        b1.append(E[1:k, k] / np.sqrt(n))
    g = -2 * sum(w * np.sum(o * a) for w, o, a in zip(weights, O, A1)) / d
    m1 = la.solve(np.eye(d) - sum(w * o for w, o in zip(weights, O)), sum(w * b for w, b in zip(weights, b1)))
    v = sum(w * np.sum((o @ m1 + b - m1) ** 2) for w, o, b in zip(weights, O, b1))
    return float(g), float(v)


def main():
    x, w = np.polynomial.legendre.leggauss(6)
    x, w = x / 2, w / 2                                                     # u - 1/2 and its weight
    full, small = basis(2 ** N), basis(10)
    lower = [cir.site(cir.LOWER, i, N) for i in range(N)]

    L = sum(c * s for c, s in zip(cir.SIGNS["signed"], lower))
    B = la.null_space(L)
    D = real(dissipator(L), full, full)
    into = real(np.kron(B, B.conj()), full, small)                          # dark coordinates to the full state
    Y = la.null_space(D.T, rcond=1e-10)
    out_of = la.solve(Y.T @ into, Y.T)                                      # dark part of the full state
    P = into @ out_of
    S = la.solve(D + P, np.eye(4 ** N)) - P                                 # inverse of D on the operators that decay
    assert la.norm(D @ S - np.eye(4 ** N) + P) < 1e-8
    D_ind = real(sum(dissipator(s) for s in lower), full, full)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for seed in rfs.deterministic_seeds(8):
            H0, H1 = cir.hamiltonians(seed, "separate")
            K0, K1 = real(commutator(H0), full, full), real(commutator(H1), full, full)
            Ks = [K0 + xi * K1 for xi in x]
            for name, case in (("signed", ([out_of @ K @ into for K in Ks], [-out_of @ K @ S @ K @ into for K in Ks], w, 10)),
                               ("separate", (Ks, [D_ind] * len(x), w, 2 ** N))):
                g, v = coefficients(*case)
                f.write(json.dumps({"seed": seed, "design": name, "g": g, "v": v}) + "\n")
                f.flush()


def analyse():
    rows = [json.loads(line) for line in open(OUT)]
    for name in ("signed", "separate"):
        g, v = np.array([(r["g"], r["v"]) for r in rows if r["design"] == name]).T
        print(f"{name}: {len(g)} reservoirs, g from {g.min():.3f} to {g.max():.3f}, v from {v.min():.2f} to {v.max():.2f}")


if __name__ == "__main__":
    if "--analyse" not in sys.argv:
        main()
    analyse()
