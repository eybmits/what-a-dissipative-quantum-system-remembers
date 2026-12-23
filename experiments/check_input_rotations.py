#!/usr/bin/env python3
"""Do the rotations that the inputs drive generate all rotations? (condition (2) of Theorem 1)

At vanishing leak one step is the unitary U(u) = exp[-i dt (H0 + (u - 1/2) H1)] on n states: the ten dark states of a
collective channel, or all 32 states for weak independent decay. The generators W(u) = i U(u)^dagger dU/du lie in the
Lie algebra of the closed group that the steps U(u) generate, and so does every V^dagger W(u) V with V a product of
steps. If these matrices span all traceless Hermitian matrices (dimension n^2 - 1: 99 or 1023), the group contains all
special unitary rotations, and only multiples of the identity are unchanged by the mean rotation of covariances. The
dimension is the rank of 4 n^2 such matrices along a random input sequence. For equal phases H1 has no matrix element
between dark states, so W = 0 and every step is the same rotation.

Also stored are the spectral radius of the mean rotation E[O(u)] on the n^2 - 1 coordinates, which condition (1) needs
below one, and the number of linearly independent symmetric matrices that E[O X O^T] leaves unchanged, for the dark
states only. Input amplitude eta = 1, eight reservoirs.

Run with:  python experiments/check_input_rotations.py [--workers 3]   (resumes; about twenty minutes)
           python experiments/check_input_rotations.py --analyse
"""
import argparse

import exact_capacity as ec  # sets the BLAS threads from --threads
import numpy as np
import run_final_scaling as rfs
import scipy.linalg as la
from run_leak_size import LOWER, X, Z, couplings, site

OUT = ec.HERE.parent / "results" / "input_rotations" / "rotations.jsonl"
N, DT, H_FIELD = 5, ec.psim.DT, ec.psim.H_FIELD
SIGNS = {"signed": (1, 1, 1, -1, -1), "shared": (1, 1, 1, 1, 1)}


def hamiltonians(seed, name):
    """H0 at the mean input and H1 per unit input, on the dark states of a collective channel or on all states."""
    xs = [site(X, i, N) for i in range(N)]
    H0 = sum(c * xs[i] @ xs[j] for (i, j), c in couplings(seed, N).items())
    H0 = H0 + H_FIELD * sum(site(Z, i, N) for i in range(N)) + 1.5 * H_FIELD * sum(xs)
    H1 = H_FIELD * sum(xs)
    if name == "separate":
        return H0, H1
    B = la.null_space(sum(c * site(LOWER, i, N) for i, c in enumerate(SIGNS[name])))
    return B.conj().T @ H0 @ B, B.conj().T @ H1 @ B


def traceless_basis(n):
    """Orthonormal Hermitian traceless matrices, as rows of length n^2."""
    rows = []
    for i in range(n):
        for j in range(i):
            for z in (1.0, 1j):
                M = np.zeros((n, n), complex)
                M[i, j], M[j, i] = z / np.sqrt(2), np.conj(z) / np.sqrt(2)
                rows.append(M.ravel())
        if i:
            rows.append(np.diag(np.r_[np.ones(i), -i, np.zeros(n - i - 1)] / np.sqrt(i * (i + 1))).ravel())
    return np.array(rows)


def case(task):
    seed, name = task
    H0, H1 = hamiltonians(seed, name)
    n = len(H0)
    rng = np.random.default_rng(seed)

    def step(u):
        """U(u) and W(u) = i U^dagger dU/du."""
        E = la.expm(-1j * DT * np.block([[H0 + (u - 0.5) * H1, H1], [np.zeros((n, n)), H0 + (u - 0.5) * H1]]))
        U = E[:n, :n]
        W = 1j * U.conj().T @ E[:n, n:]
        return U, (W + W.conj().T) / 2 - np.trace(W).real / n * np.eye(n)

    V, rows = np.eye(n, dtype=complex), []
    for u in rng.uniform(0, 1, 4 * n * n):
        U, W = step(u)
        rows.append((V.conj().T @ W @ V).ravel())
        V = U @ V
    rows = np.array(rows)
    s = la.svdvals(np.hstack([rows.real, rows.imag]))
    dimension = int(np.sum(s > 1e-9 * max(s[0], 1.0)))

    # the mean rotation of the n^2 - 1 coordinates, and of their covariances
    T = traceless_basis(n)
    x, w = np.polynomial.legendre.leggauss(6)
    O = [(T.conj() @ np.kron(U, U.conj()) @ T.T).real for U in (step((xi + 1) / 2)[0] for xi in x)]
    radius = float(abs(la.eigvals(sum(q / 2 * o for q, o in zip(w, O)))).max())
    out = {"seed": seed, "design": name, "states": n, "full": n * n - 1, "dimension": dimension,
           "input_norm": float(la.norm(H1 - np.trace(H1) / n * np.eye(n), 2)),
           "smallest_kept": float(s[dimension - 1] / s[0]) if dimension else None,
           "largest_dropped": float(s[dimension] / s[0]) if 0 < dimension < len(s) else None, "mean_rotation_radius": radius}
    if name != "separate":
        d = n * n - 1
        i, j = np.triu_indices(d)
        c = np.where(i == j, 1.0, np.sqrt(2))
        M = np.zeros((len(i), len(i)))
        for q, o in zip(w, O):                                    # E[O X O^T] on the symmetric matrices
            M += q / 2 * 0.5 * (o[np.ix_(i, i)] * o[np.ix_(j, j)] + o[np.ix_(i, j)] * o[np.ix_(j, i)]) * np.outer(c, c)
        # an average of rotations leaves X unchanged only if its symmetric part does
        gap = 1 - la.eigvalsh((M + M.T) / 2)[::-1]
        out.update(unchanged_covariances=int(np.sum(gap < 1e-9)), next_gap=float(gap[gap >= 1e-9][0]))
    return out


def analyse():
    rows = ec.rows(OUT)
    for name in ("signed", "separate", "shared"):
        use = [r for r in rows if r["design"] == name]
        if not use:
            continue
        print(f"{name}: {len(use)} reservoirs, {use[0]['states']} states, dimension {sorted(r['dimension'] for r in use)} "
              f"of {use[0]['full']}, input within these states {max(r['input_norm'] for r in use):.1e}")
        print("   smallest singular value kept", min((r["smallest_kept"] for r in use if r["smallest_kept"]), default=None),
              "largest dropped", max((r["largest_dropped"] for r in use if r["largest_dropped"]), default=None))
    
        if "unchanged_covariances" in use[0]:
            print("   unchanged covariances", [r["unchanged_covariances"] for r in use], "gap of the next one from "
                  "%.1e to %.1e" % (min(r["next_gap"] for r in use), max(r["next_gap"] for r in use)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--analyse", action="store_true")
    a = p.parse_args()
    if not a.analyse:
        ec.resume(OUT, [(s, n) for n in ("signed", "shared", "separate") for s in rfs.deterministic_seeds(8)], case,
                  ("seed", "design"), a.workers)
    analyse()
