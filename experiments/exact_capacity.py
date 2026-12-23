"""Stationary covariances of the five-spin reservoir and its capacity with a finite number of shots, from exact equations.

One step maps the 1023 traceless Pauli coordinates as r -> A(u) r + b(u), with A(u) and b(u) from the generator
G + eta (u - 1/2) X1 and u uniform on [0, 1]. The stationary covariance solves

    Sigma = E[A Sigma A^T] + V = Abar Sigma Abar^T + sum_k D_k Sigma D_k^T + V,

here by GMRES on Sigma - S(sum_k D_k Sigma D_k^T) = S(V), where S solves the equation without the D_k. At strong loss
every state after one step lies in a small subspace, to which the equations are reduced first. S uses the eigenvectors of
Abar if they are well conditioned and repeated squaring of Abar otherwise. Shot noise adds the mean covariance of one
shot, divided by the number of shots, to the covariance of the 45 features. The readout is the best linear one
(unlimited training data). Used by run_field_control.py and run_shot_noise.py.

The number of BLAS threads per process is read from --threads (default 1).
"""
from __future__ import annotations

import os
import sys

_THREADS = sys.argv[sys.argv.index("--threads") + 1] if "--threads" in sys.argv else "1"
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = _THREADS

import json
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "theory" / "finite_shots_vs_gamma"))

import _paths  # noqa: F401,E402
import numpy as np  # noqa: E402
import scipy.linalg as la  # noqa: E402
from scipy.sparse.linalg import LinearOperator, gmres  # noqa: E402

import psim  # noqa: E402

FEAT = np.asarray(psim.FEAT)
F = FEAT - 1                                               # the features among the traceless coordinates
VAR_U = 1.0 / 12.0
_X, _Z = FEAT >> psim.N, FEAT & psim.MASK
AXIS = np.where(_Z == 0, 0, np.where(_X == _Z, 1, 2))      # measured axis of each feature
SPINS = np.where(_X > 0, _X, _Z)                           # spins of each feature, as a bit mask
PRODUCT = np.array([[psim.single_axis_string("xyz"[a], p ^ q) for q in SPINS] for a, p in zip(AXIS, SPINS)])


def fields(seed, constant=(1, 1, 1, 1, 1), inputs=(1, 1, 1, 1, 1)):
    """Hamiltonian generators G at the mean input and X1 per unit input, with a sign for the constant part and for the
    input part of the transverse field of each spin: H = couplings + h sum Z + h sum (3/2 s_i + (u - 1/2) c_i) X_i."""
    J, _ = psim.couplings_and_inputs(seed, 10)
    b, h = psim.blocks(), psim.H_FIELD
    x = [psim.comm_gen(np.int64(psim.bit(i)), np.int64(0)) for i in range(psim.N)]
    G = h * b["gz"] + 1.5 * h * sum(s * xi for s, xi in zip(constant, x)) + sum(v * b["xx"][k] for k, v in J.items())
    return G, h * sum(c * xi for c, xi in zip(inputs, x))


class Covariances:
    def __init__(self, G, X1, eta, nodes=6, tol=1e-9):
        x, w = np.polynomial.legendre.leggauss(nodes)
        self.x, self.w = x / 2, w / 2                      # nodes of u - 1/2 and their weights
        E = [la.expm(psim.DT * (G + eta * xi * X1)) for xi in self.x]
        self.A, self.b = [e[1:, 1:] for e in E], [e[1:, 0] for e in E]
        u, s, _ = la.svd(np.column_stack([*self.A, *self.b]), full_matrices=False)
        self.Q = u[:, s > 1e-13 * s[0]]                    # every state after one step lies in this space
        self.A, self.b = [self.Q.T @ a @ self.Q for a in self.A], [self.Q.T @ c for c in self.b]
        self.Abar = sum(p * a for p, a in zip(self.w, self.A))
        n = len(self.Abar)
        self.mean = la.solve(np.eye(n) - self.Abar, sum(p * c for p, c in zip(self.w, self.b)))
        self.dev = [a @ self.mean + c - self.mean for a, c in zip(self.A, self.b)]
        self.V = sum(p * np.outer(d, d) for p, d in zip(self.w, self.dev))
        # the few independent combinations D_k of the deviations A(u) - Abar
        D = np.array([np.sqrt(p) * (a - self.Abar).ravel() for p, a in zip(self.w, self.A)])
        ev, O = la.eigh(D @ D.T)
        self.D = [(O[:, k] @ D).reshape(n, n) for k in range(nodes) if ev[k] > 1e-18 * np.sum(self.Abar ** 2)]
        lam, P = la.eig(self.Abar)
        self.powers, self.eig = [self.Abar], None
        if np.linalg.cond(P) < 1e3:
            self.eig = P, la.inv(P), 1 / (1 - np.outer(lam, lam))
        while self.eig is None and abs(self.powers[-1]).max() > 1e-9:      # Abar^(2^k) until it has decayed
            self.powers.append(self.powers[-1] @ self.powers[-1])
            assert len(self.powers) < 40, "the memory does not fade"
        self._solve(tol)

    def stein(self, C):
        """X - Abar X Abar^T = C."""
        if self.eig is not None:
            P, inverse, R = self.eig
            C = ((P @ (R * (inverse @ C @ inverse.T))) @ P.T).real
        else:
            for p in self.powers:
                C = C + p @ C @ p.T
        return (C + C.T) / 2

    def mix(self, Y):
        return sum(d @ Y @ d.T for d in self.D)

    def _solve(self, tol):
        n = len(self.Abar)
        rhs = self.stein(self.V)
        op = LinearOperator((n * n, n * n), dtype=float,
                            matvec=lambda v: (v.reshape(n, n) - self.stein(self.mix(v.reshape(n, n)))).ravel())
        x, info = gmres(op, rhs.ravel(), rtol=tol, restart=80, maxiter=3)
        self.Sigma = (x.reshape(n, n) + x.reshape(n, n).T) / 2
        self.converged = info == 0
        T = self.Abar @ self.Sigma @ self.Abar.T + self.mix(self.Sigma)
        self.residual = float(la.norm(self.Sigma - T - self.V) / la.norm(self.V))
        self.feature_mean, self.feature_cov = self.Q[F] @ self.mean, self.Q[F] @ self.Sigma @ self.Q[F].T

    def shot_covariance(self):
        """Covariance of one shot, averaged over the inputs. Features of different settings are independent."""
        full = np.r_[1.0, self.Q @ self.mean]
        N = full[PRODUCT] - np.outer(self.feature_mean, self.feature_mean) - self.feature_cov
        return np.where(AXIS[:, None] == AXIS[None, :], N, 0.0)

    def capacity(self, shots=(None,)):
        """Linear memory capacity over all delays, for each number of shots per step and setting (None: exact)."""
        g = sum(p * xi * d for p, xi, d in zip(self.w, self.x, self.dev))      # covariance of the state with its input
        L = self.Abar @ self.stein(np.outer(g, g)) @ self.Abar.T               # summed over the delays 1, 2, ...
        L, S, N = self.Q[F] @ L @ self.Q[F].T / VAR_U, self.feature_cov, self.shot_covariance()
        out = []
        for n in shots:
            M = S if n is None else S + N / n
            k = 1 / np.sqrt(np.diag(M))                                        # features of unit variance
            inverse = np.linalg.pinv(M * np.outer(k, k), rcond=1e-12, hermitian=True)
            out.append(float(np.sum(inverse * L * np.outer(k, k))))
        return out


def resume(path, tasks, case, key, workers):
    """Run the tasks whose key is not in the file yet and append one line for each."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.dumps([r[k] for k in key]) for r in map(json.loads, path.open())} if path.exists() else set()
    tasks = [t for t in tasks if json.dumps(list(t)) not in done]
    print(f"{path.name}: {len(tasks)} tasks left", flush=True)
    with get_context("spawn").Pool(workers) as pool, path.open("a") as handle:
        for i, record in enumerate(pool.imap_unordered(case, tasks), 1):
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(f"{i}/{len(tasks)}", {k: v for k, v in record.items() if not isinstance(v, list)}, flush=True)


def rows(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def summary(values):
    return f"{np.mean(values):.3f} +- {np.std(values, ddof=1) if len(values) > 1 else 0:.3f} (n = {len(values)}, " \
           f"{min(values):.3f} to {max(values):.3f})"
