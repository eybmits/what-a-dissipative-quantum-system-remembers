"""The five-spin simulator of experiments/ and the library in src/qrc are written independently. Do they agree?"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import psim  # noqa: E402

from qrc import dissipators, readout, reservoirs, sparse_evolve  # noqa: E402


@pytest.mark.parametrize("design, jumps", [
    ("separate", dissipators.local_loss(5, 2.0)),
    ("shared", dissipators.collective_loss(5, 2.0)),
    ("signed", dissipators.collective_loss(5, 2.0, (1, 1, 1, -1, -1)))])
def test_features_agree(design, jumps):
    pairs, inputs = psim.couplings_and_inputs(7, 12)
    J = np.zeros((5, 5))
    for (i, j), value in pairs.items():
        J[i, j] = J[j, i] = value
    X = 0.5 * reservoirs.transverse_drive(5)
    library = sparse_evolve.SparseLindbladReservoir.from_terms(
        5, reservoirs.ising_xx_hamiltonian(J, 0.5, 5) + X, X, jumps, 0.5)
    rows, _, _ = psim.run(design, 2.0, 7, 12, 0)
    np.testing.assert_allclose(rows[:, psim.FEAT], library.run(inputs, readout.pauli_observables(5)), atol=1e-8)
