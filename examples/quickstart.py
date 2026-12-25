#!/usr/bin/env python3
"""How much does a small quantum reservoir remember? Compare two forms of loss, or try your own.

Four interacting spins receive one random input per step. A linear readout of simple expectation values then has to recall the
inputs of the past. The capacity counts how many it recalls: 1 is one past input recalled perfectly.

Run with:  python examples/quickstart.py        (about ten seconds)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qrc import dissipators, readout, reservoirs

SPINS, FIELD, STEP = 4, 0.5, 0.5
WASHOUT, TRAIN, TEST, DELAYS = 4000, 3000, 2000, 200
LEVELS = 65                                        # inputs take 65 values between 0 and 1, so every step can be stored


def independent(gamma):
    """Every spin decays on its own."""
    return dissipators.local_loss(SPINS, gamma)


def collective(gamma, phases=(1, 1, 1, 1)):
    """All spins decay together. The phases decide which states are dark."""
    return dissipators.collective_loss(SPINS, gamma, phases)


def capacity(jumps, seed=1):
    """Linear memory capacity of the reservoir with these jump operators, a list of (operator, rate)."""
    rng = np.random.default_rng(seed)
    couplings = reservoirs.random_couplings(SPINS, 1.0, rng)
    inputs = rng.integers(LEVELS, size=WASHOUT + TRAIN + TEST) / (LEVELS - 1)
    H = reservoirs.ising_xx_hamiltonian(couplings, FIELD, SPINS)
    X = reservoirs.transverse_drive(SPINS)
    reservoir = reservoirs.LindbladReservoir.from_terms(SPINS, H + FIELD * X, FIELD * X, jumps, STEP, quantize=LEVELS)
    features = readout.add_bias(reservoir.run(inputs, readout.pauli_observables(SPINS), washout=WASHOUT))
    total = 0.0
    for delay in range(1, DELAYS + 1):
        target = inputs[WASHOUT - delay:len(inputs) - delay]
        weights = readout.train_readout(features[:TRAIN], target[:TRAIN])
        total += readout.capacity(target[TRAIN:], readout.predict(features[TRAIN:], weights))
    return total


if __name__ == "__main__":
    print("loss rate   independent decay   collective decay")
    for gamma in (0.25, 1.0, 4.0, 16.0, 64.0):
        print(f"{gamma:9g}   {capacity(independent(gamma)):17.1f}   {capacity(collective(gamma)):16.1f}")
