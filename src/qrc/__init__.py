"""Small open quantum systems as reservoir computers, with freely chosen jump operators.

    operators      Pauli operators, tensor products, partial trace
    dissipators    jump operators: independent and collective decay, dephasing, gain and loss, hopping, two-body loss
    liouvillian    Lindblad generators as dense matrices, one-step maps, steady states
    sparse_evolve  the same for sparse generators
    reservoirs     Hamiltonians and reservoirs that turn an input sequence into features
    readout        expectation values, linear training, capacity and error measures
    tasks          delayed recall, NARMA, parity, Mackey-Glass
    diagnostics    spectral gap, trace distance, effective rank

The baseline models follow Sannia et al., Quantum 8, 1291 (2024). See examples/quickstart.py for a first run.
"""

__version__ = "3.0.0"
