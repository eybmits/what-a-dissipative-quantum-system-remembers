"""Seeds of the eight reservoirs, and the capacity split by degree."""
import itertools
from collections import defaultdict

import numpy as np
from numpy.polynomial import legendre

# (polynomial orders, longest delay) for each kind of target. Products are confined to shorter delays, where their capacity lies.
CLASSES = (((1,), 120), ((2,), 120), ((1, 1), 40), ((3,), 60), ((2, 1), 30), ((1, 1, 1), 20),
           ((4,), 40), ((3, 1), 16), ((2, 2), 16), ((2, 1, 1), 12), ((1, 1, 1, 1), 12))


def deterministic_seeds(n):
    """Seeds of the first n reservoirs. A longer list extends a shorter one."""
    return [int(x) for x in np.random.default_rng(2024).integers(0, 2**31 - 1, n)]


def legendre_value(order, x):
    coefficients = np.zeros(order + 1)
    coefficients[order] = 1.0
    return legendre.legval(x, coefficients)


def targets():
    """Yield (degree, {delay: order}) without duplicates."""
    seen = set()
    for orders, window in CLASSES:
        for delays in itertools.permutations(range(1, window + 1), len(orders)):
            key = tuple(sorted(zip(delays, orders)))
            if key not in seen:
                seen.add(key)
                yield sum(orders), dict(zip(delays, orders))


def capacity_by_degree(features, raw, washout, rng):
    """Information processing capacity (Dambre et al., Sci. Rep. 2, 514 (2012)) summed over the targets of each degree.

    Targets are products of Legendre polynomials of the past inputs `raw`, uniform on [-1, 1]. Capacities below the 99th
    percentile of shuffled targets count as zero. Returns {degree: capacity} and the number of independent features.
    """
    centred = features - features.mean(axis=0)
    singular = np.linalg.svd(centred, compute_uv=False)
    rank = int(np.sum(singular > singular[0] * 1e-9))
    Q, _ = np.linalg.qr(np.column_stack([centred, np.ones(len(centred))]))
    T = len(centred)

    def capacity(target):
        target = target - target.mean()
        return float(np.sum((Q.T @ target) ** 2) / float(target @ target))

    floor = float(np.percentile([capacity(rng.permutation(raw[washout: washout + T])) for _ in range(300)], 99))
    total = defaultdict(float)
    for degree, factors in targets():
        product = np.ones(T)
        for delay, order in factors.items():
            product = product * legendre_value(order, raw[washout - delay: washout - delay + T])
        value = capacity(product)
        if value > floor:
            total[degree] += value
    return {str(k): v for k, v in sorted(total.items())}, rank
