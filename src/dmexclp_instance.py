"""
O2.1/O2.2 - Random small DMEXCLP relocation instance generator.

Decision variables:
  x[a, b] in {0,1}  - idle ambulance a is assigned to candidate base b
  y[j, k] in {0,1}  - zone j is "covered at level >= k" (ordered auxiliary,
                       k = 1..K)

Objective (maximize):
  sum_j d_j * sum_k w_k * y[j,k]   -   mu * sum_{a,b} tau[a,b] * x[a,b]
  where w_k = (1-q) * q^(k-1)  (MEXCLP marginal-coverage weights, decreasing)

Constraints:
  (1) one-hot:     sum_b x[a,b] = 1                          for each a
  (2) ordered:     y[j,k] >= y[j,k+1]                        for each j, k=1..K-1
  (3) linking:     sum_{a, b in N(j)} x[a,b] >= sum_k y[j,k]  for each j
  (4) reloc cap:   sum_a x[a, cur(a)] >= |A| - R_max          (global)

This module only builds instances small enough for brute force (used by the
O2.3 correctness gate); Phase 3 will scale these up for real benchmarking.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class DMEXCLPInstance:
    n_ambulances: int
    n_bases: int
    n_zones: int
    K: int
    tau: np.ndarray            # [A, B] travel time, ambulance a's current loc -> base b
    demand: np.ndarray         # [D] weight d_j
    coverage_sets: list        # coverage_sets[j] = list of base indices in N(j)
    cur_base: np.ndarray       # [A] each ambulance's current base index
    q: float
    mu: float
    R_max: int

    @property
    def weights(self) -> np.ndarray:
        return (1 - self.q) * self.q ** np.arange(self.K)

    @property
    def n_x(self) -> int:
        return self.n_ambulances * self.n_bases

    @property
    def n_y(self) -> int:
        return self.n_zones * self.K

    @property
    def n_core_vars(self) -> int:
        return self.n_x + self.n_y

    def x_idx(self, a, b):
        return a * self.n_bases + b

    def y_idx(self, j, k):
        return self.n_x + j * self.K + k


def random_instance(rng: np.random.Generator, n_ambulances, n_bases, n_zones, K,
                     q=0.3, mu=1.0, R_max=None, coverage_prob=0.5) -> DMEXCLPInstance:
    tau = rng.uniform(1.0, 20.0, size=(n_ambulances, n_bases)).round(1)
    demand = rng.uniform(0.5, 5.0, size=n_zones).round(2)
    coverage_sets = []
    for j in range(n_zones):
        # ensure each zone has at least one covering base, else it's structurally uncoverable
        mask = rng.random(n_bases) < coverage_prob
        if not mask.any():
            mask[rng.integers(0, n_bases)] = True
        coverage_sets.append(list(np.flatnonzero(mask)))
    cur_base = rng.integers(0, n_bases, size=n_ambulances)
    if R_max is None:
        R_max = int(rng.integers(0, n_ambulances + 1))
    return DMEXCLPInstance(
        n_ambulances=n_ambulances, n_bases=n_bases, n_zones=n_zones, K=K,
        tau=tau, demand=demand, coverage_sets=coverage_sets, cur_base=cur_base,
        q=q, mu=mu, R_max=R_max,
    )
