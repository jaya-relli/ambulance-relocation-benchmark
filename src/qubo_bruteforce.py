"""
Vectorized exhaustive QUBO ground-state search.

`dmexclp_qubo.brute_force_qubo_ground_state` enumerates 2^n states in pure
Python, which is fine for the ~2^15 instances Paper 1's O2.3 gate hit most
often but becomes the dominant cost at the 2^21 worst case, and Paper 2's
gate has to run that worst case far more often (every instance is evaluated
at a nonzero equity weight, where more of the y-space is in play).

This module computes the same answer by chunked matrix arithmetic. It is
cross-checked against the pure-Python version in `verify_against_reference`,
and the gate script asserts that check before trusting any result from here.
"""
import numpy as np


def _bit_rows(start: int, stop: int, n: int) -> np.ndarray:
    """Rows start..stop-1 of the 2^n x n binary enumeration matrix, bit i of
    the row index in column i (same ordering convention as
    itertools.product([0,1], repeat=n) reversed - ordering is irrelevant to
    an argmin over all states, but kept explicit)."""
    idx = np.arange(start, stop, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n, dtype=np.int64)[None, :]) & 1).astype(np.float64)


def brute_force_ground_state(Q: np.ndarray, chunk_bits: int = 18):
    """Exact minimizer of z^T Q z over z in {0,1}^n. Returns (energy, z).

    Memory is bounded by 2^chunk_bits * n floats regardless of n.
    """
    n = Q.shape[0]
    if n == 0:
        return 0.0, np.zeros(0, dtype=int)
    total = 1 << n
    step = 1 << min(chunk_bits, n)
    best_e, best_i = np.inf, 0
    for start in range(0, total, step):
        Z = _bit_rows(start, min(start + step, total), n)
        e = np.einsum("ij,ij->i", Z @ Q, Z)
        i = int(np.argmin(e))
        if e[i] < best_e:
            best_e, best_i = float(e[i]), start + i
    z = ((best_i >> np.arange(n, dtype=np.int64)) & 1).astype(int)
    return best_e, z


def verify_against_reference(n_trials: int = 40, max_n: int = 12, seed: int = 0) -> bool:
    """Confirm this module agrees with the pure-Python reference used in
    Paper 1, on random dense Q. Ground-state *energies* must match exactly;
    the argmin itself may differ between equally-optimal states, so the check
    is on energy (and on the returned z actually achieving it)."""
    from dmexclp_qubo import brute_force_qubo_ground_state, qubo_energy

    rng = np.random.default_rng(seed)
    for _ in range(n_trials):
        n = int(rng.integers(1, max_n + 1))
        Q = np.triu(rng.normal(0, 1, size=(n, n)))
        e_ref, _ = brute_force_qubo_ground_state(Q)
        e_fast, z_fast = brute_force_ground_state(Q)
        if abs(e_ref - e_fast) > 1e-9 or abs(qubo_energy(Q, z_fast) - e_fast) > 1e-9:
            return False
    return True


if __name__ == "__main__":
    import time
    print("cross-check vs pure-Python reference:",
          "PASS" if verify_against_reference() else "FAIL")
    rng = np.random.default_rng(1)
    for n in (18, 20, 21, 22):
        Q = np.triu(rng.normal(0, 1, size=(n, n)))
        t = time.perf_counter()
        brute_force_ground_state(Q)
        print(f"  n={n}: {time.perf_counter() - t:.2f}s")
