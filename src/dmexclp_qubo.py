"""
O2.2 - QUBO encoding of the DMEXCLP relocation instance.

Objective is converted to a minimization: H_obj = -coverage + mu*cost.
Penalty coefficient P is *derived*, not hand-tuned: P = R + 1, where R is a
provable upper bound on H_obj's range over the *entire* hypercube (not just
the feasible subspace):

    R = sum_j d_j * sum_k w_k          (max possible coverage term)
      + mu * sum_{a,b} tau[a,b]        (max possible cost term)

Since every constraint, after slack introduction, is an equality L(z) = 0
with integer coefficients (so L is integer-valued), any violation has
|L| >= 1, costing >= P > R - which exceeds the entire possible spread of
H_obj. That guarantees the QUBO ground state is feasible and, among feasible
points, ranks them by the true objective - i.e. QUBO argmin == MILP argmax.

Two inequality encodings are provided for each of the three inequality
constraint families (ordering, linking, relocation cap):
  - slack:      exact slack variables with range-restricted binary encoding
                (ceil(log2(U+1)) bits, weights [1,2,4,...,U-(2^(m-1)-1)])
  - unbalanced: Montanez-Barrera & Michielsen-style unbalanced penalization,
                no slack variables, approximate (not expected to be exact -
                its match rate against the true optimum is a *quality*
                metric for O2.4, not a hard requirement).
"""
import math

import numpy as np

from dmexclp_instance import DMEXCLPInstance


def slack_bit_weights(U: int) -> list[int]:
    """Weights for a range-restricted binary encoding of an integer in [0, U]
    using the minimum ceil(log2(U+1)) bits."""
    if U <= 0:
        return []
    m = math.ceil(math.log2(U + 1))
    if m == 1:
        return [U]
    weights = [2 ** i for i in range(m - 1)]
    weights.append(U - (2 ** (m - 1) - 1))
    return weights


class QUBOBuilder:
    def __init__(self, inst: DMEXCLPInstance):
        self.inst = inst
        self.n_core = inst.n_core_vars
        self.slack_offsets = {}   # name -> (start_index, list_of_weights)
        self.n_total = self.n_core

    def _new_slack(self, name, U):
        weights = slack_bit_weights(U)
        start = self.n_total
        self.slack_offsets[name] = (start, weights)
        self.n_total += len(weights)
        return start, weights

    def _add_linear(self, Q, idx, coef):
        Q[idx, idx] += coef

    def _add_penalty_squared(self, Q, index_coef: list, const: float, P: float):
        # P * (sum_i c_i z_i + const)^2, dropping the constant term (doesn't affect argmin)
        #
        # Bug found in Phase 4: this used to write Q[i, j] assuming index_coef
        # is sorted by increasing variable index (true for every synthetic
        # test instance, where coverage_sets come from np.flatnonzero and are
        # naturally sorted) - but real coverage sets built from real travel
        # times (phase4_common.py) are sorted by *proximity*, not index. That
        # silently wrote some penalty terms into Q's lower triangle, which
        # then got silently dropped wherever Q was exported to a dimod BQM
        # (upper-triangle-only dict), producing an under-constrained QUBO
        # missing several one-hot penalty terms - Tabu then found badly
        # infeasible "solutions" (e.g. one ambulance assigned to 3 bases at
        # once) scored as if they were excellent, because the terms that
        # would have penalized them were never in the BQM at all. Writing to
        # Q[min(i,j), max(i,j)] makes this correct regardless of input order.
        for i, ci in index_coef:
            Q[i, i] += P * (ci * ci + 2 * const * ci)
        for a in range(len(index_coef)):
            i, ci = index_coef[a]
            for b in range(a + 1, len(index_coef)):
                j, cj = index_coef[b]
                lo, hi = (i, j) if i < j else (j, i)
                Q[lo, hi] += P * 2 * ci * cj

    def penalty_bound(self) -> float:
        inst = self.inst
        range_cov = float((inst.demand[:, None] * inst.weights[None, :]).sum())
        range_cost = float(inst.mu * inst.tau.sum())
        R = range_cov + range_cost
        return R + 1.0

    def _objective_terms(self, Q):
        inst = self.inst
        for j in range(inst.n_zones):
            for k in range(inst.K):
                coef = -inst.demand[j] * inst.weights[k]  # minimize -coverage
                self._add_linear(Q, inst.y_idx(j, k), coef)
        for a in range(inst.n_ambulances):
            for b in range(inst.n_bases):
                coef = inst.mu * inst.tau[a, b]  # minimize +mu*cost
                self._add_linear(Q, inst.x_idx(a, b), coef)

    def _onehot_terms(self, Q, P):
        inst = self.inst
        for a in range(inst.n_ambulances):
            terms = [(inst.x_idx(a, b), 1.0) for b in range(inst.n_bases)]
            self._add_penalty_squared(Q, terms, const=-1.0, P=P)

    def build_slack(self) -> tuple[np.ndarray, int, float]:
        inst = self.inst
        self.slack_offsets = {}
        self.n_total = self.n_core
        # first pass: register slack variables (need final n_total for matrix size)
        ord_names = [(j, k) for j in range(inst.n_zones) for k in range(inst.K - 1)]
        for j, k in ord_names:
            self._new_slack(("ord", j, k), U=1)
        for j in range(inst.n_zones):
            self._new_slack(("link", j), U=inst.n_ambulances)
        self._new_slack(("cap",), U=inst.R_max)

        Q = np.zeros((self.n_total, self.n_total))
        P = self.penalty_bound()

        self._objective_terms(Q)
        self._onehot_terms(Q, P)

        for j, k in ord_names:
            start, weights = self.slack_offsets[("ord", j, k)]
            terms = [(inst.y_idx(j, k), 1.0), (inst.y_idx(j, k + 1), -1.0)]
            terms += [(start + i, -w) for i, w in enumerate(weights)]
            self._add_penalty_squared(Q, terms, const=0.0, P=P)

        for j in range(inst.n_zones):
            start, weights = self.slack_offsets[("link", j)]
            terms = [(inst.x_idx(a, b), 1.0) for a in range(inst.n_ambulances) for b in inst.coverage_sets[j]]
            terms += [(inst.y_idx(j, k), -1.0) for k in range(inst.K)]
            terms += [(start + i, -w) for i, w in enumerate(weights)]
            self._add_penalty_squared(Q, terms, const=0.0, P=P)

        start, weights = self.slack_offsets[("cap",)]
        terms = [(inst.x_idx(a, inst.cur_base[a]), 1.0) for a in range(inst.n_ambulances)]
        terms += [(start + i, -w) for i, w in enumerate(weights)]
        self._add_penalty_squared(Q, terms, const=-(inst.n_ambulances - inst.R_max), P=P)

        return Q, self.n_total, P

    def build_unbalanced(self, lambda1: float = None, lambda2: float = None) -> tuple[np.ndarray, int, float, float]:
        """No slack variables. Inequality g(z) >= 0 penalized as
        H_ineq = lambda1 * min(0, g(z))^2-free surrogate:
        we use the standard unbalanced form H = lambda1*(-g) + lambda2*(-g)^2,
        applied unconditionally (this is what makes it 'unbalanced': over-
        satisfying the constraint is not penalized at all, since -g<0 then
        contributes a negative linear term but a positive quadratic term;
        under-satisfying is penalized increasingly). lambda1, lambda2 default
        to the same derived bound P used for the slack encoding (matching
        Montanez-Barrera & Michielsen's guidance to scale both to the
        problem's natural penalty strength; no per-instance manual tuning).
        """
        inst = self.inst
        self.n_total = self.n_core
        Q = np.zeros((self.n_total, self.n_total))
        P = self.penalty_bound()
        if lambda1 is None:
            lambda1 = P
        if lambda2 is None:
            lambda2 = P

        self._objective_terms(Q)
        self._onehot_terms(Q, P)  # equality constraint: still exact squared penalty

        def add_unbalanced(index_coef, const):
            # h = -(g) = -(sum c_i z_i + const) = sum(-c_i) z_i + (-const)
            h_terms = [(i, -ci) for i, ci in index_coef]
            h_const = -const
            # linear part: lambda1 * h
            for i, ci in h_terms:
                Q[i, i] += lambda1 * ci
            # quadratic part: lambda2 * h^2
            for i, ci in h_terms:
                Q[i, i] += lambda2 * (ci * ci + 2 * h_const * ci)
            for a in range(len(h_terms)):
                i, ci = h_terms[a]
                for b in range(a + 1, len(h_terms)):
                    j, cj = h_terms[b]
                    lo, hi = (i, j) if i < j else (j, i)
                    Q[lo, hi] += lambda2 * 2 * ci * cj

        for j in range(inst.n_zones):
            for k in range(inst.K - 1):
                terms = [(inst.y_idx(j, k), 1.0), (inst.y_idx(j, k + 1), -1.0)]
                add_unbalanced(terms, const=0.0)

        for j in range(inst.n_zones):
            terms = [(inst.x_idx(a, b), 1.0) for a in range(inst.n_ambulances) for b in inst.coverage_sets[j]]
            terms += [(inst.y_idx(j, k), -1.0) for k in range(inst.K)]
            add_unbalanced(terms, const=0.0)

        terms = [(inst.x_idx(a, inst.cur_base[a]), 1.0) for a in range(inst.n_ambulances)]
        add_unbalanced(terms, const=-(inst.n_ambulances - inst.R_max))

        return Q, self.n_total, lambda1, lambda2


def qubo_energy(Q: np.ndarray, z: np.ndarray) -> float:
    return float(z @ Q @ z)


def brute_force_qubo_ground_state(Q: np.ndarray):
    import itertools
    n = Q.shape[0]
    best_e, best_z = None, None
    for bits in itertools.product([0, 1], repeat=n):
        z = np.array(bits)
        e = qubo_energy(Q, z)
        if best_e is None or e < best_e:
            best_e, best_z = e, z
    return best_e, best_z
