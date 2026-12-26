"""
O2.1 - Exact reference solver for DMEXCLP relocation instances.

Two independent solvers, cross-validated against each other:
  - brute_force_solve: exhaustive enumeration over the *original* (x,y)
    variable space. Only tractable for small instances, but unambiguous
    ground truth with zero solver-integration risk - this is what the O2.3
    correctness gate compares QUBO ground states against.
  - milp_solve: OR-Tools CP-SAT, usable at larger scale (Phase 3 benchmarking
    ground truth / optimality-gap reference).
"""
import itertools

import numpy as np

from dmexclp_instance import DMEXCLPInstance


def decode(bits: np.ndarray, inst: DMEXCLPInstance):
    x = bits[:inst.n_x].reshape(inst.n_ambulances, inst.n_bases)
    y = bits[inst.n_x:inst.n_x + inst.n_y].reshape(inst.n_zones, inst.K)
    return x, y


def is_feasible(x: np.ndarray, y: np.ndarray, inst: DMEXCLPInstance) -> bool:
    # (1) one-hot
    if not np.all(x.sum(axis=1) == 1):
        return False
    # (2) ordered coverage
    for j in range(inst.n_zones):
        for k in range(inst.K - 1):
            if y[j, k] < y[j, k + 1]:
                return False
    # (3) linking
    for j in range(inst.n_zones):
        cov = x[:, inst.coverage_sets[j]].sum()
        if cov < y[j, :].sum():
            return False
    # (4) relocation cap
    stay = sum(x[a, inst.cur_base[a]] for a in range(inst.n_ambulances))
    if stay < inst.n_ambulances - inst.R_max:
        return False
    return True


def objective(x: np.ndarray, y: np.ndarray, inst: DMEXCLPInstance) -> float:
    coverage_term = float((inst.demand[:, None] * inst.weights[None, :] * y).sum())
    cost_term = float((inst.tau * x).sum())
    return coverage_term - inst.mu * cost_term


def brute_force_solve(inst: DMEXCLPInstance):
    """Returns (best_objective, best_x, best_y). None if no feasible solution."""
    n = inst.n_core_vars
    best_obj, best_x, best_y = None, None, None
    for bits_tuple in itertools.product([0, 1], repeat=n):
        bits = np.array(bits_tuple)
        x, y = decode(bits, inst)
        if not is_feasible(x, y, inst):
            continue
        obj = objective(x, y, inst)
        if best_obj is None or obj > best_obj:
            best_obj, best_x, best_y = obj, x.copy(), y.copy()
    return best_obj, best_x, best_y


def milp_solve(inst: DMEXCLPInstance):
    """OR-Tools CP-SAT reference. Objective scaled to integers internally."""
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    x = {(a, b): model.NewBoolVar(f"x_{a}_{b}")
         for a in range(inst.n_ambulances) for b in range(inst.n_bases)}
    y = {(j, k): model.NewBoolVar(f"y_{j}_{k}")
         for j in range(inst.n_zones) for k in range(inst.K)}

    for a in range(inst.n_ambulances):
        model.Add(sum(x[a, b] for b in range(inst.n_bases)) == 1)

    for j in range(inst.n_zones):
        for k in range(inst.K - 1):
            model.Add(y[j, k] >= y[j, k + 1])

    for j in range(inst.n_zones):
        cov = sum(x[a, b] for a in range(inst.n_ambulances) for b in inst.coverage_sets[j])
        model.Add(cov >= sum(y[j, k] for k in range(inst.K)))

    stay = sum(x[a, inst.cur_base[a]] for a in range(inst.n_ambulances))
    model.Add(stay >= inst.n_ambulances - inst.R_max)

    SCALE = 1000
    obj_terms = []
    for j in range(inst.n_zones):
        for k in range(inst.K):
            coef = int(round(inst.demand[j] * inst.weights[k] * SCALE))
            obj_terms.append(coef * y[j, k])
    for a in range(inst.n_ambulances):
        for b in range(inst.n_bases):
            coef = int(round(inst.mu * inst.tau[a, b] * SCALE))
            obj_terms.append(-coef * x[a, b])
    model.Maximize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, None, None
    x_arr = np.array([[int(solver.Value(x[a, b])) for b in range(inst.n_bases)]
                       for a in range(inst.n_ambulances)])
    y_arr = np.array([[int(solver.Value(y[j, k])) for k in range(inst.K)]
                       for j in range(inst.n_zones)])
    return objective(x_arr, y_arr, inst), x_arr, y_arr
