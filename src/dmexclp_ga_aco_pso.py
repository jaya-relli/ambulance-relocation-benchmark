"""
Genetic algorithm, ant colony optimization, and particle swarm optimization
solvers for the DMEXCLP QUBO, added to the solver portfolio in response to
the need for broader metaheuristic coverage beyond SA/Tabu/PT.

All three operate directly on the QUBO energy (qubo_energy(Q, z)), the same
interface used by sa_solve/tabu_solve/parallel_tempering_solve, so they plug
directly into the existing TTT/crossover analysis scripts.
"""
import numpy as np

from dmexclp_qubo import qubo_energy


def ga_solve(Q: np.ndarray, rng: np.random.Generator, pop_size=30, generations=50,
             crossover_rate=0.8, mutation_rate=0.02):
    """Standard binary-string GA: tournament selection, single-point
    crossover, bit-flip mutation, elitism (best individual always survives)."""
    n = Q.shape[0]
    pop = rng.integers(0, 2, size=(pop_size, n))

    def energies_of(p):
        return np.array([qubo_energy(Q, z) for z in p])

    best_z, best_e = None, None
    for _ in range(generations):
        energies = energies_of(pop)
        idx = np.argmin(energies)
        if best_e is None or energies[idx] < best_e:
            best_e, best_z = energies[idx], pop[idx].copy()

        fitness = -energies  # maximize fitness = minimize energy
        new_pop = [pop[idx].copy()]  # elitism
        while len(new_pop) < pop_size:
            i, j = rng.integers(0, pop_size, size=2)
            parent1 = pop[i] if fitness[i] > fitness[j] else pop[j]
            i, j = rng.integers(0, pop_size, size=2)
            parent2 = pop[i] if fitness[i] > fitness[j] else pop[j]
            if rng.random() < crossover_rate and n > 1:
                point = rng.integers(1, n)
                child = np.concatenate([parent1[:point], parent2[point:]])
            else:
                child = parent1.copy()
            mutate_mask = rng.random(n) < mutation_rate
            child = np.where(mutate_mask, 1 - child, child)
            new_pop.append(child)
        pop = np.array(new_pop[:pop_size])

    energies = energies_of(pop)
    idx = np.argmin(energies)
    if energies[idx] < best_e:
        best_e, best_z = energies[idx], pop[idx].copy()
    return best_z, best_e


def aco_solve(Q: np.ndarray, rng: np.random.Generator, n_ants=20, iterations=30,
              evaporation=0.1, elite_frac=0.2):
    """Binary ant system: pheromone[i] is the probability variable i is set
    to 1; each ant samples a full bit-string from these probabilities, and
    pheromone is reinforced towards the elite (lowest-energy) ants each
    iteration, then evaporated."""
    n = Q.shape[0]
    pheromone = np.full(n, 0.5)
    best_z, best_e = None, None
    n_elite = max(1, int(n_ants * elite_frac))

    for _ in range(iterations):
        ants = (rng.random((n_ants, n)) < pheromone).astype(int)
        energies = np.array([qubo_energy(Q, z) for z in ants])
        order = np.argsort(energies)
        if best_e is None or energies[order[0]] < best_e:
            best_e, best_z = energies[order[0]], ants[order[0]].copy()

        elite = ants[order[:n_elite]]
        pheromone = (1 - evaporation) * pheromone + evaporation * elite.mean(axis=0)
        pheromone = np.clip(pheromone, 0.02, 0.98)

    return best_z, best_e


def pso_solve(Q: np.ndarray, rng: np.random.Generator, n_particles=20, iterations=30,
              w=0.7, c1=1.5, c2=1.5):
    """Binary PSO (Kennedy & Eberhart): velocity updates as in standard PSO,
    position sampled via a sigmoid transfer function of velocity."""
    n = Q.shape[0]
    pos = rng.integers(0, 2, size=(n_particles, n)).astype(float)
    vel = rng.uniform(-1, 1, size=(n_particles, n))

    def energies_of(p):
        return np.array([qubo_energy(Q, row.astype(int)) for row in p])

    pbest = pos.copy()
    pbest_e = energies_of(pos)
    gbest_idx = int(np.argmin(pbest_e))
    gbest, gbest_e = pbest[gbest_idx].copy(), pbest_e[gbest_idx]

    for _ in range(iterations):
        r1, r2 = rng.random((n_particles, n)), rng.random((n_particles, n))
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        vel = np.clip(vel, -6, 6)  # avoid sigmoid saturation/overflow
        sig = 1.0 / (1.0 + np.exp(-vel))
        pos = (rng.random((n_particles, n)) < sig).astype(float)

        energies = energies_of(pos)
        improved = energies < pbest_e
        pbest[improved] = pos[improved]
        pbest_e[improved] = energies[improved]
        idx = int(np.argmin(pbest_e))
        if pbest_e[idx] < gbest_e:
            gbest_e, gbest = pbest_e[idx], pbest[idx].copy()

    return gbest.astype(int), gbest_e
