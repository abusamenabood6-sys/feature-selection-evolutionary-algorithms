"""Binary Particle Swarm Optimization (BPSO, Kennedy and Eberhart, 1997)."""
import numpy as np

from evolutionary_algorithm import random_population, repair


def binary_pso(evaluate, n_features, swarm_size, iterations, w, c, v_max, rng):
    """
    velocity = w*velocity + c*r1*(personal best - x) + c*r2*(global best - x)
    A bit becomes 1 with probability sigmoid(velocity).

    Same chromosome, fitness and number of fitness calls as the EA when
    swarm_size = population size and iterations = generations.
    """
    x = random_population(swarm_size, n_features, rng)
    velocity = rng.uniform(-1, 1, size=x.shape)
    fitness = np.array([evaluate(s) for s in x])
    personal, personal_fitness = x.copy(), fitness.copy()
    history = []

    for iteration in range(iterations + 1):
        leader = np.argmax(personal_fitness)
        history.append({"generation": iteration,
                        "best_fitness": float(personal_fitness[leader]),
                        "mean_fitness": float(fitness.mean())})
        if iteration == iterations:
            break
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        velocity = (w * velocity + c * r1 * (personal - x) + c * r2 * (personal[leader] - x))
        velocity = np.clip(velocity, -v_max, v_max)
        x = (rng.random(x.shape) < 1 / (1 + np.exp(-velocity))).astype(int)
        x = np.array([repair(s, rng) for s in x])
        fitness = np.array([evaluate(s) for s in x])
        better = fitness > personal_fitness
        personal[better], personal_fitness[better] = x[better], fitness[better]

    leader = np.argmax(personal_fitness)
    return personal[leader].copy(), float(personal_fitness[leader]), history
