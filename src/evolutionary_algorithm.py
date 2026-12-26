"""Configurable evolutionary algorithm (extension of the baseline EA)."""
import numpy as np

from operators.crossover import CROSSOVER
from operators.mutation import MUTATION
from operators.parent_selection import PARENT_SELECTION
from operators.survival_selection import SURVIVAL

# The operators of the provided baseline.
BASELINE = {"mutation": "bit_flip", "crossover": "single_point",
            "parent_selection": "random", "survival": "elitist"}


def repair(solution, rng):
    """An empty subset is invalid: switch one random feature on."""
    if solution.sum() == 0:
        solution[rng.integers(len(solution))] = 1
    return solution


def random_population(size, n_features, rng):
    population = rng.integers(0, 2, size=(size, n_features))
    return np.array([repair(s, rng) for s in population])


def evolutionary_algorithm(evaluate, n_features, population_size, generations, Pc, Pm, rng,
                           mutation="bit_flip", crossover="single_point",
                           parent_selection="random", survival="elitist"):
    """Operators are chosen by name. Returns the best solution ever found, its
    fitness and the history (generation 0 is the random initial population)."""
    mutate, cross = MUTATION[mutation], CROSSOVER[crossover]
    select, survive = PARENT_SELECTION[parent_selection], SURVIVAL[survival]

    population = random_population(population_size, n_features, rng)
    fitness = np.array([evaluate(s) for s in population])
    best_solution, best_fitness, stagnation, history = None, -np.inf, 0, []

    for generation in range(generations + 1):
        top = np.argmax(fitness)
        if fitness[top] > best_fitness:
            best_solution, best_fitness = population[top].copy(), float(fitness[top])
            stagnation = 0
        else:
            stagnation += 1
        history.append({"generation": generation, "best_fitness": best_fitness,
                        "mean_fitness": float(fitness.mean())})
        if generation == generations:
            break

        children = []
        while len(children) < population_size:
            parent1, parent2 = select(population, fitness, rng)
            for child in cross(parent1, parent2, Pc, rng):
                children.append(repair(mutate(child, Pm, rng, stagnation), rng))
        children = np.array(children[:population_size])
        children_fitness = np.array([evaluate(s) for s in children])
        population, fitness = survive(population, fitness, children, children_fitness)

    return best_solution, best_fitness, history
