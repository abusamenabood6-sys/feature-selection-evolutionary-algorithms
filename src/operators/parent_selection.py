"""Parent selection: (population, fitness, rng) -> two parents.

`random` is the provided baseline. The three implemented techniques are
roulette-wheel, tournament and rank-based selection.
"""
import numpy as np


def random_selection(population, fitness, rng):
    """Baseline: every individual has the same chance."""
    i, j = rng.integers(len(population), size=2)
    return population[i], population[j]


def roulette_selection(population, fitness, rng):
    """Chance proportional to fitness (shifted so that it is never negative)."""
    weights = fitness - fitness.min() + 1e-6
    i, j = rng.choice(len(population), size=2, p=weights / weights.sum())
    return population[i], population[j]


def tournament_selection(population, fitness, rng, k=3):
    """The best of k random individuals becomes a parent."""
    parents = []
    for _ in range(2):
        group = rng.integers(len(population), size=k)
        parents.append(population[group[np.argmax(fitness[group])]])
    return parents[0], parents[1]


def rank_selection(population, fitness, rng):
    """Chance proportional to rank: worst = 1, best = N. Only the order matters,
    so one very fit individual cannot dominate."""
    n = len(population)
    ranks = np.empty(n)
    ranks[np.argsort(fitness, kind="stable")] = np.arange(1, n + 1)
    i, j = rng.choice(n, size=2, p=ranks / ranks.sum())
    return population[i], population[j]


PARENT_SELECTION = {"random": random_selection, "roulette": roulette_selection,
                    "tournament": tournament_selection, "rank": rank_selection}
