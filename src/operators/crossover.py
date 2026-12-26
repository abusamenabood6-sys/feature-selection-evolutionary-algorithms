"""Crossover variants: (parent1, parent2, Pc, rng) -> two children.

If crossover does not happen, the children are copies of the parents.
"""
import numpy as np


def single_point_crossover(parent1, parent2, Pc, rng):
    """Baseline: exchange the tails after one random cut."""
    if rng.random() >= Pc:
        return parent1.copy(), parent2.copy()
    point = rng.integers(1, len(parent1))
    return (np.concatenate((parent1[:point], parent2[point:])),
            np.concatenate((parent2[:point], parent1[point:])))


def uniform_crossover(parent1, parent2, Pc, rng):
    """Every bit is exchanged with probability 0.5."""
    child1, child2 = parent1.copy(), parent2.copy()
    if rng.random() < Pc:
        mask = rng.random(len(parent1)) < 0.5
        child1[mask], child2[mask] = parent2[mask], parent1[mask]
    return child1, child2


def arithmetic_crossover(parent1, parent2, Pc, rng):
    """Weighted average a*p1 + (1-a)*p2 with one random weight a. The average is
    between 0 and 1, so it is used as the probability that the bit becomes 1.
    Where both parents agree, the child always keeps that bit."""
    if rng.random() >= Pc:
        return parent1.copy(), parent2.copy()
    a = rng.random()
    average1 = a * parent1 + (1 - a) * parent2
    average2 = (1 - a) * parent1 + a * parent2
    n = len(parent1)
    return ((rng.random(n) < average1).astype(parent1.dtype),
            (rng.random(n) < average2).astype(parent1.dtype))


CROSSOVER = {"single_point": single_point_crossover, "uniform": uniform_crossover,
             "arithmetic": arithmetic_crossover}
