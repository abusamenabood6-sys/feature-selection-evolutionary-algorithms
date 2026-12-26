"""Mutation variants: (solution, Pm, rng, stagnation) -> new solution.

`stagnation` is the number of generations without improvement. Only the
adaptive variant uses it.
"""


def bit_flip_mutation(solution, Pm, rng, stagnation=0):
    """Baseline: flip every bit with probability Pm."""
    child = solution.copy()
    flips = rng.random(len(child)) < Pm
    child[flips] = 1 - child[flips]
    return child


def swap_mutation(solution, Pm, rng, stagnation=0):
    """Each position swaps with a random position with probability Pm.
    The number of selected features stays the same."""
    child = solution.copy()
    for i in range(len(child)):
        if rng.random() < Pm:
            j = rng.integers(len(child))
            child[i], child[j] = child[j], child[i]
    return child


def adaptive_mutation(solution, Pm, rng, stagnation=0):
    """Bit-flip whose rate grows while the search is stuck:
    Pm * (1 + stagnation / 10), at most 3 * Pm and never above 0.5.
    It returns to Pm as soon as the best fitness improves."""
    rate = min(Pm * min(1 + stagnation / 10, 3), 0.5)
    return bit_flip_mutation(solution, rate, rng)


MUTATION = {"bit_flip": bit_flip_mutation, "swap": swap_mutation,
            "adaptive": adaptive_mutation}
