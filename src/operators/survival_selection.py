"""Survival selection:
(population, fitness, children, children_fitness) -> next population and fitness.
"""
import numpy as np


def elitist_survival(pop, fit, children, child_fit):
    """Baseline: the best parent survives, children fill the other places."""
    best = np.argmax(fit)
    return (np.vstack((pop[best:best + 1], children[:-1])),
            np.concatenate((fit[best:best + 1], child_fit[:-1])))


def generational_survival(pop, fit, children, child_fit):
    """The children replace all parents, so the best solution can be lost."""
    return children, child_fit


def mu_plus_lambda_survival(pop, fit, children, child_fit):
    """The best N of parents and children together survive."""
    all_pop, all_fit = np.vstack((pop, children)), np.concatenate((fit, child_fit))
    order = np.argsort(-all_fit, kind="stable")[:len(pop)]
    return all_pop[order], all_fit[order]


SURVIVAL = {"elitist": elitist_survival, "generational": generational_survival,
            "mu_plus_lambda": mu_plus_lambda_survival}
