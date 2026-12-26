"""
OPTIONAL: score all 2^23 - 1 = 8,388,607 subsets for each final seed and check how
often the EA and the swarm found the true best fitness.

Needs one extra package:   pip install numba
Run from the project folder, after run_experiments.py:
    python src/exact_optimum.py
"""
import numba
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from evaluation import PENALTY, Fitness
from extraction import load_data, split


@numba.njit
def best_by_size(parts, label_train, label_valid, fold_of_row):
    """Gray-code order: consecutive subsets differ by one feature, so one integer
    addition or subtraction updates all distances exactly. Returns the best F1 and
    a subset for every subset size."""
    n, rows, cols = parts.shape
    total = np.zeros((rows, cols), dtype=np.int32)
    best = np.full(n + 1, -1.0)
    code_of_best = np.zeros(n + 1, dtype=np.int64)
    code, size = 0, 0
    for step in range(1, 2 ** n):
        bit = 0
        while not (step >> bit) & 1:
            bit += 1
        sign = -1 if (code >> bit) & 1 else 1
        code ^= 1 << bit
        size += sign
        tp = wrong = 0
        for r in range(rows):
            row, part = total[r], parts[bit, r]
            for j in range(cols):
                row[j] += sign * part[j]
            nearest, smallest = 0, row[0]
            limit = fold_of_row[r]
            for j in range(1, limit):
                if row[j] < smallest:
                    nearest, smallest = j, row[j]
            predicted = label_train[r, nearest]
            tp += predicted == 1 and label_valid[r] == 1
            wrong += predicted != label_valid[r]
        f1 = 2 * tp / (2 * tp + wrong) if tp else 0.0
        if f1 > best[size]:
            best[size], code_of_best[size] = f1, code
    return best, code_of_best


def optimum(X, y, seed):
    X_train, _, y_train, _ = split(X, y, seed)
    fitness = Fitness(X_train, y_train, seed)
    n = fitness.n_features
    cols = max(p.shape[2] for p, _, _ in fitness.folds)
    parts, train, valid, limits = [], [], [], []
    for p, y_tr, y_va in fitness.folds:
        pad = cols - p.shape[2]
        parts.append(np.pad(p, ((0, 0), (0, 0), (0, pad))))
        train.append(np.tile(np.pad(y_tr, (0, pad)), (len(y_va), 1)))
        valid.append(y_va)
        limits += [p.shape[2]] * len(y_va)
    parts = np.concatenate(parts, axis=1)
    assert parts.sum(axis=0).max() < 2 ** 31
    best, codes = best_by_size(np.ascontiguousarray(parts.astype(np.int32)),
                               np.concatenate(train), np.concatenate(valid), np.array(limits))
    scores = best - PENALTY * np.arange(n + 1) / n
    code = int(codes[1 + np.argmax(scores[1:])])
    solution = np.array([(code >> i) & 1 for i in range(n)])
    return {"seed": seed, "optimum_fitness": fitness(solution), "n_features": solution.sum(),
            "selected_features": "|".join(X.columns[solution == 1])}


if __name__ == "__main__":
    import os
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project folder
    X, y = load_data()
    results = pd.read_csv("results/results.csv")
    results = results[results.experiment == "ea_vs_swarm"]
    table = pd.DataFrame(Parallel(n_jobs=-1)(delayed(optimum)(X, y, s)
                                             for s in results.seed.unique()))
    table.to_csv("results/exact_optimum.csv", index=False)
    gap = results.seed.map(table.set_index("seed").optimum_fitness) - results.best_fitness
    assert gap.min() > -1e-9
    summary = results.assign(gap=gap, found=gap < 1e-9).groupby("configuration").agg(
        mean_gap=("gap", "mean"), optimum_found=("found", "sum"), runs=("run", "count"))
    summary.round(4).to_csv("results/exact_optimum_summary.csv")
    print(summary)
