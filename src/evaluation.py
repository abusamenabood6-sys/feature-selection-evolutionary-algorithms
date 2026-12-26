"""Preprocessing, fitness function and final test scores."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

PENALTY = 0.05      # weight of the feature-count penalty
N_FOLDS = 5         # folds used inside the fitness function


def preprocess(X_train, X_other):
    """Standardise numeric columns and one-hot encode categorical columns, using
    statistics of X_train only (no data leakage).

    owner[j] is the original feature of encoded column j, so one bit controls all
    the columns of a categorical feature."""
    train_parts, other_parts, owner = [], [], []
    for i, col in enumerate(X_train.columns):
        a, b = X_train[col], X_other[col]
        if pd.api.types.is_numeric_dtype(a):
            mean, std = a.mean(), a.std(ddof=0) or 1.0
            train_parts.append(((a - mean) / std).to_numpy())
            other_parts.append(((b - mean) / std).to_numpy())
            owner.append(i)
        else:
            for category in sorted(a.unique()):
                train_parts.append((a == category).to_numpy(float))
                other_parts.append((b == category).to_numpy(float))
                owner.append(i)
    return np.column_stack(train_parts), np.column_stack(other_parts), np.array(owner)


class Fitness:
    """
    Fitness = F1 (cross-validated 1-NN) - PENALTY * selected / total

    F1 is for the injured class; predictions of all folds are pooled first.

    Speed: a squared Euclidean distance is a sum over features. The part of each
    feature is computed once; a subset only adds the parts of its features. The
    parts are stored as integers (x 1,000,000) so that ties are exact.
    Every subset is scored once and then remembered in `cache`.
    """

    def __init__(self, X_train, y_train, seed):
        self.n_features = X_train.shape[1]
        self.cache = {}
        self.folds = []
        cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
        for tr, va in cv.split(X_train, y_train):
            A, B, owner = preprocess(X_train.iloc[tr], X_train.iloc[va])
            squares = (B[:, None, :] - A[None, :, :]) ** 2
            parts = np.stack([squares[:, :, owner == f].sum(axis=2)
                              for f in range(self.n_features)])
            parts = np.round(parts * 1e6).astype(np.int64)
            self.folds.append((parts, y_train[tr], y_train[va]))

    def cv_f1(self, solution):
        chosen = np.flatnonzero(solution)
        tp = wrong = 0
        for parts, y_tr, y_va in self.folds:
            nearest = parts[chosen].sum(axis=0).argmin(axis=1)
            predicted = y_tr[nearest]
            tp += int(np.sum((predicted == 1) & (y_va == 1)))
            wrong += int(np.sum(predicted != y_va))
        return 2 * tp / (2 * tp + wrong) if tp else 0.0

    def __call__(self, solution):
        if solution.sum() == 0:         # constraint: at least one feature
            return -1.0
        key = solution.tobytes()
        if key not in self.cache:
            penalty = PENALTY * solution.sum() / self.n_features
            self.cache[key] = float(self.cv_f1(solution) - penalty)
        return self.cache[key]


def test_scores(X_train, y_train, X_test, y_test, solution):
    """Train 1-NN on the whole training part, score once on the unseen test part."""
    A, B, owner = preprocess(X_train, X_test)
    columns = solution[owner] == 1
    knn = KNeighborsClassifier(n_neighbors=1).fit(A[:, columns], y_train)
    predicted = knn.predict(B[:, columns])
    return {"test_accuracy": accuracy_score(y_test, predicted),
            "test_f1": f1_score(y_test, predicted, zero_division=0),
            "test_balanced_accuracy": balanced_accuracy_score(y_test, predicted)}
