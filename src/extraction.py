"""
extraction.py: the provided baseline (Part 1) and its extension (Part 2).

Run from the project folder:   python src/extraction.py
"""
# ======================================================================
# PART 1: PROVIDED BASELINE (code unchanged)
# ======================================================================
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np
import random

from sklearn.preprocessing import OneHotEncoder


def stratified_sample(X, y, sample_size):
    if sample_size > len(X):
        raise ValueError("Sample size cannot be greater than the total dataset size.")
    
    # Calculate the test size as a proportion of the dataset
    test_size = sample_size / len(X)
    
    # Perform stratified split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
    
    return X_test, y_test


def transform_categorical_to_numerical(data):
    # Identify categorical columns
    categorical_cols = data.select_dtypes(include=['object', 'category']).columns

    # Initialize OneHotEncoder
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore') 

    # Apply OneHotEncoder to categorical columns
    encoded_data = encoder.fit_transform(data[categorical_cols])

    # Get the column names for the encoded features
    encoded_col_names = encoder.get_feature_names_out(categorical_cols)

    # Create a DataFrame with the encoded data
    encoded_df = pd.DataFrame(encoded_data, columns=encoded_col_names, index=data.index)

    # Drop original categorical columns and concatenate with encoded columns
    data_transformed = pd.concat([data.drop(columns=categorical_cols), encoded_df], axis=1)

    return data_transformed


def initialization(numFeaturs, populationSize):
    # Initialize the population with random binary chromosomes.
    return np.random.randint(2, size=(populationSize, numFeaturs))


def crossover(parent1, parent2, Pc):
    # Perform single-point crossover on two parents to produce offspring.
    if random.random() < Pc:
        point = random.randint(1, len(parent1) - 1)
        child1 = np.concatenate((parent1[:point], parent2[point:]))
        child2 = np.concatenate((parent2[:point], parent1[point:]))
        return child1, child2
    else:
        return None, None


def mutation(solution, Pm):
    # Perform mutation on an individual by flipping bits with a given probability.
    for i in range(len(solution)):
        if random.random() < Pm:
            solution[i] = 1 - solution[i]  # Flip bit
    return solution


def Evaluation(X,y, sol):
    selected_features = X.loc[:, sol == 1]
    if selected_features.shape[1] == 0:
        return 0
    X_train, X_valid, y_train, y_valid = train_test_split(selected_features, y, test_size=0.2, random_state=42)
    dt = DecisionTreeClassifier()
    knn = KNeighborsClassifier(n_neighbors =1)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_valid)
    accuracy = accuracy_score(y_valid, y_pred)
    return accuracy


def EA(X, y, populationSize, numIterations, Pc, Pm):
    numFeatures = X.shape[1]
    population = initialization(numFeatures,populationSize)    
    fitness =  np.zeros(populationSize)

    for generation in range(numIterations):
        fitness = np.array([Evaluation(X, y, sol) for sol in population])
        sorted_indices = np.argsort(fitness)[::-1]
        population = population[sorted_indices]  # Sort population by fitness
        fitness = fitness[sorted_indices]
        
        max_accuracy = fitness[0]
        print(f"Max Accuracy: {max_accuracy}")
        
        new_population = []
        # Elitism: Carry the top individual directly to the next generation
        new_population.append(population[0])

        # Generate offspring
        while len(new_population) < populationSize:
            parent1, parent2 = random.choices(population[:populationSize], k=2)  # Select parents
            child1, child2 = crossover(parent1, parent2, Pc)
            if child1 is not None:
                child1 = mutation(child1, Pm)
                child2 = mutation(child2, Pm)
                new_population.extend([child1, child2])

        population = np.array(new_population[:populationSize])

    # Return the best solution
    best_individual = population[0]
    best_fitness = fitness [0]
    return best_individual, best_fitness


# ======================================================================
# PART 2: EXTENSION
# ======================================================================
import time

from evaluation import Fitness, test_scores
from evolutionary_algorithm import BASELINE, evolutionary_algorithm
from swarm_method import binary_pso

DATA = "data/collegiate_athlete_injury_dataset.csv"
TARGET = "Injury_Indicator"
TEST_SIZE = 0.30    # part of the data that the search never sees


def add_engineered_features(X):
    """Add 8 features calculated from the 15 original ones. Each formula uses only
    the athlete's own row. The target and ACL_Risk_Score are not used."""
    X = X.copy()
    X["BMI"] = X.Weight_kg / (X.Height_cm / 100) ** 2
    X["Training_Load"] = X.Training_Intensity * X.Training_Hours_Per_Week
    X["Load_Per_Recovery_Day"] = X.Training_Load / X.Recovery_Days_Per_Week
    X["Matches_Per_Rest_Day"] = X.Match_Count_Per_Week / X.Rest_Between_Events_Days
    X["Fatigue_Per_Recovery_Day"] = X.Fatigue_Score / X.Recovery_Days_Per_Week
    X["Total_Rest_Days"] = X.Recovery_Days_Per_Week + X.Rest_Between_Events_Days
    X["Performance_Per_Training_Hour"] = X.Performance_Score / X.Training_Hours_Per_Week
    X["Performance_Per_Fatigue"] = X.Performance_Score / X.Fatigue_Score
    return X


def load_data(path=DATA, drop=()):
    """Return X (15 original + 8 engineered features) and y (1 = ACL injury)."""
    data = pd.read_csv(path)
    y = data[TARGET].to_numpy()
    X = add_engineered_features(data.drop(columns=["Athlete_ID", TARGET]))
    return X.drop(columns=list(drop)), y


def split(X, y, seed):
    """Stratified train/test split; the test part is hidden from the search."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)


def run_once(X, y, seed, method, **settings):
    """One complete run: split, search on the training part, score on the test part.
    method is "EA" or "BPSO". The same seed gives every configuration the same split,
    folds and initial population."""
    X_train, X_test, y_train, y_test = split(X, y, seed)
    search = {"EA": evolutionary_algorithm, "BPSO": binary_pso}[method]
    start = time.perf_counter()
    evaluate = Fitness(X_train, y_train, seed)
    solution, fitness, history = search(evaluate, X.shape[1],
                                        rng=np.random.default_rng(seed), **settings)
    runtime = time.perf_counter() - start
    result = {
        "seed": seed, "best_fitness": fitness, "cv_f1": evaluate.cv_f1(solution),
        **test_scores(X_train, y_train, X_test, y_test, solution),
        "n_features": int(solution.sum()), "runtime_s": runtime,
        "generation_of_best": next(h["generation"] for h in history
                                   if h["best_fitness"] >= fitness),
        "unique_evaluations": len(evaluate.cache),
        "selected_features": "|".join(X.columns[solution == 1]),
    }
    return result, history


if __name__ == "__main__":
    import os
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project folder
    X, y = load_data()
    print(f"{X.shape[0]} athletes, {X.shape[1]} features, {y.sum()} injured")
    result, _ = run_once(X, y, seed=1, method="EA", population_size=20, generations=50,
                         Pc=1.0, Pm=0.05, **BASELINE)
    for name, value in result.items():
        print(f"{name}: {value}")
