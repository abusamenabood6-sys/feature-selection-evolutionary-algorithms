# Feature Selection using Evolutionary Algorithms (D2)

Optimization Algorithms (03007404), Al-Ahliyya Amman University

- Abedalrhman Abualsamen
- Muntasr Anwar

An evolutionary algorithm (EA) and a swarm method (binary PSO) choose a subset of 23
features to predict ACL injury with a k-NN classifier.

## 1. Installation

Developed with Python 3.13; Python 3.12 or newer is needed for the pinned versions.
Clone or download this repository, open a terminal in its folder and run:

```
pip install -r requirements.txt
```

## 2. How to run

**Jupyter (everything in one place):** run `jupyter notebook`, open `D2_notebook.ipynb` and
choose Run > Run All Cells (about 5 minutes on 2 CPU cores).

**Command line**, from this folder:

| Command | What it does |
| --- | --- |
| `python src/extraction.py` | One EA run with the baseline operators (seconds) |
| `python src/run_experiments.py` | Tuning, all EA experiments, swarm method, tables, plots (about 4 min) |
| `python src/exact_optimum.py` | Optional: scores every subset (about 25 min, needs `pip install numba`) |

The notebook and the scripts contain the same code and give the same results. Both overwrite
the files in `results`.

## 3. Folder structure

```
src/
  extraction.py              Part 1: provided baseline, unchanged. Part 2: data, features, one run
  operators/                 mutation, crossover, parent_selection, survival_selection
  evolutionary_algorithm.py  EA; operators are chosen by name
  swarm_method.py            binary particle swarm optimization (BPSO)
  evaluation.py              preprocessing, fitness, test scores
  run_experiments.py         tuning, comparisons, statistics, plots
  exact_optimum.py           optional exhaustive search
results/
  results.csv                one row per run (400 runs)
  summary.csv                mean and SD per configuration
  statistical_tests.csv      paired Wilcoxon tests with Holm correction
  no_selection.csv           the classifier with all features
  exact_optimum.csv, exact_optimum_summary.csv
  convergence/               convergence.csv (best and mean fitness per generation) and plots
  tuning/                    all tuning runs, summaries, selected_settings.json
baseline/                    provided notebook, unchanged
data/                        dataset
D2_notebook.ipynb  dataset_url.txt  requirements.txt
```

## 4. Dataset and features

200 athletes, 14 with an ACL injury (7%). `Athlete_ID` is removed. The dataset has **15 original
features**. We calculate **8 engineered features** from them, which gives **23**:

| Engineered feature | Formula |
| --- | --- |
| BMI | weight (kg) / height (m)^2 |
| Training_Load | training intensity x training hours |
| Load_Per_Recovery_Day | training load / recovery days |
| Matches_Per_Rest_Day | matches / rest days between events |
| Fatigue_Per_Recovery_Day | fatigue score / recovery days |
| Total_Rest_Days | recovery days + rest days between events |
| Performance_Per_Training_Hour | performance score / training hours |
| Performance_Per_Fatigue | performance score / fatigue score |

Each formula uses only the athlete's own row; the target is never used.

## 5. Problem formulation

- **Chromosome:** 23 bits, 1 = keep the feature, 0 = drop it. One bit controls all one-hot
  columns of a categorical feature.
- **Fitness (maximised):** `F1 - 0.05 * selected / total`. F1 is for the injured class, from
  5-fold stratified cross-validation with pooled predictions.
- **Constraint:** at least one feature; an empty chromosome gets one random bit.
- **Classifier:** 1-nearest neighbour. **Preprocessing:** standardisation and one-hot encoding,
  fitted on training data only.
- **Evaluation:** stratified 70/30 split per seed. The 30% test part is never used in the search.

F1 replaces accuracy because predicting "not injured" for everyone already gives 93% accuracy.

## 6. Operators

| Family | Techniques |
| --- | --- |
| Mutation | `bit_flip` (baseline), `swap`, `adaptive` |
| Crossover | `single_point` (baseline), `uniform`, `arithmetic` |
| Parent selection | `roulette`, `tournament` (k=3), `rank`; plus `random` (baseline) |
| Survival selection | `elitist` (baseline), `generational`, `mu_plus_lambda` |

Example: `run_once(X, y, seed=1, method="EA", population_size=20, generations=100, Pm=0.05,
Pc=0.8, mutation="swap", crossover="uniform", parent_selection="rank", survival="elitist")`

## 7. Experiments, seeds and hyperparameters

| Step | Seeds | Design |
| --- | --- | --- |
| Tuning | 101-110 | EA: full grid of population 10/20/40, generations 25/50/100, Pm 0.02/0.05/0.10/0.20, Pc 0.6/0.8/1.0. BPSO: w 0.4/0.7/0.9, c 1/1.5/2, v_max 2/4/6 |
| Operator comparison | 1-20 | One operator changed at a time, everything else fixed |
| Best EA versus BPSO | 201-230 | New seeds, same number of fitness calls (20 x 101) |
| Without `ACL_Risk_Score` | 201-230 | The same comparison with 22 features |

- **EA settings:** population 20, 100 generations, Pm 0.05, Pc 0.8. Rule: the fewest fitness
  calls among settings within 0.01 of the best mean fitness.
- **BPSO settings:** 20 particles, 100 iterations, w 0.9, c 1.5, v_max 6 (best mean fitness).
- The same seed gives every configuration the same split, folds and initial population.

## 8. Columns of results.csv

| Column | Meaning |
| --- | --- |
| `experiment` | `operators`, `ea_vs_swarm` or `without_ACL_Risk_Score` |
| `configuration`, `varied_operator`, `method` | Name, operator family that changed, EA or BPSO |
| `run`, `seed` | Run number and random seed |
| `population_size`, `generations`, `Pm`, `Pc` | EA hyperparameters (empty for BPSO) |
| `mutation`, `crossover`, `parent_selection`, `survival` | EA operators (empty for BPSO) |
| `swarm_size`, `iterations`, `w`, `c`, `v_max` | BPSO hyperparameters (empty for EA) |
| `best_fitness`, `cv_f1` | Best fitness, and its F1 without the penalty |
| `test_accuracy`, `test_f1`, `test_balanced_accuracy` | Scores on the unseen test part |
| `n_features`, `selected_features` | Size and content of the best subset |
| `runtime_s` | Search time in seconds (changes between computers) |
| `generation_of_best` | First generation that reached the best fitness |
| `unique_evaluations` | Different subsets actually scored |

## 9. Results and best configuration

Full tables: `results/summary.csv` (mean ± SD) and `results/statistical_tests.csv`.

| Configuration (seeds 201-230) | Fitness | Test accuracy | Test F1 | Features |
| --- | --- | --- | --- | --- |
| Baseline EA | 0.895 ± 0.050 | 0.933 ± 0.029 | 0.44 | 8.5 |
| Best EA (tournament parent selection) | 0.924 ± 0.050 | 0.932 ± 0.021 | 0.40 | 7.9 |
| Binary PSO | 0.927 ± 0.055 | 0.926 ± 0.028 | 0.42 | 7.5 |

- **Best EA configuration:** tournament parent selection with the other baseline operators.
  It had the highest mean fitness in the operator comparison (0.912, tied with (μ+λ) survival)
  and beat the baseline in 15 of 20 paired runs.
- Generational survival was significantly worse (Holm-corrected p = 0.001).
- **EA versus swarm:** both clearly beat the baseline EA, but the difference between the best
  EA and PSO is not significant (p = 0.57), and test accuracy is the same. The EA is slightly
  faster (0.25 s against 0.34 s per run), so we consider it at least as suitable for this
  small, 23-feature problem.

## 10. Limitations

- The dataset is synthetic. Each test part has only 4 injured athletes, so test scores vary a lot.
- `ACL_Risk_Score` nearly determines the label and was selected in 87 of the 90 final runs that had it.
- Feature selection improved the cross-validated fitness, but not the test scores: with all 23
  features, mean test F1 was 0.53, against 0.40 for the best EA. The search partly overfits the
  small training set.
