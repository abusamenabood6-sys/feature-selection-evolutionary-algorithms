"""
Tuning, controlled operator comparison, EA versus swarm, tables and plots.

Run from the project folder:   python src/run_experiments.py
"""
import itertools
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

from evolutionary_algorithm import BASELINE
from extraction import load_data, run_once, split
from evaluation import Fitness, test_scores
from operators.crossover import CROSSOVER
from operators.mutation import MUTATION
from operators.parent_selection import PARENT_SELECTION
from operators.survival_selection import SURVIVAL

TUNING_SEEDS = range(101, 111)      # used only for tuning
COMPARISON_SEEDS = range(1, 21)     # operator comparison: 20 runs each
FINAL_SEEDS = range(201, 231)       # EA versus swarm on new seeds: 30 runs each
TOLERANCE = 0.01                    # "as good as the best" when tuning

EA_GRID = {"population_size": [10, 20, 40], "generations": [25, 50, 100],
           "Pm": [0.02, 0.05, 0.10, 0.20], "Pc": [0.6, 0.8, 1.0]}
PSO_GRID = {"w": [0.4, 0.7, 0.9], "c": [1.0, 1.5, 2.0], "v_max": [2.0, 4.0, 6.0]}
FAMILIES = {"mutation": MUTATION, "crossover": CROSSOVER,
            "parent_selection": PARENT_SELECTION, "survival": SURVIVAL}


def make_folders():
    for folder in ("results/convergence", "results/tuning"):
        os.makedirs(folder, exist_ok=True)


def run_many(X, y, jobs):
    """jobs = list of (seed, method, settings); uses all CPU cores."""
    return Parallel(n_jobs=-1)(delayed(run_once)(X, y, seed, method, **settings)
                               for seed, method, settings in jobs)


# ---------------------------------------------------------------- tuning
def tune_ea(X, y):
    """Full grid with the baseline operators. Results for fewer generations are read
    from the history of the longest run. Rule: among the settings within TOLERANCE of
    the best mean fitness, take the one with the fewest fitness calls."""
    longest = max(EA_GRID["generations"])
    combos = list(itertools.product(EA_GRID["population_size"], EA_GRID["Pm"],
                                    EA_GRID["Pc"], TUNING_SEEDS))
    runs = run_many(X, y, [(seed, "EA", {"population_size": n, "generations": longest,
                                         "Pm": pm, "Pc": pc, **BASELINE})
                           for n, pm, pc, seed in combos])
    raw = pd.DataFrame([{"population_size": n, "generations": g, "Pm": pm, "Pc": pc,
                         "seed": seed, "best_fitness": history[g]["best_fitness"]}
                        for (n, pm, pc, seed), (_, history) in zip(combos, runs)
                        for g in EA_GRID["generations"]])
    raw.to_csv("results/tuning/ea_tuning_runs.csv", index=False)
    table = raw.groupby(list(EA_GRID)).best_fitness.agg(["mean", "std"]).reset_index()
    table["fitness_calls"] = table.population_size * (table.generations + 1)
    table = table.sort_values("mean", ascending=False)
    table.to_csv("results/tuning/ea_tuning_summary.csv", index=False)
    good = table[table["mean"] >= table["mean"].max() - TOLERANCE]
    best = good.sort_values(["fitness_calls", "mean"], ascending=[True, False]).iloc[0]
    return {"population_size": int(best.population_size), "generations": int(best.generations),
            "Pm": float(best.Pm), "Pc": float(best.Pc)}, table


def tune_pso(X, y, ea_settings):
    """The swarm gets the same number of fitness calls as the EA; w, c and v_max are
    tuned on the same seeds. The best mean fitness is selected."""
    budget = {"swarm_size": ea_settings["population_size"],
              "iterations": ea_settings["generations"]}
    combos = list(itertools.product(*PSO_GRID.values(), TUNING_SEEDS))
    runs = run_many(X, y, [(seed, "BPSO", {**budget, "w": w, "c": c, "v_max": v})
                           for w, c, v, seed in combos])
    raw = pd.DataFrame([{"w": w, "c": c, "v_max": v, "seed": seed,
                         "best_fitness": result["best_fitness"]}
                        for (w, c, v, seed), (result, _) in zip(combos, runs)])
    raw.to_csv("results/tuning/pso_tuning_runs.csv", index=False)
    table = raw.groupby(list(PSO_GRID)).best_fitness.agg(["mean", "std"]).reset_index()
    table = table.sort_values("mean", ascending=False)
    table.to_csv("results/tuning/pso_tuning_summary.csv", index=False)
    best = table.iloc[0]
    return {**budget, "w": float(best.w), "c": float(best.c), "v_max": float(best.v_max)}, table


# ----------------------------------------------------------- experiments
def run_experiment(X, y, experiment, configurations, seeds):
    """configurations = list of (name, varied operator, method, settings)."""
    jobs = [(config, number, seed) for config in configurations
            for number, seed in enumerate(seeds, start=1)]
    runs = run_many(X, y, [(seed, c[2], c[3]) for c, _, seed in jobs])
    rows, curves = [], []
    for ((name, varied, method, settings), number, seed), (result, history) in zip(jobs, runs):
        rows.append({"experiment": experiment, "configuration": name,
                     "varied_operator": varied, "method": method, "run": number,
                     **settings, **result})
        curves += [{"experiment": experiment, "configuration": name, "run": number,
                    "seed": seed, **h} for h in history]
    return pd.DataFrame(rows), pd.DataFrame(curves)


def operator_configurations(ea_settings):
    """The baseline, then ONE operator changed at a time."""
    configurations = [("baseline", "none", "EA", {**ea_settings, **BASELINE})]
    for family, variants in FAMILIES.items():
        for variant in variants:
            if variant != BASELINE[family]:
                configurations.append((f"{family}={variant}", family, "EA",
                                       {**ea_settings, **BASELINE, family: variant}))
    return configurations


def combined_configuration(results, ea_settings):
    """The best variant of every family together, chosen by mean fitness."""
    mean = results.groupby("configuration").best_fitness.mean()
    chosen = {family: max(variants, key=lambda v: mean[
        "baseline" if v == BASELINE[family] else f"{family}={v}"])
        for family, variants in FAMILIES.items()}
    return ("combined", "all", "EA", {**ea_settings, **chosen})


def no_selection_reference(X, y, seeds):
    """The same classifier with all features (no search)."""
    rows = []
    for seed in seeds:
        X_train, X_test, y_train, y_test = split(X, y, seed)
        ones = np.ones(X.shape[1], dtype=int)
        rows.append({"seed": seed, "fitness": Fitness(X_train, y_train, seed)(ones),
                     **test_scores(X_train, y_train, X_test, y_test, ones)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tables
def summarize(results):
    """Mean and standard deviation over the runs."""
    columns = {"runs": ("run", "count")}
    for short, column in (("fitness", "best_fitness"), ("accuracy", "test_accuracy"),
                          ("f1", "test_f1"), ("balanced_accuracy", "test_balanced_accuracy"),
                          ("n_features", "n_features"), ("runtime_s", "runtime_s")):
        columns[f"{short}_mean"] = (column, "mean")
        columns[f"{short}_sd"] = (column, "std")
    return results.groupby(["experiment", "configuration"], sort=False).agg(
        **columns).reset_index()


def compare_pairs(results, reference, value="best_fitness"):
    """Paired Wilcoxon tests against `reference` (same seeds), Holm-corrected."""
    table = results.pivot(index="seed", columns="configuration", values=value)
    rows = []
    for name in table.columns.drop(reference):
        difference = (table[name] - table[reference]).round(9)
        p = wilcoxon(difference).pvalue if difference.any() else 1.0
        rows.append({"configuration": name, "reference": reference, "measure": value,
                     "mean_difference": difference.mean(), "better": int((difference > 0).sum()),
                     "equal": int((difference == 0).sum()),
                     "worse": int((difference < 0).sum()), "p": p})
    tests = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    corrected = [min(1.0, p * (len(tests) - i)) for i, p in enumerate(tests.p)]
    tests["p_holm"] = np.maximum.accumulate(corrected)
    return tests


# ----------------------------------------------------------------- plots
COLORS = ["#222222", "#0072B2", "#D55E00", "#009E73"]
STYLES = ["-", "--", "-.", ":"]


def plot_operators(curves, path):
    """Best (top) and mean (bottom) fitness per generation for every variant."""
    curves = curves[curves.experiment == "operators"]
    mean = curves.groupby(["configuration", "generation"])[["best_fitness", "mean_fitness"]].mean()
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey="row")
    for column, (family, variants) in enumerate(FAMILIES.items()):
        for row, measure in enumerate(("best_fitness", "mean_fitness")):
            ax = axes[row, column]
            for variant, color, style in zip(variants, COLORS, STYLES):
                base = variant == BASELINE[family]
                line = mean.loc["baseline" if base else f"{family}={variant}", measure]
                ax.plot(line.index, line, style, color=color, lw=1.8,
                        label=variant + (" (baseline)" if base else ""))
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="best")
        axes[0, column].set_title(family.replace("_", " ").capitalize())
        axes[1, column].set_xlabel("Generation")
    axes[0, 0].set_ylabel("Best fitness")
    axes[1, 0].set_ylabel("Mean fitness of population")
    fig.suptitle(f"Convergence by operator (mean of {len(COMPARISON_SEEDS)} runs)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    return fig


def plot_methods(curves, experiment, path, title):
    """Best and mean fitness for the baseline, the best EA and the swarm."""
    curves = curves[curves.experiment == experiment]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, measure, label in zip(axes, ("best_fitness", "mean_fitness"),
                                  ("Best fitness", "Mean fitness of population")):
        for name, color, style in zip(curves.configuration.unique(), COLORS, STYLES):
            group = curves[curves.configuration == name].groupby("generation")[measure]
            m, s = group.mean(), group.std()
            ax.plot(m.index, m, style, color=color, lw=2, label=name)
            ax.fill_between(m.index, m - s, m + s, color=color, alpha=0.10)
        ax.set(xlabel="Generation / iteration", title=label)
        ax.grid(alpha=0.3)
        ax.legend(loc="best")
    axes[0].set_ylabel("Fitness (mean ± SD)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    return fig


# ------------------------------------------------------------ everything
def main():
    make_folders()
    X, y = load_data()

    print("1/4 Tuning ...")
    ea_settings, _ = tune_ea(X, y)
    pso_settings, _ = tune_pso(X, y, ea_settings)
    print("  EA:  ", ea_settings, "\n  BPSO:", pso_settings)

    print("2/4 Operator comparison ...")
    configurations = operator_configurations(ea_settings)
    r1, c1 = run_experiment(X, y, "operators", configurations, COMPARISON_SEEDS)
    combined = combined_configuration(r1, ea_settings)
    r2, c2 = run_experiment(X, y, "operators", [combined], COMPARISON_SEEDS)
    r1 = pd.concat([r1, r2])
    best_name = r1.groupby("configuration").best_fitness.mean().idxmax()
    best_ea = next(c for c in configurations + [combined] if c[0] == best_name)
    print("  Combined:", {f: combined[3][f] for f in FAMILIES}, "\n  Best EA:", best_name)

    print("3/4 Best EA versus swarm on new seeds ...")
    finalists = [configurations[0]] + [("best EA", best_ea[1], "EA", best_ea[3]),
                                       ("BPSO", "method", "BPSO", pso_settings)]
    r3, c3 = run_experiment(X, y, "ea_vs_swarm", finalists, FINAL_SEEDS)
    X_hard, _ = load_data(drop=["ACL_Risk_Score"])
    r4, c4 = run_experiment(X_hard, y, "without_ACL_Risk_Score", finalists, FINAL_SEEDS)

    print("4/4 Tables and plots ...")
    results, curves = pd.concat([r1, r3, r4]), pd.concat([c1, c2, c3, c4])
    results.to_csv("results/results.csv", index=False)
    curves.round(6).to_csv("results/convergence/convergence.csv", index=False)
    summary = summarize(results)
    summary.round(4).to_csv("results/summary.csv", index=False)
    tests = pd.concat([
        compare_pairs(r1, "baseline").assign(experiment="operators"),
        *[compare_pairs(r, "BPSO", v).assign(experiment=e)
          for r, e in ((r3, "ea_vs_swarm"), (r4, "without_ACL_Risk_Score"))
          for v in ("best_fitness", "test_f1", "test_accuracy")]])
    tests.round(5).to_csv("results/statistical_tests.csv", index=False)
    pd.concat([no_selection_reference(X, y, FINAL_SEEDS).assign(features=X.shape[1]),
               no_selection_reference(X_hard, y, FINAL_SEEDS).assign(features=X_hard.shape[1])]
              ).to_csv("results/no_selection.csv", index=False)
    with open("results/tuning/selected_settings.json", "w") as f:
        json.dump({"EA": ea_settings, "BPSO": pso_settings,
                   "combined_operators": {k: combined[3][k] for k in FAMILIES},
                   "best_EA": {"name": best_name, **best_ea[3]}}, f, indent=2)
    plot_operators(curves, "results/convergence/operators.png")
    shown = curves[curves.configuration.isin(["baseline", best_name, "combined"])]
    plot_methods(shown, "operators", "results/convergence/combined.png",
                 "Baseline, best single change and combined operators")
    plot_methods(curves, "ea_vs_swarm", "results/convergence/ea_vs_swarm.png",
                 "EA versus binary PSO (23 features)")
    plot_methods(curves, "without_ACL_Risk_Score",
                 "results/convergence/without_ACL_Risk_Score.png",
                 "Without ACL_Risk_Score (22 features)")
    return results, curves, summary, tests


if __name__ == "__main__":
    import os
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project folder
    plt.switch_backend("Agg")
    _, _, summary, tests = main()
    print(summary.round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))
