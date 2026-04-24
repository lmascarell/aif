"""Generate paper-quality figures from experiment results."""

import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paper style: serif fonts, clean spines, no title
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load_results(path):
    with open(path) as f:
        return json.load(f)


def plot_prediction_sweep(results, output_dir):
    """NLL vs epsilon for all predictors (Env A only)."""
    epsilons = results["epsilons"]
    fo, gru_p, gru_e, bayes, oracle = [], [], [], [], []

    for eps in epsilons:
        e = results["per_epsilon"][f"{eps:.2f}"]
        fo.append(e["nll_first_order"])
        gru_p.append(e["nll_gru_pooled"])
        gru_e.append(e["nll_gru_per_env"]["A"])
        bayes.append(e["nll_bayes"]["A"])
        oracle.append(e["nll_oracle"]["A"])

    fig, ax = plt.subplots(figsize=(5, 3.5))

    # Colorblind-safe palette
    ax.plot(epsilons, fo, "s--", color="#888888", markersize=5, label="One-step")
    ax.plot(
        epsilons, gru_p, "d:", color="#56B4E9", markersize=5, label=r"GRU$_\mathrm{pool}$"
    )
    ax.plot(
        epsilons,
        gru_e,
        "^-.",
        color="#0072B2",
        markersize=5,
        label=r"GRU$_\mathrm{env}$",
    )
    ax.plot(epsilons, bayes, "o-", color="#009E73", markersize=5, label="Bayes")
    ax.plot(epsilons, oracle, "v-", color="#D55E00", markersize=5, label="Oracle")

    ax.set_xlabel(r"Coupling strength $\varepsilon$")
    ax.set_ylabel("NLL (nats)")
    ax.legend(loc="lower left", framealpha=0.9)

    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(
            os.path.join(output_dir, f"fig_prediction_sweep.{ext}"), dpi=300
        )
    plt.close(fig)
    print("  Saved fig_prediction_sweep.{pdf,png}")


def plot_blanket_fisher_envdiff(bf_results, output_dir):
    """Relative env difference in predictor-parameter Fisher vs history window k."""
    ks = bf_results["ks"]
    has_sem = "env_diff_rel_mean" in bf_results["per_epsilon"]["0.00"]["1"]

    # Visual hierarchy: weak coupling thin/gray, strong coupling bold/colored
    all_eps = [
        (0.00, "#BBBBBB", "x", True),
        (0.02, "#CCCCCC", ".", True),
        (0.04, "#CCCCCC", ".", True),
        (0.06, "#BBBBBB", "x", True),
        (0.08, "#D55E00", "s", False),
        (0.10, "#CC79A7", "o", False),
    ]

    fig, ax = plt.subplots(figsize=(5, 3.5))

    for eps, color, marker, is_weak in all_eps:
        eps_key = f"{eps:.2f}"
        if has_sem:
            means = [bf_results["per_epsilon"][eps_key][str(k)]["env_diff_rel_mean"] for k in ks]
            sems = [bf_results["per_epsilon"][eps_key][str(k)]["env_diff_rel_sem"] for k in ks]
            lo = [m - s for m, s in zip(means, sems)]
            hi = [m + s for m, s in zip(means, sems)]
        else:
            means = [bf_results["per_epsilon"][eps_key][str(k)]["env_difference_relative"] for k in ks]
            sems = None

        lw = 1.0 if is_weak else 1.8
        ls = "--" if is_weak else "-"
        ms = 4 if is_weak else 5
        ax.plot(
            ks, means, marker=marker, linestyle=ls, color=color,
            markersize=ms, linewidth=lw,
            label=f"$\\varepsilon={eps:.2f}$",
        )
        if sems:
            ax.fill_between(ks, lo, hi, color=color, alpha=0.15 if not is_weak else 0.08)

    ax.set_xlabel("History window $k$")
    ax.set_ylabel(
        r"Relative $\|I_{\mathcal{B}}^A(\theta) - I_{\mathcal{B}}^B(\theta)\|_F$"
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(
            os.path.join(output_dir, f"fig_blanket_fisher_envdiff.{ext}"), dpi=300
        )
    plt.close(fig)
    print("  Saved fig_blanket_fisher_envdiff.{pdf,png}")


def plot_classification_sweep(results, output_dir):
    """Classifier accuracy vs epsilon with 95% CI bands."""
    epsilons = results["epsilons"]
    gru_acc, gru_lo, gru_hi = [], [], []
    lr_acc, lr_lo, lr_hi = [], [], []

    for eps in epsilons:
        e = results["per_epsilon"][f"{eps:.2f}"]
        gc = e["seq_classifier"]["gru"]
        lc = e["seq_classifier"]["feature_lr"]
        gru_acc.append(gc["acc"])
        gru_lo.append(gc["ci95"][0])
        gru_hi.append(gc["ci95"][1])
        lr_acc.append(lc["acc"])
        lr_lo.append(lc["ci95"][0])
        lr_hi.append(lc["ci95"][1])

    fig, ax = plt.subplots(figsize=(5, 3.5))

    # Chance line
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=0.8, alpha=0.6)

    # Feature LR
    ax.plot(
        epsilons, lr_acc, "s-", color="#009E73", markersize=5, label=r"LR$_\mathrm{clf}$"
    )
    ax.fill_between(epsilons, lr_lo, lr_hi, color="#009E73", alpha=0.12)

    # GRU classifier
    ax.plot(
        epsilons,
        gru_acc,
        "o-",
        color="#D55E00",
        markersize=5,
        label=r"GRU$_\mathrm{clf}$",
    )
    ax.fill_between(epsilons, gru_lo, gru_hi, color="#D55E00", alpha=0.12)

    ax.set_xlabel(r"Coupling strength $\varepsilon$")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.35, 1.0)
    ax.legend(loc="upper left", framealpha=0.9)

    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(
            os.path.join(output_dir, f"fig_classification_sweep.{ext}"), dpi=300
        )
    plt.close(fig)
    print("  Saved fig_classification_sweep.{pdf,png}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    output_dir = script_dir  # paper/ directory

    # Fisher sweep results (prediction + classification)
    results_path = os.path.join(project_dir, "results", "fisher_sweep.json")
    print(f"Loading {results_path}")
    results = load_results(results_path)

    print("Generating figures...")
    plot_prediction_sweep(results, output_dir)
    plot_classification_sweep(results, output_dir)

    # Blanket Fisher results (predictor-parameter Fisher)
    bf_path = os.path.join(project_dir, "results", "blanket_fisher.json")
    if os.path.exists(bf_path):
        print(f"Loading {bf_path}")
        bf_results = load_results(bf_path)
        plot_blanket_fisher_envdiff(bf_results, output_dir)

    print("Done.")
