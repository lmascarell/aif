"""Visualization: prediction, identification, transition matrix, and sweep plots."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_prediction(predictor_results, output_path, epsilon=0.0):
    """Plot 1: Grouped bars for NLL across predictors and envs.

    Parameters
    ----------
    predictor_results : dict with predictor keys, each containing
        'env_A' and 'env_B' sub-dicts with 'nll', 'accuracy' keys.
    output_path : str
    epsilon : float
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Bayes-optimal values (first-order, ignoring coupling)
    p = 0.9
    bayes_nll = -(p * np.log(p) + (1 - p) * np.log(1 - p))

    pred_keys = ["first_order", "gru", "gru_per_env", "flip_gru", "bayes", "oracle"]
    predictors = ["1st-Order", "GRU", "GRU/env", "Flip-GRU", "Bayes", "Oracle"]
    colors_a = ["#4C72B0", "#55A868", "#8DA0CB", "#E78AC3", "#FC8D62", "#C44E52"]
    colors_b = ["#A0CBE8", "#8FBC8F", "#B8C8E0", "#F0B8D8", "#FDB99B", "#E8A0A0"]

    # Filter to only keys present in results
    available = [
        (k, lbl, ca, cb)
        for k, lbl, ca, cb in zip(pred_keys, predictors, colors_a, colors_b)
        if k in predictor_results
    ]
    pred_keys = [row[0] for row in available]
    predictors = [row[1] for row in available]
    colors_a = [row[2] for row in available]
    colors_b = [row[3] for row in available]

    x = np.arange(len(predictors))
    w = 0.35

    # NLL panel
    nlls_a = [predictor_results[k]["env_A"]["nll"] for k in pred_keys]
    nlls_b = [predictor_results[k]["env_B"]["nll"] for k in pred_keys]
    ax1.bar(x - w / 2, nlls_a, w, label="Env A", color=colors_a)
    ax1.bar(x + w / 2, nlls_b, w, label="Env B", color=colors_b)
    ax1.axhline(
        bayes_nll,
        color="red",
        linestyle="--",
        linewidth=1,
        label=f"First-order optimal ({bayes_nll:.3f})",
    )
    ax1.set_ylabel("Cross-entropy (nats)")
    ax1.set_title("Predictor Cross-Entropy")
    ax1.set_xticks(x)
    ax1.set_xticklabels(predictors, fontsize=8, rotation=15)
    ax1.legend(fontsize=7)

    # Accuracy panel
    accs_a = [predictor_results[k]["env_A"]["accuracy"] for k in pred_keys]
    accs_b = [predictor_results[k]["env_B"]["accuracy"] for k in pred_keys]
    ax2.bar(x - w / 2, accs_a, w, label="Env A", color=colors_a)
    ax2.bar(x + w / 2, accs_b, w, label="Env B", color=colors_b)
    ax2.axhline(p, color="red", linestyle="--", linewidth=1, label=f"P(stay) = {p}")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Predictor Accuracy")
    ax2.set_xticks(x)
    ax2.set_xticklabels(predictors, fontsize=8, rotation=15)
    ax2.legend(fontsize=7)
    ax2.set_ylim(0, 1)

    fig.suptitle(
        f"Predictive Success (ε={epsilon:.2f})",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_identification(classifier_results, output_path, epsilon=0.0):
    """Plot 2: Classifier accuracy bars with bootstrap 95% CI error bars.

    Parameters
    ----------
    classifier_results : dict with 'feature_lr' and 'gru' sub-dicts
    output_path : str
    epsilon : float
    """
    fig, ax = plt.subplots(figsize=(6, 4))

    names = ["Feature LR", "GRU"]
    accs = [
        classifier_results["feature_lr"]["accuracy"],
        classifier_results["gru"]["accuracy"],
    ]
    cis = [
        classifier_results["feature_lr"]["ci_95"],
        classifier_results["gru"]["ci_95"],
    ]
    yerr_lo = [accs[i] - cis[i][0] for i in range(2)]
    yerr_hi = [cis[i][1] - accs[i] for i in range(2)]

    ax.bar(
        names,
        accs,
        yerr=[yerr_lo, yerr_hi],
        capsize=5,
        color=["#4C72B0", "#DD8452"],
        width=0.4,
    )
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance (0.5)")
    ax.set_ylabel("Test Accuracy")
    ax.set_title(
        f"Hidden-Structure Identification (ε={epsilon:.2f})",
        fontweight="bold",
    )
    ax.legend()
    ax.set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_transitions(transition_matrices, output_path, epsilon=0.0):
    """Plot 3: 2x2 heatmap grid of transition matrices.

    Top row: hidden-mode transitions (differ between envs).
    Bottom row: blanket transitions (match between envs).

    Parameters
    ----------
    transition_matrices : dict with keys env_A_hidden, env_A_blanket, etc.
    output_path : str
    epsilon : float
    """
    fig, axes = plt.subplots(2, 2, figsize=(8, 7))

    titles = [
        ("Env A: Hidden Mode", "env_A_hidden"),
        ("Env B: Hidden Mode", "env_B_hidden"),
        ("Env A: Blanket", "env_A_blanket"),
        ("Env B: Blanket", "env_B_blanket"),
    ]

    for idx, (title, key) in enumerate(titles):
        row, col = divmod(idx, 2)
        ax = axes[row, col]
        mat = transition_matrices[key]
        ax.imshow(mat, vmin=0, vmax=1, cmap="Blues", aspect="equal")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xlabel("To state")
        ax.set_ylabel("From state")

        # Annotate cells
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{mat[i, j]:.3f}",
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="white" if mat[i, j] > 0.5 else "black",
                )

    fig.suptitle(
        f"Transition Matrices (ε={epsilon:.2f})",
        fontweight="bold",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_prediction_sweep(sweep_results, output_path):
    """Plot 4: Prediction NLL vs epsilon for all predictors.

    Left panel: NLL vs ε for all predictors × 2 envs.
    Right panel: NLL gap (first-order minus each predictor) vs ε, Env A only.

    Parameters
    ----------
    sweep_results : list of dicts, each with 'epsilon' and 'predictor' keys
    output_path : str
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    epsilons = [r["epsilon"] for r in sweep_results]

    pred_configs = [
        ("first_order", "First-Order", "#4C72B0"),
        ("gru", "GRU (pooled)", "#55A868"),
        ("gru_per_env", "GRU (per-env)", "#8DA0CB"),
        ("flip_gru", "Flip-GRU", "#E78AC3"),
        ("bayes", "Bayes Filter", "#FC8D62"),
        ("oracle", "Oracle", "#C44E52"),
    ]
    # Filter to available keys
    pred_configs = [
        (k, lbl, c) for k, lbl, c in pred_configs if k in sweep_results[0]["predictor"]
    ]

    env_styles = {"env_A": "-", "env_B": "--"}

    for pk, label, color in pred_configs:
        for env, style in env_styles.items():
            nlls = [r["predictor"][pk][env]["nll"] for r in sweep_results]
            env_label = "A" if env == "env_A" else "B"
            ax1.plot(
                epsilons,
                nlls,
                style,
                color=color,
                marker="o",
                markersize=4,
                label=f"{label} ({env_label})",
            )

    ax1.set_xlabel("ε (coupling strength)")
    ax1.set_ylabel("NLL (nats)")
    ax1.set_title("Prediction NLL vs Coupling")
    ax1.legend(fontsize=6, ncol=2, loc="lower left")
    ax1.grid(True, alpha=0.3)

    # Right panel: NLL gap relative to first-order, Env A only
    fo_nlls_a = [r["predictor"]["first_order"]["env_A"]["nll"] for r in sweep_results]
    for pk, label, color in pred_configs:
        if pk == "first_order":
            continue
        nlls = [r["predictor"][pk]["env_A"]["nll"] for r in sweep_results]
        gaps = [fo - pred for fo, pred in zip(fo_nlls_a, nlls)]
        ax2.plot(
            epsilons,
            gaps,
            "-o",
            color=color,
            markersize=4,
            label=label,
        )

    ax2.axhline(0, color="gray", linestyle=":", linewidth=1)
    ax2.set_xlabel("ε (coupling strength)")
    ax2.set_ylabel("NLL improvement over first-order (nats)")
    ax2.set_title("History/Oracle Advantage (Env A)")
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Prediction Sweep", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_classification_sweep(sweep_results, output_path):
    """Plot 5: Classification accuracy vs epsilon with bootstrap CI bands.

    Parameters
    ----------
    sweep_results : list of dicts, each with 'epsilon' and 'classifiers' keys
    output_path : str
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    epsilons = [r["epsilon"] for r in sweep_results]

    clf_names = ["feature_lr", "gru"]
    labels = ["Feature LR", "GRU"]
    colors = ["#4C72B0", "#DD8452"]

    for name, label, color in zip(clf_names, labels, colors):
        accs = [r["classifiers"][name]["accuracy"] for r in sweep_results]
        ci_lo = [r["classifiers"][name]["ci_95"][0] for r in sweep_results]
        ci_hi = [r["classifiers"][name]["ci_95"][1] for r in sweep_results]

        ax.plot(epsilons, accs, "-o", color=color, markersize=5, label=label)
        ax.fill_between(epsilons, ci_lo, ci_hi, color=color, alpha=0.2)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance (0.5)")
    ax.set_xlabel("ε (coupling strength)")
    ax.set_ylabel("Classification Accuracy")
    ax.set_title("Classification Sweep", fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_ylim(0.3, 1.0)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
