"""Visualization: prediction, identification, and transition matrix plots."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_prediction(pred_A, pred_B, output_path):
    """Plot 1: Grouped bars for cross-entropy and accuracy (Env A, Env B).

    Parameters
    ----------
    pred_A, pred_B : dict with keys 'nll', 'accuracy', 'sticky_baseline_acc'
    output_path : str
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Bayes-optimal values
    p = 0.9
    bayes_nll = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    bayes_acc = p

    # Cross-entropy
    envs = ["Env A", "Env B"]
    nlls = [pred_A["nll"], pred_B["nll"]]
    ax1.bar(envs, nlls, color=["#4C72B0", "#DD8452"], width=0.5)
    ax1.axhline(
        bayes_nll,
        color="red",
        linestyle="--",
        linewidth=1,
        label=f"Bayes-optimal ({bayes_nll:.3f} nats)",
    )
    ax1.set_ylabel("Cross-entropy (nats)")
    ax1.set_title("Predictor Cross-Entropy")
    ax1.legend(fontsize=8)

    # Accuracy
    accs = [pred_A["accuracy"], pred_B["accuracy"]]
    baseline = [pred_A["sticky_baseline_acc"], pred_B["sticky_baseline_acc"]]
    x = np.arange(2)
    w = 0.3
    ax2.bar(x - w / 2, accs, w, label="Predictor", color=["#4C72B0", "#DD8452"])
    ax2.bar(
        x + w / 2, baseline, w, label="Sticky baseline", color=["#A0CBE8", "#FFBE7D"]
    )
    ax2.axhline(
        bayes_acc,
        color="red",
        linestyle="--",
        linewidth=1,
        label=f"Bayes-optimal ({bayes_acc:.1f})",
    )
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Predictor Accuracy")
    ax2.set_xticks(x)
    ax2.set_xticklabels(envs)
    ax2.legend(fontsize=8)
    ax2.set_ylim(0, 1)

    fig.suptitle("Predictive Success: Both Environments", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_identification(classifier_results, output_path):
    """Plot 2: Classifier accuracy bars with bootstrap 95% CI error bars.

    Parameters
    ----------
    classifier_results : dict with 'feature_lr' and 'gru' sub-dicts
    output_path : str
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
        "Hidden-Structure Identification:\nClassifiers Cannot Distinguish Environments",
        fontweight="bold",
    )
    ax.legend()
    ax.set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_transitions(transition_matrices, output_path):
    """Plot 3: 2x2 heatmap grid of transition matrices.

    Top row: hidden-mode transitions (differ between envs).
    Bottom row: blanket transitions (match between envs).

    Parameters
    ----------
    transition_matrices : dict with keys env_A_hidden, env_A_blanket, etc.
    output_path : str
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
        "Transition Matrices: Hidden Structure Differs, Blanket Dynamics Match",
        fontweight="bold",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
