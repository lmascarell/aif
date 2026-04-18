"""Visualization for Fisher information extension."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_fisher_vs_epsilon(results, output_path):
    """Fisher I_bar(k) vs epsilon, one line per k, log y-axis."""
    fig, ax = plt.subplots(figsize=(8, 5))

    epsilons = results["epsilons"]
    ks = results["ks"]
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(ks)))

    for ki, k in enumerate(ks):
        fisher_a = []
        fisher_b = []
        for eps in epsilons:
            eps_key = f"{eps:.2f}"
            fa = results["per_epsilon"][eps_key]["fisher_A"]["env_alpha_Ibar"][str(k)]
            fb = results["per_epsilon"][eps_key]["fisher_B"]["env_alpha_Ibar"][str(k)]
            fisher_a.append(fa)
            fisher_b.append(fb)

        ax.plot(
            epsilons,
            fisher_a,
            "-o",
            color=colors[ki],
            markersize=4,
            label=f"k={k} (A)",
        )
        ax.plot(
            epsilons,
            fisher_b,
            "--s",
            color=colors[ki],
            markersize=4,
            label=f"k={k} (B)",
            alpha=0.7,
        )

    ax.set_xlabel("ε (coupling strength)")
    ax.set_ylabel("Fisher Information (log scale)")
    ax.set_title("Blanket Fisher vs Coupling Strength", fontweight="bold")
    ax.set_yscale("log")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_fisher_vs_k(results, output_path):
    """Fisher I_bar(k) vs k, one line per epsilon."""
    fig, ax = plt.subplots(figsize=(8, 5))

    epsilons = results["epsilons"]
    ks = results["ks"]
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(epsilons)))

    for ei, eps in enumerate(epsilons):
        eps_key = f"{eps:.2f}"
        fisher_vals = [
            results["per_epsilon"][eps_key]["fisher_A"]["env_alpha_Ibar"][str(k)]
            for k in ks
        ]
        ax.plot(
            ks,
            fisher_vals,
            "-o",
            color=colors[ei],
            markersize=5,
            label=f"ε={eps:.2f}",
        )

    ax.set_xlabel("k (history window length)")
    ax.set_ylabel("Fisher Information")
    ax.set_title("Fisher vs History Window (Env A)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_classification_vs_epsilon(results, output_path):
    """History-window classifier accuracy vs epsilon, one line per k."""
    fig, ax = plt.subplots(figsize=(8, 5))

    epsilons = results["epsilons"]
    ks = results["ks"]
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(ks)))

    for ki, k in enumerate(ks):
        accs = []
        ci_lo_vals = []
        ci_hi_vals = []
        for eps in epsilons:
            eps_key = f"{eps:.2f}"
            hc = results["per_epsilon"][eps_key]["history_classifier"][str(k)]
            accs.append(hc["acc"])
            ci_lo_vals.append(hc["ci95"][0])
            ci_hi_vals.append(hc["ci95"][1])

        ax.plot(
            epsilons,
            accs,
            "-o",
            color=colors[ki],
            markersize=5,
            label=f"k={k}",
        )
        ax.fill_between(
            epsilons,
            ci_lo_vals,
            ci_hi_vals,
            color=colors[ki],
            alpha=0.15,
        )

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance")
    ax.set_xlabel("ε (coupling strength)")
    ax.set_ylabel("Classification Accuracy")
    ax.set_title("History-Window Classifier Accuracy", fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_ylim(0.3, 1.0)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_nll_gains_vs_epsilon(results, output_path):
    """NLL gaps between predictor tiers vs epsilon."""
    fig, ax = plt.subplots(figsize=(8, 5))

    epsilons = results["epsilons"]

    fo_nlls = []
    gru_nlls = []
    bayes_nlls = []
    oracle_nlls = []

    for eps in epsilons:
        eps_key = f"{eps:.2f}"
        pe = results["per_epsilon"][eps_key]
        fo_nlls.append(pe["nll_first_order"])
        gru_nlls.append(pe["nll_gru_pooled"])
        bayes_nlls.append(pe["nll_bayes"]["A"])
        oracle_nlls.append(pe["nll_oracle"]["A"])

    gap_fo_gru = [f - g for f, g in zip(fo_nlls, gru_nlls)]
    gap_gru_bayes = [g - b for g, b in zip(gru_nlls, bayes_nlls)]
    gap_bayes_oracle = [b - o for b, o in zip(bayes_nlls, oracle_nlls)]

    ax.plot(epsilons, gap_fo_gru, "-o", color="#4C72B0", label="FO − GRU")
    ax.plot(epsilons, gap_gru_bayes, "-s", color="#55A868", label="GRU − Bayes")
    ax.plot(
        epsilons,
        gap_bayes_oracle,
        "-^",
        color="#C44E52",
        label="Bayes − Oracle",
    )
    ax.axhline(0, color="gray", linestyle=":", linewidth=1)

    ax.set_xlabel("ε (coupling strength)")
    ax.set_ylabel("NLL Gap (nats)")
    ax.set_title("NLL Gains Between Predictor Tiers (Env A)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_higher_order_separation(results, output_path):
    """Autocorrelation + run-length histograms at eps=0.10."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ho = results["higher_order"]["0.10"]
    autocorr_a = ho["autocorr_env_A"]
    autocorr_b = ho["autocorr_env_B"]
    lags = np.arange(1, len(autocorr_a) + 1)

    # Left: autocorrelation
    ax1.plot(lags, autocorr_a, "-o", color="#4C72B0", markersize=4, label="Env A")
    ax1.plot(lags, autocorr_b, "-s", color="#C44E52", markersize=4, label="Env B")
    ax1.set_xlabel("Lag τ")
    ax1.set_ylabel("Corr(b_t, b_{t+τ})")
    ax1.set_title("Autocorrelation at ε=0.10")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Right: run-length histograms
    runs_a = ho["run_lengths_A"]
    runs_b = ho["run_lengths_B"]
    max_len = int(min(max(max(runs_a), max(runs_b)), 50))
    bins = np.arange(0.5, max_len + 1.5, 1)

    ax2.hist(
        runs_a,
        bins=bins,
        density=True,
        alpha=0.6,
        color="#4C72B0",
        label="Env A",
    )
    ax2.hist(
        runs_b,
        bins=bins,
        density=True,
        alpha=0.6,
        color="#C44E52",
        label="Env B",
    )
    ax2.set_xlabel("Run Length")
    ax2.set_ylabel("Density")
    ax2.set_title("Run-Length Distribution at ε=0.10")
    ax2.legend()
    ax2.set_xlim(0, max_len + 1)

    fig.suptitle("Higher-Order Separation", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
