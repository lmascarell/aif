"""Compute predictor-parameter blanket Fisher I_B(theta) for window-k linear models.

For each (epsilon, k), trains a Linear(k, 1) predictor on pooled A+B data,
then computes the empirical Fisher matrix separately on Env A and Env B test data.
This measures how sensitively the predictor's blanket predictions change as
its parameters vary — the object defined as blanket Fisher in the paper.

Supports multiple seeds for error bars.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn.functional as F
from numpy.random import SeedSequence

from src.data import generate_all_data
from src.fisher import train_window_k_predictor, compute_fisher_window_k, _extract_windows

EPSILONS = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10]
KS = [1, 2, 4, 8, 16]


def compute_nll(model, test_sequences, k):
    """Compute test NLL for a window-k predictor."""
    windows, targets = _extract_windows(test_sequences, k)
    x_t = torch.from_numpy(windows)
    y_t = torch.from_numpy(targets)
    model.eval()
    with torch.no_grad():
        logits = model(x_t).squeeze(1)
        nll = F.binary_cross_entropy_with_logits(logits, y_t, reduction="mean")
    return float(nll)


def compute_env_frob_rel(model, test_A, test_B, k):
    """Compute relative Frobenius distance between per-env Fisher matrices."""
    model.eval()
    with torch.no_grad():
        # Env A matrix
        wa, ya = _extract_windows(test_A, k)
        xa = torch.from_numpy(wa)
        ya_t = torch.from_numpy(ya)
        logits_a = model(xa).squeeze(1)
        res_a = ya_t - torch.sigmoid(torch.clamp(logits_a, -20, 20))
        xa_aug = torch.cat([xa, torch.ones(len(xa), 1)], dim=1)
        sc_a = xa_aug * res_a.unsqueeze(1)
        mat_a = (sc_a.T @ sc_a).numpy() / len(xa)

        # Env B matrix
        wb, yb = _extract_windows(test_B, k)
        xb = torch.from_numpy(wb)
        yb_t = torch.from_numpy(yb)
        logits_b = model(xb).squeeze(1)
        res_b = yb_t - torch.sigmoid(torch.clamp(logits_b, -20, 20))
        xb_aug = torch.cat([xb, torch.ones(len(xb), 1)], dim=1)
        sc_b = xb_aug * res_b.unsqueeze(1)
        mat_b = (sc_b.T @ sc_b).numpy() / len(xb)

    frob_diff = float(np.linalg.norm(mat_a - mat_b, "fro"))
    norm_a = float(np.linalg.norm(mat_a, "fro"))
    norm_b = float(np.linalg.norm(mat_b, "fro"))
    frob_rel = frob_diff / ((norm_a + norm_b) / 2) if (norm_a + norm_b) > 0 else 0.0
    return frob_rel, frob_diff


def run_single_seed(seed, verbose=True):
    """Run the full ε×k sweep for a single seed. Returns per-(ε,k) results."""
    root_ss = SeedSequence(seed)
    data_ss, model_ss = root_ss.spawn(2)
    data_seeds = data_ss.spawn(len(EPSILONS))
    model_seeds = model_ss.spawn(len(EPSILONS))

    seed_results = {}

    for ei, epsilon in enumerate(EPSILONS):
        eps_key = f"{epsilon:.2f}"
        if verbose:
            print(f"  ε={epsilon:.2f}: ", end="", flush=True)

        data = generate_all_data(
            data_seeds[ei], T=200, n_train=1200, n_test=1000, epsilon=epsilon
        )

        per_k = {}
        k_seeds = model_seeds[ei].spawn(len(KS))

        for ki, k in enumerate(KS):
            seed_val = int(k_seeds[ki].generate_state(1)[0]) % (2**31)

            pooled_train = data["train_A"] + data["train_B"]
            model = train_window_k_predictor(pooled_train, k, seed_val)

            fisher_a = compute_fisher_window_k(model, data["test_A"], k)
            fisher_b = compute_fisher_window_k(model, data["test_B"], k)

            frob_rel, frob_diff = compute_env_frob_rel(
                model, data["test_A"], data["test_B"], k
            )

            nll_a = compute_nll(model, data["test_A"], k)
            nll_b = compute_nll(model, data["test_B"], k)

            per_k[str(k)] = {
                "env_A": fisher_a,
                "env_B": fisher_b,
                "env_difference_frob": frob_diff,
                "env_difference_relative": frob_rel,
                "nll_A": nll_a,
                "nll_B": nll_b,
            }

            if verbose:
                print(f"k={k}:{frob_rel:.3f}(nll={nll_a:.3f}) ", end="", flush=True)

        if verbose:
            print()
        seed_results[eps_key] = per_k

    return seed_results


def main():
    parser = argparse.ArgumentParser(
        description="Predictor-parameter blanket Fisher sweep"
    )
    parser.add_argument("--n-seeds", type=int, default=5, help="Number of seeds")
    parser.add_argument(
        "--output-dir", type=str, default="results", help="Output directory"
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    seeds = list(range(args.n_seeds))

    # Collect per-seed results
    all_seed_results = []
    for seed in seeds:
        print(f"\n{'=' * 60}")
        print(f"Seed {seed}/{args.n_seeds - 1}")
        print(f"{'=' * 60}")
        seed_results = run_single_seed(seed)
        all_seed_results.append(seed_results)

    # Aggregate: mean and SEM across seeds
    results = {
        "seeds": seeds,
        "epsilons": EPSILONS,
        "ks": KS,
        "per_epsilon": {},
    }

    for ei, epsilon in enumerate(EPSILONS):
        eps_key = f"{epsilon:.2f}"
        per_k = {}
        for ki, k in enumerate(KS):
            # Collect per-seed values
            rel_vals = [
                sr[eps_key][str(k)]["env_difference_relative"]
                for sr in all_seed_results
            ]
            frob_vals = [
                sr[eps_key][str(k)]["env_difference_frob"]
                for sr in all_seed_results
            ]
            trace_a_vals = [
                sr[eps_key][str(k)]["env_A"]["trace"]
                for sr in all_seed_results
            ]
            trace_b_vals = [
                sr[eps_key][str(k)]["env_B"]["trace"]
                for sr in all_seed_results
            ]
            nll_a_vals = [
                sr[eps_key][str(k)]["nll_A"]
                for sr in all_seed_results
            ]
            nll_b_vals = [
                sr[eps_key][str(k)]["nll_B"]
                for sr in all_seed_results
            ]

            n_seeds = len(rel_vals)
            per_k[str(k)] = {
                "env_diff_rel_mean": float(np.mean(rel_vals)),
                "env_diff_rel_sem": float(np.std(rel_vals, ddof=1) / np.sqrt(n_seeds)),
                "env_diff_rel_per_seed": rel_vals,
                "env_diff_frob_mean": float(np.mean(frob_vals)),
                "env_A_trace_mean": float(np.mean(trace_a_vals)),
                "env_B_trace_mean": float(np.mean(trace_b_vals)),
                "nll_A_mean": float(np.mean(nll_a_vals)),
                "nll_A_sem": float(np.std(nll_a_vals, ddof=1) / np.sqrt(n_seeds)),
                "nll_B_mean": float(np.mean(nll_b_vals)),
                "nll_B_sem": float(np.std(nll_b_vals, ddof=1) / np.sqrt(n_seeds)),
                # Keep first seed's full data for reference
                "env_A": all_seed_results[0][eps_key][str(k)]["env_A"],
                "env_B": all_seed_results[0][eps_key][str(k)]["env_B"],
                # Backwards compat
                "env_difference_relative": float(np.mean(rel_vals)),
                "env_difference_frob": float(np.mean(frob_vals)),
            }

        results["per_epsilon"][eps_key] = per_k

    # Save
    output_path = os.path.join(args.output_dir, "blanket_fisher.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Print summary
    print(f"\n{'=' * 60}")
    print("Summary: env_diff_rel mean ± SEM")
    print(f"{'=' * 60}")
    print(f"{'ε':>6s}", "".join(f"  k={k:<4d}" for k in KS))
    for eps in EPSILONS:
        ek = f"{eps:.2f}"
        vals = [
            f"  {results['per_epsilon'][ek][str(k)]['env_diff_rel_mean']:.3f}"
            f"±{results['per_epsilon'][ek][str(k)]['env_diff_rel_sem']:.3f}"
            for k in KS
        ]
        print(f"{eps:6.2f}", "".join(vals))

    print(f"\n{'=' * 60}")
    print("Summary: NLL (Env A) mean ± SEM")
    print(f"{'=' * 60}")
    print(f"{'ε':>6s}", "".join(f"  k={k:<4d}" for k in KS))
    for eps in EPSILONS:
        ek = f"{eps:.2f}"
        vals = [
            f"  {results['per_epsilon'][ek][str(k)]['nll_A_mean']:.4f}"
            f"±{results['per_epsilon'][ek][str(k)]['nll_A_sem']:.4f}"
            for k in KS
        ]
        print(f"{eps:6.2f}", "".join(vals))


if __name__ == "__main__":
    main()
