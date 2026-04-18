"""Run the Fisher information extension: sweep over epsilon x k grid."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from numpy.random import SeedSequence, default_rng

from src.envs import (
    P_B_STAY,
    P_S_STAY_A,
    P_S_STAY_B,
    generate_sequence,
    verify_observational_equivalence,
)
from src.data import generate_all_data
from src.predictor import (
    train_predictor,
    eval_predictor,
    train_gru_predictor,
    eval_gru_predictor,
    train_gru_predictor_single_env,
    train_oracle_predictor,
    eval_oracle_predictor,
    bayes_optimal_nll,
)
from src.classifier import run_classifiers
from src.fisher import compute_fisher_option_a, compute_fisher_option_b
from src.higher_order_stats import compute_higher_order_stats
from src.history_classifier import train_history_classifier
from src.fisher_plots import (
    plot_fisher_vs_epsilon,
    plot_fisher_vs_k,
    plot_classification_vs_epsilon,
    plot_nll_gains_vs_epsilon,
    plot_higher_order_separation,
)

EPSILONS = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10]
KS = [1, 2, 4, 8, 16]


def main():
    parser = argparse.ArgumentParser(
        description="Fisher information extension: epsilon x k sweep"
    )
    parser.add_argument("--seed", type=int, default=0, help="Root random seed")
    parser.add_argument(
        "--output-dir", type=str, default="results", help="Output directory"
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    root_ss = SeedSequence(args.seed)
    per_eps_ss, fisher_traj_ss, higher_order_ss, verify_ss = root_ss.spawn(4)

    results = {
        "seed": args.seed,
        "epsilons": EPSILONS,
        "ks": KS,
        "one_step_marginal_match": {},
        "higher_order": {},
        "per_epsilon": {},
    }

    eps_seeds = per_eps_ss.spawn(len(EPSILONS))
    fisher_seeds = fisher_traj_ss.spawn(len(EPSILONS))
    ho_seeds = higher_order_ss.spawn(len(EPSILONS))
    verify_seeds = verify_ss.spawn(len(EPSILONS))

    for ei, epsilon in enumerate(EPSILONS):
        eps_key = f"{epsilon:.2f}"
        print(f"\n{'=' * 60}")
        print(f"Epsilon = {epsilon:.2f}")
        print(f"{'=' * 60}")

        # --- 1. One-step marginal match ---
        print(f"  [{eps_key}] Verifying one-step marginal match...")
        equiv = verify_observational_equivalence(
            verify_seeds[ei], n_steps=200_000, epsilon=epsilon
        )
        results["one_step_marginal_match"][eps_key] = equiv["max_abs_diff"]
        print(f"    Max diff: {equiv['max_abs_diff']:.5f}")

        # --- 2. Generate shared data ---
        eps_ss = eps_seeds[ei]
        data_ss, pred_ss, seq_clf_ss, hist_clf_ss, bootstrap_ss = eps_ss.spawn(5)
        data = generate_all_data(data_ss, T=200, epsilon=epsilon)

        # --- 3. V2 predictors ---
        print(f"  [{eps_key}] Training predictors...")
        fo_ss, gru_ss, oracle_ss, gru_a_ss, gru_b_ss = pred_ss.spawn(5)

        fo_model = train_predictor(data, fo_ss)
        fo_A = eval_predictor(fo_model, data["test_A"])
        fo_B = eval_predictor(fo_model, data["test_B"])

        gru_model = train_gru_predictor(data, gru_ss)
        gru_A = eval_gru_predictor(gru_model, data["test_A"])
        gru_B = eval_gru_predictor(gru_model, data["test_B"])

        gru_a_model = train_gru_predictor_single_env(data["train_A"], gru_a_ss)
        gru_b_model = train_gru_predictor_single_env(data["train_B"], gru_b_ss)
        gru_env_A = eval_gru_predictor(gru_a_model, data["test_A"])
        gru_env_B = eval_gru_predictor(gru_b_model, data["test_B"])

        oracle_model = train_oracle_predictor(data, oracle_ss)
        oracle_A = eval_oracle_predictor(oracle_model, data["test_A"])
        oracle_B = eval_oracle_predictor(oracle_model, data["test_B"])

        bayes_A = bayes_optimal_nll(data["test_A"], P_S_STAY_A, epsilon)
        bayes_B = bayes_optimal_nll(data["test_B"], P_S_STAY_B, epsilon)

        print(
            f"    FO: {fo_A['nll']:.4f}/{fo_B['nll']:.4f}  "
            f"GRU: {gru_A['nll']:.4f}/{gru_B['nll']:.4f}  "
            f"Oracle: {oracle_A['nll']:.4f}/{oracle_B['nll']:.4f}"
        )

        # --- 4. V2 sequence classifiers ---
        print(f"  [{eps_key}] Training sequence classifiers...")
        clf_ss_lr, clf_ss_bootstrap = seq_clf_ss.spawn(2)
        clf_results = run_classifiers(data, clf_ss_lr, clf_ss_bootstrap)
        for name in ["feature_lr", "gru"]:
            r = clf_results[name]
            print(
                f"    {name}: acc={r['accuracy']:.4f} "
                f"CI=[{r['ci_95'][0]:.4f}, {r['ci_95'][1]:.4f}]"
            )

        # --- 5. History-window classifiers ---
        print(f"  [{eps_key}] Training history classifiers...")
        hist_clf_seeds = hist_clf_ss.spawn(len(KS))
        bootstrap_rng = default_rng(bootstrap_ss)
        history_clf_results = {}
        for ki, k in enumerate(KS):
            hc = train_history_classifier(data, k, hist_clf_seeds[ki], bootstrap_rng)
            history_clf_results[str(k)] = {
                "acc": hc["accuracy"],
                "ci95": hc["ci_95"],
                "train_accuracy": hc["train_accuracy"],
            }
            print(
                f"    k={k}: acc={hc['accuracy']:.4f} "
                f"CI=[{hc['ci_95'][0]:.4f}, {hc['ci_95'][1]:.4f}]"
            )

        # --- 6. Fisher Option A ---
        print(f"  [{eps_key}] Computing Fisher Option A...")
        f_ss_a, f_ss_b = fisher_seeds[ei].spawn(2)
        b_a, _ = generate_sequence(
            100_000, P_B_STAY, P_S_STAY_A, f_ss_a, epsilon=epsilon
        )
        b_b, _ = generate_sequence(
            100_000, P_B_STAY, P_S_STAY_B, f_ss_b, epsilon=epsilon
        )

        fisher_a_results = {}
        fisher_b_results = {}
        for k in KS:
            fa = compute_fisher_option_a(b_a, k, P_S_STAY_A, epsilon)
            fb = compute_fisher_option_a(b_b, k, P_S_STAY_B, epsilon)
            fisher_a_results[str(k)] = fa
            fisher_b_results[str(k)] = fb
            print(f"    k={k}: Fisher_A={fa:.6f}, Fisher_B={fb:.6f}")

        # --- 7. Fisher Option B ---
        print(f"  [{eps_key}] Computing Fisher Option B...")
        fisher_b_pred_a = compute_fisher_option_b([b_a])
        fisher_b_pred_b = compute_fisher_option_b([b_b])
        print(f"    Env A eigenvalues: {fisher_b_pred_a['eigenvalues']}")
        print(f"    Env B eigenvalues: {fisher_b_pred_b['eigenvalues']}")

        # --- 8. Higher-order stats ---
        print(f"  [{eps_key}] Computing higher-order stats...")
        ho_stats = compute_higher_order_stats(epsilon, ho_seeds[ei])
        # Strip raw run-lengths for JSON (too large), keep summary stats
        ho_summary = {
            k: v
            for k, v in ho_stats.items()
            if k not in ("run_lengths_A", "run_lengths_B")
        }
        results["higher_order"][eps_key] = ho_summary
        print(
            f"    Two-step L_inf diff: " f"{ho_stats['P_b_tplus2_given_bt_Linf']:.5f}"
        )

        # Store run-lengths for plotting (only for eps=0.10)
        if epsilon == 0.10:
            results["higher_order"][eps_key]["run_lengths_A"] = ho_stats[
                "run_lengths_A"
            ]
            results["higher_order"][eps_key]["run_lengths_B"] = ho_stats[
                "run_lengths_B"
            ]

        # --- Assemble per-epsilon results ---
        results["per_epsilon"][eps_key] = {
            "nll_first_order": fo_A["nll"],
            "nll_gru_pooled": gru_A["nll"],
            "nll_gru_per_env": {"A": gru_env_A["nll"], "B": gru_env_B["nll"]},
            "nll_bayes": {"A": bayes_A["nll"], "B": bayes_B["nll"]},
            "nll_oracle": {"A": oracle_A["nll"], "B": oracle_B["nll"]},
            "seq_classifier": {
                "feature_lr": {
                    "acc": clf_results["feature_lr"]["accuracy"],
                    "ci95": clf_results["feature_lr"]["ci_95"],
                },
                "gru": {
                    "acc": clf_results["gru"]["accuracy"],
                    "ci95": clf_results["gru"]["ci_95"],
                },
            },
            "history_classifier": history_clf_results,
            "fisher_A": {
                "env_alpha_Ibar": fisher_a_results,
                "predictor_theta": fisher_b_pred_a,
            },
            "fisher_B": {
                "env_alpha_Ibar": fisher_b_results,
                "predictor_theta": fisher_b_pred_b,
            },
        }

    # --- Save JSON ---
    json_path = os.path.join(args.output_dir, "fisher_sweep.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {json_path}")

    # --- Generate plots ---
    print("Generating plots...")
    plot_fisher_vs_epsilon(
        results, os.path.join(args.output_dir, "fig_fisher_vs_epsilon.png")
    )
    plot_fisher_vs_k(results, os.path.join(args.output_dir, "fig_fisher_vs_k.png"))
    plot_classification_vs_epsilon(
        results,
        os.path.join(args.output_dir, "fig_classification_vs_epsilon.png"),
    )
    plot_nll_gains_vs_epsilon(
        results, os.path.join(args.output_dir, "fig_nll_gains_vs_epsilon.png")
    )
    plot_higher_order_separation(
        results,
        os.path.join(args.output_dir, "fig_higher_order_separation.png"),
    )
    print(f"Saved plots to {args.output_dir}")

    print("\nDone!")


if __name__ == "__main__":
    main()
