"""Run the full experiment: epsilon sweep over coupled environments."""

import argparse
import json
import os
import sys

# Allow running as `python scripts/run_experiment.py`
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from numpy.random import SeedSequence

from src.envs import P_S_STAY_A, P_S_STAY_B, verify_observational_equivalence
from src.data import generate_all_data
from src.predictor import (
    train_predictor,
    eval_predictor,
    train_gru_predictor,
    eval_gru_predictor,
    train_gru_predictor_single_env,
    train_flip_gru_predictor,
    eval_flip_gru_predictor,
    train_oracle_predictor,
    eval_oracle_predictor,
    bayes_optimal_nll,
)
from src.classifier import run_classifiers
from src.diagnostics import estimate_all_transitions
from src.plots import (
    plot_prediction,
    plot_identification,
    plot_transitions,
    plot_prediction_sweep,
    plot_classification_sweep,
)


def run_single_epsilon(epsilon, eps_ss, output_dir, seq_length=200):
    """Run the full experiment for a single epsilon value.

    Parameters
    ----------
    epsilon : float
    eps_ss : SeedSequence
    output_dir : str
    seq_length : int
        Number of transitions per sequence.

    Returns
    -------
    dict with all metrics for this epsilon
    """
    os.makedirs(output_dir, exist_ok=True)

    data_ss, predictor_ss, classifier_ss, verify_ss, bootstrap_ss = eps_ss.spawn(5)
    fo_ss, gru_ss, oracle_ss, gru_a_ss, gru_b_ss, flip_gru_ss = predictor_ss.spawn(6)

    # 1. Verify observational equivalence
    print(f"  [ε={epsilon:.2f}] Verifying observational equivalence...")
    equiv = verify_observational_equivalence(verify_ss, epsilon=epsilon)
    print(f"    Max blanket matrix diff: {equiv['max_abs_diff']:.5f}")

    # 2. Generate data
    print(f"  [ε={epsilon:.2f}] Generating data...")
    data = generate_all_data(data_ss, T=seq_length, epsilon=epsilon)

    # 3. Train & eval first-order predictor
    print(f"  [ε={epsilon:.2f}] Training first-order predictor...")
    fo_model = train_predictor(data, fo_ss)
    fo_A = eval_predictor(fo_model, data["test_A"])
    fo_B = eval_predictor(fo_model, data["test_B"])
    print(f"    First-order — A NLL: {fo_A['nll']:.4f}, B NLL: {fo_B['nll']:.4f}")

    # 4. Train & eval pooled GRU predictor
    print(f"  [ε={epsilon:.2f}] Training GRU predictor (pooled)...")
    gru_model = train_gru_predictor(data, gru_ss)
    gru_A = eval_gru_predictor(gru_model, data["test_A"])
    gru_B = eval_gru_predictor(gru_model, data["test_B"])
    print(f"    GRU (pooled) — A NLL: {gru_A['nll']:.4f}, B NLL: {gru_B['nll']:.4f}")

    # 5. Train & eval per-environment GRU predictors
    print(f"  [ε={epsilon:.2f}] Training per-env GRU predictors...")
    gru_model_a = train_gru_predictor_single_env(data["train_A"], gru_a_ss)
    gru_model_b = train_gru_predictor_single_env(data["train_B"], gru_b_ss)
    gru_env_A = eval_gru_predictor(gru_model_a, data["test_A"])
    gru_env_B = eval_gru_predictor(gru_model_b, data["test_B"])
    print(
        f"    GRU (per-env) — A NLL: {gru_env_A['nll']:.4f}, "
        f"B NLL: {gru_env_B['nll']:.4f}"
    )

    # 6. Train & eval flip-indicator GRU predictor
    print(f"  [ε={epsilon:.2f}] Training flip-indicator GRU predictor...")
    flip_gru_model = train_flip_gru_predictor(data, flip_gru_ss)
    flip_gru_A = eval_flip_gru_predictor(flip_gru_model, data["test_A"])
    flip_gru_B = eval_flip_gru_predictor(flip_gru_model, data["test_B"])
    print(
        f"    Flip-GRU — A NLL: {flip_gru_A['nll']:.4f}, "
        f"B NLL: {flip_gru_B['nll']:.4f}"
    )

    # 7. Train & eval oracle predictor
    print(f"  [ε={epsilon:.2f}] Training oracle predictor...")
    oracle_model = train_oracle_predictor(data, oracle_ss)
    oracle_A = eval_oracle_predictor(oracle_model, data["test_A"])
    oracle_B = eval_oracle_predictor(oracle_model, data["test_B"])
    print(f"    Oracle — A NLL: {oracle_A['nll']:.4f}, B NLL: {oracle_B['nll']:.4f}")

    # 8. Bayes-optimal filter (analytic)
    print(f"  [ε={epsilon:.2f}] Computing Bayes-optimal filter...")
    bayes_A = bayes_optimal_nll(data["test_A"], P_S_STAY_A, epsilon)
    bayes_B = bayes_optimal_nll(data["test_B"], P_S_STAY_B, epsilon)
    print(
        f"    Bayes filter — A NLL: {bayes_A['nll']:.4f}, "
        f"B NLL: {bayes_B['nll']:.4f}"
    )

    # 9. Train & eval classifiers
    print(f"  [ε={epsilon:.2f}] Training classifiers...")
    clf_results = run_classifiers(data, classifier_ss, bootstrap_ss)
    for name in ["feature_lr", "gru"]:
        r = clf_results[name]
        print(
            f"    {name} — Acc: {r['accuracy']:.4f}, "
            f"CI: [{r['ci_95'][0]:.4f}, {r['ci_95'][1]:.4f}]"
        )

    # 10. Estimate transition matrices
    trans = estimate_all_transitions(data)

    # 11. Build predictor results dict
    predictor_results = {
        "first_order": {"env_A": fo_A, "env_B": fo_B},
        "gru": {"env_A": gru_A, "env_B": gru_B},
        "gru_per_env": {"env_A": gru_env_A, "env_B": gru_env_B},
        "flip_gru": {"env_A": flip_gru_A, "env_B": flip_gru_B},
        "oracle": {"env_A": oracle_A, "env_B": oracle_B},
        "bayes": {"env_A": bayes_A, "env_B": bayes_B},
    }

    # 12. Save per-epsilon metrics
    metrics = {
        "epsilon": epsilon,
        "observational_equivalence": equiv,
        "predictor": predictor_results,
        "classifiers": clf_results,
        "transition_matrices": {k: v.tolist() for k, v in trans.items()},
    }
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # 13. Generate per-epsilon plots
    plot_prediction(
        predictor_results,
        os.path.join(output_dir, "fig1_prediction.png"),
        epsilon=epsilon,
    )
    plot_identification(
        clf_results,
        os.path.join(output_dir, "fig2_identification.png"),
        epsilon=epsilon,
    )
    plot_transitions(
        trans,
        os.path.join(output_dir, "fig3_transitions.png"),
        epsilon=epsilon,
    )

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Predictive Success vs Hidden-Structure Recovery (v2 — coupled)"
    )
    parser.add_argument("--seed", type=int, default=0, help="Root random seed")
    parser.add_argument(
        "--output-dir", type=str, default="outputs", help="Output directory"
    )
    parser.add_argument(
        "--epsilon-values",
        type=str,
        default="0.00,0.02,0.04,0.06,0.08,0.10",
        help="Comma-separated epsilon values to sweep",
    )
    parser.add_argument(
        "--seq-length",
        type=int,
        default=200,
        help="Number of transitions per sequence (default 200)",
    )
    args = parser.parse_args()

    epsilons = [float(e.strip()) for e in args.epsilon_values.split(",")]
    os.makedirs(args.output_dir, exist_ok=True)

    root_ss = SeedSequence(args.seed)
    eps_seeds = root_ss.spawn(len(epsilons))

    sweep_results = []

    for epsilon, eps_ss in zip(epsilons, eps_seeds):
        print(f"\n{'='*60}")
        print(f"Running epsilon = {epsilon:.2f}")
        print(f"{'='*60}")

        eps_dir = os.path.join(args.output_dir, f"eps_{epsilon:.2f}")
        metrics = run_single_epsilon(
            epsilon, eps_ss, eps_dir, seq_length=args.seq_length
        )
        sweep_results.append(metrics)

    # Save sweep-level metrics
    sweep_path = os.path.join(args.output_dir, "sweep_metrics.json")
    with open(sweep_path, "w") as f:
        json.dump(sweep_results, f, indent=2)
    print(f"\nSaved sweep metrics to {sweep_path}")

    # Generate sweep plots
    print("Generating sweep plots...")
    plot_prediction_sweep(
        sweep_results, os.path.join(args.output_dir, "fig4_prediction_sweep.png")
    )
    plot_classification_sweep(
        sweep_results, os.path.join(args.output_dir, "fig5_classification_sweep.png")
    )
    print(f"Saved sweep plots to {args.output_dir}")

    print("\nDone!")


if __name__ == "__main__":
    main()
