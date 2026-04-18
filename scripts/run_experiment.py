"""Run the full experiment: verify equivalence, generate data, train, evaluate, plot."""

import argparse
import json
import os
import sys

# Allow running as `python scripts/run_experiment.py`
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from numpy.random import SeedSequence

from src.envs import verify_observational_equivalence
from src.data import generate_all_data
from src.predictor import train_predictor, eval_predictor
from src.classifier import run_classifiers
from src.diagnostics import estimate_all_transitions
from src.plots import plot_prediction, plot_identification, plot_transitions


def main():
    parser = argparse.ArgumentParser(
        description="Predictive Success vs Hidden-Structure Recovery"
    )
    parser.add_argument("--seed", type=int, default=0, help="Root random seed")
    parser.add_argument(
        "--output-dir", type=str, default="outputs", help="Output directory"
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    root_ss = SeedSequence(args.seed)
    data_ss, predictor_ss, classifier_ss, verify_ss, bootstrap_ss = root_ss.spawn(5)

    # 1. Verify observational equivalence
    print("Step 1: Verifying observational equivalence...")
    equiv = verify_observational_equivalence(verify_ss)
    print(f"  Max blanket matrix diff: {equiv['max_abs_diff']:.5f}")

    # 2. Generate data
    print("Step 2: Generating data...")
    data = generate_all_data(data_ss)
    print(f"  Train: {len(data['train_A'])} A + {len(data['train_B'])} B sequences")
    print(f"  Test:  {len(data['test_A'])} A + {len(data['test_B'])} B sequences")

    # 3. Train & eval predictor
    print("Step 3: Training predictor...")
    model = train_predictor(data, predictor_ss)
    pred_A = eval_predictor(model, data["test_A"])
    pred_B = eval_predictor(model, data["test_B"])
    print(f"  Env A — NLL: {pred_A['nll']:.4f}, Acc: {pred_A['accuracy']:.4f}")
    print(f"  Env B — NLL: {pred_B['nll']:.4f}, Acc: {pred_B['accuracy']:.4f}")

    # 4. Train & eval classifiers
    print("Step 4: Training classifiers...")
    clf_results = run_classifiers(data, classifier_ss, bootstrap_ss)
    for name in ["feature_lr", "gru"]:
        r = clf_results[name]
        print(
            f"  {name} — Acc: {r['accuracy']:.4f}, AUC: {r['auc']:.4f}, "
            f"CI: [{r['ci_95'][0]:.4f}, {r['ci_95'][1]:.4f}], "
            f"Train Acc: {r['train_accuracy']:.4f}"
        )

    # 5. Estimate transition matrices
    print("Step 5: Estimating transition matrices...")
    trans = estimate_all_transitions(data)

    # 6. Save metrics
    metrics = {
        "seed": args.seed,
        "observational_equivalence": equiv,
        "predictor": {"env_A": pred_A, "env_B": pred_B},
        "classifiers": clf_results,
        "transition_matrices": {k: v.tolist() for k, v in trans.items()},
    }
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved {metrics_path}")

    # 7. Generate plots
    print("Step 6: Generating plots...")
    plot_prediction(
        pred_A, pred_B, os.path.join(args.output_dir, "fig1_prediction.png")
    )
    plot_identification(
        clf_results, os.path.join(args.output_dir, "fig2_identification.png")
    )
    plot_transitions(trans, os.path.join(args.output_dir, "fig3_transitions.png"))
    print("  Saved all plots to", args.output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
