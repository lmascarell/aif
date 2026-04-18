"""Standalone one-step marginal matching check across all epsilon values."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse

from numpy.random import SeedSequence

from src.envs import verify_observational_equivalence


def main():
    parser = argparse.ArgumentParser(description="Verify one-step blanket matching")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    epsilons = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10]
    root_ss = SeedSequence(args.seed)
    seeds = root_ss.spawn(len(epsilons))

    print("One-step marginal matching verification")
    print("=" * 50)
    all_pass = True
    for eps, ss in zip(epsilons, seeds):
        result = verify_observational_equivalence(ss, n_steps=200_000, epsilon=eps)
        passed = result["max_abs_diff"] < 0.005
        status = "PASS" if passed else "FAIL"
        print(f"  eps={eps:.2f}: max_diff={result['max_abs_diff']:.5f} [{status}]")
        if not passed:
            all_pass = False

    print("=" * 50)
    print(f"Overall: {'PASS' if all_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
