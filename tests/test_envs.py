"""Tests for the hidden-environment Markov chain generators."""

import numpy as np
from numpy.random import SeedSequence

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.envs import (
    P_B_STAY,
    P_S_STAY_A,
    P_S_STAY_B,
    generate_sequence,
    verify_observational_equivalence,
    estimate_conditional_flip_probs,
)


def _p_stay(chain):
    """Fraction of transitions where the value stays the same."""
    chain = np.asarray(chain)
    return (chain[:-1] == chain[1:]).mean()


class TestEnvA:
    def test_hidden_mode_stickiness(self):
        """Env A: P(s stays) should be ~0.9 over 50k steps."""
        ss = SeedSequence(42)
        _, s = generate_sequence(50_000, P_B_STAY, P_S_STAY_A, ss)
        p = _p_stay(s)
        assert abs(p - 0.9) < 0.01, f"Env A hidden P(stay)={p:.4f}, expected ~0.9"


class TestEnvB:
    def test_hidden_mode_volatility(self):
        """Env B: P(s stays) should be ~0.1 over 50k steps."""
        ss = SeedSequence(43)
        _, s = generate_sequence(50_000, P_B_STAY, P_S_STAY_B, ss)
        p = _p_stay(s)
        assert abs(p - 0.1) < 0.01, f"Env B hidden P(stay)={p:.4f}, expected ~0.1"


class TestBlanketDynamics:
    def test_blanket_dynamics_match_spec(self):
        """Both envs: P(b stays) should be ~0.9 over 50k steps."""
        for i, p_s in enumerate([P_S_STAY_A, P_S_STAY_B]):
            ss = SeedSequence(100 + i)
            b, _ = generate_sequence(50_000, P_B_STAY, p_s, ss)
            p = _p_stay(b)
            assert (
                abs(p - 0.9) < 0.01
            ), f"Env {'AB'[i]} blanket P(stay)={p:.4f}, expected ~0.9"


class TestObservationalEquivalence:
    def test_observational_equivalence(self):
        """Blanket transition matrices should agree within 0.005 over 100k steps."""
        ss = SeedSequence(200)
        result = verify_observational_equivalence(ss, n_steps=100_000)
        assert result["max_abs_diff"] < 0.005


class TestIndependence:
    def test_independence_of_b_and_s(self):
        """P(b'|b,s) should approximately equal P(b'|b) for all (b,s) combos."""
        ss = SeedSequence(300)
        T = 200_000
        b, s = generate_sequence(T, P_B_STAY, P_S_STAY_A, ss)

        # Estimate P(b'=1 | b) marginal
        p_b1_given_b = {}
        for bval in [0, 1]:
            mask = b[:-1] == bval
            p_b1_given_b[bval] = (b[1:][mask] == 1).mean()

        # Estimate P(b'=1 | b, s) conditional
        for bval in [0, 1]:
            for sval in [0, 1]:
                mask = (b[:-1] == bval) & (s[:-1] == sval)
                count = mask.sum()
                if count < 100:
                    continue
                p_cond = (b[1:][mask] == 1).mean()
                p_marg = p_b1_given_b[bval]
                diff = abs(p_cond - p_marg)
                assert diff < 0.01, (
                    f"P(b'=1|b={bval},s={sval})={p_cond:.4f} vs "
                    f"P(b'=1|b={bval})={p_marg:.4f}, diff={diff:.4f}"
                )


class TestReproducibility:
    def test_reproducibility(self):
        """Same seed should produce bit-identical sequences."""
        ss1 = SeedSequence(999)
        ss2 = SeedSequence(999)
        b1, s1 = generate_sequence(1000, P_B_STAY, P_S_STAY_A, ss1)
        b2, s2 = generate_sequence(1000, P_B_STAY, P_S_STAY_A, ss2)
        np.testing.assert_array_equal(b1, b2)
        np.testing.assert_array_equal(s1, s2)


# --- v2 tests: coupled environments ---


class TestCoupledFlipRates:
    def test_conditional_flip_rates(self):
        """At ε=0.06, P(b flips|s=0) ≈ 0.04 and P(b flips|s=1) ≈ 0.16."""
        ss = SeedSequence(500)
        epsilon = 0.06
        b, s = generate_sequence(200_000, P_B_STAY, P_S_STAY_A, ss, epsilon=epsilon)
        probs = estimate_conditional_flip_probs(b, s)

        expected_s0 = 0.10 - epsilon  # 0.04
        expected_s1 = 0.10 + epsilon  # 0.16
        assert (
            abs(probs["p_flip_s0"] - expected_s0) < 0.01
        ), f"P(flip|s=0)={probs['p_flip_s0']:.4f}, expected ~{expected_s0}"
        assert (
            abs(probs["p_flip_s1"] - expected_s1) < 0.01
        ), f"P(flip|s=1)={probs['p_flip_s1']:.4f}, expected ~{expected_s1}"


class TestMarginalInvariance:
    def test_marginal_p_stay_invariant_to_epsilon(self):
        """Marginal P(b stays) ≈ 0.9 for all epsilon values."""
        for eps in [0.00, 0.02, 0.04, 0.06, 0.08]:
            ss = SeedSequence(600 + int(eps * 100))
            b, _ = generate_sequence(100_000, P_B_STAY, P_S_STAY_A, ss, epsilon=eps)
            p = _p_stay(b)
            assert abs(p - 0.9) < 0.01, f"ε={eps}: P(b stays)={p:.4f}, expected ~0.9"


class TestCoupledDependence:
    def test_flip_gap_at_nonzero_epsilon(self):
        """At ε=0.06, gap between P(b flips|s=0) and P(b flips|s=1) > 0.08."""
        ss = SeedSequence(700)
        epsilon = 0.06
        b, s = generate_sequence(200_000, P_B_STAY, P_S_STAY_A, ss, epsilon=epsilon)
        probs = estimate_conditional_flip_probs(b, s)
        gap = probs["p_flip_s1"] - probs["p_flip_s0"]
        assert gap > 0.08, f"Gap={gap:.4f}, expected > 0.08"


class TestCoupledObservationalEquivalence:
    def test_first_order_equivalence_at_nonzero_epsilon(self):
        """At ε=0.06, first-order blanket matrices still agree within 0.005."""
        ss = SeedSequence(800)
        result = verify_observational_equivalence(ss, n_steps=200_000, epsilon=0.06)
        assert (
            result["max_abs_diff"] < 0.005
        ), f"max_abs_diff={result['max_abs_diff']:.5f}, expected < 0.005"


class TestBackwardCompatibility:
    def test_epsilon_zero_matches_no_epsilon(self):
        """ε=0 produces bit-identical output to calling without ε."""
        ss1 = SeedSequence(900)
        ss2 = SeedSequence(900)
        b1, s1 = generate_sequence(1000, P_B_STAY, P_S_STAY_A, ss1)
        b2, s2 = generate_sequence(1000, P_B_STAY, P_S_STAY_A, ss2, epsilon=0.0)
        np.testing.assert_array_equal(b1, b2)
        np.testing.assert_array_equal(s1, s2)
