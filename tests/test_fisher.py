"""Tests for Fisher information computations."""

import os
import sys

from numpy.random import SeedSequence

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.envs import P_B_STAY, P_S_STAY_A, P_S_STAY_B, generate_sequence
from src.envs import verify_observational_equivalence
from src.fisher import (
    compute_fisher_option_a,
    windowed_forward_filter_batch,
)
from src.higher_order_stats import two_step_linf_diff


class TestOneStepMarginalMatch:
    def test_one_step_marginal_match(self):
        """P_A(b'|b) and P_B(b'|b) agree within 0.005 at all epsilon."""
        epsilons = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10]
        root_ss = SeedSequence(1000)
        seeds = root_ss.spawn(len(epsilons))
        for eps, ss in zip(epsilons, seeds):
            result = verify_observational_equivalence(ss, n_steps=200_000, epsilon=eps)
            assert (
                result["max_abs_diff"] < 0.005
            ), f"eps={eps}: max_diff={result['max_abs_diff']:.5f}"


class TestHigherOrderSeparation:
    def test_higher_order_separates_at_eps_nonzero(self):
        """At eps=0.10, P(b''|b) differs between envs by > 0.01."""
        ss = SeedSequence(2000)
        ss_a, ss_b = ss.spawn(2)
        T = 200_000
        b_a, _ = generate_sequence(T, P_B_STAY, P_S_STAY_A, ss_a, epsilon=0.10)
        b_b, _ = generate_sequence(T, P_B_STAY, P_S_STAY_B, ss_b, epsilon=0.10)
        diff = two_step_linf_diff(b_a, b_b)
        assert diff > 0.01, f"Two-step L_inf diff = {diff:.5f}, expected > 0.01"


class TestFisherNearZeroAtK1:
    def test_fisher_near_zero_at_k1(self):
        """At every epsilon, I_bar(k=1) < 1e-3."""
        epsilons = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10]
        root_ss = SeedSequence(3000)
        eps_seeds = root_ss.spawn(len(epsilons))
        for eps, eps_ss in zip(epsilons, eps_seeds):
            ss_a = eps_ss.spawn(1)[0]
            b_a, _ = generate_sequence(100_000, P_B_STAY, P_S_STAY_A, ss_a, epsilon=eps)
            fisher_a = compute_fisher_option_a(b_a, k=1, alpha=P_S_STAY_A, epsilon=eps)
            assert (
                fisher_a < 1e-3
            ), f"eps={eps}: Fisher(k=1) = {fisher_a:.6f}, expected < 1e-3"


class TestFisherGrowsWithK:
    def test_fisher_grows_with_k(self):
        """At eps=0.10, Fisher(k=16) > 10 * Fisher(k=1)."""
        ss = SeedSequence(4000)
        b, _ = generate_sequence(100_000, P_B_STAY, P_S_STAY_A, ss, epsilon=0.10)
        f1 = compute_fisher_option_a(b, k=1, alpha=P_S_STAY_A, epsilon=0.10)
        f16 = compute_fisher_option_a(b, k=16, alpha=P_S_STAY_A, epsilon=0.10)
        assert f16 > 10 * f1, f"Fisher(16)={f16:.6f} not > 10*Fisher(1)={10 * f1:.6f}"


class TestFisherGrowsWithEpsilon:
    def test_fisher_grows_with_epsilon(self):
        """At k=16, Fisher(eps=0.10) >= 4 * Fisher(eps=0.02)."""
        ss = SeedSequence(5000)
        ss_002, ss_010 = ss.spawn(2)

        b_002, _ = generate_sequence(
            100_000, P_B_STAY, P_S_STAY_A, ss_002, epsilon=0.02
        )
        b_010, _ = generate_sequence(
            100_000, P_B_STAY, P_S_STAY_A, ss_010, epsilon=0.10
        )

        f_002 = compute_fisher_option_a(b_002, k=16, alpha=P_S_STAY_A, epsilon=0.02)
        f_010 = compute_fisher_option_a(b_010, k=16, alpha=P_S_STAY_A, epsilon=0.10)

        assert f_010 >= 4 * f_002, (
            f"Fisher(eps=0.10)={f_010:.6f} not >= "
            f"4*Fisher(eps=0.02)={4 * f_002:.6f}"
        )


class TestFisherSymmetry:
    def test_fisher_symmetry(self):
        """Fisher at alpha=0.9 and alpha=0.1 agree within order of magnitude.

        At eps=0.10, p_flip_s0=0 (boundary), creating genuine asymmetry
        between the two evaluation points. The FISHER_TASK.md notes:
        "They need not be identical — this is a local quantity at two
        different points of the parameter space — but order-of-magnitude
        agreement is expected."
        """
        ss = SeedSequence(6000)
        ss_a, ss_b = ss.spawn(2)
        eps = 0.10

        b_a, _ = generate_sequence(100_000, P_B_STAY, P_S_STAY_A, ss_a, epsilon=eps)
        b_b, _ = generate_sequence(100_000, P_B_STAY, P_S_STAY_B, ss_b, epsilon=eps)

        for k in [1, 2, 4, 8, 16]:
            fa = compute_fisher_option_a(b_a, k, P_S_STAY_A, eps)
            fb = compute_fisher_option_a(b_b, k, P_S_STAY_B, eps)
            if max(fa, fb) < 1e-6:
                continue  # both near zero, skip ratio check
            ratio = max(fa, fb) / max(min(fa, fb), 1e-12)
            assert (
                ratio < 10
            ), f"k={k}: Fisher_A={fa:.6f}, Fisher_B={fb:.6f}, ratio={ratio:.2f}"


class TestFiniteDifferenceStepIndependence:
    def test_finite_difference_step_independence(self):
        """Fisher with delta=1e-3 and delta=1e-4 agree within 5%."""
        ss = SeedSequence(7000)
        b, _ = generate_sequence(100_000, P_B_STAY, P_S_STAY_A, ss, epsilon=0.06)

        f_3 = compute_fisher_option_a(
            b, k=4, alpha=P_S_STAY_A, epsilon=0.06, delta_alpha=1e-3
        )
        f_4 = compute_fisher_option_a(
            b, k=4, alpha=P_S_STAY_A, epsilon=0.06, delta_alpha=1e-4
        )

        if max(f_3, f_4) < 1e-8:
            return  # both near zero, pass
        ratio = abs(f_3 - f_4) / max(f_3, f_4)
        assert ratio < 0.05, (
            f"Fisher(delta=1e-3)={f_3:.6f}, Fisher(delta=1e-4)={f_4:.6f}, "
            f"relative diff={ratio:.4f}"
        )


class TestReproducibility:
    def test_reproducibility(self):
        """Same seed produces identical Fisher results."""
        results = []
        for _trial in range(2):
            ss = SeedSequence(8000)
            b, _ = generate_sequence(50_000, P_B_STAY, P_S_STAY_A, ss, epsilon=0.06)
            f = compute_fisher_option_a(b, k=4, alpha=P_S_STAY_A, epsilon=0.06)
            results.append(f)
        assert results[0] == results[1], f"Run 1: {results[0]}, Run 2: {results[1]}"


class TestForwardFilterMatchesBruteForce:
    """Validate windowed filter against brute-force enumeration at small k."""

    def _brute_force_p_flip(self, b_window, alpha, epsilon, p_b_stay=P_B_STAY):
        """Compute P(b_{t+1} flips | b_window) by enumerating all s sequences."""
        k = len(b_window)
        p_flip_s0 = 1.0 - (p_b_stay + epsilon)
        p_flip_s1 = 1.0 - (p_b_stay - epsilon)

        total_weight = 0.0
        weighted_p_flip = 0.0

        for s_bits in range(2**k):
            s_seq = [(s_bits >> j) & 1 for j in range(k)]

            # P(s sequence): stationary start P(s_0) = 0.5, Markov transitions
            p_s = 0.5
            for j in range(1, k):
                if s_seq[j] == s_seq[j - 1]:
                    p_s *= alpha
                else:
                    p_s *= 1 - alpha

            # P(b observations | s sequence)
            p_b = 1.0
            for j in range(k - 1):
                flipped = b_window[j] != b_window[j + 1]
                p_flip_j = p_flip_s0 if s_seq[j] == 0 else p_flip_s1
                p_b *= p_flip_j if flipped else (1 - p_flip_j)

            weight = p_s * p_b

            # P(flip at next step | s_t = s_seq[-1])
            # b_{t+1} depends on s_t (the current hidden state)
            s_t = s_seq[-1]
            p_flip_next = p_flip_s0 if s_t == 0 else p_flip_s1
            weighted_p_flip += weight * p_flip_next
            total_weight += weight

        return weighted_p_flip / total_weight

    def test_filter_matches_brute_force_k2(self):
        self._check_k(2)

    def test_filter_matches_brute_force_k3(self):
        self._check_k(3)

    def test_filter_matches_brute_force_k4(self):
        self._check_k(4)

    def _check_k(self, k):
        ss = SeedSequence(9000 + k)
        eps = 0.08
        T = 1000
        b, _ = generate_sequence(T, P_B_STAY, P_S_STAY_A, ss, epsilon=eps)

        # Windowed filter results
        filter_results = windowed_forward_filter_batch(b, k, P_S_STAY_A, eps)

        # Brute-force results for a subset of positions
        n_check = min(50, len(filter_results))
        for i in range(n_check):
            window = b[i : i + k]
            bf_p_flip = self._brute_force_p_flip(window, P_S_STAY_A, eps)
            assert abs(filter_results[i] - bf_p_flip) < 1e-6, (
                f"k={k}, pos={i}: filter={filter_results[i]:.8f}, "
                f"brute_force={bf_p_flip:.8f}"
            )
