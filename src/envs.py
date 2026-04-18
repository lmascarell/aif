"""Two structurally distinct hidden environments with identical blanket dynamics."""

import numpy as np
from numpy.random import default_rng

# Blanket (observable) chain: P(b stays same)
P_B_STAY = 0.9
# Hidden mode chain: P(s stays same) differs between envs
P_S_STAY_A = 0.9  # Env A: sticky hidden mode
P_S_STAY_B = 0.1  # Env B: volatile hidden mode


def generate_sequence(T, p_b_stay, p_s_stay, seq_ss, epsilon=0.0):
    """Generate a coupled (b, s) chain of length T+1.

    When epsilon=0, b and s are independent binary Markov chains.
    When epsilon>0, s influences b's transition probability:
        P(b flips | s=0) = (1 - p_b_stay) - epsilon  (s=0 stabilizes b)
        P(b flips | s=1) = (1 - p_b_stay) + epsilon  (s=1 destabilizes b)

    The marginal P(b flips) is invariant to epsilon because P(s=0) = P(s=1) = 0.5.

    Parameters
    ----------
    T : int
        Number of transitions (output length is T+1).
    p_b_stay : float
        Baseline probability that b stays the same at each step.
    p_s_stay : float
        Probability that s stays the same at each step.
    seq_ss : SeedSequence
        Seed sequence for this particular sequence.
    epsilon : float
        Coupling strength between s and b transitions. Default 0.0.

    Returns
    -------
    b : ndarray of int8, shape (T+1,)
    s : ndarray of int8, shape (T+1,)
    """
    b_ss, s_ss = seq_ss.spawn(2)
    b_rng = default_rng(b_ss)
    s_rng = default_rng(s_ss)

    # Pre-draw raw uniforms (same RNG draw order as v1)
    b_randoms = b_rng.random(T)
    s_flips = s_rng.random(T) >= p_s_stay

    b = np.empty(T + 1, dtype=np.int8)
    s = np.empty(T + 1, dtype=np.int8)

    # Initial states from first bit of each rng
    b[0] = int(b_rng.random() < 0.5)
    s[0] = int(s_rng.random() < 0.5)

    # Generate full s chain first
    for t in range(T):
        s[t + 1] = s[t] ^ s_flips[t]

    # Generate b with s-dependent thresholds
    for t in range(T):
        # p_stay_t = p_b_stay when s=0 (+epsilon), p_b_stay when s=1 (-epsilon)
        # s=0 stabilizes: P(stay) = p_b_stay + epsilon
        # s=1 destabilizes: P(stay) = p_b_stay - epsilon
        p_stay_t = p_b_stay - epsilon * (2 * s[t] - 1)
        b[t + 1] = b[t] ^ (b_randoms[t] >= p_stay_t)

    return b, s


def estimate_binary_transition_matrix(chain):
    """Estimate 2x2 transition matrix from a binary chain.

    Returns
    -------
    P : ndarray of shape (2, 2)
        P[i, j] = estimated P(x_{t+1}=j | x_t=i)
    """
    chain = np.asarray(chain)
    P = np.zeros((2, 2))
    for i in range(2):
        mask = chain[:-1] == i
        count = mask.sum()
        if count > 0:
            transitions = chain[1:][mask]
            for j in range(2):
                P[i, j] = (transitions == j).sum() / count
    return P


def verify_observational_equivalence(verify_ss, n_steps=200_000, epsilon=0.0):
    """Verify that Env A and Env B have identical blanket transition dynamics.

    Generates one long chain per environment, estimates 2x2 blanket transition
    matrices, and asserts elementwise agreement within 0.005.

    Returns
    -------
    dict with keys: env_A_blanket_P_stay, env_B_blanket_P_stay, max_abs_diff
    """
    ss_a, ss_b = verify_ss.spawn(2)

    b_a, _ = generate_sequence(n_steps, P_B_STAY, P_S_STAY_A, ss_a, epsilon=epsilon)
    b_b, _ = generate_sequence(n_steps, P_B_STAY, P_S_STAY_B, ss_b, epsilon=epsilon)

    P_a = estimate_binary_transition_matrix(b_a)
    P_b = estimate_binary_transition_matrix(b_b)

    max_diff = np.max(np.abs(P_a - P_b))
    assert (
        max_diff < 0.005
    ), f"Blanket transition matrices differ by {max_diff:.4f} (threshold 0.005)"

    return {
        "env_A_blanket_P_stay": float(P_a[0, 0]),
        "env_B_blanket_P_stay": float(P_b[0, 0]),
        "max_abs_diff": float(max_diff),
    }


def estimate_conditional_flip_probs(b, s):
    """Estimate P(b flips | s=0) and P(b flips | s=1) empirically.

    Parameters
    ----------
    b, s : ndarray, shape (T+1,)

    Returns
    -------
    dict with keys: p_flip_s0, p_flip_s1
    """
    b = np.asarray(b)
    s = np.asarray(s)
    flips = b[:-1] != b[1:]

    results = {}
    for sval, key in [(0, "p_flip_s0"), (1, "p_flip_s1")]:
        mask = s[:-1] == sval
        count = mask.sum()
        if count > 0:
            results[key] = float(flips[mask].mean())
        else:
            results[key] = float("nan")

    return results
