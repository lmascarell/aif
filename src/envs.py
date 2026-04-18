"""Two structurally distinct hidden environments with identical blanket dynamics."""

import numpy as np
from numpy.random import default_rng

# Blanket (observable) chain: P(b stays same)
P_B_STAY = 0.9
# Hidden mode chain: P(s stays same) differs between envs
P_S_STAY_A = 0.9  # Env A: sticky hidden mode
P_S_STAY_B = 0.1  # Env B: volatile hidden mode


def generate_sequence(T, p_b_stay, p_s_stay, seq_ss):
    """Generate a coupled (b, s) chain of length T+1.

    b and s are independent binary Markov chains.
    Independence is guaranteed structurally: b uses only b_rng, s uses only s_rng.

    Parameters
    ----------
    T : int
        Number of transitions (output length is T+1).
    p_b_stay : float
        Probability that b stays the same at each step.
    p_s_stay : float
        Probability that s stays the same at each step.
    seq_ss : SeedSequence
        Seed sequence for this particular sequence.

    Returns
    -------
    b : ndarray of int8, shape (T+1,)
    s : ndarray of int8, shape (T+1,)
    """
    b_ss, s_ss = seq_ss.spawn(2)
    b_rng = default_rng(b_ss)
    s_rng = default_rng(s_ss)

    # Pre-draw all flip decisions in batch
    b_flips = b_rng.random(T) >= p_b_stay  # True = flip
    s_flips = s_rng.random(T) >= p_s_stay

    b = np.empty(T + 1, dtype=np.int8)
    s = np.empty(T + 1, dtype=np.int8)

    # Initial states from first bit of each rng
    b[0] = int(b_rng.random() < 0.5)
    s[0] = int(s_rng.random() < 0.5)

    # Iterate with XOR: if flip is True, new state = 1 - old state
    for t in range(T):
        b[t + 1] = b[t] ^ b_flips[t]
        s[t + 1] = s[t] ^ s_flips[t]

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


def verify_observational_equivalence(verify_ss, n_steps=200_000):
    """Verify that Env A and Env B have identical blanket transition dynamics.

    Generates one long chain per environment, estimates 2x2 blanket transition
    matrices, and asserts elementwise agreement within 0.005.

    Returns
    -------
    dict with keys: env_A_blanket_P_stay, env_B_blanket_P_stay, max_abs_diff
    """
    ss_a, ss_b = verify_ss.spawn(2)

    b_a, _ = generate_sequence(n_steps, P_B_STAY, P_S_STAY_A, ss_a)
    b_b, _ = generate_sequence(n_steps, P_B_STAY, P_S_STAY_B, ss_b)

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
