"""Higher-order blanket statistics: P(b_{t+2}|b_t), autocorrelation, run-lengths."""

import numpy as np
from src.envs import P_B_STAY, P_S_STAY_A, P_S_STAY_B, generate_sequence


def estimate_two_step_transition(b):
    """Estimate P(b_{t+2} | b_t) from a blanket sequence.

    Returns
    -------
    P : ndarray, shape (2, 2)
        P[i, j] = estimated P(b_{t+2}=j | b_t=i)
    """
    b = np.asarray(b)
    P = np.zeros((2, 2))
    for i in range(2):
        mask = b[:-2] == i
        count = mask.sum()
        if count > 0:
            targets = b[2:][mask]
            for j in range(2):
                P[i, j] = (targets == j).sum() / count
    return P


def two_step_linf_diff(b_a, b_b):
    """Compute ||P_A(b_{t+2}|b_t) - P_B(b_{t+2}|b_t)||_inf."""
    P_a = estimate_two_step_transition(b_a)
    P_b = estimate_two_step_transition(b_b)
    return float(np.max(np.abs(P_a - P_b)))


def autocorrelation(b, max_lag=20):
    """Compute Corr(b_t, b_{t+tau}) for tau in 1..max_lag.

    Returns
    -------
    corrs : ndarray, shape (max_lag,)
    """
    b = b.astype(np.float64)
    mean_b = b.mean()
    var_b = b.var()
    if var_b < 1e-12:
        return np.zeros(max_lag)
    corrs = np.empty(max_lag)
    for tau in range(1, max_lag + 1):
        corrs[tau - 1] = np.mean((b[:-tau] - mean_b) * (b[tau:] - mean_b)) / var_b
    return corrs


def run_length_stats(b):
    """Compute run-length mean, variance, and raw runs.

    Returns
    -------
    dict with keys: mean, var, runs (list of int run lengths)
    """
    b = np.asarray(b)
    change_points = np.where(b[:-1] != b[1:])[0] + 1
    boundaries = np.concatenate([[0], change_points, [len(b)]])
    run_lengths = np.diff(boundaries).astype(np.float64)
    return {
        "mean": float(run_lengths.mean()),
        "var": float(run_lengths.var()),
        "runs": run_lengths.tolist(),
    }


def compute_higher_order_stats(epsilon, traj_ss, T=200_000, max_lag=20):
    """Compute all higher-order stats for a given epsilon.

    Parameters
    ----------
    epsilon : float
    traj_ss : SeedSequence
    T : int
        Trajectory length.
    max_lag : int

    Returns
    -------
    dict with higher-order statistics for both environments.
    """
    ss_a, ss_b = traj_ss.spawn(2)
    b_a, _ = generate_sequence(T, P_B_STAY, P_S_STAY_A, ss_a, epsilon=epsilon)
    b_b, _ = generate_sequence(T, P_B_STAY, P_S_STAY_B, ss_b, epsilon=epsilon)

    rl_a = run_length_stats(b_a)
    rl_b = run_length_stats(b_b)

    return {
        "P_b_tplus2_given_bt_Linf": two_step_linf_diff(b_a, b_b),
        "autocorr_env_A": autocorrelation(b_a, max_lag).tolist(),
        "autocorr_env_B": autocorrelation(b_b, max_lag).tolist(),
        "run_length_mean_A": rl_a["mean"],
        "run_length_mean_B": rl_b["mean"],
        "run_length_var_A": rl_a["var"],
        "run_length_var_B": rl_b["var"],
        "run_lengths_A": rl_a["runs"],
        "run_lengths_B": rl_b["runs"],
    }
