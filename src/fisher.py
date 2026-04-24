"""Fisher information computations for blanket observations.

Option A: Environment-parameter Fisher I_bar_B^(alpha)(k) at history window k.
Option B: Predictor-parameter Fisher I_B(theta) for first-order model.
Option C: Predictor-parameter Fisher I_B(theta) for window-k linear model.
"""

import numpy as np
import torch
import torch.nn as nn
from src.envs import P_B_STAY


def windowed_forward_filter_batch(b, k, alpha, epsilon, p_b_stay=P_B_STAY):
    """Vectorized windowed Bayes filter over a blanket sequence.

    For each position t, computes P(b_{t+1} flips | b_{t-k+1:t+1}) by running
    a k-step forward filter starting from uniform prior P(s=0) = 0.5.

    Parameters
    ----------
    b : ndarray, shape (T+1,)
        Blanket sequence.
    k : int
        History window length (number of b-values used, including b_t).
    alpha : float
        P(s_{t+1} = s_t), the hidden-mode persistence parameter.
    epsilon : float
        Coupling strength.
    p_b_stay : float
        Baseline blanket stay probability.

    Returns
    -------
    p_flip : ndarray, shape (T-k+1,)
        Predicted P(b_{t+1} flips | b_{t-k+1:t+1}) for valid windows.
    """
    T = len(b) - 1
    n_out = T - k + 1
    if n_out <= 0:
        return np.array([])

    p_flip_s0 = 1.0 - (p_b_stay + epsilon)
    p_flip_s1 = 1.0 - (p_b_stay - epsilon)

    # Pre-compute all flip indicators
    all_flips = b[:-1] != b[1:]  # shape (T,)

    # Initialize beliefs for all windows: P(s=0) = 0.5
    p_s0 = np.full(n_out, 0.5)

    # Process k-1 filter steps (observations within each window)
    # Window i covers b[i] through b[i+k-1], predicting b[i+k].
    # Filter steps process transitions b[i+j] -> b[i+j+1] for j=0..k-2.
    for j in range(k - 1):
        flipped = all_flips[j : j + n_out].astype(np.float64)

        lik_s0 = flipped * p_flip_s0 + (1 - flipped) * (1 - p_flip_s0)
        lik_s1 = flipped * p_flip_s1 + (1 - flipped) * (1 - p_flip_s1)

        numer = p_s0 * lik_s0
        denom = numer + (1 - p_s0) * lik_s1
        post_s0 = numer / denom

        # Predict next s via transition
        p_s0 = alpha * post_s0 + (1 - alpha) * (1 - post_s0)

    # Final prediction: P(b_{t+1} flips | history)
    p_flip_out = p_s0 * p_flip_s0 + (1 - p_s0) * p_flip_s1
    return p_flip_out


def compute_fisher_option_a(b, k, alpha, epsilon, delta_alpha=1e-3, p_b_stay=P_B_STAY):
    """Compute environment-parameter Fisher I_bar_B^(alpha)(k).

    Uses two-sided finite differences on the log-likelihood to approximate
    the score function, then averages score^2 over the trajectory.

    Parameters
    ----------
    b : ndarray, shape (T+1,)
        Blanket sequence generated at the true alpha.
    k : int
        History window length.
    alpha : float
        Hidden-mode persistence parameter (point of evaluation).
    epsilon : float
        Coupling strength.
    delta_alpha : float
        Finite difference step size.
    p_b_stay : float
        Baseline blanket stay probability.

    Returns
    -------
    fisher : float
        Estimated Fisher information I_bar_B^(alpha)(k).
    """
    p_flip_plus = windowed_forward_filter_batch(
        b, k, alpha + delta_alpha, epsilon, p_b_stay
    )
    p_flip_minus = windowed_forward_filter_batch(
        b, k, alpha - delta_alpha, epsilon, p_b_stay
    )

    # Observed transitions aligned with filter outputs
    # Filter output[i] predicts b[i+k] from b[i:i+k]
    # The transition is b[i+k-1] -> b[i+k]
    all_flips = (b[:-1] != b[1:]).astype(np.float64)
    actual_flips = all_flips[k - 1 : k - 1 + len(p_flip_plus)]

    # P(observed outcome | alpha +/- delta)
    p_obs_plus = actual_flips * p_flip_plus + (1 - actual_flips) * (1 - p_flip_plus)
    p_obs_minus = actual_flips * p_flip_minus + (1 - actual_flips) * (1 - p_flip_minus)

    # Clamp for numerical stability
    p_obs_plus = np.clip(p_obs_plus, 1e-12, 1 - 1e-12)
    p_obs_minus = np.clip(p_obs_minus, 1e-12, 1 - 1e-12)

    # Score via finite differences
    score = (np.log(p_obs_plus) - np.log(p_obs_minus)) / (2 * delta_alpha)

    # Fisher = E[score^2]
    return float(np.mean(score**2))


def compute_fisher_option_b(b_sequences, p_b_stay=P_B_STAY):
    """Compute predictor-parameter Fisher for first-order blanket model.

    Fits q_theta(b_{t+1}|b_t) with 2 logit parameters:
      theta[0] = logit(P(b_{t+1}=1 | b_t=0))
      theta[1] = logit(P(b_{t+1}=1 | b_t=1))

    Returns the empirical Fisher matrix and its eigenvalues.

    Parameters
    ----------
    b_sequences : list of ndarray
        List of blanket sequences.
    p_b_stay : float
        Not used for fitting (we estimate from data); kept for API consistency.

    Returns
    -------
    dict with keys: matrix (2x2 list), eigenvalues (list of 2 floats)
    """
    # Pool all (b_t, b_{t+1}) pairs
    counts = np.zeros((2, 2))  # counts[b_t, b_{t+1}]
    for b in b_sequences:
        b = np.asarray(b)
        for bt in range(2):
            mask = b[:-1] == bt
            for bt1 in range(2):
                counts[bt, bt1] += (b[1:][mask] == bt1).sum()

    # MLE estimates
    p = np.zeros(2)  # P(b_{t+1}=1 | b_t=i)
    for i in range(2):
        row_total = counts[i].sum()
        if row_total > 0:
            p[i] = counts[i, 1] / row_total
        else:
            p[i] = 0.5
    p = np.clip(p, 1e-8, 1 - 1e-8)

    # Per-sample score contributions
    # For b_t=i: score_i = b_{t+1} - p[i] (gradient of log Bernoulli w.r.t. logit)
    # Score vector is 2D: only the i-th component is nonzero when b_t=i.
    fisher_matrix = np.zeros((2, 2))
    total = 0
    for b in b_sequences:
        b = np.asarray(b)
        for t in range(len(b) - 1):
            bt = int(b[t])
            bt1 = int(b[t + 1])
            score = np.zeros(2)
            score[bt] = bt1 - p[bt]
            fisher_matrix += np.outer(score, score)
            total += 1

    if total > 0:
        fisher_matrix /= total

    eigenvalues = np.sort(np.linalg.eigvalsh(fisher_matrix))[::-1]

    return {
        "matrix": fisher_matrix.tolist(),
        "eigenvalues": eigenvalues.tolist(),
    }


# --- Option C: Window-k predictor Fisher ---


def _extract_windows(b_sequences, k):
    """Extract (window, target) pairs from blanket sequences.

    Parameters
    ----------
    b_sequences : list of dicts with key "b" (ndarray) or list of ndarrays
    k : int
        Window length.

    Returns
    -------
    windows : ndarray, shape (N, k), float32
    targets : ndarray, shape (N,), float32
    """
    wins, tgts = [], []
    for seq in b_sequences:
        b = seq["b"] if isinstance(seq, dict) else np.asarray(seq)
        b = np.asarray(b, dtype=np.float32)
        for t in range(k, len(b)):
            wins.append(b[t - k : t])
            tgts.append(b[t])
    return np.array(wins), np.array(tgts)


def train_window_k_predictor(train_sequences, k, seed, epochs=50, lr=1e-2):
    """Train a Linear(k, 1) predictor on k-length windows.

    Parameters
    ----------
    train_sequences : list of sequence dicts (with key "b")
    k : int
        Window length.
    seed : int
        Random seed for reproducibility.
    epochs : int
    lr : float

    Returns
    -------
    model : nn.Linear, trained
    """
    torch.manual_seed(seed)
    windows, targets = _extract_windows(train_sequences, k)
    x_t = torch.from_numpy(windows)
    y_t = torch.from_numpy(targets)

    model = nn.Linear(k, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(x_t)
    batch_size = 512
    for epoch in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            logits = model(x_t[idx]).squeeze(1)
            loss = loss_fn(logits, y_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


def compute_fisher_window_k(model, test_sequences, k):
    """Compute empirical Fisher for a window-k linear predictor.

    Computes I_B(theta) = E[grad log q_theta * grad log q_theta^T]
    using the analytic Bernoulli-logit gradient, fully vectorized.

    For Linear(k, 1) with logit = w·x + b:
        score = (y - sigma(logit)) * [x_1, ..., x_k, 1]
        Fisher = (1/N) * sum_n outer(score_n, score_n)

    Parameters
    ----------
    model : nn.Linear(k, 1)
    test_sequences : list of sequence dicts
    k : int

    Returns
    -------
    dict with keys: eigenvalues, trace, max_eigenvalue, effective_rank
    """
    windows, targets = _extract_windows(test_sequences, k)
    x_t = torch.from_numpy(windows)
    y_t = torch.from_numpy(targets)

    model.eval()
    with torch.no_grad():
        logits = model(x_t).squeeze(1)  # (N,)
        probs = torch.sigmoid(logits)
        probs = torch.clamp(probs, 1e-7, 1 - 1e-7)
        residuals = y_t - probs  # (N,)

        # Augment input with ones column for bias gradient
        n = len(x_t)
        x_aug = torch.cat([x_t, torch.ones(n, 1)], dim=1)  # (N, k+1)

        # Score vectors: each row is residual_i * [x_i, 1]
        scored = x_aug * residuals.unsqueeze(1)  # (N, k+1)

        # Fisher = (1/N) * scored^T @ scored
        fisher_matrix = (scored.T @ scored).numpy() / n  # (k+1, k+1)

    eigenvalues = np.sort(np.linalg.eigvalsh(fisher_matrix))[::-1]
    trace = float(np.sum(eigenvalues))
    max_eig = float(eigenvalues[0]) if eigenvalues[0] > 0 else 1e-12
    eff_rank = trace / max_eig if max_eig > 1e-12 else 0.0

    return {
        "eigenvalues": eigenvalues.tolist(),
        "trace": trace,
        "max_eigenvalue": float(eigenvalues[0]),
        "effective_rank": eff_rank,
    }
