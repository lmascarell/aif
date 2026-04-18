"""History-window classifier: logistic regression on flattened b_{t-k:t}."""

import numpy as np
import torch
import torch.nn as nn


def _extract_history_windows(sequences, k):
    """Extract overlapping windows of length k+1 from sequences.

    For each sequence of length T+1, extracts windows b[t-k:t+1] for t >= k.
    Each window is a feature vector of length k+1.

    Parameters
    ----------
    sequences : list of dicts with 'b' arrays
    k : int
        Window length (feature vector has k+1 elements).

    Returns
    -------
    windows : ndarray, shape (n_windows, k+1)
    """
    windows = []
    for seq in sequences:
        b = seq["b"].astype(np.float32)
        T = len(b) - 1
        for t in range(k, T + 1):
            windows.append(b[t - k : t + 1])
    return np.stack(windows)


def train_history_classifier(data, k, clf_ss, bootstrap_rng):
    """Train LR classifier on flattened history windows, evaluate with bootstrap CI.

    Parameters
    ----------
    data : dict from generate_all_data
    k : int
        History window length.
    clf_ss : SeedSequence
        Seed for torch initialization.
    bootstrap_rng : numpy Generator
        RNG for bootstrap resampling.

    Returns
    -------
    dict with keys: accuracy, ci_95 (list of [lo, hi]), train_accuracy
    """
    seed = int(clf_ss.generate_state(1)[0]) % (2**31)
    torch.manual_seed(seed)

    # Extract windows
    X_train_A = _extract_history_windows(data["train_A"], k)
    X_train_B = _extract_history_windows(data["train_B"], k)
    X_test_A = _extract_history_windows(data["test_A"], k)
    X_test_B = _extract_history_windows(data["test_B"], k)

    X_train = np.concatenate([X_train_A, X_train_B])
    X_test = np.concatenate([X_test_A, X_test_B])
    y_train = np.concatenate(
        [np.zeros(len(X_train_A)), np.ones(len(X_train_B))]
    ).astype(np.float32)
    y_test = np.concatenate([np.zeros(len(X_test_A)), np.ones(len(X_test_B))]).astype(
        np.float32
    )

    # Standardize
    mu = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std < 1e-8] = 1.0
    X_train = (X_train - mu) / std
    X_test = (X_test - mu) / std

    # Train logistic regression
    X_tr = torch.from_numpy(X_train)
    y_tr = torch.from_numpy(y_train)
    X_te = torch.from_numpy(X_test)

    model = nn.Linear(k + 1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()

    for _epoch in range(50):
        logits = model(X_tr).squeeze(1)
        loss = loss_fn(logits, y_tr)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Evaluate
    with torch.no_grad():
        train_preds = (model(X_tr).squeeze(1) > 0).float()
        train_acc = (train_preds == y_tr).float().mean().item()

        test_logits = model(X_te).squeeze(1)
        test_preds = (test_logits > 0).float().numpy()

    test_acc = float((test_preds == y_test).mean())

    # Bootstrap CI
    n = len(y_test)
    n_resamples = 1000
    accs = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = bootstrap_rng.integers(0, n, size=n)
        accs[i] = (y_test[idx] == test_preds[idx]).mean()
    ci_lo, ci_hi = float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))

    return {
        "accuracy": test_acc,
        "ci_95": [ci_lo, ci_hi],
        "train_accuracy": float(train_acc),
    }
