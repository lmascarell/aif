"""Predictor: logistic regression on b_t → b_{t+1}."""

import numpy as np
import torch
import torch.nn as nn


def _make_pairs(sequences):
    """Extract (b_t, b_{t+1}) pairs from a list of sequence dicts."""
    xs, ys = [], []
    for seq in sequences:
        b = seq["b"]
        xs.append(b[:-1])
        ys.append(b[1:])
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)


def train_predictor(data, predictor_ss):
    """Train a logistic regression predictor on pooled train_A + train_B blanket data.

    Parameters
    ----------
    data : dict from generate_all_data
    predictor_ss : SeedSequence

    Returns
    -------
    model : nn.Module (trained)
    """
    seed = int(predictor_ss.generate_state(1)[0]) % (2**31)
    torch.manual_seed(seed)

    x, y = _make_pairs(data["train_A"] + data["train_B"])
    x_t = torch.from_numpy(x).unsqueeze(1)
    y_t = torch.from_numpy(y)

    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(x_t)
    batch_size = 512
    for epoch in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            logits = model(x_t[idx]).squeeze(1)
            loss = loss_fn(logits, y_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


def eval_predictor(model, test_sequences):
    """Evaluate predictor on test sequences.

    Returns
    -------
    dict with keys: nll (nats), accuracy, sticky_baseline_acc
    """
    x, y = _make_pairs(test_sequences)
    x_t = torch.from_numpy(x).unsqueeze(1)
    y_t = torch.from_numpy(y)

    with torch.no_grad():
        logits = model(x_t).squeeze(1)
        nll = nn.functional.binary_cross_entropy_with_logits(
            logits, y_t, reduction="mean"
        ).item()
        preds = (logits > 0).float()
        accuracy = (preds == y_t).float().mean().item()

    # Sticky baseline: always predict b_{t+1} = b_t
    sticky_acc = (x == y).mean()

    return {
        "nll": float(nll),
        "accuracy": float(accuracy),
        "sticky_baseline_acc": float(sticky_acc),
    }
