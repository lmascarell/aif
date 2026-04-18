"""Classifiers: distinguish Env A from Env B using blanket observations only."""

import numpy as np
import torch
import torch.nn as nn
from numpy.random import default_rng


def extract_features(b):
    """Extract hand-crafted features from a blanket sequence.

    Features: [mean(b), num_switches, first_bit, last_bit,
               run_length_mean, run_length_var]
    """
    b = np.asarray(b, dtype=np.float64)
    switches = np.sum(b[:-1] != b[1:])
    # Run lengths: lengths of consecutive same-value runs
    change_points = np.where(b[:-1] != b[1:])[0] + 1
    boundaries = np.concatenate([[0], change_points, [len(b)]])
    run_lengths = np.diff(boundaries).astype(np.float64)

    return np.array(
        [
            b.mean(),
            switches,
            b[0],
            b[-1],
            run_lengths.mean(),
            run_lengths.var() if len(run_lengths) > 1 else 0.0,
        ],
        dtype=np.float64,
    )


def _roc_auc(y_true, y_score):
    """Manual ROC AUC via threshold sweep + trapezoidal integration."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    thresholds = np.sort(np.unique(y_score))[::-1]

    tprs, fprs = [0.0], [0.0]
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    for thresh in thresholds:
        pred_pos = y_score >= thresh
        tp = (pred_pos & (y_true == 1)).sum()
        fp = (pred_pos & (y_true == 0)).sum()
        tprs.append(tp / n_pos)
        fprs.append(fp / n_neg)

    return float(np.trapezoid(tprs, fprs))


def _bootstrap_accuracy_ci(y_true, y_pred, n_resamples=1000, rng=None):
    """Bootstrap 95% confidence interval for accuracy."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    accs = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        accs[i] = (y_true[idx] == y_pred[idx]).mean()
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return float(lo), float(hi)


def _prepare_classification_data(data):
    """Build feature matrices and labels for A-vs-B classification."""
    train_feats, test_feats = [], []
    train_labels, test_labels = [], []

    for seq in data["train_A"]:
        train_feats.append(extract_features(seq["b"]))
        train_labels.append(0)
    for seq in data["train_B"]:
        train_feats.append(extract_features(seq["b"]))
        train_labels.append(1)
    for seq in data["test_A"]:
        test_feats.append(extract_features(seq["b"]))
        test_labels.append(0)
    for seq in data["test_B"]:
        test_feats.append(extract_features(seq["b"]))
        test_labels.append(1)

    X_train = np.stack(train_feats)
    X_test = np.stack(test_feats)
    y_train = np.array(train_labels, dtype=np.float32)
    y_test = np.array(test_labels, dtype=np.float32)

    # Standardize features using train statistics
    mu = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std < 1e-8] = 1.0
    X_train = (X_train - mu) / std
    X_test = (X_test - mu) / std

    return X_train, X_test, y_train, y_test


def _train_feature_lr(X_train, y_train, X_test, y_test, lr_ss):
    """Train a feature-based logistic regression classifier."""
    seed = int(lr_ss.generate_state(1)[0]) % (2**31)
    torch.manual_seed(seed)

    X_tr = torch.from_numpy(X_train.astype(np.float32))
    y_tr = torch.from_numpy(y_train)
    X_te = torch.from_numpy(X_test.astype(np.float32))

    model = nn.Linear(6, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(50):
        logits = model(X_tr).squeeze(1)
        loss = loss_fn(logits, y_tr)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Training accuracy
    with torch.no_grad():
        train_preds = (model(X_tr).squeeze(1) > 0).float()
        train_acc = (train_preds == y_tr).float().mean().item()

        test_logits = model(X_te).squeeze(1)
        test_scores = torch.sigmoid(test_logits).numpy()
        test_preds = (test_logits > 0).float().numpy()

    return test_preds, test_scores, train_acc


def _prepare_gru_data(data):
    """Prepare raw blanket sequences for GRU (no feature extraction)."""
    train_seqs, test_seqs = [], []
    train_labels, test_labels = [], []

    for seq in data["train_A"]:
        train_seqs.append(seq["b"].astype(np.float32))
        train_labels.append(0)
    for seq in data["train_B"]:
        train_seqs.append(seq["b"].astype(np.float32))
        train_labels.append(1)
    for seq in data["test_A"]:
        test_seqs.append(seq["b"].astype(np.float32))
        test_labels.append(0)
    for seq in data["test_B"]:
        test_seqs.append(seq["b"].astype(np.float32))
        test_labels.append(1)

    # Stack into tensors: (N, T+1, 1)
    X_train = torch.from_numpy(np.stack(train_seqs)).unsqueeze(-1)
    X_test = torch.from_numpy(np.stack(test_seqs)).unsqueeze(-1)
    y_train = torch.tensor(train_labels, dtype=torch.float32)
    y_test = torch.tensor(test_labels, dtype=torch.float32)

    return X_train, X_test, y_train, y_test


class GRUClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 16, 1, batch_first=True)
        self.fc = nn.Linear(16, 1)

    def forward(self, x):
        _, h = self.gru(x)  # h: (1, N, 16)
        return self.fc(h.squeeze(0)).squeeze(1)


def _train_gru(data, gru_ss):
    """Train a GRU classifier on raw blanket sequences."""
    seed = int(gru_ss.generate_state(1)[0]) % (2**31)
    torch.manual_seed(seed)

    X_train, X_test, y_train, y_test = _prepare_gru_data(data)

    model = GRUClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(X_train)
    batch_size = 64
    for epoch in range(100):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            logits = model(X_train[idx])
            loss = loss_fn(logits, y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Training accuracy
    with torch.no_grad():
        train_logits = model(X_train)
        train_acc = ((train_logits > 0).float() == y_train).float().mean().item()

        test_logits = model(X_test)
        test_scores = torch.sigmoid(test_logits).numpy()
        test_preds = (test_logits > 0).float().numpy()

    return test_preds, test_scores, train_acc


def run_classifiers(data, classifier_ss, bootstrap_ss):
    """Run both classifiers and return metrics.

    Returns
    -------
    dict with classifier results including accuracy, AUC, CIs, and training accuracy.
    """
    lr_ss, gru_ss = classifier_ss.spawn(2)
    bootstrap_rng = default_rng(bootstrap_ss)

    X_train, X_test, y_train, y_test = _prepare_classification_data(data)

    # Feature LR
    lr_preds, lr_scores, lr_train_acc = _train_feature_lr(
        X_train, y_train, X_test, y_test, lr_ss
    )
    lr_acc = (lr_preds == y_test).mean()
    lr_auc = _roc_auc(y_test, lr_scores)
    lr_ci = _bootstrap_accuracy_ci(y_test, lr_preds, rng=bootstrap_rng)

    # GRU
    gru_preds, gru_scores, gru_train_acc = _train_gru(data, gru_ss)
    y_test_gru = np.concatenate(
        [np.zeros(len(data["test_A"])), np.ones(len(data["test_B"]))]
    )
    gru_acc = (gru_preds == y_test_gru).mean()
    gru_auc = _roc_auc(y_test_gru, gru_scores)
    gru_ci = _bootstrap_accuracy_ci(y_test_gru, gru_preds, rng=bootstrap_rng)

    return {
        "feature_lr": {
            "accuracy": float(lr_acc),
            "auc": float(lr_auc),
            "ci_95": [lr_ci[0], lr_ci[1]],
            "train_accuracy": float(lr_train_acc),
        },
        "gru": {
            "accuracy": float(gru_acc),
            "auc": float(gru_auc),
            "ci_95": [gru_ci[0], gru_ci[1]],
            "train_accuracy": float(gru_train_acc),
        },
    }
