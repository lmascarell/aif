"""Predictors: first-order, GRU, oracle, Bayes filter, per-env GRU, flip-indicator GRU."""

import numpy as np
import torch
import torch.nn as nn

from src.envs import P_B_STAY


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


# --- GRU Predictor (sequence-to-sequence: b_{0:T-1} → b_{1:T}) ---


class GRUPredictor(nn.Module):
    def __init__(self, hidden_size=32):
        super().__init__()
        self.gru = nn.GRU(1, hidden_size, 1, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (N, T, 1) → output logits: (N, T, 1)
        out, _ = self.gru(x)
        return self.fc(out)


def train_gru_predictor(data, gru_ss):
    """Train a GRU predictor on pooled train_A + train_B blanket sequences.

    The GRU sees b_{0:T-1} and predicts b_{1:T} (sequence-to-sequence).

    Parameters
    ----------
    data : dict from generate_all_data
    gru_ss : SeedSequence

    Returns
    -------
    model : GRUPredictor (trained)
    """
    seed = int(gru_ss.generate_state(1)[0]) % (2**31)
    torch.manual_seed(seed)

    all_seqs = data["train_A"] + data["train_B"]
    # Build input/target tensors: input b[:-1], target b[1:]
    inputs = []
    targets = []
    for seq in all_seqs:
        b = seq["b"].astype(np.float32)
        inputs.append(b[:-1])
        targets.append(b[1:])
    # (N, T, 1) and (N, T)
    x = torch.from_numpy(np.stack(inputs)).unsqueeze(-1)
    y = torch.from_numpy(np.stack(targets))

    model = GRUPredictor()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(x)
    batch_size = 64
    for epoch in range(100):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            logits = model(x[idx]).squeeze(-1)  # (batch, T)
            loss = loss_fn(logits, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


def eval_gru_predictor(model, test_sequences):
    """Evaluate GRU predictor on test sequences.

    Returns
    -------
    dict with keys: nll (nats), accuracy
    """
    inputs = []
    targets = []
    for seq in test_sequences:
        b = seq["b"].astype(np.float32)
        inputs.append(b[:-1])
        targets.append(b[1:])
    x = torch.from_numpy(np.stack(inputs)).unsqueeze(-1)
    y = torch.from_numpy(np.stack(targets))

    with torch.no_grad():
        logits = model(x).squeeze(-1)
        nll = nn.functional.binary_cross_entropy_with_logits(
            logits, y, reduction="mean"
        ).item()
        preds = (logits > 0).float()
        accuracy = (preds == y).float().mean().item()

    return {"nll": float(nll), "accuracy": float(accuracy)}


def train_gru_predictor_single_env(sequences, gru_ss):
    """Train a GRU predictor on sequences from a single environment.

    Parameters
    ----------
    sequences : list of dicts with 'b' arrays
    gru_ss : SeedSequence

    Returns
    -------
    model : GRUPredictor (trained)
    """
    seed = int(gru_ss.generate_state(1)[0]) % (2**31)
    torch.manual_seed(seed)

    inputs = []
    targets = []
    for seq in sequences:
        b = seq["b"].astype(np.float32)
        inputs.append(b[:-1])
        targets.append(b[1:])
    x = torch.from_numpy(np.stack(inputs)).unsqueeze(-1)
    y = torch.from_numpy(np.stack(targets))

    model = GRUPredictor()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(x)
    batch_size = 64
    for epoch in range(100):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            logits = model(x[idx]).squeeze(-1)
            loss = loss_fn(logits, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


# --- Flip-Indicator GRU Predictor ---


class FlipGRUPredictor(nn.Module):
    def __init__(self, hidden_size=32):
        super().__init__()
        self.gru = nn.GRU(1, hidden_size, 1, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out)


def train_flip_gru_predictor(data, gru_ss):
    """Train a GRU predictor on flip indicators (b_t XOR b_{t-1}).

    Input: flip_{1:T-1} (whether b flipped at each step)
    Target: flip_{2:T} (whether b will flip at next step)

    Parameters
    ----------
    data : dict from generate_all_data
    gru_ss : SeedSequence

    Returns
    -------
    model : FlipGRUPredictor (trained)
    """
    seed = int(gru_ss.generate_state(1)[0]) % (2**31)
    torch.manual_seed(seed)

    all_seqs = data["train_A"] + data["train_B"]
    inputs = []
    targets = []
    for seq in all_seqs:
        b = seq["b"].astype(np.float32)
        flips = (b[:-1] != b[1:]).astype(np.float32)  # length T
        # Input: flips[:-1] (steps 0..T-2), target: flips[1:] (steps 1..T-1)
        inputs.append(flips[:-1])
        targets.append(flips[1:])
    x = torch.from_numpy(np.stack(inputs)).unsqueeze(-1)
    y = torch.from_numpy(np.stack(targets))

    model = FlipGRUPredictor()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(x)
    batch_size = 64
    for epoch in range(100):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            logits = model(x[idx]).squeeze(-1)
            loss = loss_fn(logits, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


def eval_flip_gru_predictor(model, test_sequences):
    """Evaluate flip-indicator GRU predictor.

    Returns NLL and accuracy for predicting flips, plus the equivalent
    b_{t+1} NLL for comparison with other predictors.

    Returns
    -------
    dict with keys: nll (nats), accuracy, flip_nll (nats)
    """
    inputs = []
    targets = []
    b_arrays = []
    for seq in test_sequences:
        b = seq["b"].astype(np.float32)
        flips = (b[:-1] != b[1:]).astype(np.float32)
        inputs.append(flips[:-1])
        targets.append(flips[1:])
        b_arrays.append(b)
    x = torch.from_numpy(np.stack(inputs)).unsqueeze(-1)
    y = torch.from_numpy(np.stack(targets))

    with torch.no_grad():
        logits = model(x).squeeze(-1)
        flip_nll = nn.functional.binary_cross_entropy_with_logits(
            logits, y, reduction="mean"
        ).item()
        flip_preds = (logits > 0).float()
        flip_acc = (flip_preds == y).float().mean().item()

    # Convert flip prediction to b_{t+1} prediction NLL for comparison.
    # P(b_{t+1}=1 | history) = P(flip)*P(b_t=0) + P(stay)*P(b_t=1)
    #                        = P(flip)*(1-b_t) + (1-P(flip))*b_t
    #                        = b_t + P(flip)*(1 - 2*b_t)
    # But we know b_t exactly, so:
    # P(b_{t+1}=1) = b_t * (1 - P(flip)) + (1-b_t) * P(flip)
    with torch.no_grad():
        p_flip = torch.sigmoid(logits)  # (N, T-1)
        # b values at the timesteps where we predict flips:
        # flip target[i] = b[i+1] XOR b[i+2], and input[i] = b[i] XOR b[i+1]
        # We predict flip at step i+2 given flip history up to step i+1
        # The actual b value at the time of prediction is b[i+1]
        b_current = []
        b_next = []
        for b in b_arrays:
            # flip input[i] corresponds to flip between b[i] and b[i+1]
            # flip target[i] corresponds to flip between b[i+1] and b[i+2]
            # So we need b[i+1] (current) and b[i+2] (next) for i in 0..T-2
            b_current.append(b[1:-1])  # b[1] to b[T-1]
            b_next.append(b[2:])  # b[2] to b[T]
        b_cur = torch.from_numpy(np.stack(b_current))
        b_nxt = torch.from_numpy(np.stack(b_next))

        # P(b_{t+1}=1) = b_t*(1-p_flip) + (1-b_t)*p_flip
        p_b1 = b_cur * (1 - p_flip) + (1 - b_cur) * p_flip
        p_b1 = torch.clamp(p_b1, 1e-7, 1 - 1e-7)
        b_nll = -torch.mean(b_nxt * torch.log(p_b1) + (1 - b_nxt) * torch.log(1 - p_b1))

    return {
        "nll": float(b_nll.item()),
        "accuracy": float(flip_acc),
        "flip_nll": float(flip_nll),
    }


# --- Oracle Predictor (uses both b_t and s_t) ---


class OraclePredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 1)

    def forward(self, x):
        # x: (N, 3) = (b_t, s_t, b_t * s_t)
        return self.fc(x).squeeze(1)


def _make_oracle_pairs(sequences):
    """Extract ((b_t, s_t, b_t*s_t), b_{t+1}) pairs from a list of sequence dicts."""
    xs, ys = [], []
    for seq in sequences:
        b = seq["b"].astype(np.float32)
        s = seq["s"].astype(np.float32)
        b_prev = b[:-1]
        s_prev = s[:-1]
        xs.append(np.stack([b_prev, s_prev, b_prev * s_prev], axis=1))
        ys.append(b[1:])
    return np.concatenate(xs), np.concatenate(ys)


def train_oracle_predictor(data, oracle_ss):
    """Train an oracle predictor on pooled train_A + train_B using (b_t, s_t) → b_{t+1}.

    Parameters
    ----------
    data : dict from generate_all_data
    oracle_ss : SeedSequence

    Returns
    -------
    model : OraclePredictor (trained)
    """
    seed = int(oracle_ss.generate_state(1)[0]) % (2**31)
    torch.manual_seed(seed)

    x, y = _make_oracle_pairs(data["train_A"] + data["train_B"])
    x_t = torch.from_numpy(x)
    y_t = torch.from_numpy(y)

    model = OraclePredictor()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(x_t)
    batch_size = 512
    for epoch in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            logits = model(x_t[idx])
            loss = loss_fn(logits, y_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


def eval_oracle_predictor(model, test_sequences):
    """Evaluate oracle predictor on test sequences.

    Returns
    -------
    dict with keys: nll (nats), accuracy
    """
    x, y = _make_oracle_pairs(test_sequences)
    x_t = torch.from_numpy(x)
    y_t = torch.from_numpy(y)

    with torch.no_grad():
        logits = model(x_t)
        nll = nn.functional.binary_cross_entropy_with_logits(
            logits, y_t, reduction="mean"
        ).item()
        preds = (logits > 0).float()
        accuracy = (preds == y_t).float().mean().item()

    return {"nll": float(nll), "accuracy": float(accuracy)}


# --- Bayes-Optimal Filter (analytic, no training) ---


def bayes_optimal_nll(test_sequences, p_s_stay, epsilon):
    """Compute Bayes-optimal NLL for a history-based predictor with known parameters.

    Runs an exact Bayesian filter to track P(s_t=0 | b_{0:t}), then computes
    the predicted P(b_{t+1} | b_{0:t}) and its NLL.

    Parameters
    ----------
    test_sequences : list of dicts with 'b' arrays
    p_s_stay : float
        P(s stays same) for this environment.
    epsilon : float
        Coupling strength.

    Returns
    -------
    dict with keys: nll (nats), accuracy
    """
    p_b_stay = P_B_STAY
    total_nll = 0.0
    total_correct = 0
    total_steps = 0

    for seq in test_sequences:
        b = seq["b"]
        T = len(b) - 1

        # Initialize belief: P(s_0=0) = 0.5 (uniform prior)
        p_s0 = 0.5

        for t in range(T):
            # Current belief: P(s_t=0 | b_{0:t}) = p_s0

            # Predict: P(b_{t+1} flips | b_{0:t})
            # P(flip) = P(s_t=0)*P(flip|s=0) + P(s_t=1)*P(flip|s=1)
            p_flip_s0 = 1.0 - (p_b_stay + epsilon)
            p_flip_s1 = 1.0 - (p_b_stay - epsilon)
            p_flip = p_s0 * p_flip_s0 + (1 - p_s0) * p_flip_s1

            # P(b_{t+1}=1 | b_{0:t})
            p_b1 = float(b[t]) * (1 - p_flip) + (1 - float(b[t])) * p_flip
            p_b1 = max(min(p_b1, 1 - 1e-12), 1e-12)

            # NLL contribution
            actual = float(b[t + 1])
            nll_step = -(actual * np.log(p_b1) + (1 - actual) * np.log(1 - p_b1))
            total_nll += nll_step

            # Accuracy
            pred = 1.0 if p_b1 > 0.5 else 0.0
            if pred == actual:
                total_correct += 1
            total_steps += 1

            # Update belief using observation b[t+1]
            # Did b flip?
            flipped = b[t + 1] != b[t]

            if flipped:
                lik_s0 = p_flip_s0
                lik_s1 = p_flip_s1
            else:
                lik_s0 = 1 - p_flip_s0
                lik_s1 = 1 - p_flip_s1

            # Posterior P(s_t=0 | b_{0:t+1})
            post_s0 = p_s0 * lik_s0
            post_s1 = (1 - p_s0) * lik_s1
            p_s0_post = post_s0 / (post_s0 + post_s1)

            # Predict next s: P(s_{t+1}=0 | b_{0:t+1})
            p_s0 = p_s_stay * p_s0_post + (1 - p_s_stay) * (1 - p_s0_post)

    return {
        "nll": float(total_nll / total_steps),
        "accuracy": float(total_correct / total_steps),
    }
