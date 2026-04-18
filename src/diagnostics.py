"""Transition matrix estimation from experimental data."""

import numpy as np


def estimate_all_transitions(data):
    """Estimate transition matrices per-sequence to avoid cross-boundary contamination.

    Returns
    -------
    dict with keys: env_A_hidden, env_A_blanket, env_B_hidden, env_B_blanket
        Each value is a 2x2 ndarray.
    """
    results = {}
    for label, key_prefix in [("A", "train_A"), ("B", "train_B")]:
        seqs = data[key_prefix]
        # Accumulate counts per-sequence
        hidden_counts = np.zeros((2, 2))
        blanket_counts = np.zeros((2, 2))

        for seq in seqs:
            b, s = seq["b"], seq["s"]
            for i in range(2):
                for j in range(2):
                    hidden_counts[i, j] += ((s[:-1] == i) & (s[1:] == j)).sum()
                    blanket_counts[i, j] += ((b[:-1] == i) & (b[1:] == j)).sum()

        # Normalize rows
        for mat in [hidden_counts, blanket_counts]:
            row_sums = mat.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            mat /= row_sums

        results[f"env_{label}_hidden"] = hidden_counts
        results[f"env_{label}_blanket"] = blanket_counts

    return results
