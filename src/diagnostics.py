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


def estimate_conditional_transitions(data):
    """Estimate P(b'=1 | b, s) for all (b, s) combos per environment.

    Returns
    -------
    dict with keys: env_A, env_B
        Each value is a dict mapping (b, s) tuples to P(b'=1 | b, s).
    """
    results = {}
    for label, key_prefix in [("A", "train_A"), ("B", "train_B")]:
        seqs = data[key_prefix]
        counts = {}
        totals = {}
        for bval in [0, 1]:
            for sval in [0, 1]:
                counts[(bval, sval)] = 0
                totals[(bval, sval)] = 0

        for seq in seqs:
            b, s = seq["b"], seq["s"]
            for bval in [0, 1]:
                for sval in [0, 1]:
                    mask = (b[:-1] == bval) & (s[:-1] == sval)
                    totals[(bval, sval)] += mask.sum()
                    counts[(bval, sval)] += (b[1:][mask] == 1).sum()

        env_result = {}
        for key in counts:
            if totals[key] > 0:
                env_result[f"P(b1|b={key[0]},s={key[1]})"] = float(
                    counts[key] / totals[key]
                )
            else:
                env_result[f"P(b1|b={key[0]},s={key[1]})"] = float("nan")

        results[f"env_{label}"] = env_result

    return results
