"""Data generation: train/test splits for both environments."""

from src.envs import P_B_STAY, P_S_STAY_A, P_S_STAY_B, generate_sequence


def generate_all_data(data_ss, T=50, n_train=1000, n_test=200, epsilon=0.0):
    """Generate train and test sequences for both environments.

    Parameters
    ----------
    data_ss : SeedSequence
        Branch of the root seed sequence for data generation.
    T : int
        Number of transitions per sequence (sequence length is T+1).
    n_train, n_test : int
        Number of sequences per environment.
    epsilon : float
        Coupling strength between s and b. Default 0.0.

    Returns
    -------
    dict with keys: train_A, test_A, train_B, test_B, T, epsilon
        Each *_A / *_B value is a list of dicts with 'b' and 's' ndarrays.
    """
    env_a_ss, env_b_ss = data_ss.spawn(2)

    def _gen(env_ss, p_s_stay, n):
        children = env_ss.spawn(n)
        seqs = []
        for child in children:
            b, s = generate_sequence(T, P_B_STAY, p_s_stay, child, epsilon=epsilon)
            seqs.append({"b": b, "s": s})
        return seqs

    n_total = n_train + n_test
    all_a = _gen(env_a_ss, P_S_STAY_A, n_total)
    all_b = _gen(env_b_ss, P_S_STAY_B, n_total)

    return {
        "train_A": all_a[:n_train],
        "test_A": all_a[n_train:],
        "train_B": all_b[:n_train],
        "test_B": all_b[n_train:],
        "T": T,
        "epsilon": epsilon,
    }
