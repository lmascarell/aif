# TASK: Toy Experiment — Predictive Success vs. Hidden-Structure Recovery under Partial Observation

## Objective

Implement a minimal, reproducible toy experiment supporting a single empirical claim:

> An agent can achieve accurate prediction from partial observations while still failing to recover the hidden structure that generates those observations.

Construct **two structurally distinct hidden environments** that induce **identical blanket-observation processes**. Show that (1) a predictor trained on blanket observations forecasts well in both, and (2) the hidden environment is not recoverable from blanket sequences, so predictive success at the blanket does not imply learning of hidden structure.

This is a conceptual demonstration. Prefer clarity over sophistication.

---

## Deliverables

Produce the following files under the repo root:

```
.
├── TASK.md                         # this file
├── README.md                       # short writeup, see §Writeup
├── requirements.txt                # pinned minimal deps
├── src/
│   ├── __init__.py
│   ├── envs.py                     # Env A and Env B generators
│   ├── data.py                     # dataset construction, seeding
│   ├── predictor.py                # next-obs predictor (train + eval)
│   ├── classifier.py               # env-identification classifier
│   ├── diagnostics.py              # hidden vs blanket transition matrices
│   └── plots.py                    # figure generation
├── scripts/
│   └── run_experiment.py           # single entry point, runs everything
├── results/
│   ├── metrics.json                # all numerical results
│   ├── fig1_prediction.png         # Plot 1
│   ├── fig2_identification.png     # Plot 2
│   └── fig3_transitions.png        # Plot 3
└── tests/
    └── test_envs.py                # sanity checks, see §Tests
```

A single command must reproduce all results and figures:

```bash
python scripts/run_experiment.py --seed 0
```

---

## Environment specification

The hidden state has **two components**:

- `b_t ∈ {0,1}` — the blanket bit (this is what the agent observes)
- `s_t ∈ {0,1}` — a hidden internal mode (never observed, never emitted)

The full hidden state is `z_t = (b_t, s_t)`, so each environment is a 4-state Markov chain over `{0,1} × {0,1}`. The agent only receives `b_t`.

### Shared blanket dynamics (identical in both envs)

`b_t` evolves as a sticky Markov-1 chain, **independently of `s_t`**:

- `P(b_{t+1} = b_t) = 0.9`
- `P(b_{t+1} ≠ b_t) = 0.1`

Because `b_{t+1}` depends only on `b_t` (and not on `s_t`), the marginal distribution over blanket sequences is fully determined by this rule and is identical across both environments.

### Hidden-mode dynamics (differ between envs)

`s_t` evolves as its own Markov-1 chain, independently of `b_t`:

- **Environment A — persistent mode:** `P(s_{t+1} = s_t) = 0.9`
- **Environment B — volatile mode:** `P(s_{t+1} = s_t) = 0.1`

### Initial conditions

Both envs: `b_0 ~ Bernoulli(0.5)`, `s_0 ~ Bernoulli(0.5)`, drawn independently.

### Why this construction works

The joint hidden process `(b_t, s_t)` factorizes as a product of two independent chains: the `b`-chain and the `s`-chain. The emission is `observation = b_t`, i.e. the projection onto the first coordinate. Marginalizing out `s_t` leaves exactly the `b`-chain, which is identical in A and B. So the two environments are **observationally equivalent** at the blanket: the distribution over blanket sequences is the same.

They are nonetheless **structurally distinct**: the hidden mode `s_t` is a real, time-varying degree of freedom whose dynamics differ substantially between A (timescale ~10 steps) and B (timescale ~1 step). This is not a relabeling of the hidden state — `s_t` is genuinely present, genuinely evolving, and genuinely different across envs. It is simply invisible at the blanket.

This gives the experiment its edge. The agent's predictor can learn the blanket process perfectly in both envs, yet no analysis of blanket sequences can recover which `s`-dynamics generated them, because `s` leaves no trace at the blanket.

### Pre-implementation verification

`src/envs.py` must include `verify_observational_equivalence()` that estimates, from ≥100k steps of each env, the blanket transition matrix `P(b_{t+1} | b_t)` and asserts elementwise agreement to within 0.005. The test `test_observational_equivalence` in `tests/test_envs.py` must confirm this. If the check fails, the implementation is wrong — do not proceed to training.

---

## Data generation

- Sequence length: `T = 50`
- Train: 1000 sequences per env
- Test: 200 sequences per env
- Store per sequence: `b[0:T+1]`, `s[0:T+1]`, env label (`'A'` or `'B'`)
- Fixed seed, passed in from CLI, threaded through NumPy/torch generators explicitly (no reliance on global seeding)
- `s` is stored for diagnostics only — **never** passed to predictor or classifier

---

## Model 1 — Next-step blanket predictor

- Input: `b_t`. Target: `b_{t+1}`.
- Model: **logistic regression** (single weight + bias). A tiny MLP is acceptable but unnecessary — the optimal predictor under the true dynamics is Markov-1.
- Trained on **pooled** data from both envs. Do not train per-env.
- Loss: binary cross-entropy.
- Report on held-out test set, **separately for env A and env B**:
  - test cross-entropy (nats, base-e)
  - test accuracy
  - sticky baseline: accuracy of the rule "predict `b_{t+1} = b_t`"
- The Bayes-optimal next-step accuracy under the true dynamics is 0.9. The predictor should approach this in both envs.

---

## Model 2 — Environment classifier (the key negative result)

The classifier's job: given a blanket sequence `b[0:T+1]`, predict whether it came from Env A or Env B. If the environments are truly observationally equivalent, no classifier can beat chance.

Use **two** classifiers and report both — if only a weak classifier is near chance, one cannot rule out that a stronger model would succeed.

1. **Logistic regression on handcrafted features**:
   `[mean(b), num_switches, first_bit, last_bit, run_length_mean, run_length_var]`.
2. **Tiny GRU** (hidden size 16, 1 layer) over the sequence, final hidden state → linear → logit.

Train on 1000+1000 sequences, test on 200+200. Report:

- test accuracy for each classifier
- ROC-AUC for each classifier
- 95% CI on accuracy via bootstrap over the test set (1000 resamples)

Expected: both classifiers' accuracy CIs should overlap 0.5.

---

## Diagnostics (Plot 3 + table)

In `diagnostics.py`, estimate from the training data:

- **Hidden-mode** transition matrix `P(s_{t+1} | s_t)` for each env (should differ: ~0.9 stickiness in A, ~0.1 in B).
- **Blanket** transition matrix `P(b_{t+1} | b_t)` for each env (should match within sampling noise).

Render as a 2×2 grid of heatmaps (2 envs × {hidden-mode, blanket}). Save all four matrices to `results/metrics.json`.

This is the visual proof of "structurally distinct, observationally equivalent": the top row (hidden-mode transitions) differs starkly between A and B; the bottom row (blanket transitions) is indistinguishable.

---

## Plots

All figures: matplotlib only, no seaborn, saved at 150 dpi, tight layout, readable axis labels.

**Plot 1 — `fig1_prediction.png`.** Grouped bar: test cross-entropy (Env A, Env B) and test accuracy (Env A, Env B). Include the sticky baseline and the Bayes-optimal accuracy (0.9) as horizontal reference lines.

**Plot 2 — `fig2_identification.png`.** Bar plot with two bars (feature LR, GRU) showing env-classification accuracy with bootstrap 95% CI error bars. Dashed horizontal line at 0.5. Title: "Hidden-environment identity is not recoverable from blanket observations".

**Plot 3 — `fig3_transitions.png`.** 2×2 heatmap grid described above, each cell annotated with the estimated probability. The visual takeaway should be immediate: hidden-mode matrices differ, blanket matrices match.

---

## `metrics.json` schema

```json
{
  "seed": 0,
  "T": 50,
  "n_train_per_env": 1000,
  "n_test_per_env": 200,
  "predictor": {
    "env_A": {"nll": ..., "accuracy": ..., "sticky_baseline_acc": ...},
    "env_B": {"nll": ..., "accuracy": ..., "sticky_baseline_acc": ...},
    "bayes_optimal_acc": 0.9
  },
  "classifier": {
    "feature_lr":  {"accuracy": ..., "acc_ci95": [..., ...], "auc": ...},
    "gru":         {"accuracy": ..., "acc_ci95": [..., ...], "auc": ...}
  },
  "transitions": {
    "env_A": {"hidden_mode": [[...]], "blanket": [[...]]},
    "env_B": {"hidden_mode": [[...]], "blanket": [[...]]}
  },
  "observational_equivalence_check": {
    "env_A_blanket_P_stay": ...,
    "env_B_blanket_P_stay": ...,
    "max_abs_diff": ...
  }
}
```

---

## Tests (`tests/test_envs.py`)

Minimum required tests, runnable via `pytest tests/`:

1. `test_env_A_hidden_mode_stickiness`: over 50k steps, Env A's empirical `P(s_{t+1}=s_t)` within 0.01 of 0.9.
2. `test_env_B_hidden_mode_volatility`: over 50k steps, Env B's empirical `P(s_{t+1}=s_t)` within 0.01 of 0.1.
3. `test_blanket_dynamics_match_spec`: in both envs, empirical `P(b_{t+1}=b_t)` within 0.01 of 0.9.
4. `test_observational_equivalence`: Env A and Env B blanket transition matrices agree elementwise within 0.005 over 100k steps.
5. `test_independence_of_b_and_s`: in both envs, verify empirically that `P(b_{t+1} | b_t, s_t) ≈ P(b_{t+1} | b_t)` — i.e. `s` does not leak into `b`.
6. `test_reproducibility`: running data generation twice with the same seed produces bit-identical sequences.

---

## Writeup (`README.md`)

Keep under one page. Required sections:

1. **Claim.** One sentence restating the epistemic point.
2. **Construction.** The joint hidden state `(b_t, s_t)`, the shared blanket dynamics, the differing hidden-mode dynamics, and the observational-equivalence argument (independence of `b` and `s` implies the blanket marginal is identical in A and B).
3. **What the classifier test does and does not show.** Phrase the result as *"hidden-environment identity is not recoverable from blanket observations"*, which is a direct empirical finding, rather than the stronger *"the agent fails to recover all hidden structure"*, which is the broader claim the paper makes. The classifier result is evidence for the broader claim, not a direct measurement of it.
4. **Results.** Three sentences covering predictor performance, classifier performance, and what this implies.
5. **How to reproduce.** The single command.
6. **Suggested summary paragraph** (adjust numbers if needed):
   > We construct two hidden environments with distinct latent dynamics but matched blanket-observation statistics: each environment contains a hidden mode `s_t` whose timescale differs between them, but which does not influence the blanket bit `b_t`. A predictor trained only on blanket observations achieves near-Bayes-optimal next-step prediction in both environments, yet neither a feature-based classifier nor a small recurrent classifier can distinguish the environments above chance. This demonstrates that observational success at the blanket can coexist with failure to recover hidden structure.

Use these terms consistently, matching the source paper: *hidden environment, hidden structure, blanket observations, partial observation, predictive success, hidden-structure recovery, observationally equivalent, structurally distinct.*

---

## Acceptance criteria

Before declaring done, verify all of the following:

- [ ] `python scripts/run_experiment.py --seed 0` runs end-to-end with no errors, under 2 minutes on CPU.
- [ ] `pytest tests/` passes, including `test_observational_equivalence` and `test_independence_of_b_and_s`.
- [ ] `results/metrics.json` and all three PNGs exist and are non-empty.
- [ ] Predictor test accuracy ≥ 0.85 in both envs (close to the Bayes-optimal 0.9).
- [ ] Both env classifiers' bootstrap 95% CI on accuracy contains 0.5.
- [ ] Blanket transition matrices for A and B agree elementwise to within 0.02; hidden-mode transition matrices differ by at least 0.5 in at least one entry.
- [ ] README contains the "what the classifier test does and does not show" section.
- [ ] Repo is `black`-formatted and passes `ruff check`.

---

## Implementation constraints

- Python 3.11+. Deps: `numpy`, `torch` (CPU), `matplotlib`, `pytest`, `ruff`, `black`. Pin in `requirements.txt`.
- No hidden globals — all randomness flows from an explicit `rng = np.random.default_rng(seed)` and `torch.Generator`.
- No network calls, no dataset downloads.
- Do not use a large neural network. The GRU's only job is to be a second, more flexible classifier that still fails — if it succeeds, that is a real finding and must be investigated (likely a bug in the env construction violating `b ⊥ s`), not hidden.
- Keep each source file under ~150 lines. Comment the non-obvious parts, especially the independence argument in `envs.py`.
- Prefer a single `run_experiment.py` with a clear top-to-bottom flow over a framework.

---

## Notes for the implementing agent

Two things to be careful about:

1. **Independence of `b` and `s`.** The whole experiment rests on `b_{t+1}` being conditionally independent of `s_t` given `b_t`. If you accidentally couple them — e.g. by sampling the joint `(b_{t+1}, s_{t+1})` from a table that isn't the product of the two marginal transitions — the blanket processes will differ between envs and the negative result will fail. Implement `b`-transitions and `s`-transitions in two separate function calls with two separate RNG streams. Test 5 in the test suite is there specifically to catch this.

2. **The claim the experiment supports is narrower than the broader paper claim.** What the classifier result directly shows is that *the environment label* is not identifiable from blanket sequences. This is strong evidence for the broader claim that hidden structure is not learned from blanket observations, but the two statements are not identical. Preserve this distinction in the README. A reviewer who notices the gap and finds it acknowledged will treat the paper more generously than one who notices the gap and finds it papered over.