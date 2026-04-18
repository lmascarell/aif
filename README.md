# Predictive Opacity: When Prediction and Identification Come Apart

## Claim

An agent can achieve near-optimal predictive accuracy from partial (blanket) observations while being fundamentally unable to recover the hidden structure generating those observations. Predictive success does not imply structural identification.

## Construction

Two environments (A and B) share a binary blanket chain **b** (observable) coupled to a binary hidden-mode chain **s** (unobservable) via a parameter ε:

- **Coupling:** P(b flips | s=0) = 0.10 - ε, P(b flips | s=1) = 0.10 + ε
- **Marginal invariance:** P(b flips) = 0.10 regardless of ε (since P(s=0) = P(s=1) = 0.5)
- **Hidden-mode dynamics:** Env A has P(s stays) = 0.9 (sticky); Env B has P(s stays) = 0.1 (volatile)

At ε=0 the chains are independent (v1 baseline). At ε>0, the hidden state genuinely influences blanket transitions, but the first-order blanket statistics remain identical across environments.

## Results

### Three-layer statistical hierarchy (v2, seed 0, ε=0.10)

| Layer | What | NLL (nats) | Improvement |
|-------|------|-----------|-------------|
| 1. First-order marginal | P(b flips)=0.10 | 0.315 | — |
| 2. Temporal structure | Bayes filter | 0.306 | 0.009 (3%) |
| 3. Hidden state | Oracle | 0.248 | 0.067 (21%) |

History captures only **13%** of what direct hidden-state access provides. The remaining 87% is predictively opaque from blanket observations.

### Classification vs prediction

| ε | Feature LR | GRU Classifier | Bayes filter gain |
|---|-----------|----------------|-------------------|
| 0.00 | 0.487 | 0.535 | 0.000 nats |
| 0.06 | 0.627 | 0.583 | 0.001 nats |
| 0.10 | 0.775 | 0.887 | 0.009 nats |

Classification (aggregate distributional detection) succeeds well before prediction (per-step belief tracking) materially improves.

### Fisher information (v3, seed 0)

Blanket Fisher I(k) measures sensitivity of k-step history predictions to the hidden-environment parameter α = P(s stays).

| ε | k=1 | k=2 | k=4 | k=8 | k=16 |
|---|-----|-----|-----|-----|------|
| 0.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.04 | 0.000 | 0.001 | 0.008 | 0.026 | 0.036 |
| 0.10 | 0.000 | 0.032 | 0.286 | 0.909 | 1.085 |

Key findings:

- **Fisher(k=1) = 0 exactly** at all ε — the one-step blanket is provably blind to α
- **Fisher saturates near k ≈ τ_s** (autocorrelation time of s ≈ 10 steps)
- **Fisher scales as ε⁴** (not ε² as initially predicted) — two ε-dependent factors in the score multiply
- **History classifier ≈ chance** despite large Fisher at k=16 — per-step KL divergence is only 0.036 nats, too small for reliable classification from short windows

## How to reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run tests
pytest tests/                              # 22 tests (11 env + 11 Fisher)

# Run v2 experiment
python scripts/run_experiment.py --seed 0  # ~15 min, outputs to outputs/

# Run v3 Fisher extension
python scripts/run_fisher_sweep.py --seed 0  # ~8 min, outputs to results/
```

## Project structure

```
src/
  envs.py              # Markov chain environments, sequence generation
  data.py              # Train/test split generation
  predictor.py         # 6 predictors: first-order, GRU, per-env GRU, flip-GRU, oracle, Bayes filter
  classifier.py        # Feature LR + GRU classifiers
  diagnostics.py       # Transition matrix estimation
  plots.py             # v2 plots (prediction, identification, transitions, sweeps)
  fisher.py            # Windowed forward filter, Fisher Option A + B
  higher_order_stats.py # Two-step transitions, autocorrelation, run-lengths
  history_classifier.py # History-window classifier
  fisher_plots.py      # v3 plots (Fisher vs ε/k, classification, NLL gains, higher-order)
scripts/
  run_experiment.py    # v2 epsilon sweep
  run_fisher_sweep.py  # v3 Fisher extension sweep
  run_verification.py  # Standalone one-step marginal check
tests/
  test_envs.py         # 11 environment tests
  test_fisher.py       # 11 Fisher tests (including brute-force filter validation)
outputs/               # v2 results
results/               # v3 results: fisher_sweep.json, 5 PNGs, INTERPRETATION.md
```

## Summary

This experiment demonstrates a precise hierarchy of statistical access from blanket observations. Two structurally distinct hidden environments share identical first-order blanket dynamics (verified empirically, confirmed at the Fisher level with I(k=1) = 0 exactly). Longer blanket histories break this degeneracy — Fisher information grows monotonically with history window length k, saturating near the hidden state's autocorrelation time. Yet this temporal accumulation captures only ~13% of the predictive value available from direct hidden-state access. The Fisher-classifier disconnect (large Fisher at k=16 but classifier accuracy at chance) is explained by the tiny per-step KL divergence (0.036 nats): sensitivity is high, but evidence accumulates slowly.
