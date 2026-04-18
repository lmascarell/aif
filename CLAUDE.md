# Project: Predictive Success vs Hidden-Structure Recovery (v2 — Coupled)

## What this is

An experiment demonstrating that an agent can predict near-optimally from blanket observations while remaining blind to hidden generative structure — even when that structure genuinely influences observations. Two structurally distinct hidden environments share identical first-order blanket dynamics via a coupling parameter ε. Six predictors (first-order, GRU, per-env GRU, flip-indicator GRU, Bayes filter, oracle) and two classifiers probe three layers of statistical structure.

## Project structure

```
src/
  __init__.py          # empty
  envs.py              # Markov chain environments, generate_sequence(epsilon=), verify_observational_equivalence(), estimate_conditional_flip_probs()
  data.py              # generate_all_data(epsilon=) — train/test splits for both envs
  predictor.py         # 6 predictors: first-order LR, GRU (pooled), GRU (per-env), flip-indicator GRU, oracle, Bayes filter
  classifier.py        # Feature LR + GRU classifiers, ROC AUC, bootstrap CI
  diagnostics.py       # Transition matrix estimation, conditional P(b'|b,s) estimation
  plots.py             # 5 matplotlib figures (prediction, identification, transitions, prediction sweep, classification sweep)
tests/
  test_envs.py         # 11 tests: 6 original + 5 coupled-environment tests
scripts/
  run_experiment.py    # Epsilon sweep orchestrator with --epsilon-values, --seq-length, --seed
outputs/               # Generated: per-epsilon dirs (metrics.json, fig1-3), sweep_metrics.json, fig4-5 sweep plots
```

## Environment design

- **Blanket chain (b):** P(b stays) = 0.9 baseline, modulated by coupling ε
- **Hidden chain (s):** Env A: P(s stays) = 0.9 (sticky); Env B: P(s stays) = 0.1 (volatile)
- **Coupling:** P(b flips | s=0) = 0.10 - ε, P(b flips | s=1) = 0.10 + ε
- **Marginal invariance:** P(b flips) = 0.5·(0.10-ε) + 0.5·(0.10+ε) = 0.10 regardless of ε
- Constants in `src/envs.py`: `P_B_STAY=0.9`, `P_S_STAY_A=0.9`, `P_S_STAY_B=0.1`
- At ε=0 (default), b and s are independent (backward-compatible with v1)

## RNG hierarchy

```
SeedSequence(--seed)
  └─ spawn[i] per epsilon → eps_ss
      ├─ spawn[0] → data_ss
      │   ├─ spawn[0] → env_A_ss → spawn[i] per seq → spawn[0]=b_rng, spawn[1]=s_rng
      │   └─ spawn[1] → env_B_ss → spawn[i] per seq → spawn[0]=b_rng, spawn[1]=s_rng
      ├─ spawn[1] → predictor_ss → spawn[0]=fo_ss, [1]=gru_ss, [2]=oracle_ss, [3]=gru_a_ss, [4]=gru_b_ss, [5]=flip_gru_ss
      ├─ spawn[2] → classifier_ss → spawn[0]=lr_ss, spawn[1]=gru_ss
      ├─ spawn[3] → verify_ss
      └─ spawn[4] → bootstrap_ss
```

## Key results (seed 0, T=200)

### Prediction NLL (Env A) across epsilon sweep

| ε | 1st-Order | GRU pool | GRU/env | Bayes Filter | Oracle |
|---|-----------|----------|---------|-------------|--------|
| 0.00 | 0.323 | 0.323 | 0.323 | 0.323 | 0.323 |
| 0.06 | 0.329 | 0.329 | 0.328 | 0.328 | 0.308 |
| 0.10 | 0.330 | 0.327 | 0.322 | 0.321 | 0.262 |

### Classification accuracy across epsilon

| ε | Feature LR | GRU Classifier |
|---|-----------|----------------|
| 0.00 | 0.528 | 0.515 |
| 0.06 | 0.500 | 0.505 |
| 0.08 | 0.645 | 0.675 |
| 0.10 | 0.758 | 0.850 |

### Core findings

1. **First-order NLL invariant** to ε (~0.325 at all coupling strengths)
2. **Oracle NLL drops** 0.325 → 0.262 (21% improvement at ε=0.10), proving coupling is real
3. **Bayes filter (theoretical ceiling for history)** improves only 0.008 nats (2.5%) — history captures ~13% of oracle's advantage
4. **Per-env GRU matches Bayes filter** (~90%), confirming GRU can learn belief tracking
5. **Pooled GRU captures ~38%** of Bayes ceiling — meta-learning tax from not knowing env
6. **Classification succeeds before prediction improves** — inverted hierarchy from expected

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/                                         # 11 tests, all pass
python scripts/run_experiment.py --seed 0             # ~15 min, outputs to outputs/
python scripts/run_experiment.py --seed 0 --seq-length 50 --epsilon-values "0.00,0.10"  # quick test
```

## Development notes

- Python 3.13+ / NumPy 2.x: use `np.trapezoid` not `np.trapz` (removed in NumPy 2)
- `sys.path.insert` used in scripts/ and tests/ for `src/` imports (no package install needed)
- All code passes `black --check` and `ruff check`
- Feature normalization (standardize by train mean/std) applied before LR classifier training
- Oracle uses `nn.Linear(3, 1)` on `(b_t, s_t, b_t*s_t)` — interaction term is required because s's effect on b reverses sign depending on b (XOR-like)
- Bayes filter is analytic (no training) — runs exact Bayesian belief tracking with known env parameters
