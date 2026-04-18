# Project: Predictive Success vs Hidden-Structure Recovery

## What this is

A minimal experiment demonstrating that an agent can predict optimally from partial (blanket) observations while being unable to recover the hidden generative structure. Two structurally distinct hidden environments share identical blanket-observation dynamics. A predictor succeeds on both; classifiers cannot tell them apart.

## Project structure

```
src/
  __init__.py          # empty
  envs.py              # Markov chain environments, generate_sequence(), verify_observational_equivalence()
  data.py              # generate_all_data() — train/test splits for both envs
  predictor.py         # Logistic regression predictor (b_t → b_{t+1})
  classifier.py        # Feature LR + GRU classifiers, ROC AUC, bootstrap CI
  diagnostics.py       # Transition matrix estimation (per-sequence counting)
  plots.py             # 3 matplotlib figures (prediction, identification, transitions)
tests/
  test_envs.py         # 6 tests: stickiness, volatility, blanket dynamics, equivalence, independence, reproducibility
scripts/
  run_experiment.py    # End-to-end experiment orchestrator
outputs/               # Generated: metrics.json, fig1/2/3 PNGs
```

## Environment design

- **Blanket chain (b):** P(b stays) = 0.9 — identical in both envs
- **Hidden chain (s):** Env A: P(s stays) = 0.9 (sticky); Env B: P(s stays) = 0.1 (volatile)
- b and s are **independent** — guaranteed structurally via separate RNGs
- Constants in `src/envs.py`: `P_B_STAY=0.9`, `P_S_STAY_A=0.9`, `P_S_STAY_B=0.1`

## RNG hierarchy

```
SeedSequence(--seed)
  ├─ spawn[0] → data_ss
  │   ├─ spawn[0] → env_A_ss → spawn[i] per sequence → spawn[0]=b_rng, spawn[1]=s_rng
  │   └─ spawn[1] → env_B_ss → spawn[i] per sequence → spawn[0]=b_rng, spawn[1]=s_rng
  ├─ spawn[1] → predictor_ss → torch.manual_seed(...)
  ├─ spawn[2] → classifier_ss → spawn[0]=lr_ss, spawn[1]=gru_ss
  ├─ spawn[3] → verify_ss
  └─ spawn[4] → bootstrap_ss
```

## Key results (seed 0)

| Metric | Value |
|--------|-------|
| Predictor accuracy (A/B) | 0.899 / 0.898 |
| Predictor NLL (A/B) | 0.327 / 0.329 nats |
| Bayes-optimal NLL | ~0.325 nats |
| Feature LR classifier acc | 0.528, CI [0.480, 0.573] |
| GRU classifier acc | 0.485, CI [0.440, 0.535] |
| Max blanket matrix diff | 0.0006 |

Predictor is near Bayes-optimal. Both classifier CIs contain 0.5 (chance). Training accuracies ~51-52% confirm convergence — no signal to learn.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/                              # 6 tests, all pass
python scripts/run_experiment.py --seed 0  # ~30s, outputs to outputs/
```

## Development notes

- Python 3.13+ / NumPy 2.x: use `np.trapezoid` not `np.trapz` (removed in NumPy 2)
- `sys.path.insert` used in scripts/ and tests/ for `src/` imports (no package install needed)
- All code passes `black --check` and `ruff check`
- Feature normalization (standardize by train mean/std) applied before LR classifier training
- Classifier training accuracy logged to rule out "undertrained" objection
