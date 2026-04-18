# TASK: Predictive Opacity — When Prediction and Identification Come Apart

> **Status:** Complete. See also [FISHER_TASK.md](FISHER_TASK.md) for the v3 Fisher information extension.

## Objective

Demonstrate empirically that an agent can achieve near-optimal prediction from blanket observations while remaining blind to hidden generative structure — even when that structure **genuinely influences** the observations. This extends the v1 result (where b and s were independent) to a non-trivial regime with real coupling.

The experiment reveals **three layers of statistical structure**, each accessible to different levels of inference:

1. **First-order marginal** — identical across environments, accessible to any predictor
2. **Temporal structure** — differs between environments, accessible to classifiers and (modestly) to history-based predictors
3. **Instantaneous hidden state** — accessible only with direct observation of s

The core finding: layer 3 is **6x richer** than layer 2. Most of the hidden state's predictive value is inaccessible from blanket observations.

---

## Environment specification

The hidden state is `(b_t, s_t)` where `b_t` is observed and `s_t` is hidden.

### Coupling (v2)

A parameter ε ∈ [0, 0.10] controls how much s influences b's transitions:

- `P(b flips | s=0) = 0.10 - ε`  (s=0 stabilizes b)
- `P(b flips | s=1) = 0.10 + ε`  (s=1 destabilizes b)

**Marginal invariance:** Since P(s=0) = P(s=1) = 0.5 (symmetric chain), the marginal `P(b flips) = 0.10` regardless of ε. First-order blanket statistics are identical across environments at all coupling strengths.

**Higher-order differences:** In Env A (sticky s), b shows regime-switching. In Env B (volatile s), modes average out rapidly. This affects run-length distributions, autocorrelation at lag > 1, etc.

### Hidden-mode dynamics

- **Env A — sticky:** `P(s stays) = 0.9` (s stays ~10 steps)
- **Env B — volatile:** `P(s stays) = 0.1` (s flips ~every step)

### Backward compatibility

At ε=0, b and s are independent, recovering the v1 setup. Same RNG draw order ensures bit-identical output.

---

## Predictors (6 total)

| Predictor | Input | Architecture | What it tests |
|-----------|-------|-------------|---------------|
| First-order | b_t | `nn.Linear(1,1)` | Baseline: first-order marginal |
| GRU (pooled) | b_{0:t} | GRU(1,32) → Linear(32,1), pooled A+B | History exploitation with meta-learning burden |
| GRU (per-env) | b_{0:t} | Same architecture, trained per-env | History exploitation without meta-learning |
| Flip-GRU | flips_{0:t} | GRU on flip indicators | Effect of reparametrization |
| Oracle | (b_t, s_t, b_t·s_t) | `nn.Linear(3,1)` | Upper bound: direct hidden state access |
| Bayes filter | b_{0:t} + known params | Exact Bayesian belief tracking | Theoretical ceiling for history-based prediction |

---

## Classifiers (2 total)

1. **Feature LR:** Logistic regression on `[mean, switches, first, last, run_mean, run_var]`
2. **GRU classifier:** GRU(1,16) → Linear(16,1), trained on raw b sequences

---

## Key results (seed 0, T=200)

### Three-layer hierarchy

| Layer | What | NLL at ε=0.10 | Improvement over 1st-order |
|-------|------|--------------|---------------------------|
| 1. First-order marginal | P(b flips)=0.10 | 0.315 | — |
| 2. Temporal structure | Bayes filter | 0.306 | 0.009 nats (2.9%) |
| 3. Hidden state | Oracle | 0.248 | 0.067 nats (21%) |

History captures only **13%** of what the hidden state provides. The remaining 87% is predictively opaque.

### Classification vs prediction inversion

- At ε=0.08: GRU classifier reaches 74% accuracy, but GRU prediction improves by only 0.001 nats
- At ε=0.10: GRU classifier reaches 89% accuracy, but Bayes filter improves by only 0.009 nats

Classification (aggregate distributional detection) succeeds well before prediction (per-step belief tracking) materially improves.

### GRU diagnostic results

- **Per-env GRU matches Bayes filter** (captures ~90% of ceiling) → GRU CAN learn belief tracking
- **Pooled GRU captures ~38%** of ceiling → meta-learning tax costs ~60% of available improvement
- **Flip-GRU ≈ pooled GRU** → reparametrization doesn't help

---

## Deliverables

```
.
├── TASK.md                         # this file
├── CLAUDE.md                       # project context for AI assistants
├── requirements.txt                # numpy, torch, matplotlib, pytest, ruff, black
├── src/
│   ├── __init__.py
│   ├── envs.py                     # generate_sequence(epsilon=), verify_observational_equivalence(), estimate_conditional_flip_probs()
│   ├── data.py                     # generate_all_data(epsilon=)
│   ├── predictor.py                # 6 predictors: train/eval for each + Bayes filter
│   ├── classifier.py               # Feature LR + GRU classifiers
│   ├── diagnostics.py              # Transition matrices + conditional P(b'|b,s)
│   └── plots.py                    # 5 figures
├── scripts/
│   └── run_experiment.py           # Epsilon sweep with --epsilon-values, --seq-length, --seed
├── tests/
│   └── test_envs.py                # 11 tests (6 original + 5 coupled)
└── outputs/                        # Generated by run_experiment.py
    ├── eps_0.00/                    # Per-epsilon: metrics.json, fig1-3
    ├── eps_0.02/ ...
    ├── sweep_metrics.json           # All epsilon results
    ├── fig4_prediction_sweep.png    # NLL vs ε for all predictors
    └── fig5_classification_sweep.png # Classification accuracy vs ε
```

---

## Tests (`tests/test_envs.py`)

11 tests total, runnable via `pytest tests/`:

### Original (v1) — pass at ε=0

1. `TestEnvA::test_hidden_mode_stickiness` — P(s stays) ≈ 0.9
2. `TestEnvB::test_hidden_mode_volatility` — P(s stays) ≈ 0.1
3. `TestBlanketDynamics::test_blanket_dynamics_match_spec` — P(b stays) ≈ 0.9
4. `TestObservationalEquivalence::test_observational_equivalence` — blanket matrices agree within 0.005
5. `TestIndependence::test_independence_of_b_and_s` — P(b'|b,s) ≈ P(b'|b)
6. `TestReproducibility::test_reproducibility` — same seed = bit-identical output

### Coupled (v2)

7. `TestCoupledFlipRates` — at ε=0.06, P(flip|s=0) ≈ 0.04, P(flip|s=1) ≈ 0.16
8. `TestMarginalInvariance` — P(b stays) ≈ 0.9 for all ε ∈ {0.00, 0.02, 0.04, 0.06, 0.08}
9. `TestCoupledDependence` — at ε=0.06, flip rate gap > 0.08
10. `TestCoupledObservationalEquivalence` — at ε=0.06, first-order blanket matrices agree within 0.005
11. `TestBackwardCompatibility` — ε=0 output is bit-identical to calling without ε

---

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/                                         # 11 tests
python scripts/run_experiment.py --seed 0             # full sweep (~15 min)
```

---

## Acceptance criteria

- [x] `pytest tests/` — 11 tests pass
- [x] `black --check src/ scripts/ tests/` passes
- [x] `ruff check src/ scripts/ tests/` passes
- [x] `run_experiment.py --seed 0` runs end-to-end
- [x] First-order NLL ≈ 0.325 at all ε (marginal invariance)
- [x] Oracle NLL decreases with ε (coupling is real)
- [x] Bayes filter is between first-order and oracle
- [x] Per-env GRU ≈ Bayes filter (architecture validation)
- [x] Classifier CIs contain 0.5 at ε=0; accuracy rises at higher ε
- [x] Backward compatibility: ε=0 produces bit-identical sequences to v1
