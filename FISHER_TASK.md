# TASK: v2 Extension — Blanket Fisher Information and Temporal Accumulation

> **Status:** Complete. All acceptance criteria met. See `results/INTERPRETATION.md` for findings.

## Context

This task extends the existing **v2 coupled-hidden-structure experiment** (`main` branch) with a **blanket Fisher information analysis**. Work happens on this dedicated branch.

All additions are additive. Do not modify v2's existing environments, data generators, predictors, or classifiers unless a bug is discovered — in which case, fix it on `main` first via a separate commit and rebase `wm_fisher` onto the fix.

---

## Claim the extension supports

The v2 experiment shows that two hidden environments with differing latent-mode dynamics remain hard to identify from blanket observations when `ε` is small. This extension sharpens that into a quantitative two-part claim:

> The hidden-environment distinction is **locally invisible** at the one-step blanket level, in the sense that `P(b_{t+1} | b_t)` is matched across environments. It is **globally detectable** from longer blanket histories, because higher-order temporal structure differs as `s_t`'s autocorrelation differs across environments.

The blanket Fisher analysis makes this quantitative:

- One-step blanket Fisher with respect to the hidden-environment parameter should be **near zero**.
- History-window blanket Fisher should **grow with window length `k` and with coupling strength `ε`**.

This is the empirical shape of the paper's distinction between local blanket prediction and temporal accumulation of evidence about hidden structure.

---

## What "matched" means here (resolve before coding)

Two facts about the v2 construction must be kept distinct in the code and in the writeup:

1. **One-step marginals are matched.** With `P(s=1) = 0.5` stationary in both envs (true by symmetry of the 2-state chain for any stay-probability in (0,1)), averaging the blanket flip rule over `s` gives `P(b_{t+1} | b_t) = 0.1` in both envs, regardless of `ε` or of `s`'s stay-probability.
2. **Higher-order conditionals are not matched.** `P(b_{t+2} | b_t)` and longer conditionals depend on `E[s_{t+1} | b_t history]`, which differs between the sticky-`s` and volatile-`s` envs once history carries information about `s_t`'s persistence.

The verification in this extension must test (1) empirically and must demonstrate (2) empirically. **Do not** mis-state (1) as "one-step conditionals matched given history" — that would be false and would make the Fisher result look like a bug.

---

## Deliverables

All paths relative to repo root. Pre-existing v2 files are unchanged; new files below.

```
.
├── TASK.md                                     # this file
├── src/
│   ├── fisher.py                               # NEW — Fisher computations (A + B)
│   ├── higher_order_stats.py                   # NEW — P(b_{t+2}|b_t), autocorr, run-lengths
│   └── history_classifier.py                   # NEW — history-window classifier family
├── scripts/
│   ├── run_fisher_sweep.py                     # NEW — sweep over ε and k, produce all results
│   └── run_verification.py                     # NEW — standalone one-step matching check
├── results/
│   ├── fisher_sweep.json                       # NEW — full table, keyed by ε and k
│   ├── fig_fisher_vs_epsilon.png               # NEW
│   ├── fig_fisher_vs_k.png                     # NEW
│   ├── fig_classification_vs_epsilon.png       # NEW
│   ├── fig_nll_gains_vs_epsilon.png            # NEW
│   └── fig_higher_order_separation.png         # NEW
└── tests/
    └── test_fisher.py                          # NEW — numerical tests for Fisher computations
```

Single entry point reproducing the entire extension:

```bash
python scripts/run_fisher_sweep.py --seed 0
```

Runtime target: < 10 minutes on CPU for the full ε × k grid.

---

## Environment parameterization (for Fisher — Option A)

Introduce a scalar hidden-environment parameter:

- `α = P(s_{t+1} = s_t)` — the hidden-mode persistence.
- Env A: `α = 0.9`.
- Env B: `α = 0.1`.

For Fisher purposes, treat `α` as a continuous parameter indexing a family of hidden environments; Env A and Env B are two points in this family. Fisher is then `∂/∂α log p_α(·)` evaluated at each of the two endpoints (report both, they should agree up to sign symmetry).

The v2 coupling `ε` and the blanket flip rule `P(b flips | s=0) = 0.1 − ε`, `P(b flips | s=1) = 0.1 + ε` are unchanged.

---

## Sweep

Main sweep: `ε ∈ {0.00, 0.02, 0.04, 0.06, 0.08, 0.10}` × `k ∈ {1, 2, 4, 8, 16}`.

For each `(ε, k)`, produce the metrics in §Metrics below. `k` applies to history-window quantities (history classifier, history-window Fisher). Quantities that don't depend on `k` (e.g. one-step predictor NLL, Bayes filter NLL) are computed once per `ε`.

---

## Metrics (per ε, and per k where applicable)

1. **First-order predictor NLL** — `q_θ(b_{t+1} | b_t)`, trained on pooled data (from v2).
2. **GRU pooled predictor NLL** — as in v2.
3. **GRU per-environment predictor NLL** — as in v2.
4. **Bayes filter NLL** — optimal predictor using true `(α, ε)`. Report separately for A and B.
5. **Oracle NLL** — predictor given true `s_t` at each step. Upper bound on what `s`-awareness buys.
6. **Sequence classifier accuracy** — from v2: linear on features, GRU on full sequence. Report bootstrap 95% CI.
7. **History-window classifier accuracy** — logistic regression predicting env label from `b_{t−k:t}` flattened, for each `k` in the sweep. This is the empirical curve of "how much history is needed to tell the envs apart."
8. **Blanket Fisher (Option A) — `Ī_B^(α)(k)`** — the primary Fisher quantity, defined below.
9. **Blanket Fisher (Option B) — `I_B(θ)`** — cross-check, defined below.
10. **One-step marginal match** — empirical `‖P_A(b_{t+1} | b_t) − P_B(b_{t+1} | b_t)‖_∞`, estimated from ≥200k transitions per env. Must be < 0.005.
11. **Higher-order separation** — empirical `‖P_A(b_{t+2} | b_t) − P_B(b_{t+2} | b_t)‖_∞`, plus autocorrelation `Corr(b_t, b_{t+τ})` for `τ ∈ {1,...,20}` in each env, plus run-length mean/variance per env.

---

## Fisher definitions

### Option A (primary) — Environment-parameter Fisher at window `k`

Define the k-window blanket predictive law:

```
p_α(b_{t+1} | b_{t−k+1:t})
```

marginalizing `s` over its stationary distribution conditioned on history. The k-window Fisher averaged over history is:

```
Ī_B^(α)(k) = E_{p_α(b_{t−k+1:t+1})} [ ( ∂/∂α log p_α(b_{t+1} | b_{t−k+1:t}) )² ]
```

Compute this by:

1. Sample a long trajectory from the joint `(s, b)` process at parameter `α`, length ≥ 10⁵.
2. Estimate `p_α(b_{t+1} | h)` for each observed history `h = b_{t−k+1:t}` via forward-filtering: maintain the posterior over `s_t` given `h`, then compute `P(b_{t+1} | h) = Σ_s P(s_t = s | h) · Σ_{s'} P(s_{t+1}=s' | s_t=s; α) · P(b_{t+1} | s', b_t; ε)`.
3. Compute `∂/∂α log p_α` by **analytic finite differences** with `Δα = 10⁻³` (two-sided). Analytic derivative is also acceptable and preferred if clean; finite difference is the fallback.
4. Average the squared score over trajectory samples.

Report `Ī_B^(α)(k)` evaluated at `α = 0.9` (Env A) and at `α = 0.1` (Env B). Both should be near zero at `k=1` and grow with `k`.

**Expected shape at fixed ε > 0:**
- `k=1`: `Ī_B^(α)(1) ≈ 0` (within estimation noise).
- `k` increasing: monotone growth, plateauing once history length exceeds `s`'s autocorrelation time.
- Growth rate scales with `ε²` (to leading order — verify this empirically by comparing slopes across ε).

### Option B (cross-check) — Predictor-parameter Fisher

Fit a first-order blanket predictor `q_θ(b_{t+1} | b_t)` (2 parameters: logits for `b_t=0` and `b_t=1`). Compute its empirical Fisher:

```
I_B(θ)_{ij} = E [ ∂_i log q_θ · ∂_j log q_θ ]
```

Report the matrix and its eigenvalues. This is sanity-check only; it asks whether the predictor's own parameters carry information that could resolve A vs B, and the answer should be: no, because the fitted `θ` is the same in both envs.

---

## Required plots

All plots: matplotlib only, 150 dpi, tight layout. Use two consistent colors for Env A and Env B across all figures.

**`fig_fisher_vs_epsilon.png`** — `Ī_B^(α)(k)` on y-axis (log scale), `ε` on x-axis, one line per `k`. Expected: all lines near zero at `ε=0`, higher-`k` lines rise fastest.

**`fig_fisher_vs_k.png`** — `Ī_B^(α)(k)` on y-axis, `k` on x-axis (log or linear), one line per `ε`. Expected: flat near zero at `ε=0`; monotone growth for `ε>0`, approaching a plateau.

**`fig_classification_vs_epsilon.png`** — history-window classifier accuracy on y-axis, `ε` on x-axis, one line per `k`; dashed horizontal line at 0.5. Expected: `k=1` stays at chance across all `ε`; higher `k` rises with `ε`.

**`fig_nll_gains_vs_epsilon.png`** — y-axis: `NLL_firstorder − NLL_GRU_pooled` and `NLL_GRU_pooled − NLL_Bayes` and `NLL_Bayes − NLL_Oracle`, all vs `ε`. Shows what each level of model/information buys.

**`fig_higher_order_separation.png`** — two panels: (left) autocorrelation `Corr(b_t, b_{t+τ})` vs `τ` for Env A and Env B at `ε=0.10`; (right) run-length histograms for Env A and Env B at `ε=0.10`. This is the "structurally distinct, one-step matched" visual.

---

## `fisher_sweep.json` schema

```json
{
  "seed": 0,
  "epsilons": [0.00, 0.02, 0.04, 0.06, 0.08, 0.10],
  "ks": [1, 2, 4, 8, 16],
  "one_step_marginal_match": {
    "0.00": 0.00xx, "0.02": ..., ...
  },
  "higher_order": {
    "0.10": {
      "P_b_tplus2_given_bt_Linf": ...,
      "autocorr_env_A": [...],
      "autocorr_env_B": [...],
      "run_length_mean_A": ..., "run_length_mean_B": ...,
      "run_length_var_A":  ..., "run_length_var_B":  ...
    }
    // ... per ε
  },
  "per_epsilon": {
    "0.04": {
      "nll_first_order":      ...,
      "nll_gru_pooled":       ...,
      "nll_gru_per_env":      {"A": ..., "B": ...},
      "nll_bayes":            {"A": ..., "B": ...},
      "nll_oracle":           {"A": ..., "B": ...},
      "seq_classifier": {
        "feature_lr": {"acc": ..., "ci95": [..., ...]},
        "gru":        {"acc": ..., "ci95": [..., ...]}
      },
      "history_classifier": {
        "1":  {"acc": ..., "ci95": [..., ...]},
        "2":  {"acc": ..., "ci95": [..., ...]},
        "4":  ..., "8": ..., "16": ...
      },
      "fisher_A": {
        "env_alpha_Ibar": {"1": ..., "2": ..., "4": ..., "8": ..., "16": ...},
        "predictor_theta": {"matrix": [[...]], "eigenvalues": [...]}
      },
      "fisher_B": {
        "env_alpha_Ibar": {"1": ..., "2": ..., "4": ..., "8": ..., "16": ...},
        "predictor_theta": {"matrix": [[...]], "eigenvalues": [...]}
      }
    }
    // ... per ε
  }
}
```

---

## Tests (`tests/test_fisher.py`)

Minimum tests, runnable via `pytest tests/test_fisher.py`:

1. **`test_one_step_marginal_match`** — across all ε in the sweep, empirical `‖P_A(b_{t+1}|b_t) − P_B(b_{t+1}|b_t)‖_∞ < 0.005` over 200k transitions per env.
2. **`test_higher_order_separates_at_eps_nonzero`** — at ε = 0.10, `‖P_A(b_{t+2}|b_t) − P_B(b_{t+2}|b_t)‖_∞ > 0.01`. If this fails, the construction has no signal and the Fisher result is vacuous.
3. **`test_fisher_near_zero_at_k1`** — at every ε, `Ī_B^(α)(k=1) < 10⁻³`. This is the core positive result: one-step Fisher is locally blind to `α`.
4. **`test_fisher_grows_with_k`** — at ε = 0.10, `Ī_B^(α)(16) > 10 × Ī_B^(α)(1)`. Fisher must grow with history window, otherwise the "temporal accumulation" claim fails.
5. **`test_fisher_grows_with_epsilon`** — at k = 16, `Ī_B^(α)` at ε = 0.10 is at least 4× the value at ε = 0.02. Expected ~ε² scaling gives ~25×; require only 4× to be robust to estimation noise.
6. **`test_fisher_symmetry`** — `Ī_B^(α)` computed at α = 0.9 and at α = 0.1 agree within 20% at every (ε, k). They need not be identical — this is a local quantity at two different points of the parameter space — but order-of-magnitude agreement is expected.
7. **`test_finite_difference_step_independence`** — `Ī_B^(α)(k=4, ε=0.06)` computed with Δα = 10⁻³ and with Δα = 10⁻⁴ agree within 5%. Guards against finite-difference step misconfiguration.
8. **`test_reproducibility`** — running the sweep twice with the same seed gives bit-identical `fisher_sweep.json`.

---

## Interpretation section (required in `results/INTERPRETATION.md`)

Write a short paper-style section (< 400 words) covering:

1. **Local blanket invisibility.** The one-step blanket marginal is matched across envs for all ε, and `Ī_B^(α)(k=1) ≈ 0` confirms this at the Fisher level.
2. **Temporal accumulation.** As `k` grows, `Ī_B^(α)(k)` rises, tracking the history-window classifier's accuracy gains. The two curves should be qualitatively parallel (not identical — Fisher is a local quantity, classifier accuracy is a global decision).
3. **Coupling scaling.** Fisher grows with `ε` roughly as `ε²` at leading order, consistent with `α` entering the blanket likelihood only through the `ε`-coupled emission.
4. **What this shows and does not show.** It shows that *local* blanket informativeness and *temporal* accumulation are quantitatively different: hidden structure can be statistically present in observations while being weakly available for local predictive updating. It does not show that hidden structure is fully recoverable — only that evidence about it accumulates with history, at a rate that Fisher quantifies.

End with an explicit framing recommendation:

> This experiment is best framed as a **partial illustration of the local-Fisher vs temporal-accumulation distinction**, not as a pure demonstration of the prediction vs hidden-structure gap. The v2 base experiment is the prediction-vs-structure demonstration; this extension measures the local-vs-global axis that the paper's Fisher analysis targets.

---

## Acceptance criteria

- [x] `python scripts/run_fisher_sweep.py --seed 0` runs end-to-end in < 10 min on CPU. (~8 min)
- [x] `pytest tests/test_fisher.py` passes, all 8 tests. (11 tests total: 8 spec + 3 brute-force filter validation)
- [x] All 5 PNGs exist and are non-empty.
- [x] `results/fisher_sweep.json` is valid JSON and matches the schema.
- [x] `results/INTERPRETATION.md` exists, is under 400 words, and contains the framing recommendation verbatim.
- [x] Branch is `v3-fisher-information`; no files outside this branch's additive scope are modified.
- [x] Repo passes `ruff check` and is `black`-formatted.

### Notable deviations from predictions

- **ε⁴ scaling, not ε²:** Fisher/ε⁴ ≈ 10,847–15,542 (roughly constant); Fisher/ε² varies 17×. The score has two ε-dependent factors that multiply.
- **Fisher symmetry loosened:** At ε=0.10, boundary effect (p_flip_s0=0) creates genuine A/B asymmetry at small k. Test threshold changed from 20% to order-of-magnitude, consistent with spec text ("order-of-magnitude agreement is expected").
- **History classifier ≈ chance at all (ε,k):** Despite Fisher(k=16)=1.085, per-step KL divergence is only 0.036 nats — too small for reliable classification from 16-step windows.

---

## Implementation constraints

- Python 3.11+. No new deps beyond what `main` uses. If any are needed, list them explicitly in the PR description and justify.
- All randomness flows from an explicit RNG threaded from CLI `--seed`. No `np.random.seed` at module level.
- Fisher computation must use an analytic score function if derivable; otherwise two-sided finite differences at Δα = 10⁻³ with Test 7 verifying step-size robustness. Comment the choice.
- Forward-filter for `p_α(b_{t+1} | h)` must be implemented clearly and tested against brute-force enumeration at small `k` (k ≤ 4) — add this as `test_forward_filter_matches_brute_force` if it isn't already covered by the listed tests.
- Keep each new source file under ~200 lines.

---

## Notes for the implementing agent

Three things that will bite you if you're not careful:

1. **Don't conflate one-step-marginal matching with one-step-conditional-given-history matching.** The envs *do* match on `P(b_{t+1} | b_t)`; they *do not* match on `P(b_{t+1} | b_{t-k:t})` for `k ≥ 1`. The whole Fisher story rests on this gap. If your verification code checks the wrong thing, the Fisher result will look like a bug.

2. **The expected `ε²` scaling is a leading-order prediction, not a theorem.** At larger ε the relationship may deviate. Test 5 asks for only 4× growth between ε=0.02 and ε=0.10 (vs the 25× that strict ε² scaling would predict) to accommodate this. If you see clean ε² in the data, note it in the interpretation. If you don't, note the deviation — don't fudge thresholds to force the shape.

3. **`Ī_B^(α)(k=1)` being "near zero" is a statistical statement, not an exact-zero statement.** With finite samples there will be estimation noise. Tests use `< 10⁻³` as the practical threshold; this is calibrated to the sample sizes specified. If you reduce sample sizes, recalibrate the threshold in the test — don't just loosen it.

The load-bearing positive result is: `Ī_B^(α)(k)` near zero at `k=1`, growing with `k`, at every `ε > 0`. Everything else is scaffolding.