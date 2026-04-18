# Predictive Success vs Hidden-Structure Recovery

## Claim

An agent can achieve near-optimal predictive accuracy from partial (blanket) observations while being fundamentally unable to recover the hidden structure generating those observations. Predictive success does not imply structural identification.

## Construction

Two environments (A and B) are built from independent binary Markov chains:

- **Blanket chain (b):** Observable. Both environments share P(b stays) = 0.9.
- **Hidden-mode chain (s):** Unobservable. Env A has P(s stays) = 0.9 (sticky); Env B has P(s stays) = 0.1 (volatile).

Since b and s are independent, the blanket dynamics are identical across environments despite their hidden structures being completely different. The blanket transition matrix is the same in both cases — verified empirically with max elementwise difference < 0.005 over 200k steps.

## What the classifier test does

Two classifiers (feature-based logistic regression and a GRU) attempt to distinguish Env A sequences from Env B sequences using only blanket observations. If the classifiers cannot exceed chance accuracy (50%), this confirms that the blanket observations carry no information about which hidden structure generated them.

## What it does not show

This does not prove that hidden-structure recovery is impossible in general — only that it is impossible from blanket observations alone when the hidden and observed chains are independent. It demonstrates that predictive success (which depends only on blanket dynamics) is insufficient for structural identification.

## Results

With seed 0:

| Metric | Env A | Env B |
|--------|-------|-------|
| Predictor NLL (nats) | 0.3273 | 0.3292 |
| Predictor Accuracy | 0.899 | 0.898 |
| Bayes-optimal NLL | 0.325 | 0.325 |
| Bayes-optimal Accuracy | 0.9 | 0.9 |

| Classifier | Accuracy | 95% CI | AUC | Train Acc |
|-----------|----------|--------|-----|-----------|
| Feature LR | 0.528 | [0.480, 0.573] | 0.528 | 0.516 |
| GRU | 0.485 | [0.440, 0.535] | 0.497 | 0.518 |

The predictor achieves near-Bayes-optimal performance on both environments. Both classifiers achieve accuracy indistinguishable from chance, with 95% CIs containing 0.5. Training accuracy is also ~50%, confirming convergence (the classifiers are not undertrained — there is simply no signal to learn).

## How to reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run tests
pytest tests/

# Run experiment
python scripts/run_experiment.py --seed 0

# Check outputs
ls outputs/
# → metrics.json, fig1_prediction.png, fig2_identification.png, fig3_transitions.png
```

## Summary

This experiment demonstrates a fundamental asymmetry between prediction and identification. Two structurally distinct hidden environments produce identical blanket-observation dynamics. A simple logistic regression predictor achieves near-optimal next-step prediction (~90% accuracy, matching the Bayes-optimal bound) on both environments. Meanwhile, neither a feature-engineered classifier nor a GRU can distinguish which environment generated a given sequence — both score at chance level with confidence intervals firmly containing 0.5. Predictive success from partial observations does not entail recovery of the hidden generative structure.
