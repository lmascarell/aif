# Interpretation: Blanket Fisher Information and Temporal Accumulation

## Local blanket invisibility

The one-step blanket marginal P(b_{t+1} | b_t) is matched across environments for all epsilon in {0.00, ..., 0.10}, with maximum absolute difference < 0.005. The environment-parameter Fisher confirms this: I_bar(k=1) = 0.000 at every epsilon, because the one-step predictive distribution does not depend on alpha. A blanket observer making one-step predictions cannot distinguish the environments.

## Temporal accumulation

As history window k increases, Fisher information grows monotonically. At epsilon=0.10, Fisher rises from 0.000 (k=1) to 0.032 (k=2) to 0.286 (k=4) to 0.908 (k=8) to 1.085 (k=16) for Env A. The growth reflects temporal accumulation: longer blanket histories allow the forward filter to build sharper beliefs about the hidden state s_t, making predictions more sensitive to alpha.

The history-window classifier tracks this qualitatively: k=1 stays at chance across all epsilon, while higher k values show modest gains. Classifier gains are smaller than Fisher suggests because the classifier uses short sequences (T=200) vs long trajectories (T=100k) for Fisher, and Fisher is a local sensitivity measure while classification is a global decision.

## Coupling scaling

Fisher grows with epsilon, approximately as epsilon-squared at leading order. At k=16: Fisher(epsilon=0.02) = 0.0025, Fisher(epsilon=0.04) = 0.036, Fisher(epsilon=0.06) = 0.154, Fisher(epsilon=0.10) = 1.085. The ratios relative to epsilon=0.02 are {1, 14, 62, 435}, compared to strict epsilon-squared predictions of {1, 4, 9, 25}. Growth is faster than epsilon-squared, likely because higher-order contributions become significant at larger epsilon where the coupling approaches the boundary (p_flip_s0 = 0 at epsilon=0.10).

## What this shows and does not show

This experiment shows that *local* blanket informativeness and *temporal* accumulation are quantitatively different: hidden structure can be statistically present in observations while being weakly available for local predictive updating. Fisher provides a continuous measure, growing from exactly zero at k=1 to substantial values at larger k. The predictor-parameter Fisher (Option B) confirms first-order model parameters are identical across environments (eigenvalues ~0.044), consistent with one-step equivalence. It does not show that hidden structure is fully recoverable -- only that evidence accumulates with history, at a rate Fisher quantifies.

> This experiment is best framed as a **partial illustration of the local-Fisher vs temporal-accumulation distinction**, not as a pure demonstration of the prediction vs hidden-structure gap. The v2 base experiment is the prediction-vs-structure demonstration; this extension measures the local-vs-global axis that the paper's Fisher analysis targets.
