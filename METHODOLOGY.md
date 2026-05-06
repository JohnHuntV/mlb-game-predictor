# Methodology

This document covers the modelling choices that matter most: what we predict,
how we shrink, how we calibrate, and how we validate without leakage.

---

## 1. The unit of prediction is the plate appearance

Game-level win probabilities are an **aggregate** of per-PA outcomes, not a
direct prediction. The per-PA model emits a 7-class distribution

$$
P(\text{outcome} \mid \text{batter}, \text{pitcher}, \text{state}, \text{env}) \in \Delta^{6}
$$

over `{K, BB, HBP, 1B, 2B, 3B, HR}`. The simulator threads those
distributions through 9 innings with realistic base-out logic, then
aggregates 2,000 Monte Carlo runs into a single $P(\text{home wins})$.

This decomposition lets us re-use the same per-PA model for derived
predictions (player props, run distributions, in-game leverage) without
re-training, and keeps the model's mistakes interpretable.

---

## 2. Empirical-Bayes shrinkage everywhere

Rate statistics over small samples are noisy. A pitcher's last-7-day K%
might be 35% off two starts; that's almost certainly not their true talent.
Every rate feature in the pipeline is shrunk toward the league mean by
sample size:

$$
\hat{\theta} \;=\; w \cdot \bar{x} + (1-w) \cdot \mu_{\text{league}}, \qquad w \;=\; \frac{n}{n + n_0}
$$

where $n$ is the observed sample size (PA, BF, taken pitches, etc.) and
$n_0$ is the **prior strength** in equivalent observations. Typical values:

| Where | Shrinkage target | $n_0$ | Rationale |
|---|---|---|---|
| Batter wOBA / ISO vs. pitch type | League average | 50 PA | ~1 month of vs-RHP PAs |
| Pitcher K% / BB% (full season) | League average | 80 PA | ~3 starts |
| Pitcher form (L7 / L15 days) | Season-to-date pitcher rate | 200 BF | $K_{\text{PIT\_FORM}}$, swept |
| Umpire CSR | League CSR | 1,500 pitches | ~10 games of taken pitches |

The umpire prior (1,500 pitches) is on the strong side intentionally: even
the most extreme umpires post k_factors in [0.96, 1.04] after shrinkage,
which matches the published research on HP umpire effects. Tested in
`tests/test_umpire_factors.py`.

The hyperparameter $K_{\text{PIT\_FORM}}$ (pitcher recent-form prior strength)
was selected by a sweep — see `src/k_sweep.py`. The sweep evaluates Brier on
held-out PAs across $\{100, 150, 200, 300, 500\}$. 200 is the production
choice.

### Train/serve consistency

The same `_shrink(observed, league, n, reg_pa)` formula is used both at
training time (`train_matchup_model_v2._shrink`) and at inference time
(`pa_outcome_pipeline._regress`). This is enforced by a parametric test
(`test_inference_and_training_shrinkage_agree`) that asserts the two
implementations return bit-identical results. Train/serve skew on
shrinkage was a real bug we hit in development.

---

## 3. Log5 for matchup combination

Once batter and pitcher rates are individually shrunk, we combine them via
Bill James' **Log5** odds-ratio:

$$
P(\text{event} \mid B, P) \;=\; \frac{\frac{b \cdot p}{\ell}}{\frac{b \cdot p}{\ell} + \frac{(1-b)(1-p)}{1-\ell}}
$$

where $b$ is the batter's true-talent event rate, $p$ is the pitcher's
event-allowed rate, and $\ell$ is the league rate. Log5 has the right
properties: it's symmetric in $(b, p)$, returns the league rate when both
inputs match it, and stays in $[0,1]$. All four properties are pinned down
in `tests/test_shrinkage.py::TestLog5`.

---

## 4. The umpire database

Home-plate umpires meaningfully shift K% and BB% by widening or tightening
the strike zone. We built an empirical database from 2024–2025 Statcast
taken-pitch data (`src/build_umpire_db.py`):

1. Aggregate every taken pitch by HP umpire.
2. Compute called-strike rate (CSR) per umpire.
3. Empirical-Bayes shrink each umpire's CSR toward the league mean with a
   1,500-pitch prior.
4. Convert shrunk CSR into multiplicative `k_factor` and `bb_factor`
   (anti-correlated by construction — a wider zone calls more strikes
   *and* fewer walks).

Result: 96 umpires, league CSR 0.3150, k_factor range [0.96, 1.04]. Tests
verify the cross-umpire mean is ≈1.0, the k/bb factors anti-correlate at
$r < -0.5$, and unknown umpires fall back to the neutral 1.0/1.0 prior
without crashing inference.

---

## 5. Calibration

Raw LightGBM softmax probabilities for multi-class targets are usually
**overconfident**. We fit one isotonic regressor per outcome class on a
held-out validation slice and apply them at inference. The shipped
artefact bundles seven calibrators (`matchup_v3_full_calibrators.pkl`,
verified by `tests/test_pa_pipeline.py::test_calibrators_present_for_each_class`).

Final game-level calibration on the OOS slice: weighted error 2.6%, well
within the noise floor for a 1,154-game sample. See `RESULTS.md` for the
per-bucket reliability diagram.

---

## 6. Out-of-sample protocol

Backtest is **rolling weekly walk-forward** with no future leakage:

```
for week W in [Jul 1, Sep 28]:
    cutoff           = (W.start - 1 day)
    profiles         = build_profiles(data <= cutoff)         # batter/pitcher career + form
    predictions[W]   = simulate_games(W, profiles)
    actual_results   = wait until W is over, then resolve
```

Every prediction is logged to SQLite (`predictions.db`) along with the
closing market line captured separately, so the comparison is honest:
the model never sees the closing line, and the market never sees the
model.

Specifics:
- 1,154 games over 13 rolling windows (~89 games/week).
- 2,000 Monte Carlo sims per game (variance dominated by lineup
  uncertainty, not sim count, beyond ~500).
- Profile cache rebuilt fresh at the start of each window, never reused
  across windows.

---

## 7. Closing line value as the honest scorecard

A model can be well-calibrated and still lose money to the market. Brier
score against actual outcomes is *one* measure; **Brier score against the
closing line** is the more important one, because the closing line is the
sharpest available consensus probability.

The market closes with Brier 0.2138 vs. our 0.2369 — a 0.0231 gap. That
gap is the work still to do. The model has +1.54% ROI on its
high-disagreement edges *at fair (no-vig) odds*, which means the
disagreement signal is real but small, and the bookmaker's hold absorbs
all of it.

This is, in our view, the only honest framing: the market is the
benchmark, the gap is measurable, and shrinking it is the next sprint.

---

## 8. What's not modelled (explicitly)

- **In-season injury status** — features are PA-history-based; an active
  injury that hasn't shown up in the box score yet won't degrade the
  player's projection.
- **Defensive alignment** — no shift / no-shift signal. BABIP variance
  swallows it.
- **Lineup protection / order context beyond batting position** — the
  simulator handles base/out state but doesn't condition the PA model on
  who's on deck.
- **Bullpen fatigue beyond pitch counts** — manager logic uses pitch
  count and inning leverage but not multi-day usage.

All four are tractable next-pass features. None are likely to close the
2.3-point Brier gap to market on their own.
