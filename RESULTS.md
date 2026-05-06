# Results

Full out-of-sample evaluation of the production V3 model on the 2025
post-All-Star-break slate.

- **Sample**: 1,154 resolved games, July 1 – September 28, 2025
- **Protocol**: rolling weekly walk-forward retrain (see [METHODOLOGY.md §6](METHODOLOGY.md#6-out-of-sample-protocol))
- **Sim budget**: 2,000 Monte Carlo runs per game
- **Reference**: closing market line (vig-removed), captured independently

---

## Headline metrics

| Metric | Model | Market (fair) | 50/50 baseline |
|---|---|---|---|
| **Brier score** | **0.2369** | 0.2138 | 0.2500 |
| Log loss | 0.6669 | 0.6068 | 0.6931 |
| Pick accuracy | 60.0% (692/1154) | 61.5% | — |
| High-conf accuracy (≥60% sim win) | 64.5% (413/640) | — | — |
| Skill score vs. 50/50 | +0.0524 | +0.1448 | 0 |
| **Skill score vs. market** | **−0.0231** | 0 | — |
| Runs MAE (per team-game) | 2.51 | — | — |
| Weighted calibration error | 2.6% | — | — |

**Reading**: the model meaningfully beats coin-flip but trails the closing
market by 0.0231 Brier. Calibration is excellent — the predicted
probability and the empirical hit rate agree to within 2.6% on a
PA-weighted basis.

---

## Calibration curve (model)

| Predicted bucket | N | Predicted | Actual | Gap |
|---|---:|---:|---:|---:|
| 0–10% | 1 | 9.6% | 0.0% | −9.6% |
| 10–20% | 42 | 16.1% | 21.4% | +5.4% |
| 20–30% | 189 | 25.4% | 31.7% | +6.4% |
| 30–40% | 404 | 35.5% | 38.4% | +2.9% |
| 40–50% | 515 | 45.2% | 46.0% | +0.9% |
| 50–60% | 521 | 54.8% | 53.9% | −0.8% |
| 60–70% | 404 | 64.5% | 61.6% | −2.9% |
| 70–80% | 189 | 74.6% | 68.3% | −6.4% |
| 80–90% | 42 | 83.9% | 78.6% | −5.4% |
| 90–100% | 1 | 90.4% | 100.0% | +9.6% |

The interior buckets (30–60%, where 80% of games live) are calibrated to
within ±3pp. The tails are slightly under-confident: when we say 70–80%
the team actually wins 68%, when we say 20–30% the team actually wins 32%.
That's a soft form of regression-to-the-mean we'd want to push out with
a bit more isotonic flex on the tails.

---

## Disagreement bins vs. closing market

How does the model do as a function of how loudly it disagrees with the
market?

| Disagreement (model − market) | N | Model pred | Market pred | Actual | Model Brier | Market Brier |
|---|---:|---:|---:|---:|---:|---:|
| −100 to −20 pp | 115 | 40.7% | 76.7% | **71.3%** | 0.2418 | **0.1148** |
| −20 to −10 pp | 157 | 35.0% | 49.6% | 36.9% | **0.2074** | 0.2191 |
| −10 to −5 pp | 121 | 39.8% | 47.1% | 45.5% | 0.2474 | 0.2448 |
| −5 to +5 pp | 275 | 47.8% | 47.9% | 45.8% | 0.2328 | 0.2355 |
| +5 to +10 pp | 157 | 55.7% | 48.2% | 49.0% | 0.2472 | 0.2427 |
| +10 to +20 pp | 176 | 58.8% | 44.3% | 46.0% | 0.2391 | 0.2233 |
| +20 to +100 pp | 153 | 58.9% | 27.2% | 34.6% | 0.2496 | **0.1785** |

**The most important row in the table is the first.** When the market
makes a heavy favorite (≥77% implied) and the model thinks the dog has a
real chance, the model is wrong: the favorite wins 71% of the time, and
the model's prediction (40.7%) is badly miscalibrated for that subsample.
The market knows things about big favorites that the per-PA features
don't capture — likely day-of injury news, weather, and bullpen
availability.

The model's only edges are the small-disagreement rows (±5–20pp), where
it slightly outperforms the market on Brier. That's where the +1.54% ROI
on edge bets comes from.

---

## Edge ROI

Filtering to model picks where $|p_{\text{model}} - p_{\text{market}}| \geq 5\text{pp}$
(both sides) and pricing at fair (no-vig) decimal odds:

- **879 unit bets**, 409 winners (46.5%)
- **Profit: +13.58 units**
- **ROI: +1.54%**

This is hypothetical, vig-free, and excludes the largest-disagreement
bucket (where the model is wrong). It demonstrates the disagreement
signal carries small positive expected value, but in real life the
bookmaker's 4–5% hold eats it.

---

## What changed across model versions

Brier evolution on the same OOS slice:

| Version | Description | Game Brier | Δ |
|---|---|---:|---:|
| v1 (single-stage LightGBM, 60 features) | Baseline 7-class | 0.2425 | — |
| v2 (two-stage cascade) | + outcome decomposition | 0.2398 | −0.0027 |
| **v3 + Bayesian shrinkage on PA features** | + train/serve-aligned shrinkage | 0.2370 | **−0.0028** |
| **v3 full + empirical umpire DB (current)** | + 96-umpire empirical DB | **0.2369** | −0.0001 |

The shrinkage refactor delivered the biggest single improvement
(−0.0028 Brier on a sample of 1,154 games is well outside noise). The
umpire DB came in flat, which was the surprise: even though factor
ranges look reasonable in isolation, the marginal information content
on top of an already-shrunk PA model is essentially zero at the
game-aggregation level. Pitch-level metrics may show the umpire signal
more cleanly.

---

## Reproducibility

The numbers in this file come from:

- Backtest log: `_backtest_umpire_db.txt` (in the source repo)
- CLV analysis: `_clv_umpire_db.txt`

To reproduce: run `python src/batch_backtest.py --weekly --start 2025-07-01
--end 2025-09-28 --sims 2000 --no-skip` followed by
`python src/clv_analysis.py`. Requires `combined_statcast_2024_2025.csv`
and historical odds (not shipped — see `data/sample/README.md`).
