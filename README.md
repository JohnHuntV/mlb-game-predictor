# MLB Game Predictor

A Monte Carlo simulator for MLB games built around a per-plate-appearance
outcome model (LightGBM, 7 classes, 176 features) and an isotonic-calibrated
game simulator. Validated by rolling weekly walk-forward backtests against
closing market odds.

The reference benchmark is the **closing market line** (Pinnacle, vig-removed),
not a 50/50 baseline. Beating Vegas is the bar.

---

## Headline results

Out-of-sample, July 1 – September 28, 2025 (1,154 games, weekly walk-forward retrain):

| Metric | Model | Market (fair) | 50/50 baseline |
|---|---|---|---|
| Brier score | **0.2369** | 0.2138 | 0.2500 |
| Pick accuracy | 60.0% | 61.5% | — |
| Log loss | 0.6669 | 0.6068 | 0.6931 |
| Skill score vs. baseline | +0.0524 | +0.1448 | 0 |
| Skill score vs. market | **−0.0231** | 0 | — |
| Weighted calibration error | 2.6% | — | — |
| Hypothetical fair-odds ROI on ≥5pp edges | **+1.54%** (879 bets) | — | — |

The model **trails the closing market by 2.3 Brier points** — that's the
honest number. It is well-calibrated (2.6% weighted error), beats a coin flip
by a meaningful margin, and finds small positive expected value on its
high-disagreement edges. None of those things make it a profitable betting
system once the bookmaker's vig is added back in. They make it a useful
*model*, with a clear gap to chase next.

See [RESULTS.md](RESULTS.md) for the full evaluation report and
[METHODOLOGY.md](METHODOLOGY.md) for the math.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│  Lineups + park + weather + umpire  (game_environment.py)     │
└──────────────────────────────┬─────────────────────────────────┘
                               │
                               ▼
┌────────────────────────────────────────────────────────────────┐
│  PA outcome model — LightGBM, 7 classes, 176 features          │
│  (pa_outcome_pipeline.py + matchup_v3_full_*)                  │
│   • per-PA P(K, BB, HBP, 1B, 2B, 3B, HR | batter, pitcher,     │
│     count state, park, ump, weather)                           │
│   • isotonic calibration per class                             │
└──────────────────────────────┬─────────────────────────────────┘
                               │
                               ▼
┌────────────────────────────────────────────────────────────────┐
│  Game simulator — 2000 Monte Carlo runs per game               │
│  (game_simulator_v2.py)                                        │
│   • base/out states, manager bullpen logic, baserunning        │
│   • aggregates to game-level win probability                   │
└──────────────────────────────┬─────────────────────────────────┘
                               │
                               ▼
┌────────────────────────────────────────────────────────────────┐
│  Backtest harness  (batch_backtest.py)                         │
│   • walk-forward weekly retrain, no leakage                    │
│   • logs every prediction + closing odds to SQLite             │
│   • Brier / calibration / CLV reports                          │
└────────────────────────────────────────────────────────────────┘
```

Underneath the per-PA model, every batter/pitcher rate statistic is
**empirical-Bayes shrunk** toward the league mean using sample-size weights.
The same `_shrink` formula is used at training time and at inference time —
guarded by a unit test (`tests/test_shrinkage.py`) to prevent train/serve
skew.

---

## Quick start

```powershell
# 1. Set up environment
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Verify the shipped V3 model + umpire DB load and the math is sound
python -m pytest tests/ -v

# 3. Inspect the model artefact
python -c "import sys; sys.path.insert(0, 'src'); `
  from pa_outcome_pipeline import PAOutcomePipeline; `
  p = PAOutcomePipeline(); print('features:', len(p._ml_feature_names))"
```

To run the full end-to-end backtest you need a Statcast PA history
(combined_statcast_2024_2025.csv, ~3 GB) and historical odds. Both are gated
behind their respective providers and aren't shipped with the repo. See
`data/sample/README.md` for what's included for demo purposes.

---

## What ships in the repo

| Path | What's there |
|---|---|
| `src/` | All ~20 production modules (PA pipeline, game sim, backtest harness, umpire DB builder) |
| `data/models/` | Trained V3 LightGBM artefact (~16 MB), calibrators, metadata |
| `data/reference/` | Player embeddings, feature whitelists, empirical umpire DB (96 umpires) |
| `tests/` | 33 tests covering shrinkage math, umpire factor sanity, pipeline load |
| `RESULTS.md` | Full backtest evaluation report |
| `METHODOLOGY.md` | The math and the OOS protocol |

---

## What's deliberately not here

- `comprehensive_generative_pipeline.py` — kept as a thin shim. The full v2
  generative-physics pipeline (~4,000 lines, swing-by-swing pitch physics,
  exit-velocity model, ground-up baserunning) was archived in favor of the
  much smaller and better-calibrated V3 LightGBM PA model. The dataclasses
  are preserved for backwards compatibility with the simulator interface.
- Training data and historical odds — both gated behind third-party
  providers; the repo carries the *trained* model, not the source data.
- Live web app + LLM-powered game-explanation UI — out of scope for the
  modelling showcase.

---

## License

MIT. See [LICENSE](LICENSE).
