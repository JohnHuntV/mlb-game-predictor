# Sample data

This directory ships a tiny slice of real Statcast data so the pipeline is
runnable out of the box, without forcing every reader to set up
[pybaseball](https://github.com/jldbc/pybaseball) and pull a multi-GB CSV.

## What's here

| File | Size | Contents |
|---|---:|---|
| `statcast_2025-09-28.csv` | ~2.8 MB | One day of MLB Statcast (Sep 28, 2025): **4,460 pitches across 15 games** |

The schema is the standard Statcast pitch-level export — every column the
training pipeline expects, including `events`, `description`, `launch_speed`,
`launch_angle`, `pitch_type`, `umpire`, etc.

## What you can do with it

The shipped V3 model (`data/models/matchup_v3_full_model.txt`) was trained on
2024–2025 data, so this slice is **inside the training window**. Use it for:

- **Smoke-testing the inference pipeline** — confirm `pa_outcome_pipeline.py`
  loads, embeddings hook up, predictions are emitted.
- **Inspecting feature engineering** — see what `train_matchup_model_v2.py`
  actually computes for a given batter/pitcher.
- **Sanity-checking calibrators** — predicted probabilities on this slice
  should roughly match the empirical outcome distribution.

## What you cannot do with it

- **Honest backtest.** This sample is in the model's training window;
  predictions on it will be optimistically biased. Real OOS evaluation needs
  data after the model's cutoff.
- **Profile-building from scratch.** The batter/pitcher profile pipeline
  expects a long history (~1 full season). One day isn't enough to build
  meaningful career averages.

## Pulling more data

The full corpus the production model was trained on is just this CSV scaled
up to two seasons (~1.3 GB). Reproduce with:

```python
from pybaseball import statcast
df = statcast(start_dt='2024-04-01', end_dt='2025-09-28')
df.to_csv('combined_statcast_2024_2025.csv', index=False)
```

For historical odds, the pipeline expects [The Odds API](https://the-odds-api.com)
schema (see `historical_odds_fetcher.py` in the source repo for the
fetch contract). That code path isn't shipped here because it requires a
paid API key.
