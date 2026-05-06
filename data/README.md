# Data layout

This directory holds all artefacts the production pipeline needs at runtime.

| Subdirectory | Committed? | Contents |
|---|---|---|
| `models/` | ✅ Yes | Trained V3 LightGBM model + isotonic calibrators + metadata (~16 MB total) |
| `reference/` | ✅ Yes | Player embeddings, feature whitelists, empirical umpire DB |
| `sample/` | ✅ Yes | Tiny Statcast slice for smoke-testing (see [sample/README.md](sample/README.md)) |
| `cache/` | ❌ Gitignored | Profile pickles, prediction DB, scratch artifacts (created at runtime) |

## models/

| File | Size | What it is |
|---|---:|---|
| `matchup_v3_full_model.txt` | ~15.6 MB | LightGBM Booster, 7-class softmax over PA outcomes (K, BB, HBP, 1B, 2B, 3B, HR), 176 features |
| `matchup_v3_full_calibrators.pkl` | ~9 KB | One isotonic regressor per class, fit on held-out validation slice |
| `matchup_v3_full_meta.json` | ~5 KB | Feature-name list, class-name list, training params, training-window dates |

Loaded by `pa_outcome_pipeline.PAOutcomePipeline.__init__` via path
`Path(__file__).resolve().parent.parent / 'data' / 'models'`.

## reference/

| File | Size | What it is |
|---|---:|---|
| `player_embeddings.npz` | ~210 KB | 24-dim embeddings for 922 batters and 1,308 pitchers (learned via matrix factorization on PA outcomes) |
| `embedding_id_maps.json` | ~44 KB | MLBAM player-ID ↔ embedding-row-index lookups |
| `feature_whitelist_pruned60.json` | ~2 KB | Original 60-feature V3 build (not used by full model) |
| `feature_whitelist_pruned86.json` | ~3 KB | Pruned 86-feature variant from permutation-importance pass |
| `perm_importance_86.json` | ~2 KB | Permutation-importance scores driving the prune |
| `umpire_database.json` | ~15 KB | Empirical-Bayes-shrunk K/BB factors for 96 active HP umpires (built from 2024–2025 Statcast taken pitches) |
| `game_umpire_cache.json` | ~116 KB | Cached game-pk → HP umpire lookups, populated from MLB Stats API |

The umpire DB is the only artefact in this directory built by code in this
repo — see `src/build_umpire_db.py`. The embeddings were trained as part of
the V3 pipeline; the training script lives in the source repo and isn't
shipped here.

## sample/

See [sample/README.md](sample/README.md). One day of real Statcast
(~2.8 MB) so the pipeline is exercisable without external data setup.
