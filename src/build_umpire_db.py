"""Build empirical umpire K/BB tendency database from Statcast 2024-2025.

Steps:
 1. Pull unique game_pks from combined_statcast_2024_2025.csv (2024+2025 only).
 2. For each game, fetch the HP umpire via MLB boxscore API (concurrent).
    Cache the {game_pk: umpire_name} mapping to disk.
 3. Aggregate Statcast called pitches per umpire:
      - taken pitches = description in {called_strike, ball, blocked_ball}
      - CSR (called-strike rate) = called_strikes / taken_pitches
 4. Empirical-Bayes-shrink each umpire's CSR toward league baseline.
 5. Derive k_factor and bb_factor:
      - k_factor scales as 1 + alpha_k * (CSR_ump - CSR_lg) / CSR_lg
      - bb_factor inversely (more strikes called -> fewer walks)
      - Calibrate alpha so the spread matches research (~±5% for top/bottom umps).
 6. Save data/umpire_database.json: {name: {k_factor, bb_factor, n_pitches, csr}}.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).parent
CSV_PATH = ROOT / 'combined_statcast_2024_2025.csv'
DATA_DIR = ROOT / 'data'
GAME_UMP_CACHE = DATA_DIR / 'game_umpire_cache.json'
UMPIRE_DB_OUT = DATA_DIR / 'umpire_database.json'

SEASONS = {'2024', '2025'}
TAKEN_DESCRIPTIONS = {'called_strike', 'ball', 'blocked_ball'}
STRIKE_DESCRIPTIONS = {'called_strike'}

# Empirical Bayes shrinkage toward league CSR (in "equivalent prior pitches")
SHRINK_PRIOR_PITCHES = 1500.0  # ~10 games of taken pitches

# Calibration: research shows ~3pp K-rate spread top-to-bottom ump.
# That's roughly 1.05x to 0.95x k_factor. CSR spread ump-to-ump in raw data
# is typically ~6-8pp. So scale: factor_change = (CSR_ump - CSR_lg) * ALPHA.
ALPHA_K = 0.65   # CSR delta -> K-rate delta (60-70% pass-through)
ALPHA_BB = 0.45  # CSR delta -> BB-rate delta (inverse)
MAX_FACTOR_DEV = 0.10  # cap at +/-10%


def fetch_ump(game_pk: int, retries: int = 2, timeout: int = 15) -> tuple[int, str | None]:
    """Fetch HP umpire name for a single game via boxscore endpoint."""
    url = f'https://statsapi.mlb.com/api/v1/game/{game_pk}/boxscore'
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            for off in data.get('officials', []):
                if off.get('officialType') == 'Home Plate':
                    name = off.get('official', {}).get('fullName')
                    if name:
                        return game_pk, name
            return game_pk, None
        except Exception:
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
            else:
                return game_pk, None


def load_umpire_cache() -> dict[int, str]:
    if GAME_UMP_CACHE.exists():
        with open(GAME_UMP_CACHE, 'r') as f:
            d = json.load(f)
        return {int(k): v for k, v in d.items() if v}
    return {}


def save_umpire_cache(cache: dict[int, str]) -> None:
    GAME_UMP_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(GAME_UMP_CACHE, 'w') as f:
        json.dump({str(k): v for k, v in cache.items()}, f)


def fetch_all_umpires(game_pks: list[int], max_workers: int = 8) -> dict[int, str]:
    cache = load_umpire_cache()
    pending = [g for g in game_pks if g not in cache]
    print(f'Cached: {len(cache)} games')
    print(f'Pending fetch: {len(pending)} games (~{len(pending) * 0.4 / 60:.1f} min)')
    if not pending:
        return cache

    t0 = time.time()
    completed = 0
    failures = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_ump, gp): gp for gp in pending}
        for fut in as_completed(futures):
            gp, name = fut.result()
            if name:
                cache[gp] = name
            else:
                failures += 1
            completed += 1
            if completed % 250 == 0:
                elapsed = time.time() - t0
                rate = completed / elapsed
                eta = (len(pending) - completed) / max(rate, 0.1)
                save_umpire_cache(cache)
                print(f'  {completed}/{len(pending)}  rate={rate:.1f}/s  '
                      f'eta={eta/60:.1f}m  failures={failures}')

    save_umpire_cache(cache)
    print(f'Done in {(time.time()-t0)/60:.1f} min, {failures} failures')
    return cache


def main():
    print('Loading Statcast CSV (game_pk + season)...')
    df_games = pd.read_csv(
        CSV_PATH,
        usecols=['game_pk', 'game_year'],
        low_memory=False,
        dtype={'game_pk': 'Int64', 'game_year': 'Int64'},
    )
    df_games = df_games.dropna()
    df_games['game_year'] = df_games['game_year'].astype(int)
    df_games = df_games[df_games['game_year'].astype(str).isin(SEASONS)]
    game_pks = sorted(df_games['game_pk'].astype(int).unique().tolist())
    print(f'Found {len(game_pks):,} unique games in {sorted(SEASONS)}')

    print('\nFetching HP umpires...')
    game_to_ump = fetch_all_umpires(game_pks, max_workers=8)
    print(f'Resolved umpire for {len(game_to_ump):,}/{len(game_pks):,} games')

    print('\nAggregating called pitches per umpire...')
    df = pd.read_csv(
        CSV_PATH,
        usecols=['game_pk', 'description', 'game_year'],
        low_memory=False,
    )
    df = df[df['game_year'].astype(str).isin(SEASONS)].copy()
    df = df[df['description'].isin(TAKEN_DESCRIPTIONS)]
    df['umpire'] = df['game_pk'].map(game_to_ump)
    df = df.dropna(subset=['umpire'])
    df['is_called_strike'] = df['description'].isin(STRIKE_DESCRIPTIONS).astype(int)
    print(f'Total taken pitches w/ ump: {len(df):,}')

    agg = df.groupby('umpire').agg(
        taken_pitches=('is_called_strike', 'size'),
        called_strikes=('is_called_strike', 'sum'),
    ).reset_index()
    agg['csr'] = agg['called_strikes'] / agg['taken_pitches']
    league_csr = agg['called_strikes'].sum() / agg['taken_pitches'].sum()
    print(f'League CSR: {league_csr:.4f} ({len(agg)} umpires)')

    # Empirical Bayes shrinkage toward league CSR
    agg['csr_shrunk'] = (
        (agg['called_strikes'] + league_csr * SHRINK_PRIOR_PITCHES) /
        (agg['taken_pitches'] + SHRINK_PRIOR_PITCHES)
    )

    # Convert to multiplicative factors
    delta = (agg['csr_shrunk'] - league_csr) / league_csr  # relative deviation
    agg['k_factor'] = (1.0 + ALPHA_K * delta).clip(1 - MAX_FACTOR_DEV, 1 + MAX_FACTOR_DEV)
    agg['bb_factor'] = (1.0 - ALPHA_BB * delta).clip(1 - MAX_FACTOR_DEV, 1 + MAX_FACTOR_DEV)

    # Filter: require minimum 250 taken pitches (~ 1.5 games) to have a number
    agg = agg[agg['taken_pitches'] >= 250].copy()
    agg = agg.sort_values('csr_shrunk', ascending=False).reset_index(drop=True)
    print(f'Umpires with >=250 taken pitches: {len(agg)}')

    print('\nTop K-friendly umpires (high CSR -> high k_factor):')
    print(agg.head(10)[['umpire', 'taken_pitches', 'csr', 'csr_shrunk',
                        'k_factor', 'bb_factor']].to_string(index=False))
    print('\nTop hitter-friendly umpires (low CSR -> low k_factor):')
    print(agg.tail(10)[['umpire', 'taken_pitches', 'csr', 'csr_shrunk',
                        'k_factor', 'bb_factor']].to_string(index=False))

    db = {}
    for _, r in agg.iterrows():
        db[r['umpire']] = {
            'k_factor': round(float(r['k_factor']), 4),
            'bb_factor': round(float(r['bb_factor']), 4),
            'n_pitches': int(r['taken_pitches']),
            'csr': round(float(r['csr']), 4),
            'csr_shrunk': round(float(r['csr_shrunk']), 4),
        }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(UMPIRE_DB_OUT, 'w') as f:
        json.dump({
            'league_csr': round(float(league_csr), 4),
            'n_umpires': len(db),
            'shrink_prior_pitches': SHRINK_PRIOR_PITCHES,
            'alpha_k': ALPHA_K,
            'alpha_bb': ALPHA_BB,
            'max_factor_dev': MAX_FACTOR_DEV,
            'umpires': db,
        }, f, indent=2)
    print(f'\nSaved {UMPIRE_DB_OUT}')


if __name__ == '__main__':
    main()
