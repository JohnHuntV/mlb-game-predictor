"""Backfill umpire data into already-cached slate_cache JSONs.

Uses data/game_umpire_cache.json (game_pk -> umpire_name) and
data/umpire_database.json (umpire_name -> k/bb factors), both built by
_build_umpire_db.py. Avoids any network calls.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / 'data'
SLATE_DIR = DATA / 'slate_cache'

with open(DATA / 'game_umpire_cache.json') as f:
    GAME_TO_UMP: dict[int, str] = {int(k): v for k, v in json.load(f).items()}

with open(DATA / 'umpire_database.json') as f:
    UMP_DB = json.load(f)
UMPS: dict[str, dict] = UMP_DB['umpires']

print(f'Loaded {len(GAME_TO_UMP)} game→ump mappings, {len(UMPS)} ump factors')

n_files = n_games = n_filled = n_default = n_no_factor = 0
for path in sorted(SLATE_DIR.glob('slate_*.json')):
    n_files += 1
    with open(path) as f:
        slate = json.load(f)
    games = slate['games'] if isinstance(slate, dict) and 'games' in slate else slate
    changed = False
    for g in games:
        n_games += 1
        gpk = int(g.get('game_pk', 0))
        env = g.setdefault('environment', {})
        ump_old = env.get('umpire', {})
        name = GAME_TO_UMP.get(gpk)
        if not name:
            continue
        factors = UMPS.get(name)
        if not factors:
            n_no_factor += 1
            kf, bf, src = 1.0, 1.0, 'name_only_no_factor'
        else:
            kf = factors['k_factor']
            bf = factors['bb_factor']
            src = 'umpire_db'
            n_filled += 1
        new_ump = {
            'umpire_name': name,
            'umpire_id': ump_old.get('umpire_id', 0),
            'k_zone_factor': kf,
            'bb_zone_factor': bf,
            'umpire_source': src,
        }
        if new_ump != ump_old:
            env['umpire'] = new_ump
            changed = True
    if changed:
        with open(path, 'w') as f:
            json.dump(slate, f)

# Count how many games still have default
for path in sorted(SLATE_DIR.glob('slate_*.json')):
    with open(path) as f:
        slate = json.load(f)
    games = slate['games'] if isinstance(slate, dict) and 'games' in slate else slate
    for g in games:
        if g.get('environment', {}).get('umpire', {}).get('umpire_source') == 'default':
            n_default += 1

print(f'Files processed: {n_files}')
print(f'Games:            {n_games}')
print(f'Filled w/ DB:     {n_filled}')
print(f'Name only (no factor): {n_no_factor}')
print(f'Still default:    {n_default}')
