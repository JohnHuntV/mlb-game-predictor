"""
Batch Backtest — Simulate historical slates and measure model accuracy.

Iterates over a date range in backtest mode (actual lineups/starters),
logs predictions to prediction_tracker, backfills results, and prints
the evaluation report.

Usage:
    python batch_backtest.py                                 # Default: 2025-07-01 to 2025-09-28
    python batch_backtest.py --rolling --sims 200             # Rolling monthly profiles (honest)
    python batch_backtest.py --daily --sims 200               # Daily profiles (production replica)
    python batch_backtest.py --weekly --sims 200              # Weekly profiles (compromise)
    python batch_backtest.py --prebuild --daily               # Pre-build daily profile cache only
    python batch_backtest.py --start 2025-08-01 --end 2025-08-31
    python batch_backtest.py --report-only                   # Just print report from existing DB

Modes:
    Static (default):   Uses pre-built profiles from updated_player_profiles/
    Rolling (--rolling): Rebuilds profiles monthly from Statcast CSV, using only
                         data available before each prediction window. This is
                         the most honest evaluation — no look-ahead in profiles.
    Daily (--daily):    Rebuilds profiles daily — closest to production. Profiles
                         are cached to data/profile_cache/ for fast re-runs.
    Weekly (--weekly):  Rebuilds profiles weekly — good speed/honesty compromise.
    Prebuild (--prebuild): Only build + cache profiles, no simulation.
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

log = logging.getLogger("backtest")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    datefmt="%H:%M:%S")

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# Number of parallel worker processes (leave 2 cores free for OS + main)
_N_WORKERS = max(1, min(os.cpu_count() - 2, 8))

# ── Slate caching ────────────────────────────────────────────────────────────

SLATE_CACHE_DIR = ROOT / "data" / "slate_cache"


def _cached_build_slate(date_str: str) -> list:
    """Build slate with disk caching to avoid redundant MLB API calls."""
    SLATE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = SLATE_CACHE_DIR / f"slate_{date_str}.json"
    if cache_file.exists():
        with open(cache_file) as f:
            return json.load(f)
    from slate_builder import build_slate
    slate = build_slate(date_str, mode="backtest")
    with open(cache_file, "w") as f:
        json.dump(slate, f)
    return slate


# ── Worker process helpers (multiprocessing) ────────────────────────────────

_worker_pipeline = None
_worker_profiles = None


def _init_worker(batter_path: str, pitcher_path: str):
    """Initialise each worker process: load profiles + create pipeline once."""
    global _worker_pipeline, _worker_profiles
    import logging as _logging
    for mod in ['pa_outcome_pipeline', 'game_simulator_v2',
                'train_matchup_model', 'comprehensive_generative_pipeline',
                'slate_builder', 'external_lineup_sources',
                'game_environment', 'baserunning_integration',
                'mlb_api_client', 'embedding_features',
                'enhanced_player_profiles']:
        _logging.getLogger(mod).setLevel(_logging.WARNING)

    from pa_outcome_pipeline import PAOutcomePipeline
    _worker_pipeline = PAOutcomePipeline()

    with open(batter_path) as f:
        bd = json.load(f)
        bd = bd.get('batter_profiles', bd)
    with open(pitcher_path) as f:
        pd_data = json.load(f)
        pd_data = pd_data.get('pitcher_profiles', pd_data)
    _worker_profiles = {'batters': bd, 'pitchers': pd_data}


def _init_worker_from_dict(profiles_dict: dict):
    """Initialise worker with pre-loaded profiles (for rolling backtest)."""
    global _worker_pipeline, _worker_profiles
    import logging as _logging
    for mod in ['pa_outcome_pipeline', 'game_simulator_v2',
                'train_matchup_model', 'comprehensive_generative_pipeline',
                'slate_builder', 'external_lineup_sources',
                'game_environment', 'baserunning_integration',
                'mlb_api_client', 'embedding_features',
                'enhanced_player_profiles']:
        _logging.getLogger(mod).setLevel(_logging.WARNING)

    from pa_outcome_pipeline import PAOutcomePipeline
    _worker_pipeline = PAOutcomePipeline()
    _worker_profiles = profiles_dict


def _simulate_game_worker(args: tuple) -> dict | None:
    """Worker function: simulate one game N times, return aggregated result."""
    game, n_sims = args
    from game_simulator_v2 import simulate_game

    away = game['away_abbr']
    home = game['home_abbr']
    away_wins = 0
    away_rs_total = 0.0
    home_rs_total = 0.0
    valid_sims = 0

    for _ in range(n_sims):
        try:
            result = simulate_game(
                _worker_pipeline, _worker_profiles,
                game['away_lineup'], game['home_lineup'],
                game['away_sp_id'], game['home_sp_id'],
                away_bullpen=game.get('away_bullpen'),
                home_bullpen=game.get('home_bullpen'),
                verbose=False,
                venue_team=home,
                environment=game.get('environment'),
                reliever_usage=game.get('reliever_usage'),
                ability_sampling=True,
            )
            away_rs_total += result.away_total
            home_rs_total += result.home_total
            if result.away_total > result.home_total:
                away_wins += 1
            valid_sims += 1
        except Exception:
            pass

    if valid_sims == 0:
        return None

    return {
        'away': away, 'home': home,
        'away_win_pct': away_wins / valid_sims * 100,
        'away_rs': away_rs_total / valid_sims,
        'home_rs': home_rs_total / valid_sims,
    }


def iter_dates(start: str, end: str):
    """Yield YYYY-MM-DD strings from start to end inclusive."""
    d = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end, "%Y-%m-%d")
    while d <= e:
        yield d.strftime("%Y-%m-%d")
        d += timedelta(days=1)


def run_backtest(start: str, end: str, sims: int = 1000,
                 skip_existing: bool = True, n_workers: int = _N_WORKERS):
    """
    Run backtest simulations across a date range using parallel workers.

    Args:
        start: YYYY-MM-DD first date
        end: YYYY-MM-DD last date
        sims: simulations per game (default 1000)
        skip_existing: skip dates already in the prediction DB
        n_workers: number of parallel worker processes
    """
    from prediction_tracker import log_predictions, backfill_results, _get_db

    # Check what dates already exist in DB
    existing_dates = set()
    if skip_existing:
        try:
            db = _get_db()
            rows = db.execute(
                "SELECT DISTINCT game_date FROM predictions").fetchall()
            existing_dates = {r['game_date'] for r in rows}
            db.close()
        except Exception:
            pass

    dates = list(iter_dates(start, end))
    log.info(f"Backtest: {start} to {end} ({len(dates)} days, {sims} sims/game, "
             f"{n_workers} workers)")
    if existing_dates:
        skippable = sum(1 for d in dates if d in existing_dates)
        if skippable:
            log.info(f"  {skippable} date(s) already in DB (will skip)")

    # Suppress noisy sub-module logging
    for mod in ['pa_outcome_pipeline', 'game_simulator_v2',
                'train_matchup_model', 'comprehensive_generative_pipeline',
                'slate_builder', 'external_lineup_sources',
                'game_environment', 'baserunning_integration',
                'mlb_api_client', 'embedding_features']:
        logging.getLogger(mod).setLevel(logging.WARNING)

    profiles_dir = ROOT / "updated_player_profiles"
    batter_file = profiles_dir / "final_batter_profiles.json"
    pitcher_file = profiles_dir / "final_pitcher_profiles.json"

    for f in [batter_file, pitcher_file]:
        if not f.exists():
            log.error(f"Required file missing: {f.name}. Run pipeline --build --train first.")
            sys.exit(1)

    total_games = 0
    total_logged = 0
    failed_dates = []
    t_start = time.time()

    # Start worker pool once — workers load their own pipeline + profiles
    log.info(f"  Starting {n_workers} worker processes...")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(str(batter_file), str(pitcher_file)),
    ) as pool:
        for di, date_str in enumerate(dates):
            if date_str in existing_dates and skip_existing:
                continue

            log.info(f"[{di + 1}/{len(dates)}] {date_str}")

            try:
                slate = _cached_build_slate(date_str)
            except Exception as e:
                log.warning(f"  Slate build failed: {e}")
                failed_dates.append(date_str)
                continue

            if not slate:
                log.info(f"  No games found")
                continue

            n_games = len(slate)
            log.info(f"  {n_games} games")

            # Submit all games on this date to the worker pool
            futures = {
                pool.submit(_simulate_game_worker, (game, sims)): game
                for game in slate
            }

            game_results = []
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    game_results.append(result)

            if game_results:
                logged = log_predictions(date_str, game_results, odds_data=None)
                total_logged += logged
                total_games += len(game_results)
                backfill_results(game_date=date_str)

            elapsed = time.time() - t_start
            rate = total_games / elapsed * 60 if elapsed > 0 else 0
            log.info(f"  Done ({total_games} games total, {rate:.0f} games/min)")

    elapsed = time.time() - t_start
    log.info(f"\nBacktest complete: {total_games} games in {elapsed / 60:.1f} min")
    if failed_dates:
        log.warning(f"  Failed dates: {', '.join(failed_dates)}")

    # NOTE: isotonic calibration disabled — it was overwriting raw sim values
    # in the DB, destroying the original predictions. Raw values are needed
    # for honest evaluation against closing lines.
    # if total_games > 50:
    #     from win_probability_calibrator import fit_from_db, apply_calibration_to_db
    #     fit_from_db()
    #     apply_calibration_to_db()

    return total_games


# ─────────────────────────────────────────────────────────────────────────────
#  ROLLING PROFILE BACKTEST
# ─────────────────────────────────────────────────────────────────────────────

def _simulate_dates(dates, sims, profiles, pipeline, existing_dates,
                    skip_existing, t_start, running_total, pool=None):
    """Simulate games for a list of dates using provided profiles.

    If *pool* is a ProcessPoolExecutor, games are dispatched in parallel.
    Otherwise falls back to sequential simulation.

    Returns (games_simulated, failed_dates).
    """
    from prediction_tracker import log_predictions, backfill_results

    total_games = running_total
    failed_dates = []

    for di, date_str in enumerate(dates):
        if date_str in existing_dates and skip_existing:
            continue

        log.info(f"  [{di + 1}/{len(dates)}] {date_str}")

        try:
            slate = _cached_build_slate(date_str)
        except Exception as e:
            log.warning(f"    Slate build failed: {e}")
            failed_dates.append(date_str)
            continue

        if not slate:
            log.info(f"    No games found")
            continue

        log.info(f"    {len(slate)} games")

        game_results = []

        if pool is not None:
            # Parallel path
            futures = {
                pool.submit(_simulate_game_worker, (game, sims)): game
                for game in slate
            }
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    game_results.append(result)
        else:
            # Sequential fallback
            from game_simulator_v2 import simulate_game as _sim_game
            for game in slate:
                away = game['away_abbr']
                home = game['home_abbr']
                away_wins = 0
                away_rs_total = 0.0
                home_rs_total = 0.0
                valid_sims = 0

                for _ in range(sims):
                    try:
                        result = _sim_game(
                            pipeline, profiles,
                            game['away_lineup'], game['home_lineup'],
                            game['away_sp_id'], game['home_sp_id'],
                            away_bullpen=game.get('away_bullpen'),
                            home_bullpen=game.get('home_bullpen'),
                            verbose=False,
                            venue_team=home,
                            environment=game.get('environment'),
                            reliever_usage=game.get('reliever_usage'),
                            ability_sampling=True,
                        )
                        away_rs_total += result.away_total
                        home_rs_total += result.home_total
                        if result.away_total > result.home_total:
                            away_wins += 1
                        valid_sims += 1
                    except Exception:
                        pass

                if valid_sims > 0:
                    game_results.append({
                        'away': away, 'home': home,
                        'away_win_pct': away_wins / valid_sims * 100,
                        'away_rs': away_rs_total / valid_sims,
                        'home_rs': home_rs_total / valid_sims,
                    })

        if game_results:
            logged = log_predictions(date_str, game_results, odds_data=None)
            total_games += logged
            backfill_results(game_date=date_str)

        elapsed = time.time() - t_start
        rate = total_games / elapsed * 60 if elapsed > 0 else 0
        log.info(f"    Done ({total_games} games total, {rate:.0f} games/min)")

    return total_games, failed_dates


def _monthly_windows(start: str, end: str):
    """Split a date range into monthly windows with profile cutoff dates.

    Yields (window_start, window_end, profile_cutoff) tuples.
    profile_cutoff is the last day of the month before window_start.
    """
    from datetime import date
    d_start = datetime.strptime(start, "%Y-%m-%d").date()
    d_end = datetime.strptime(end, "%Y-%m-%d").date()

    # Start from the first of the month containing d_start
    cursor = d_start.replace(day=1)

    while cursor <= d_end:
        w_start = max(cursor, d_start)
        # End of this month
        if cursor.month == 12:
            next_month = cursor.replace(year=cursor.year + 1, month=1, day=1)
        else:
            next_month = cursor.replace(month=cursor.month + 1, day=1)
        w_end = min(next_month - timedelta(days=1), d_end)

        # Profile cutoff: day before window starts
        cutoff = w_start - timedelta(days=1)

        yield (w_start.isoformat(), w_end.isoformat(), cutoff.isoformat())

        cursor = next_month


def _daily_windows(start: str, end: str):
    """Each day gets its own profile snapshot.

    Yields (window_start, window_end, profile_cutoff) where window is a
    single day and cutoff is the day before.
    """
    d_start = datetime.strptime(start, "%Y-%m-%d").date()
    d_end = datetime.strptime(end, "%Y-%m-%d").date()
    cursor = d_start
    while cursor <= d_end:
        cutoff = (cursor - timedelta(days=1)).isoformat()
        yield (cursor.isoformat(), cursor.isoformat(), cutoff)
        cursor += timedelta(days=1)


def _weekly_windows(start: str, end: str):
    """7-day windows with profile cutoff = day before window start.

    Yields (window_start, window_end, profile_cutoff) tuples.
    """
    d_start = datetime.strptime(start, "%Y-%m-%d").date()
    d_end = datetime.strptime(end, "%Y-%m-%d").date()
    cursor = d_start
    while cursor <= d_end:
        w_end = min(cursor + timedelta(days=6), d_end)
        cutoff = (cursor - timedelta(days=1)).isoformat()
        yield (cursor.isoformat(), w_end.isoformat(), cutoff)
        cursor += timedelta(days=7)


# ── Profile caching ────────────────────────────────────────────────────────

PROFILE_CACHE_DIR = ROOT / "data" / "profile_cache"


def _cache_path(cutoff: str) -> Path:
    """Return the cache file path for a given profile cutoff date."""
    return PROFILE_CACHE_DIR / f"profiles_{cutoff}.pkl.gz"


def _save_profiles(profiles: dict, cutoff: str):
    """Save profiles to gzip-compressed pickle cache."""
    import pickle, gzip
    PROFILE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cutoff)
    with gzip.open(path, 'wb', compresslevel=1) as f:
        pickle.dump(profiles, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = path.stat().st_size / 1e6
    log.info(f"  Cached profiles to {path.name} ({size_mb:.1f} MB)")


def _load_profiles(cutoff: str) -> dict | None:
    """Load profiles from cache. Returns None if not cached."""
    import pickle, gzip
    path = _cache_path(cutoff)
    if not path.exists():
        return None
    with gzip.open(path, 'rb') as f:
        profiles = pickle.load(f)
    log.info(f"  Loaded cached profiles from {path.name} "
             f"({len(profiles.get('batters', {}))} batters, "
             f"{len(profiles.get('pitchers', {}))} pitchers)")
    return profiles


def run_rolling_backtest(start: str, end: str, sims: int = 200,
                         skip_existing: bool = True,
                         window_mode: str = 'monthly',
                         prebuild_only: bool = False):
    """Rolling profile backtest — rebuild profiles at specified intervals.

    For each window in the backtest range:
      1. Build (or load cached) profiles from Statcast data up to the cutoff
      2. Simulate that window's games using those profiles
      3. Store RAW (uncalibrated) win percentages

    After all windows complete, fit isotonic calibration on the full
    dataset and show the calibrated evaluation.

    Args:
        window_mode: 'monthly', 'weekly', or 'daily'
        prebuild_only: If True, only build profiles and cache them (no simulation)
    """
    import pandas as pd
    from prediction_tracker import _get_db
    from pa_outcome_pipeline import PAOutcomePipeline
    from enhanced_player_profiles import (
        build_enhanced_pitcher_profiles,
        build_enhanced_batter_profiles,
    )

    # Suppress noisy sub-module logging
    for mod in ['pa_outcome_pipeline', 'game_simulator_v2',
                'train_matchup_model', 'comprehensive_generative_pipeline',
                'slate_builder', 'external_lineup_sources',
                'game_environment', 'baserunning_integration',
                'mlb_api_client', 'enhanced_player_profiles']:
        logging.getLogger(mod).setLevel(logging.WARNING)

    # Check existing dates
    existing_dates = set()
    if skip_existing and not prebuild_only:
        try:
            db = _get_db()
            rows = db.execute(
                "SELECT DISTINCT game_date FROM predictions").fetchall()
            existing_dates = {r['game_date'] for r in rows}
            db.close()
        except Exception:
            pass

    # Load CSV once
    csv_path = ROOT / "combined_statcast_2024_2025.csv"
    log.info(f"Loading {csv_path.name}...")
    df = pd.read_csv(csv_path, low_memory=False)
    log.info(f"Loaded {len(df):,} Statcast rows")

    if 'game_date' in df.columns:
        df['game_date'] = pd.to_datetime(df['game_date'])

    # Apply profile_build.start from config (excludes spring training)
    cfg_path = ROOT / "pipeline_config.json"
    profile_start = "2024-03-28"  # default: opening day 2024
    if cfg_path.exists():
        with open(cfg_path) as f:
            cfg = json.load(f)
        ps = cfg.get("profile_build", {}).get("start")
        if ps:
            profile_start = ps
    df = df[df['game_date'] >= pd.Timestamp(profile_start)]
    log.info(f"  Filtered to ≥ {profile_start}: {len(df):,} rows")

    pipeline = None
    if not prebuild_only:
        pipeline = PAOutcomePipeline()

    # Select window generator
    if window_mode == 'daily':
        windows = list(_daily_windows(start, end))
        mode_label = 'daily'
    elif window_mode == 'weekly':
        windows = list(_weekly_windows(start, end))
        mode_label = 'weekly'
    else:
        windows = list(_monthly_windows(start, end))
        mode_label = 'monthly'

    # De-duplicate cutoff dates (daily windows can share cutoffs if
    # the same day appears in multiple windows — not typical, but safe)
    seen_cutoffs = set()
    unique_windows = []
    for w in windows:
        unique_windows.append(w)
        seen_cutoffs.add(w[2])

    n_unique_builds = len(seen_cutoffs)
    # Check how many are already cached
    n_cached = sum(1 for c in seen_cutoffs if _cache_path(c).exists())

    if prebuild_only:
        log.info(f"Pre-building {mode_label} profiles: {start} to {end} | "
                 f"{n_unique_builds} unique cutoffs ({n_cached} already cached)")
    else:
        log.info(f"Rolling backtest ({mode_label}): {start} to {end} | "
                 f"{len(windows)} windows | {sims} sims/game | "
                 f"{n_cached}/{n_unique_builds} profile snapshots cached")

    total_games = 0
    all_failed = []
    t_start = time.time()
    last_cutoff = None
    last_profiles = None

    for wi, (w_start, w_end, cutoff) in enumerate(unique_windows):
        log.info(f"\n{'=' * 60}")
        log.info(f"WINDOW {wi + 1}/{len(unique_windows)}: {w_start} to {w_end}")
        log.info(f"  Profile cutoff: {cutoff}")
        log.info(f"{'=' * 60}")

        # Re-use profiles if cutoff hasn't changed (shouldn't happen
        # with unique_windows, but defensive)
        if cutoff == last_cutoff and last_profiles is not None:
            profiles = last_profiles
        else:
            # Try loading from cache first
            profiles = _load_profiles(cutoff)

            if profiles is None:
                # Build from scratch
                cutoff_dt = pd.Timestamp(cutoff)
                df_window = df[df['game_date'] <= cutoff_dt]
                log.info(f"  Profile data: {len(df_window):,} rows (≤ {cutoff})")

                t_build = time.time()
                log.info(f"  Building pitcher profiles...")
                pitcher_profiles = build_enhanced_pitcher_profiles(
                    df_window, checkpoint_interval=99999)
                log.info(f"  Built {len(pitcher_profiles)} pitcher profiles")

                log.info(f"  Building batter profiles...")
                batter_profiles = build_enhanced_batter_profiles(
                    df_window, checkpoint_interval=99999)
                log.info(f"  Built {len(batter_profiles)} batter profiles")
                log.info(f"  Profile build: {time.time() - t_build:.0f}s")

                profiles = {'batters': batter_profiles, 'pitchers': pitcher_profiles}

                # Cache for future runs
                _save_profiles(profiles, cutoff)

            last_cutoff = cutoff
            last_profiles = profiles

        if prebuild_only:
            continue

        # Simulate this window's dates using a parallel worker pool.
        # Each window gets its own pool because profiles differ per cutoff.
        dates = list(iter_dates(w_start, w_end))
        log.info(f"  Starting {_N_WORKERS} worker processes for window...")
        with ProcessPoolExecutor(
            max_workers=_N_WORKERS,
            initializer=_init_worker_from_dict,
            initargs=(profiles,),
        ) as pool:
            total_games, failed = _simulate_dates(
                dates, sims, profiles, pipeline, existing_dates,
                skip_existing, t_start, total_games, pool=pool,
            )
        all_failed.extend(failed)

    elapsed = time.time() - t_start

    if prebuild_only:
        log.info(f"\nProfile pre-build complete in {elapsed / 60:.1f} min")
        log.info(f"  Cache directory: {PROFILE_CACHE_DIR}")
        return 0

    log.info(f"\nRolling backtest ({mode_label}) complete: "
             f"{total_games} games in {elapsed / 60:.1f} min")
    if all_failed:
        log.warning(f"  Failed dates: {', '.join(all_failed)}")

    # NOTE: isotonic calibration disabled — see static backtest comment above
    # from win_probability_calibrator import fit_from_db, apply_calibration_to_db
    # fit_from_db()
    # apply_calibration_to_db()

    return total_games


def main():
    parser = argparse.ArgumentParser(
        description='Batch backtest: simulate historical slates and evaluate model accuracy',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python batch_backtest.py                                    # Full 2H 2025 backtest
    python batch_backtest.py --rolling --sims 200                # Rolling monthly profiles
    python batch_backtest.py --daily --sims 200                  # Daily profiles (production replica)
    python batch_backtest.py --weekly --sims 200                 # Weekly profiles (compromise)
    python batch_backtest.py --prebuild --daily                  # Pre-build daily profile cache
    python batch_backtest.py --start 2025-08-01 --end 2025-08-07  # One week
    python batch_backtest.py --sims 500                         # Faster (less precise)
    python batch_backtest.py --report-only                      # Just show existing results
    python batch_backtest.py --no-skip                          # Re-run all dates (overwrite)
        """)

    parser.add_argument('--start', default='2025-07-01',
                        help='Start date YYYY-MM-DD (default: 2025-07-01)')
    parser.add_argument('--end', default='2025-09-28',
                        help='End date YYYY-MM-DD (default: 2025-09-28)')
    parser.add_argument('--sims', type=int, default=1000,
                        help='Sims per game (default: 1000). Lower = faster but noisier.')
    parser.add_argument('--rolling', action='store_true',
                        help='Rolling monthly profiles — rebuild profiles at each month boundary')
    parser.add_argument('--daily', action='store_true',
                        help='Daily profiles — closest to production. Profiles cached to disk.')
    parser.add_argument('--weekly', action='store_true',
                        help='Weekly profiles — good speed/honesty compromise.')
    parser.add_argument('--prebuild', action='store_true',
                        help='Only build and cache profiles, no simulation.')
    parser.add_argument('--report-only', action='store_true',
                        help='Skip simulation, just print evaluation report')
    parser.add_argument('--no-skip', action='store_true',
                        help='Re-run dates already in the DB (overwrites)')
    parser.add_argument('--workers', type=int, default=_N_WORKERS,
                        help=f'Number of parallel worker processes (default: {_N_WORKERS})')

    args = parser.parse_args()

    if args.report_only:
        from prediction_tracker import print_evaluation_report
        print_evaluation_report()
        return

    # Determine window mode
    if args.daily:
        window_mode = 'daily'
    elif args.weekly:
        window_mode = 'weekly'
    elif args.rolling:
        window_mode = 'monthly'
    else:
        window_mode = None  # static mode

    if window_mode:
        n = run_rolling_backtest(args.start, args.end, sims=args.sims,
                                 skip_existing=not args.no_skip,
                                 window_mode=window_mode,
                                 prebuild_only=args.prebuild)
    else:
        if args.prebuild:
            log.error("--prebuild requires --daily, --weekly, or --rolling")
            return
        n = run_backtest(args.start, args.end, sims=args.sims,
                         skip_existing=not args.no_skip,
                         n_workers=args.workers)

    if n > 0:
        from prediction_tracker import print_evaluation_report
        print_evaluation_report()


if __name__ == '__main__':
    main()
