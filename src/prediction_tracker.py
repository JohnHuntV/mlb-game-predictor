"""
Prediction Tracker — Persistent evaluation of simulation accuracy.

Three evaluation pillars:
  1. Brier Score:  Mean squared error of probabilistic forecasts
  2. Calibration:  Bucketed predicted-vs-actual win rates
  3. CLV:          Closing Line Value — did we beat the market?

Stores all predictions + results in SQLite for longitudinal analysis.

Usage:
    # Called automatically by pipeline after simulation
    from prediction_tracker import log_predictions, backfill_results, print_evaluation_report

    # Manual evaluation
    python prediction_tracker.py                   # Show full report
    python prediction_tracker.py --backfill        # Fetch results for completed games
    python prediction_tracker.py --closing-odds    # Capture closing lines
"""

import json
import logging
import math
import sqlite3
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

ROOT = Path(__file__).parent
DB_PATH = ROOT / "predictions.db"


# ─────────────────────────────────────────────────────────────────────────────
#  SCHEMA
# ─────────────────────────────────────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    game_date       TEXT    NOT NULL,
    away_team       TEXT    NOT NULL,
    home_team       TEXT    NOT NULL,
    sim_away_win_pct REAL,
    sim_home_win_pct REAL,
    sim_away_runs   REAL,
    sim_home_runs   REAL,
    opening_away_ml INTEGER,
    opening_home_ml INTEGER,
    opening_away_implied REAL,
    opening_home_implied REAL,
    opening_book    TEXT,
    closing_away_ml INTEGER,
    closing_home_ml INTEGER,
    closing_away_implied REAL,
    closing_home_implied REAL,
    closing_book    TEXT,
    actual_away_runs INTEGER,
    actual_home_runs INTEGER,
    actual_winner   TEXT,
    prediction_ts   TEXT,
    closing_ts      TEXT,
    result_ts       TEXT,
    UNIQUE(game_date, away_team, home_team)
);

CREATE INDEX IF NOT EXISTS idx_pred_date ON predictions(game_date);
CREATE INDEX IF NOT EXISTS idx_pred_result ON predictions(actual_winner);

-- Raw MC win percentage (before any calibration) for calibrator fitting
CREATE TABLE IF NOT EXISTS _col_check (x INTEGER);
DROP TABLE IF EXISTS _col_check;
"""


def _get_db() -> sqlite3.Connection:
    """Open (and initialize if needed) the predictions database."""
    db = sqlite3.connect(str(DB_PATH))
    db.row_factory = sqlite3.Row
    db.executescript(_SCHEMA)
    # Add raw_mc_away_win_pct column if missing (ALTERing existing DBs)
    try:
        db.execute("SELECT raw_mc_away_win_pct FROM predictions LIMIT 1")
    except sqlite3.OperationalError:
        db.execute("ALTER TABLE predictions ADD COLUMN raw_mc_away_win_pct REAL")
        db.commit()
    return db


# ─────────────────────────────────────────────────────────────────────────────
#  1. LOG PREDICTIONS (called after simulation)
# ─────────────────────────────────────────────────────────────────────────────

def log_predictions(game_date: str,
                    game_results: list,
                    odds_data: Optional[Dict] = None) -> int:
    """
    Persist simulation predictions and opening odds to SQLite.

    Args:
        game_date: YYYY-MM-DD
        game_results: list of dicts from step_simulate (must have away, home,
                      away_win_pct, away_rs, home_rs)
        odds_data: dict from fetch_odds {(away, home): {...}} or None

    Returns:
        Number of predictions logged.
    """
    if not game_results:
        return 0

    db = _get_db()
    now = datetime.now(timezone.utc).isoformat()
    logged = 0

    # OAK ↔ ATH normalization for odds lookup
    _EQUIV = {'OAK': 'ATH', 'ATH': 'OAK'}

    for gr in game_results:
        away = gr['away']
        home = gr['home']
        sim_away = gr['away_win_pct']  # 0-100 scale (calibrated)
        sim_home = 100.0 - sim_away
        raw_away = gr.get('raw_away_win_pct', sim_away)  # 0-100 raw MC

        # Find matching odds
        o_away_ml = o_home_ml = None
        o_away_imp = o_home_imp = None
        o_book = None
        if odds_data:
            key = (away, home)
            if key not in odds_data:
                for a, h in [(_EQUIV.get(away, away), home),
                             (away, _EQUIV.get(home, home)),
                             (_EQUIV.get(away, away), _EQUIV.get(home, home))]:
                    if (a, h) in odds_data:
                        key = (a, h)
                        break
            od = odds_data.get(key)
            if od:
                o_away_ml = od.get('away_ml')
                o_home_ml = od.get('home_ml')
                o_away_imp = od.get('away_implied')
                o_home_imp = od.get('home_implied')
                o_book = od.get('book')

        try:
            db.execute("""
                INSERT INTO predictions
                    (game_date, away_team, home_team,
                     sim_away_win_pct, sim_home_win_pct,
                     sim_away_runs, sim_home_runs,
                     opening_away_ml, opening_home_ml,
                     opening_away_implied, opening_home_implied,
                     opening_book, prediction_ts,
                     raw_mc_away_win_pct)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_date, away_team, home_team)
                DO UPDATE SET
                    sim_away_win_pct = excluded.sim_away_win_pct,
                    sim_home_win_pct = excluded.sim_home_win_pct,
                    sim_away_runs = excluded.sim_away_runs,
                    sim_home_runs = excluded.sim_home_runs,
                    opening_away_ml = excluded.opening_away_ml,
                    opening_home_ml = excluded.opening_home_ml,
                    opening_away_implied = excluded.opening_away_implied,
                    opening_home_implied = excluded.opening_home_implied,
                    opening_book = excluded.opening_book,
                    prediction_ts = excluded.prediction_ts,
                    raw_mc_away_win_pct = excluded.raw_mc_away_win_pct
            """, (game_date, away, home,
                  round(sim_away / 100, 4), round(sim_home / 100, 4),
                  round(gr['away_rs'], 3), round(gr['home_rs'], 3),
                  o_away_ml, o_home_ml,
                  round(o_away_imp, 4) if o_away_imp else None,
                  round(o_home_imp, 4) if o_home_imp else None,
                  o_book, now,
                  round(raw_away / 100, 4)))
            logged += 1
        except Exception as e:
            log.warning(f"  Failed to log prediction {away}@{home}: {e}")

    db.commit()
    db.close()
    log.info(f"  Logged {logged} prediction(s) to {DB_PATH.name}")
    return logged


# ─────────────────────────────────────────────────────────────────────────────
#  2. CAPTURE CLOSING ODDS (run near game time, ~30 min before first pitch)
# ─────────────────────────────────────────────────────────────────────────────

def capture_closing_odds(api_key: str, game_date: Optional[str] = None) -> int:
    """
    Fetch current odds and store as closing lines for games on game_date.
    Should be called as close to game time as possible.

    Returns number of games updated.
    """
    if not api_key:
        log.warning("  No API key — cannot capture closing odds")
        return 0

    try:
        from odds_and_dfs import fetch_odds
        odds = fetch_odds(api_key)
    except Exception as e:
        log.warning(f"  Failed to fetch closing odds: {e}")
        return 0

    if not odds:
        return 0

    if not game_date:
        game_date = datetime.now().strftime('%Y-%m-%d')

    db = _get_db()
    now = datetime.now(timezone.utc).isoformat()
    updated = 0

    _EQUIV = {'OAK': 'ATH', 'ATH': 'OAK'}

    for (away, home), od in odds.items():
        # Try both abbreviation variants
        candidates = [
            (away, home),
            (_EQUIV.get(away, away), home),
            (away, _EQUIV.get(home, home)),
            (_EQUIV.get(away, away), _EQUIV.get(home, home)),
        ]
        for a, h in candidates:
            cur = db.execute(
                "SELECT id FROM predictions WHERE game_date = ? AND away_team = ? AND home_team = ?",
                (game_date, a, h))
            row = cur.fetchone()
            if row:
                db.execute("""
                    UPDATE predictions SET
                        closing_away_ml = ?, closing_home_ml = ?,
                        closing_away_implied = ?, closing_home_implied = ?,
                        closing_book = ?, closing_ts = ?
                    WHERE id = ?
                """, (od.get('away_ml'), od.get('home_ml'),
                      round(od.get('away_implied', 0), 4),
                      round(od.get('home_implied', 0), 4),
                      od.get('book', ''), now, row['id']))
                updated += 1
                break

    db.commit()
    db.close()
    log.info(f"  Captured closing odds for {updated} game(s)")
    return updated


# ─────────────────────────────────────────────────────────────────────────────
#  3. BACKFILL ACTUAL RESULTS (run after games complete)
# ─────────────────────────────────────────────────────────────────────────────

def backfill_results(game_date: Optional[str] = None,
                     days_back: int = 3) -> int:
    """
    Fetch actual game results from MLB Stats API and update predictions.

    Checks all games in the DB without results, going back `days_back` days.
    Returns number of games updated.
    """
    db = _get_db()
    now = datetime.now(timezone.utc).isoformat()

    # Find predictions missing results
    if game_date:
        rows = db.execute(
            "SELECT id, game_date, away_team, home_team FROM predictions "
            "WHERE actual_winner IS NULL AND game_date = ?",
            (game_date,)).fetchall()
    else:
        rows = db.execute(
            "SELECT id, game_date, away_team, home_team FROM predictions "
            "WHERE actual_winner IS NULL "
            "ORDER BY game_date DESC").fetchall()

    if not rows:
        log.info("  No predictions pending results")
        db.close()
        return 0

    # Group by date for efficient API calls
    dates = sorted(set(r['game_date'] for r in rows))
    log.info(f"  Backfilling results for {len(rows)} game(s) across {len(dates)} date(s)")

    # OAK ↔ ATH normalization
    _MLB_ABBR_MAP = {
        'ARI': 'AZ', 'AZ': 'AZ', 'WSN': 'WSH', 'WSH': 'WSH',
        'ATH': 'ATH', 'OAK': 'OAK',
    }
    _EQUIV = {'OAK': 'ATH', 'ATH': 'OAK'}

    updated = 0
    for date_str in dates:
        actual_scores = _fetch_actual_scores(date_str)
        if not actual_scores:
            continue

        date_rows = [r for r in rows if r['game_date'] == date_str]
        for r in date_rows:
            away, home = r['away_team'], r['home_team']
            # Try direct match and equivalents
            score = None
            for a, h in [(away, home),
                         (_EQUIV.get(away, away), home),
                         (away, _EQUIV.get(home, home)),
                         (_EQUIV.get(away, away), _EQUIV.get(home, home))]:
                if (a, h) in actual_scores:
                    score = actual_scores[(a, h)]
                    break

            if score is None:
                continue

            a_runs, h_runs = score
            winner = 'away' if a_runs > h_runs else 'home'
            db.execute("""
                UPDATE predictions SET
                    actual_away_runs = ?, actual_home_runs = ?,
                    actual_winner = ?, result_ts = ?
                WHERE id = ?
            """, (a_runs, h_runs, winner, now, r['id']))
            updated += 1

    db.commit()
    db.close()
    log.info(f"  Backfilled results for {updated} game(s)")
    return updated


def _fetch_actual_scores(date_str: str) -> Dict[Tuple[str, str], Tuple[int, int]]:
    """Fetch final scores from MLB Stats API for a given date."""
    url = (f"https://statsapi.mlb.com/api/v1/schedule"
           f"?sportId=1&date={date_str}"
           f"&hydrate=linescore")

    # MLB team ID → abbreviation
    _TEAM_ID_TO_ABBR = {
        108: 'LAA', 109: 'AZ',  110: 'BAL', 111: 'BOS', 112: 'CHC',
        113: 'CIN', 114: 'CLE', 115: 'COL', 116: 'DET', 117: 'HOU',
        118: 'KC',  119: 'LAD', 120: 'WSH', 121: 'NYM', 133: 'ATH',
        134: 'PIT', 135: 'SD',  136: 'SEA', 137: 'SF',  138: 'STL',
        139: 'TB',  140: 'TEX', 141: 'TOR', 142: 'MIN', 143: 'PHI',
        144: 'ATL', 145: 'CWS', 146: 'MIA', 147: 'NYY', 158: 'MIL',
    }

    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'BaseballPredictor/1.0'})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
    except Exception as e:
        log.warning(f"  Failed to fetch scores for {date_str}: {e}")
        return {}

    scores = {}
    for date_entry in data.get('dates', []):
        for game in date_entry.get('games', []):
            status = game.get('status', {}).get('detailedState', '')
            if status not in ('Final', 'Game Over', 'Completed Early'):
                continue

            away_id = game.get('teams', {}).get('away', {}).get('team', {}).get('id')
            home_id = game.get('teams', {}).get('home', {}).get('team', {}).get('id')
            away_abbr = _TEAM_ID_TO_ABBR.get(away_id, '???')
            home_abbr = _TEAM_ID_TO_ABBR.get(home_id, '???')

            linescore = game.get('linescore', {})
            away_runs = linescore.get('teams', {}).get('away', {}).get('runs')
            home_runs = linescore.get('teams', {}).get('home', {}).get('runs')

            if away_runs is not None and home_runs is not None:
                scores[(away_abbr, home_abbr)] = (away_runs, home_runs)

    return scores


# ─────────────────────────────────────────────────────────────────────────────
#  4. BRIER SCORE
# ─────────────────────────────────────────────────────────────────────────────

def compute_brier_score(game_date: Optional[str] = None,
                        last_n: Optional[int] = None) -> Optional[dict]:
    """
    Compute Brier score over all resolved predictions.

    Brier = (1/N) * Σ(forecast - outcome)²
    where forecast = sim_away_win_pct (0-1) and outcome = 1 if away won, 0 if home won

    Baseline (always guess 0.50) = 0.250
    Good model < 0.230
    Sharp closing lines ≈ 0.200-0.210

    Returns dict with brier_score, n_games, baseline, skill_score, or None.
    """
    db = _get_db()

    if game_date:
        rows = db.execute(
            "SELECT sim_away_win_pct, actual_winner FROM predictions "
            "WHERE actual_winner IS NOT NULL AND game_date = ?",
            (game_date,)).fetchall()
    elif last_n:
        rows = db.execute(
            "SELECT sim_away_win_pct, actual_winner FROM predictions "
            "WHERE actual_winner IS NOT NULL "
            "ORDER BY game_date DESC LIMIT ?",
            (last_n,)).fetchall()
    else:
        rows = db.execute(
            "SELECT sim_away_win_pct, actual_winner FROM predictions "
            "WHERE actual_winner IS NOT NULL").fetchall()

    db.close()

    if not rows:
        return None

    n = len(rows)
    sse = 0.0
    for r in rows:
        forecast = r['sim_away_win_pct']  # 0-1
        outcome = 1.0 if r['actual_winner'] == 'away' else 0.0
        sse += (forecast - outcome) ** 2

    brier = sse / n
    baseline = 0.25  # always-50% model
    # Brier Skill Score: 1 - (brier / baseline), >0 means better than coin flip
    skill = 1.0 - (brier / baseline) if baseline > 0 else 0.0

    return {
        'brier_score': round(brier, 4),
        'n_games': n,
        'baseline': baseline,
        'skill_score': round(skill, 4),
        'better_than_coin_flip': brier < baseline,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  5. CALIBRATION ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def compute_calibration(n_buckets: int = 10) -> Optional[list]:
    """
    Group predictions into probability buckets and compare to actual outcomes.

    Returns list of dicts: [{bucket_low, bucket_high, bucket_mid,
                             n_games, predicted_avg, actual_pct, gap}]
    """
    db = _get_db()
    rows = db.execute(
        "SELECT sim_away_win_pct, sim_home_win_pct, actual_winner "
        "FROM predictions WHERE actual_winner IS NOT NULL").fetchall()
    db.close()

    if not rows:
        return None

    # For calibration, we evaluate from EACH team's perspective.
    # This doubles the sample size and makes the curve symmetric.
    predictions = []
    for r in rows:
        # Away team perspective
        predictions.append((r['sim_away_win_pct'],
                            1.0 if r['actual_winner'] == 'away' else 0.0))
        # Home team perspective
        predictions.append((r['sim_home_win_pct'],
                            1.0 if r['actual_winner'] == 'home' else 0.0))

    bucket_size = 1.0 / n_buckets
    buckets = []
    for i in range(n_buckets):
        lo = i * bucket_size
        hi = (i + 1) * bucket_size
        mid = (lo + hi) / 2

        in_bucket = [(f, o) for f, o in predictions if lo <= f < hi]
        if i == n_buckets - 1:  # last bucket includes upper bound
            in_bucket = [(f, o) for f, o in predictions if lo <= f <= hi]

        if not in_bucket:
            buckets.append({
                'bucket_low': round(lo, 2), 'bucket_high': round(hi, 2),
                'bucket_mid': round(mid, 2),
                'n_games': 0, 'predicted_avg': None,
                'actual_pct': None, 'gap': None,
            })
            continue

        n = len(in_bucket)
        pred_avg = sum(f for f, _ in in_bucket) / n
        actual_avg = sum(o for _, o in in_bucket) / n
        gap = actual_avg - pred_avg

        buckets.append({
            'bucket_low': round(lo, 2), 'bucket_high': round(hi, 2),
            'bucket_mid': round(mid, 2),
            'n_games': n,
            'predicted_avg': round(pred_avg, 3),
            'actual_pct': round(actual_avg, 3),
            'gap': round(gap, 3),
        })

    return buckets


# ─────────────────────────────────────────────────────────────────────────────
#  6. CLV — CLOSING LINE VALUE
# ─────────────────────────────────────────────────────────────────────────────

def compute_clv() -> Optional[dict]:
    """
    Compute Closing Line Value: how often did our prediction-time odds
    represent value that the market later confirmed by moving toward us?

    CLV = closing_implied - opening_implied
    Positive CLV = we got a better price than closing (i.e., we beat the market).
    """
    db = _get_db()
    rows = db.execute(
        "SELECT away_team, home_team, game_date, "
        "  sim_away_win_pct, sim_home_win_pct, "
        "  opening_away_implied, opening_home_implied, "
        "  closing_away_implied, closing_home_implied "
        "FROM predictions "
        "WHERE opening_away_implied IS NOT NULL "
        "  AND closing_away_implied IS NOT NULL").fetchall()
    db.close()

    if not rows:
        return None

    clv_values = []
    beat_count = 0
    total = 0

    for r in rows:
        # For each side, compute CLV if our model identified value
        for side in ['away', 'home']:
            sim = r[f'sim_{side}_win_pct']
            opening_imp = r[f'opening_{side}_implied']
            closing_imp = r[f'closing_{side}_implied']

            if opening_imp is None or closing_imp is None:
                continue

            # Did our model think this side had value? (sim > opening implied)
            edge = sim - opening_imp
            if edge <= 0:
                continue  # We didn't identify value on this side

            # CLV = how much the line moved in our direction
            # If closing implied > opening implied, market moved toward us = positive CLV
            clv = closing_imp - opening_imp
            clv_values.append(clv)
            total += 1
            if clv > 0:
                beat_count += 1

    if not clv_values:
        return None

    return {
        'n_value_bets': total,
        'beat_close_pct': round(beat_count / total * 100, 1),
        'avg_clv': round(sum(clv_values) / len(clv_values) * 100, 2),  # in pct points
        'median_clv': round(sorted(clv_values)[len(clv_values) // 2] * 100, 2),
        'positive_clv': beat_count,
        'negative_clv': total - beat_count,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  7. COMPREHENSIVE REPORT
# ─────────────────────────────────────────────────────────────────────────────

def _record_accuracy() -> Optional[dict]:
    """Straight-up pick accuracy: did our favorite win?"""
    db = _get_db()
    rows = db.execute(
        "SELECT sim_away_win_pct, actual_winner FROM predictions "
        "WHERE actual_winner IS NOT NULL").fetchall()
    db.close()

    if not rows:
        return None

    correct = 0
    total = 0
    confident_correct = 0  # >60% confidence
    confident_total = 0

    for r in rows:
        pred_away = r['sim_away_win_pct']
        fav = 'away' if pred_away > 0.5 else 'home'
        total += 1
        if fav == r['actual_winner']:
            correct += 1

        conf = max(pred_away, 1 - pred_away)
        if conf >= 0.60:
            confident_total += 1
            if fav == r['actual_winner']:
                confident_correct += 1

    return {
        'total': total,
        'correct': correct,
        'accuracy': round(correct / total * 100, 1) if total else 0,
        'confident_total': confident_total,
        'confident_correct': confident_correct,
        'confident_accuracy': round(confident_correct / confident_total * 100, 1) if confident_total else 0,
    }


def _runs_accuracy() -> Optional[dict]:
    """Compare simulated avg runs to actual runs."""
    db = _get_db()
    rows = db.execute(
        "SELECT sim_away_runs, sim_home_runs, actual_away_runs, actual_home_runs "
        "FROM predictions WHERE actual_winner IS NOT NULL").fetchall()
    db.close()

    if not rows:
        return None

    total_errors = []
    for r in rows:
        if r['sim_away_runs'] and r['actual_away_runs'] is not None:
            total_errors.append(abs(r['sim_away_runs'] - r['actual_away_runs']))
        if r['sim_home_runs'] and r['actual_home_runs'] is not None:
            total_errors.append(abs(r['sim_home_runs'] - r['actual_home_runs']))

    if not total_errors:
        return None

    return {
        'mae_runs': round(sum(total_errors) / len(total_errors), 2),
        'n_team_games': len(total_errors),
    }


def print_evaluation_report(last_n: Optional[int] = None):
    """Print comprehensive evaluation dashboard."""
    SEP = "=" * 80
    print(f"\n{SEP}")
    print("  MODEL EVALUATION REPORT")
    print(SEP)

    db = _get_db()
    total_preds = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    resolved = db.execute(
        "SELECT COUNT(*) FROM predictions WHERE actual_winner IS NOT NULL").fetchone()[0]
    pending = db.execute(
        "SELECT COUNT(*) FROM predictions WHERE actual_winner IS NULL").fetchone()[0]
    with_closing = db.execute(
        "SELECT COUNT(*) FROM predictions WHERE closing_away_implied IS NOT NULL").fetchone()[0]
    dates = db.execute(
        "SELECT MIN(game_date), MAX(game_date) FROM predictions "
        "WHERE actual_winner IS NOT NULL").fetchone()
    db.close()

    print(f"\n  Database: {total_preds} predictions | "
          f"{resolved} resolved | {pending} pending | "
          f"{with_closing} with closing odds")
    if dates[0]:
        print(f"  Date range: {dates[0]} to {dates[1]}")

    if resolved == 0:
        print(f"\n  No resolved predictions yet. Run: python prediction_tracker.py --backfill")
        print(SEP)
        return

    # ── Brier Score ──
    brier = compute_brier_score(last_n=last_n)
    if brier:
        print(f"\n  -- BRIER SCORE {'(last ' + str(last_n) + ')' if last_n else ''} --")
        bs = brier['brier_score']
        n = brier['n_games']
        skill = brier['skill_score']
        verdict = ("CAPTURING SIGNAL" if bs < 0.230 else
                    "MARGINAL" if bs < 0.250 else
                    "NO SKILL (worse than coin flip)")
        print(f"  Brier Score:  {bs:.4f}  ({n} games)")
        print(f"  Baseline:     0.2500  (always pick 50%)")
        print(f"  Skill Score:  {skill:+.4f}  ({verdict})")
        print(f"  Target:       < 0.2300")

        # Rolling 50-game Brier
        if n >= 50:
            brier_50 = compute_brier_score(last_n=50)
            if brier_50:
                print(f"  Rolling 50:   {brier_50['brier_score']:.4f}")

    # ── Record Accuracy ──
    acc = _record_accuracy()
    if acc:
        print(f"\n  -- PICK ACCURACY --")
        print(f"  Overall:      {acc['correct']}/{acc['total']} "
              f"({acc['accuracy']}%)")
        if acc['confident_total']:
            print(f"  High conf:    {acc['confident_correct']}/{acc['confident_total']} "
                  f"({acc['confident_accuracy']}%)  [>=60% sim win]")

    # ── Runs Accuracy ──
    runs = _runs_accuracy()
    if runs:
        print(f"  Runs MAE:     {runs['mae_runs']} per team-game")

    # ── Calibration ──
    cal = compute_calibration()
    if cal:
        print(f"\n  -- CALIBRATION CURVE --")
        print(f"  {'Bucket':>12s}  {'N':>5s}  {'Predicted':>9s}  {'Actual':>8s}  {'Gap':>7s}  Visual")
        print(f"  {'-' * 65}")

        for b in cal:
            if b['n_games'] == 0:
                print(f"  {b['bucket_low']:.0%}-{b['bucket_high']:.0%}"
                      f"{'':>5s}   {'- no data -':>30s}")
                continue
            lo = f"{b['bucket_low']:.0%}"
            hi = f"{b['bucket_high']:.0%}"
            gap = b['gap']
            gap_str = f"{gap:+.1%}"
            # Visual bar: | marks perfect calibration
            bar_len = 20
            pred_pos = int(b['predicted_avg'] * bar_len)
            act_pos = int(b['actual_pct'] * bar_len)
            bar = list('.' * (bar_len + 1))
            bar[pred_pos] = 'o'
            bar[act_pos] = '#'
            if pred_pos == act_pos:
                bar[pred_pos] = '@'

            print(f"  {lo:>5s}-{hi:<5s}  {b['n_games']:>5d}  "
                  f"{b['predicted_avg']:>8.1%}  {b['actual_pct']:>7.1%}  "
                  f"{gap_str:>7s}  {''.join(bar)}")

        # Overall calibration error
        filled = [b for b in cal if b['n_games'] > 0]
        if filled:
            weighted_gap = sum(abs(b['gap']) * b['n_games'] for b in filled) / sum(b['n_games'] for b in filled)
            print(f"\n  Weighted calibration error: {weighted_gap:.1%}")

    # ── CLV ──
    clv = compute_clv()
    if clv:
        print(f"\n  -- CLOSING LINE VALUE --")
        print(f"  Value bets identified: {clv['n_value_bets']}")
        print(f"  Beat closing line:     {clv['positive_clv']}/{clv['n_value_bets']} "
              f"({clv['beat_close_pct']}%)")
        print(f"  Average CLV:           {clv['avg_clv']:+.2f}%")
        print(f"  Median CLV:            {clv['median_clv']:+.2f}%")
        verdict = ("BEATING THE MARKET" if clv['beat_close_pct'] > 55 else
                    "MARGINAL" if clv['beat_close_pct'] > 50 else
                    "NOT BEATING THE MARKET")
        print(f"  Verdict:               {verdict}")
    elif with_closing == 0:
        print(f"\n  -- CLOSING LINE VALUE --")
        print(f"  No closing odds captured yet.")
        print(f"  Run before first pitch: python prediction_tracker.py --closing-odds")

    print(f"\n{SEP}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(
        description='Prediction tracking & model evaluation',
        epilog="""
Examples:
  python prediction_tracker.py                     # Full evaluation report
  python prediction_tracker.py --backfill          # Fetch results for completed games
  python prediction_tracker.py --closing-odds      # Capture closing lines (run near game time)
  python prediction_tracker.py --last 50           # Report on last 50 games only
  python prediction_tracker.py --dump              # Dump all predictions as CSV
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('--backfill', action='store_true',
                        help='Fetch actual results for completed games')
    parser.add_argument('--closing-odds', action='store_true',
                        help='Capture current odds as closing lines')
    parser.add_argument('--last', type=int, default=None,
                        help='Limit report to last N games')
    parser.add_argument('--dump', action='store_true',
                        help='Dump all predictions to CSV')
    parser.add_argument('--date', default=None,
                        help='Specific date (YYYY-MM-DD) to backfill')
    args = parser.parse_args()

    if args.backfill:
        backfill_results(game_date=args.date)

    if args.closing_odds:
        cfg_path = ROOT / "pipeline_config.json"
        api_key = ""
        if cfg_path.exists():
            with open(cfg_path) as f:
                cfg = json.load(f)
            api_key = cfg.get('odds_api', {}).get('api_key', '')
        capture_closing_odds(api_key, game_date=args.date)

    if args.dump:
        db = _get_db()
        rows = db.execute(
            "SELECT game_date, away_team, home_team, "
            "sim_away_win_pct, sim_home_win_pct, "
            "sim_away_runs, sim_home_runs, "
            "opening_away_ml, opening_home_ml, "
            "closing_away_ml, closing_home_ml, "
            "actual_away_runs, actual_home_runs, actual_winner "
            "FROM predictions ORDER BY game_date, away_team").fetchall()
        db.close()
        if rows:
            import csv
            import sys
            writer = csv.writer(sys.stdout)
            writer.writerow([desc for desc in rows[0].keys()])
            for r in rows:
                writer.writerow(list(r))
        return

    # Default: show report
    print_evaluation_report(last_n=args.last)

    # Also run backfill if there are pending results but user didn't explicitly ask
    if not args.backfill:
        db = _get_db()
        pending = db.execute(
            "SELECT COUNT(*) FROM predictions WHERE actual_winner IS NULL").fetchone()[0]
        db.close()
        if pending > 0:
            print(f"  TIP: {pending} game(s) pending results. "
                  f"Run: python prediction_tracker.py --backfill\n")


if __name__ == '__main__':
    main()
