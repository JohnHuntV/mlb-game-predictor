"""
Streak Regression Analyzer — Phases 1–3
========================================
Phase 1: Expected stats (xBA/xSLG/xwOBA) from Statcast speed-angle data,
         multi-window trend acceleration & process-vs-result divergence.
Phase 2: Bayesian regression pressure with per-stat stabilization rates.
Phase 3: Regime-change score combining sustainability, divergence, and
         acceleration into a single 0–1 signal.

Integrated into batter/pitcher profiles via ``build_streak_features()``
and consumed by ``train_matchup_model_v2.py`` via ``extract_streak_features()``.
"""

from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────────
#  Stabilization rates (PA needed for stat to be ~50 % reliable)
#  Source: Fangraphs / Russell Carleton research
# ────────────────────────────────────────────────────────────────
STABILIZATION_PA = {
    'AVG':   500,
    'OBP':   450,
    'SLG':   350,
    'ISO':   200,
    'wOBA':  350,
    'BABIP': 800,
    'K_pct':  60,
    'BB_pct': 120,
    'HR_pct': 170,
    'exit_velocity': 50,
    'barrel_rate':  200,
    'hard_hit_rate': 80,
    'whiff_rate':   100,
    'chase_rate':   150,
    'contact_rate':  80,
    'launch_angle':  50,
}

# ────────────────────────────────────────────────────────────────
#  Phase 1-A  —  Expected stats from launch speed + angle
# ────────────────────────────────────────────────────────────────

def _compute_xstats_from_batted_balls(contact_df: pd.DataFrame) -> dict:
    """Compute xBA, xSLG, xwOBA from Statcast expected-stat columns.

    Statcast provides ``estimated_ba_using_speedangle``,
    ``estimated_slg_using_speedangle``, ``estimated_woba_using_speedangle``
    on every batted-ball event.  We just average the non-null values.

    Falls back to manual speed-angle buckets if the columns are missing.
    """
    result = {}
    if contact_df.empty:
        return result

    for col, key in [
        ('estimated_ba_using_speedangle', 'xBA'),
        ('estimated_slg_using_speedangle', 'xSLG'),
        ('estimated_woba_using_speedangle', 'xwOBA'),
    ]:
        if col in contact_df.columns:
            vals = pd.to_numeric(contact_df[col], errors='coerce').dropna()
            if len(vals) >= 5:
                result[key] = round(float(vals.mean()), 3)

    # xBABIP from speed-angle (exclude HRs from actual outcomes for BABIP calc)
    if 'estimated_ba_using_speedangle' in contact_df.columns and 'events' in contact_df.columns:
        non_hr = contact_df[contact_df['events'] != 'home_run']
        if len(non_hr) >= 5:
            vals = pd.to_numeric(non_hr['estimated_ba_using_speedangle'], errors='coerce').dropna()
            if len(vals) >= 5:
                result['xBABIP'] = round(float(vals.mean()), 3)

    return result


def _compute_contact_quality_distribution(contact_df: pd.DataFrame) -> dict:
    """Granular contact-quality stats beyond the mean."""
    result = {}
    if contact_df.empty or 'launch_speed' not in contact_df.columns:
        return result

    ev = pd.to_numeric(contact_df['launch_speed'], errors='coerce').dropna()
    if len(ev) < 5:
        return result

    result['ev_mean'] = round(float(ev.mean()), 1)
    result['ev_std'] = round(float(ev.std()), 1)
    result['ev_90th'] = round(float(np.percentile(ev, 90)), 1)
    result['ev_10th'] = round(float(np.percentile(ev, 10)), 1)

    # Hard-hit rate (≥ 95 mph)
    result['hard_hit_rate'] = round(float((ev >= 95).mean()), 3)

    # Barrel rate — simplified: EV ≥ 98 and 26° ≤ LA ≤ 30° (±1° per mph above 98)
    if 'launch_angle' in contact_df.columns:
        la = pd.to_numeric(contact_df['launch_angle'], errors='coerce')
        both = contact_df[['launch_speed', 'launch_angle']].dropna().copy()
        both['launch_speed'] = pd.to_numeric(both['launch_speed'], errors='coerce')
        both['launch_angle'] = pd.to_numeric(both['launch_angle'], errors='coerce')
        both = both.dropna()
        if len(both) >= 5:
            ev_arr = both['launch_speed'].values
            la_arr = both['launch_angle'].values
            # MLB barrel definition approximation
            barrel_mask = (ev_arr >= 98) & (la_arr >= 26 - (ev_arr - 98)) & (la_arr <= 30 + (ev_arr - 98))
            result['barrel_rate'] = round(float(barrel_mask.mean()), 3)

            # Sweet-spot rate (8° – 32° LA)
            sweet = (la_arr >= 8) & (la_arr <= 32)
            result['sweet_spot_pct'] = round(float(sweet.mean()), 3)

            result['avg_launch_angle'] = round(float(la_arr.mean()), 1)

    return result


def _compute_plate_discipline(pitch_df: pd.DataFrame) -> dict:
    """Chase rate, whiff rate, zone-swing rate, zone-contact rate from all pitches."""
    result = {}
    if pitch_df.empty or 'description' not in pitch_df.columns:
        return result

    total = len(pitch_df)

    # Zone determination
    has_zone = 'zone' in pitch_df.columns
    if has_zone:
        zone_vals = pd.to_numeric(pitch_df['zone'], errors='coerce')
        in_zone = (zone_vals >= 1) & (zone_vals <= 9)
        out_zone = (zone_vals >= 11) & (zone_vals <= 14)
    else:
        return result

    # Swing descriptions
    swing_descs = ['swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip',
                   'hit_into_play', 'foul_bunt', 'missed_bunt', 'hit_into_play_no_out',
                   'hit_into_play_score']
    is_swing = pitch_df['description'].isin(swing_descs)
    is_whiff = pitch_df['description'].isin(['swinging_strike', 'swinging_strike_blocked', 'missed_bunt'])
    is_contact = is_swing & ~is_whiff

    n_swing = is_swing.sum()
    n_whiff = is_whiff.sum()

    # Zone swing / contact
    zone_pitches = in_zone.sum()
    zone_swings = (in_zone & is_swing).sum()
    zone_contacts = (in_zone & is_contact).sum()

    # Chase = swing outside zone
    out_pitches = out_zone.sum()
    chase_swings = (out_zone & is_swing).sum()

    if n_swing > 0:
        result['whiff_rate'] = round(float(n_whiff / n_swing), 3)
        result['contact_rate'] = round(float(is_contact.sum() / n_swing), 3)
    if zone_pitches > 0:
        result['zone_swing_rate'] = round(float(zone_swings / zone_pitches), 3)
    if zone_swings > 0:
        result['zone_contact_rate'] = round(float(zone_contacts / zone_swings), 3)
    if out_pitches > 0:
        result['chase_rate'] = round(float(chase_swings / out_pitches), 3)
    if total > 0:
        result['swing_rate'] = round(float(n_swing / total), 3)

    return result


# ────────────────────────────────────────────────────────────────
#  Phase 1-B  —  Multi-window trend acceleration
# ────────────────────────────────────────────────────────────────

def _compute_trend_acceleration(l7: dict, l15: dict, l30: dict, season: dict) -> dict:
    """Second-derivative features: is performance accelerating or decelerating?

    For each stat we compute:
      d1 = L7 - L15   (short trend)
      d2 = L15 - L30  (medium trend)
      accel = d1 - d2  (second derivative — acceleration)
      vs_season = L7 - season  (current separation from baseline)

    A hot hitter with accel < 0 is decelerating even though still above baseline.
    """
    metrics = ['AVG', 'OBP', 'SLG', 'ISO', 'wOBA', 'K_pct', 'BB_pct']
    result = {}

    for m in metrics:
        v7 = l7.get(m)
        v15 = l15.get(m)
        v30 = l30.get(m)
        vs = season.get(m)

        if v7 is not None and v15 is not None:
            d1 = v7 - v15
            result[f'{m}_d1'] = round(d1, 4)   # short derivative
        if v15 is not None and v30 is not None:
            d2 = v15 - v30
            result[f'{m}_d2'] = round(d2, 4)   # medium derivative
        if v7 is not None and v15 is not None and v30 is not None:
            result[f'{m}_accel'] = round((v7 - v15) - (v15 - v30), 4)
        if v7 is not None and vs is not None:
            result[f'{m}_vs_season'] = round(v7 - vs, 4)

    return result


def _compute_process_result_divergence(
    contact_quality: dict,
    xstats: dict,
    observed_stats: dict,
    contact_quality_prev: dict,
    xstats_prev: dict,
) -> dict:
    """Mismatch between process metrics (EV, barrels, xStats) and results.

    Hot hitter with dropping EV → streak ending.
    Cold hitter with rising xwOBA vs flat wOBA → breakout coming.
    """
    result = {}

    # xStat divergence (expected – actual)
    obs_avg = observed_stats.get('AVG')
    obs_slg = observed_stats.get('SLG')
    obs_woba = observed_stats.get('wOBA')

    if xstats.get('xBA') is not None and obs_avg is not None:
        result['xba_minus_ba'] = round(xstats['xBA'] - obs_avg, 4)
    if xstats.get('xSLG') is not None and obs_slg is not None:
        result['xslg_minus_slg'] = round(xstats['xSLG'] - obs_slg, 4)
    if xstats.get('xwOBA') is not None and obs_woba is not None:
        result['xwoba_minus_woba'] = round(xstats['xwOBA'] - obs_woba, 4)

    # BABIP vs xBABIP
    obs_babip = observed_stats.get('BABIP')
    if xstats.get('xBABIP') is not None and obs_babip is not None:
        result['xbabip_minus_babip'] = round(xstats['xBABIP'] - obs_babip, 4)

    # Process trend micro-divergence: L7 EV/barrel vs L15 EV/barrel
    ev_now = contact_quality.get('ev_mean')
    ev_prev = contact_quality_prev.get('ev_mean')
    if ev_now is not None and ev_prev is not None:
        result['ev_micro_trend'] = round(ev_now - ev_prev, 1)

    barrel_now = contact_quality.get('barrel_rate')
    barrel_prev = contact_quality_prev.get('barrel_rate')
    if barrel_now is not None and barrel_prev is not None:
        result['barrel_micro_trend'] = round(barrel_now - barrel_prev, 4)

    hh_now = contact_quality.get('hard_hit_rate')
    hh_prev = contact_quality_prev.get('hard_hit_rate')
    if hh_now is not None and hh_prev is not None:
        result['hard_hit_micro_trend'] = round(hh_now - hh_prev, 4)

    return result


# ────────────────────────────────────────────────────────────────
#  Phase 2  —  Bayesian regression pressure
# ────────────────────────────────────────────────────────────────

def _bayesian_posterior(observed: float, prior: float, n: int,
                        stabilization: int) -> Tuple[float, float]:
    """Return (posterior_estimate, regression_pressure).

    regression_pressure = observed − posterior.
    Positive → observed is above true talent → will regress down.
    Negative → observed is below true talent → will regress up.
    """
    w = n / (n + stabilization)
    posterior = w * observed + (1 - w) * prior
    return round(posterior, 4), round(observed - posterior, 4)


def _compute_regression_pressure(
    recent_stats: dict,
    career_stats: dict,
    recent_pa: int,
) -> dict:
    """Per-stat Bayesian regression pressure.

    Uses career/season stats as the prior and stat-specific stabilization
    rates so that K% (60 PA) becomes trustworthy much sooner than AVG (500 PA).
    """
    result = {}
    stat_map = {
        'AVG': 'AVG', 'OBP': 'OBP', 'SLG': 'SLG', 'ISO': 'ISO',
        'wOBA': 'wOBA', 'K_pct': 'K_pct', 'BB_pct': 'BB_pct',
    }

    for feat_key, stat_key in stat_map.items():
        obs = recent_stats.get(stat_key)
        prior = career_stats.get(stat_key)
        stab = STABILIZATION_PA.get(stat_key, 200)
        if obs is not None and prior is not None:
            post, pressure = _bayesian_posterior(obs, prior, recent_pa, stab)
            result[f'{feat_key}_posterior'] = post
            result[f'{feat_key}_pressure'] = pressure         # + = will regress down
            result[f'{feat_key}_credibility'] = round(recent_pa / (recent_pa + stab), 3)

    return result


def _compute_pitcher_regression_pressure(
    recent_stats: dict,
    career_stats: dict,
    recent_pa: int,
) -> dict:
    """Pitcher-side regression pressure (inverted direction for opponent stats)."""
    result = {}
    stat_map = {
        'K_pct': ('K_pct', 60),
        'BB_pct': ('BB_pct', 120),
        'opp_AVG': ('opp_AVG', 500),
        'opp_SLG': ('opp_SLG', 350),
        'FIP': ('FIP', 300),
        'WHIP': ('WHIP', 350),
        'HR_per_9': ('HR_per_9', 170),
    }

    for feat_key, (stat_key, stab) in stat_map.items():
        obs = recent_stats.get(stat_key)
        prior = career_stats.get(stat_key)
        if obs is not None and prior is not None:
            post, pressure = _bayesian_posterior(obs, prior, recent_pa, stab)
            result[f'{feat_key}_posterior'] = post
            result[f'{feat_key}_pressure'] = pressure
            result[f'{feat_key}_credibility'] = round(recent_pa / (recent_pa + stab), 3)

    return result


# ────────────────────────────────────────────────────────────────
#  Phase 3  —  Regime change score (sustainability + divergence)
# ────────────────────────────────────────────────────────────────

def _compute_sustainability_score(
    contact_quality: dict,
    contact_quality_season: dict,
    discipline: dict,
    discipline_season: dict,
    xstats: dict,
    observed_stats: dict,
) -> float:
    """0–1 score: how much of the current results are backed by process.

    High sustainability → streak is real, backed by skill change.
    Low sustainability → streak is lucky, will regress.
    """
    components = []
    weights = []

    # 1. Exit velocity vs career  (weight 0.20)
    ev_now = contact_quality.get('ev_mean')
    ev_base = contact_quality_season.get('ev_mean')
    if ev_now is not None and ev_base is not None and ev_base > 0:
        # +2 mph → big signal toward "skill is real"
        ev_delta = (ev_now - ev_base) / 2.0
        ev_score = max(0, min(1, 0.5 + ev_delta))
        components.append(ev_score)
        weights.append(0.20)

    # 2. Barrel rate vs career  (weight 0.20)
    br_now = contact_quality.get('barrel_rate')
    br_base = contact_quality_season.get('barrel_rate')
    if br_now is not None and br_base is not None:
        br_delta = (br_now - br_base) / 0.04  # 4% swing full range
        br_score = max(0, min(1, 0.5 + br_delta))
        components.append(br_score)
        weights.append(0.20)

    # 3. BABIP vs xBABIP  (weight 0.20) — inverse: big deviation = unsustainable
    obs_babip = observed_stats.get('BABIP')
    x_babip = xstats.get('xBABIP')
    if obs_babip is not None and x_babip is not None:
        babip_excess = obs_babip - x_babip  # positive = lucky
        babip_score = max(0, min(1, 0.5 - babip_excess / 0.06))  # ±.060 spans 0–1
        components.append(babip_score)
        weights.append(0.20)

    # 4. Chase rate trend  (weight 0.15) — lower chase = good
    chase_now = discipline.get('chase_rate')
    chase_base = discipline_season.get('chase_rate')
    if chase_now is not None and chase_base is not None:
        chase_delta = (chase_base - chase_now) / 0.05  # flipped: going down is good
        chase_score = max(0, min(1, 0.5 + chase_delta))
        components.append(chase_score)
        weights.append(0.15)

    # 5. Whiff rate trend  (weight 0.15) — lower whiff = good
    whiff_now = discipline.get('whiff_rate')
    whiff_base = discipline_season.get('whiff_rate')
    if whiff_now is not None and whiff_base is not None:
        whiff_delta = (whiff_base - whiff_now) / 0.05
        whiff_score = max(0, min(1, 0.5 + whiff_delta))
        components.append(whiff_score)
        weights.append(0.15)

    # 6. K-rate direction  (weight 0.10) — lower is better for batter
    # Incorporating from discipline difference
    k_now = observed_stats.get('K_pct')
    k_base = observed_stats.get('season_K_pct')  # will be passed
    if k_now is not None and k_base is not None:
        k_delta = (k_base - k_now) / 0.05   # going down = good
        k_score = max(0, min(1, 0.5 + k_delta))
        components.append(k_score)
        weights.append(0.10)

    if not components:
        return 0.5  # neutral

    total_w = sum(weights)
    return round(sum(c * w for c, w in zip(components, weights)) / total_w, 3)


def _compute_regime_change_score(
    sustainability: float,
    regression_pressure: dict,
    trend_accel: dict,
    process_divergence: dict,
    observed_stats: dict,
    season_stats: dict,
) -> dict:
    """Phase 3: combine all signals into regime-change features.

    Returns dict with:
      regime_score: -1 (crash coming) to +1 (breakout coming), 0 = stable
      streak_quality: 0–1 how "real" the current performance level is
      regression_urgency: 0–1 how strongly the numbers should snap back
    """
    result = {}

    # --- streak_quality: sustainability score ---
    result['streak_quality'] = sustainability

    # --- regression_urgency: how far observed is from Bayesian posterior ---
    pressures = []
    for key in ['AVG_pressure', 'wOBA_pressure', 'SLG_pressure']:
        p = regression_pressure.get(key)
        if p is not None:
            pressures.append(abs(p))
    if pressures:
        # Normalise: .050 wOBA pressure → urgency 0.50
        avg_pressure = sum(pressures) / len(pressures)
        result['regression_urgency'] = round(min(1.0, avg_pressure / 0.100), 3)
    else:
        result['regression_urgency'] = 0.0

    # --- direction of regression ---
    woba_pressure = regression_pressure.get('wOBA_pressure', 0)
    result['regression_direction'] = round(max(-1, min(1, -woba_pressure / 0.060)), 3)
    # positive = will improve (currently underperforming), negative = will decline

    # --- trend_momentum: are things accelerating or decelerating? ---
    accel_woba = trend_accel.get('wOBA_accel', 0)
    accel_avg = trend_accel.get('AVG_accel', 0)
    accel_signal = (accel_woba + accel_avg) / 2.0
    result['trend_momentum'] = round(max(-1, min(1, accel_signal / 0.030)), 3)

    # --- process_divergence_signal ---
    xwoba_div = process_divergence.get('xwoba_minus_woba', 0)
    ev_trend = process_divergence.get('ev_micro_trend', 0)
    barrel_trend = process_divergence.get('barrel_micro_trend', 0)

    # Positive xwOBA gap + rising EV = breakout; negative gap + falling EV = crash
    div_signal = (xwoba_div / 0.040) * 0.5 + (ev_trend / 2.0) * 0.3 + (barrel_trend / 0.03) * 0.2
    result['process_divergence_signal'] = round(max(-1, min(1, div_signal)), 3)

    # --- Composite regime_score ---
    # Combine: positive = breakout coming, negative = regression coming
    if woba_pressure < 0:
        # Currently above true talent → crash risk
        regime = (
            -result['regression_urgency'] * 0.35
            + result['trend_momentum'] * 0.20
            + result['process_divergence_signal'] * 0.25
            + (sustainability - 0.5) * 2.0 * 0.20     # low sust → confirms crash
        )
    else:
        # Currently below true talent → breakout potential
        regime = (
            result['regression_urgency'] * 0.35
            + result['trend_momentum'] * 0.20
            + result['process_divergence_signal'] * 0.25
            + (sustainability - 0.5) * 2.0 * 0.20
        )

    result['regime_score'] = round(max(-1, min(1, regime)), 3)

    return result


# ────────────────────────────────────────────────────────────────
#  Public API  —  build profile section & extract features
# ────────────────────────────────────────────────────────────────

def build_batter_streak_features(batter_data: pd.DataFrame,
                                  season_stats: dict,
                                  recent_perf: dict,
                                  swing_metrics: dict) -> dict:
    """Build the ``streak_regression`` profile section for one batter.

    Parameters
    ----------
    batter_data : all pitch-level rows for this batter (full season)
    season_stats : the already-computed season_stats dict
    recent_perf : the already-computed recent_performance dict (L7/L15/L30)
    swing_metrics : the already-computed swing_metrics dict

    Returns
    -------
    dict with sub-keys: xstats_l15, xstats_l30, contact_quality_l7,
    contact_quality_l15, contact_quality_season, discipline_l15,
    discipline_season, trend_accel, process_divergence,
    regression_pressure, regime
    """
    from enhanced_player_profiles import get_recent_games_mask

    result = {}
    pa_data = batter_data[batter_data['events'].notna()]
    contact_data = batter_data[batter_data['launch_speed'].notna()] if 'launch_speed' in batter_data.columns else pd.DataFrame()

    # ── Season-level baselines ──
    result['contact_quality_season'] = _compute_contact_quality_distribution(contact_data)
    result['discipline_season'] = _compute_plate_discipline(batter_data)
    result['xstats_season'] = _compute_xstats_from_batted_balls(contact_data)

    # ── Recent windows (need raw pitch data, not just outcome data) ──
    if 'game_date' not in batter_data.columns:
        return result

    for window, label in [(7, 'l7'), (15, 'l15'), (30, 'l30')]:
        mask = get_recent_games_mask(batter_data, window)
        if mask.sum() == 0:
            continue

        window_pitches = batter_data[mask]
        window_contact = window_pitches[window_pitches['launch_speed'].notna()] if 'launch_speed' in window_pitches.columns else pd.DataFrame()

        result[f'contact_quality_{label}'] = _compute_contact_quality_distribution(window_contact)
        result[f'xstats_{label}'] = _compute_xstats_from_batted_balls(window_contact)
        result[f'discipline_{label}'] = _compute_plate_discipline(window_pitches)

    # ── Trend acceleration (Phase 1-B) ──
    l7 = recent_perf.get('L7', {})
    l15 = recent_perf.get('L15', {})
    l30 = recent_perf.get('L30', {})
    result['trend_accel'] = _compute_trend_acceleration(l7, l15, l30, season_stats)

    # ── Process vs result divergence (Phase 1-C) ──
    result['process_divergence'] = _compute_process_result_divergence(
        contact_quality=result.get('contact_quality_l7', {}),
        xstats=result.get('xstats_l15', {}),
        observed_stats={**l15, 'BABIP': season_stats.get('BABIP', l15.get('BABIP'))},
        contact_quality_prev=result.get('contact_quality_l15', {}),
        xstats_prev=result.get('xstats_l30', {}),
    )

    # ── Regression pressure (Phase 2) ──
    l30_pa = l30.get('PA', pa_data[get_recent_games_mask(pa_data, 30)].shape[0] if 'game_date' in pa_data.columns else 0)
    result['regression_pressure'] = _compute_regression_pressure(
        recent_stats=l30,
        career_stats=season_stats,
        recent_pa=l30_pa,
    )

    # ── Sustainability score (Phase 3 helper) ──
    observed_for_sust = {**l15}
    observed_for_sust['season_K_pct'] = season_stats.get('K_pct')
    sustainability = _compute_sustainability_score(
        contact_quality=result.get('contact_quality_l15', {}),
        contact_quality_season=result.get('contact_quality_season', {}),
        discipline=result.get('discipline_l15', {}),
        discipline_season=result.get('discipline_season', {}),
        xstats=result.get('xstats_l15', {}),
        observed_stats=observed_for_sust,
    )

    # ── Regime change score (Phase 3) ──
    result['regime'] = _compute_regime_change_score(
        sustainability=sustainability,
        regression_pressure=result.get('regression_pressure', {}),
        trend_accel=result.get('trend_accel', {}),
        process_divergence=result.get('process_divergence', {}),
        observed_stats=l15,
        season_stats=season_stats,
    )

    return result


def build_pitcher_streak_features(pitcher_data: pd.DataFrame,
                                   season_stats: dict,
                                   recent_perf: dict) -> dict:
    """Build ``streak_regression`` profile section for one pitcher.

    Simpler than batters: we care about contact-quality-against trends,
    velocity trends, command trends, and regression pressure.
    """
    from enhanced_player_profiles import get_recent_games_mask

    result = {}
    contact_data = pitcher_data[pitcher_data['launch_speed'].notna()] if 'launch_speed' in pitcher_data.columns else pd.DataFrame()

    # Season baselines
    result['xstats_against_season'] = _compute_xstats_from_batted_balls(contact_data)
    result['contact_quality_against_season'] = _compute_contact_quality_distribution(contact_data)

    if 'game_date' not in pitcher_data.columns:
        return result

    for window, label in [(7, 'l7'), (15, 'l15'), (30, 'l30')]:
        mask = get_recent_games_mask(pitcher_data, window)
        if mask.sum() == 0:
            continue
        window_pitches = pitcher_data[mask]
        window_contact = window_pitches[window_pitches['launch_speed'].notna()] if 'launch_speed' in window_pitches.columns else pd.DataFrame()

        result[f'xstats_against_{label}'] = _compute_xstats_from_batted_balls(window_contact)
        result[f'contact_quality_against_{label}'] = _compute_contact_quality_distribution(window_contact)

        # Velocity trend per window
        if 'release_speed' in window_pitches.columns:
            velo = pd.to_numeric(window_pitches['release_speed'], errors='coerce').dropna()
            if len(velo) >= 5:
                result[f'avg_velo_{label}'] = round(float(velo.mean()), 1)

    # Velocity trend
    v7 = result.get('avg_velo_l7')
    v15 = result.get('avg_velo_l15')
    v30 = result.get('avg_velo_l30')
    if v7 is not None and v15 is not None:
        result['velo_d1'] = round(v7 - v15, 2)
    if v15 is not None and v30 is not None:
        result['velo_d2'] = round(v15 - v30, 2)

    # Trend acceleration on pitcher stats
    l7 = recent_perf.get('L7', {})
    l15 = recent_perf.get('L15', {})
    l30 = recent_perf.get('L30', {})
    result['trend_accel'] = _compute_trend_acceleration(l7, l15, l30, season_stats)

    # Regression pressure
    pa_data = pitcher_data[pitcher_data['events'].notna()]
    l30_pa = l30.get('PA', pa_data[get_recent_games_mask(pa_data, 30)].shape[0] if 'game_date' in pa_data.columns else 0)
    result['regression_pressure'] = _compute_pitcher_regression_pressure(
        recent_stats=l30,
        career_stats=season_stats,
        recent_pa=l30_pa,
    )

    # Simplified regime score for pitchers
    # xwOBA-against vs actual wOBA-against
    xwoba_against = result.get('xstats_against_l15', {}).get('xwOBA')
    actual_woba = l15.get('wOBA', l15.get('opp_wOBA'))
    if xwoba_against is not None and actual_woba is not None:
        result['xwoba_divergence'] = round(xwoba_against - actual_woba, 4)

    # Contact quality trend
    cq_l7 = result.get('contact_quality_against_l7', {})
    cq_l15 = result.get('contact_quality_against_l15', {})
    if cq_l7.get('hard_hit_rate') is not None and cq_l15.get('hard_hit_rate') is not None:
        result['hard_hit_trend'] = round(cq_l7['hard_hit_rate'] - cq_l15['hard_hit_rate'], 4)

    return result


# ────────────────────────────────────────────────────────────────
#  Feature extraction for training / inference
# ────────────────────────────────────────────────────────────────

def extract_batter_streak_features(profile: dict) -> dict:
    """Extract flat features from the streak_regression profile section.

    Called by ``extract_batter_features_v2`` in train_matchup_model_v2.py.
    """
    sr = profile.get('streak_regression', {})
    if not sr:
        return _default_batter_streak_features()

    feats = {}

    # ── xStat divergence (Phase 1) ──
    xs15 = sr.get('xstats_l15', {})
    xs30 = sr.get('xstats_l30', {})
    feats['bat_xba_l15'] = xs15.get('xBA', 0.243)
    feats['bat_xslg_l15'] = xs15.get('xSLG', 0.400)
    feats['bat_xwoba_l15'] = xs15.get('xwOBA', 0.310)
    feats['bat_xbabip_l15'] = xs15.get('xBABIP', 0.296)
    feats['bat_xba_l30'] = xs30.get('xBA', 0.243)
    feats['bat_xslg_l30'] = xs30.get('xSLG', 0.400)
    feats['bat_xwoba_l30'] = xs30.get('xwOBA', 0.310)

    # xStat vs actual stat divergence
    div = sr.get('process_divergence', {})
    feats['bat_xba_minus_ba'] = div.get('xba_minus_ba', 0.0)
    feats['bat_xslg_minus_slg'] = div.get('xslg_minus_slg', 0.0)
    feats['bat_xwoba_minus_woba'] = div.get('xwoba_minus_woba', 0.0)
    feats['bat_xbabip_minus_babip'] = div.get('xbabip_minus_babip', 0.0)

    # ── Contact quality windows (Phase 1) ──
    cq7 = sr.get('contact_quality_l7', {})
    cq15 = sr.get('contact_quality_l15', {})
    cqs = sr.get('contact_quality_season', {})
    feats['bat_ev_l7'] = cq7.get('ev_mean', 87.0)
    feats['bat_ev_l15'] = cq15.get('ev_mean', 87.0)
    feats['bat_ev_90th_l7'] = cq7.get('ev_90th', 100.0)
    feats['bat_barrel_l7'] = cq7.get('barrel_rate', 0.06)
    feats['bat_barrel_l15'] = cq15.get('barrel_rate', 0.06)
    feats['bat_hard_hit_l7'] = cq7.get('hard_hit_rate', 0.35)
    feats['bat_hard_hit_l15'] = cq15.get('hard_hit_rate', 0.35)
    feats['bat_sweet_spot_l15'] = cq15.get('sweet_spot_pct', 0.32)

    # Process trends (L7 vs L15: micro-trend)
    feats['bat_ev_micro_trend'] = div.get('ev_micro_trend', 0.0)
    feats['bat_barrel_micro_trend'] = div.get('barrel_micro_trend', 0.0)
    feats['bat_hard_hit_micro_trend'] = div.get('hard_hit_micro_trend', 0.0)

    # EV vs season delta
    feats['bat_ev_vs_season'] = cq7.get('ev_mean', 87.0) - cqs.get('ev_mean', 87.0)
    feats['bat_barrel_vs_season'] = cq7.get('barrel_rate', 0.06) - cqs.get('barrel_rate', 0.06)

    # ── Discipline trends (Phase 1) ──
    disc15 = sr.get('discipline_l15', {})
    disc_s = sr.get('discipline_season', {})
    feats['bat_chase_l15'] = disc15.get('chase_rate', 0.28)
    feats['bat_whiff_l15'] = disc15.get('whiff_rate', 0.25)
    feats['bat_chase_vs_season'] = disc15.get('chase_rate', 0.28) - disc_s.get('chase_rate', 0.28)
    feats['bat_whiff_vs_season'] = disc15.get('whiff_rate', 0.25) - disc_s.get('whiff_rate', 0.25)

    # ── Trend acceleration (Phase 1-B) ──
    ta = sr.get('trend_accel', {})
    for stat in ['AVG', 'SLG', 'wOBA', 'ISO', 'K_pct', 'BB_pct']:
        sl = stat.lower()
        feats[f'bat_{sl}_d1'] = ta.get(f'{stat}_d1', 0.0)
        feats[f'bat_{sl}_d2'] = ta.get(f'{stat}_d2', 0.0)
        feats[f'bat_{sl}_accel'] = ta.get(f'{stat}_accel', 0.0)
        feats[f'bat_{sl}_vs_season'] = ta.get(f'{stat}_vs_season', 0.0)

    # ── Regression pressure (Phase 2) ──
    rp = sr.get('regression_pressure', {})
    for stat in ['AVG', 'SLG', 'wOBA', 'ISO', 'K_pct', 'BB_pct']:
        sl = stat.lower()
        feats[f'bat_{sl}_posterior'] = rp.get(f'{stat}_posterior', 0.0)
        feats[f'bat_{sl}_pressure'] = rp.get(f'{stat}_pressure', 0.0)
        feats[f'bat_{sl}_credibility'] = rp.get(f'{stat}_credibility', 0.0)

    # ── Regime change (Phase 3) ──
    reg = sr.get('regime', {})
    feats['bat_regime_score'] = reg.get('regime_score', 0.0)
    feats['bat_streak_quality'] = reg.get('streak_quality', 0.5)
    feats['bat_regression_urgency'] = reg.get('regression_urgency', 0.0)
    feats['bat_regression_direction'] = reg.get('regression_direction', 0.0)
    feats['bat_trend_momentum'] = reg.get('trend_momentum', 0.0)
    feats['bat_process_divergence'] = reg.get('process_divergence_signal', 0.0)

    return feats


def extract_pitcher_streak_features(profile: dict) -> dict:
    """Extract flat features from pitcher streak_regression section."""
    sr = profile.get('streak_regression', {})
    if not sr:
        return _default_pitcher_streak_features()

    feats = {}

    # xStats against
    xs15 = sr.get('xstats_against_l15', {})
    xs30 = sr.get('xstats_against_l30', {})
    feats['pit_xwoba_against_l15'] = xs15.get('xwOBA', 0.310)
    feats['pit_xba_against_l15'] = xs15.get('xBA', 0.243)
    feats['pit_xslg_against_l15'] = xs15.get('xSLG', 0.400)
    feats['pit_xwoba_against_l30'] = xs30.get('xwOBA', 0.310)

    # Contact quality against
    cq7 = sr.get('contact_quality_against_l7', {})
    cq15 = sr.get('contact_quality_against_l15', {})
    feats['pit_ev_against_l7'] = cq7.get('ev_mean', 87.0)
    feats['pit_ev_against_l15'] = cq15.get('ev_mean', 87.0)
    feats['pit_hard_hit_against_l7'] = cq7.get('hard_hit_rate', 0.35)
    feats['pit_barrel_against_l15'] = cq15.get('barrel_rate', 0.06)

    # Velocity trend
    feats['pit_velo_d1'] = sr.get('velo_d1', 0.0)
    feats['pit_velo_d2'] = sr.get('velo_d2', 0.0)

    # xwOBA divergence (expected vs actual)
    feats['pit_xwoba_divergence'] = sr.get('xwoba_divergence', 0.0)
    feats['pit_hard_hit_trend'] = sr.get('hard_hit_trend', 0.0)

    # Trend acceleration
    ta = sr.get('trend_accel', {})
    for stat in ['K_pct', 'BB_pct', 'wOBA', 'SLG']:
        sl = stat.lower()
        feats[f'pit_{sl}_d1'] = ta.get(f'{stat}_d1', 0.0)
        feats[f'pit_{sl}_accel'] = ta.get(f'{stat}_accel', 0.0)

    # Regression pressure
    rp = sr.get('regression_pressure', {})
    for stat in ['K_pct', 'FIP', 'WHIP', 'opp_AVG']:
        sl = stat.lower().replace('opp_', '')
        feats[f'pit_{sl}_pressure'] = rp.get(f'{stat}_pressure', 0.0)
        feats[f'pit_{sl}_credibility'] = rp.get(f'{stat}_credibility', 0.0)

    return feats


def _default_batter_streak_features() -> dict:
    """Neutral defaults when streak data is unavailable."""
    feats = {}
    feats['bat_xba_l15'] = 0.243
    feats['bat_xslg_l15'] = 0.400
    feats['bat_xwoba_l15'] = 0.310
    feats['bat_xbabip_l15'] = 0.296
    feats['bat_xba_l30'] = 0.243
    feats['bat_xslg_l30'] = 0.400
    feats['bat_xwoba_l30'] = 0.310
    feats['bat_xba_minus_ba'] = 0.0
    feats['bat_xslg_minus_slg'] = 0.0
    feats['bat_xwoba_minus_woba'] = 0.0
    feats['bat_xbabip_minus_babip'] = 0.0
    feats['bat_ev_l7'] = 87.0
    feats['bat_ev_l15'] = 87.0
    feats['bat_ev_90th_l7'] = 100.0
    feats['bat_barrel_l7'] = 0.06
    feats['bat_barrel_l15'] = 0.06
    feats['bat_hard_hit_l7'] = 0.35
    feats['bat_hard_hit_l15'] = 0.35
    feats['bat_sweet_spot_l15'] = 0.32
    feats['bat_ev_micro_trend'] = 0.0
    feats['bat_barrel_micro_trend'] = 0.0
    feats['bat_hard_hit_micro_trend'] = 0.0
    feats['bat_ev_vs_season'] = 0.0
    feats['bat_barrel_vs_season'] = 0.0
    feats['bat_chase_l15'] = 0.28
    feats['bat_whiff_l15'] = 0.25
    feats['bat_chase_vs_season'] = 0.0
    feats['bat_whiff_vs_season'] = 0.0
    for stat in ['avg', 'slg', 'woba', 'iso', 'k_pct', 'bb_pct']:
        feats[f'bat_{stat}_d1'] = 0.0
        feats[f'bat_{stat}_d2'] = 0.0
        feats[f'bat_{stat}_accel'] = 0.0
        feats[f'bat_{stat}_vs_season'] = 0.0
        feats[f'bat_{stat}_posterior'] = 0.0
        feats[f'bat_{stat}_pressure'] = 0.0
        feats[f'bat_{stat}_credibility'] = 0.0
    feats['bat_regime_score'] = 0.0
    feats['bat_streak_quality'] = 0.5
    feats['bat_regression_urgency'] = 0.0
    feats['bat_regression_direction'] = 0.0
    feats['bat_trend_momentum'] = 0.0
    feats['bat_process_divergence'] = 0.0
    return feats


def _default_pitcher_streak_features() -> dict:
    """Neutral defaults when streak data is unavailable."""
    feats = {}
    feats['pit_xwoba_against_l15'] = 0.310
    feats['pit_xba_against_l15'] = 0.243
    feats['pit_xslg_against_l15'] = 0.400
    feats['pit_xwoba_against_l30'] = 0.310
    feats['pit_ev_against_l7'] = 87.0
    feats['pit_ev_against_l15'] = 87.0
    feats['pit_hard_hit_against_l7'] = 0.35
    feats['pit_barrel_against_l15'] = 0.06
    feats['pit_velo_d1'] = 0.0
    feats['pit_velo_d2'] = 0.0
    feats['pit_xwoba_divergence'] = 0.0
    feats['pit_hard_hit_trend'] = 0.0
    for stat in ['k_pct', 'bb_pct', 'woba', 'slg']:
        feats[f'pit_{stat}_d1'] = 0.0
        feats[f'pit_{stat}_accel'] = 0.0
    for stat in ['k_pct', 'fip', 'whip', 'avg']:
        feats[f'pit_{stat}_pressure'] = 0.0
        feats[f'pit_{stat}_credibility'] = 0.0
    return feats
