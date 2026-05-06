"""
Matchup Model V2 — Expanded Feature Extraction + Two-Stage Cascade
====================================================================

Improvements over V1:
  1. Arsenal-aware matchup: extracts batter-vs-pitch-type stats weighted by
     pitcher's actual pitch usage (not just "primary FB" summaries)
  2. Much richer pitcher arsenal features per-pitch (movement, location command,
     count-specific usage, stuff/command scores)
  3. Expanded count-level features, fatigue patterns, recent form
  4. Two-stage hierarchical model:
        Stage A:  K / BB / HBP / BIP  (4 classes, ~22/7/1/69%)
        Stage B:  HR / XBH / 1B / Out  (4 classes on BIP only, ~5/6/18/71%)
     Final probs = Stage_A × Stage_B for hit subtypes
  5. Isotonic calibration on validation set (no hardcoded multipliers)
  6. Better hyperparameters: fewer leaves, more rounds
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import classification_report, log_loss

from embedding_features import EmbeddingProvider

log = logging.getLogger('train_matchup_v2')
log.setLevel(logging.INFO)
if not log.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter('%(asctime)s %(message)s', datefmt='%H:%M:%S'))
    log.addHandler(h)

DATA_DIR = Path(__file__).parent
PROFILES_DIR = DATA_DIR / 'updated_player_profiles'

# ── Outcome mappings ─────────────────────────────────────────────────────────

# V1 8-class mapping (kept for compatibility / final output)
OUTCOME_MAP_8 = {
    'strikeout': 0, 'walk': 1, 'hit_by_pitch': 2,
    'home_run': 3, 'triple': 4, 'double': 5, 'single': 6,
    'field_out': 7, 'grounded_into_double_play': 7, 'double_play': 7,
    'force_out': 7, 'fielders_choice': 7, 'fielders_choice_out': 7,
    'sac_fly': 7, 'sac_bunt': 7, 'field_error': 6,
    'catcher_interf': 2,
}

CLASS_NAMES_8 = ['strikeout', 'walk', 'hbp', 'home_run', 'triple', 'double', 'single', 'field_out']

# Stage A: K / BB / HBP / BIP
STAGE_A_MAP = {
    'strikeout': 0, 'walk': 1, 'hit_by_pitch': 2, 'catcher_interf': 2,
    'home_run': 3, 'triple': 3, 'double': 3, 'single': 3,
    'field_out': 3, 'grounded_into_double_play': 3, 'double_play': 3,
    'force_out': 3, 'fielders_choice': 3, 'fielders_choice_out': 3,
    'sac_fly': 3, 'sac_bunt': 3, 'field_error': 3,
}
STAGE_A_NAMES = ['strikeout', 'walk', 'hbp', 'bip']

# Stage B: HR / XBH / 1B / Out  (only for BIP outcomes)
STAGE_B_MAP = {
    'home_run': 0, 'triple': 1, 'double': 1,
    'single': 2, 'field_error': 2,
    'field_out': 3, 'grounded_into_double_play': 3, 'double_play': 3,
    'force_out': 3, 'fielders_choice': 3, 'fielders_choice_out': 3,
    'sac_fly': 3, 'sac_bunt': 3,
}
STAGE_B_NAMES = ['home_run', 'xbh', 'single', 'field_out']

# V3 single-model: 7-class multinomial (no cascade)
V3_LABEL_MAP = {
    'strikeout': 0, 'walk': 1, 'hit_by_pitch': 2, 'catcher_interf': 2,
    'home_run': 3,
    'triple': 4, 'double': 4,                         # XBH (split post-hoc)
    'single': 5, 'field_error': 5,
    'field_out': 6, 'grounded_into_double_play': 6, 'double_play': 6,
    'force_out': 6, 'fielders_choice': 6, 'fielders_choice_out': 6,
    'sac_fly': 6, 'sac_bunt': 6,
}
V3_LABEL_NAMES = ['strikeout', 'walk', 'hbp', 'home_run', 'xbh', 'single', 'field_out']


# ── Pitch type grouping ──────────────────────────────────────────────────────

FASTBALL_TYPES = {'FF', 'SI', 'FC'}
BREAKING_TYPES = {'SL', 'CU', 'ST', 'KC', 'SV', 'CS'}
OFFSPEED_TYPES = {'CH', 'FS'}
ALL_PITCH_TYPES = FASTBALL_TYPES | BREAKING_TYPES | OFFSPEED_TYPES


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  V2 Feature Extraction
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _safe(val, default=0.0):
    """Return val if truthy numeric, else default."""
    if val is None:
        return default
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _shrink(observed, league_avg, n, reg_pa=50):
    """Bayesian shrinkage: blend observed stat toward league average.

    At n=reg_pa: 50% weight on observed.  At n=4*reg_pa: 80% weight.
    """
    if n <= 0:
        return league_avg
    w = n / (n + reg_pa)
    return w * observed + (1 - w) * league_avg


def _log5_rate(batter_rate, pitcher_rate, league_rate):
    """Bill James Log5 odds-ratio combination for matchup rates."""
    b = np.clip(_safe(batter_rate, league_rate), 0.001, 0.999)
    p = np.clip(_safe(pitcher_rate, league_rate), 0.001, 0.999)
    lg = np.clip(_safe(league_rate, 0.5), 0.001, 0.999)
    num = b * p / lg
    den = num + (1.0 - b) * (1.0 - p) / (1.0 - lg)
    return float(num / max(den, 1e-9))


# League average baselines for shrinkage targets
LEAGUE_AVG_BAT = {
    'AVG': 0.243, 'OBP': 0.316, 'SLG': 0.400, 'ISO': 0.157, 'wOBA': 0.310,
    'K_pct': 0.224, 'BB_pct': 0.083, 'BABIP': 0.296,
    'whiff_rate': 0.25, 'chase_rate': 0.28, 'avg_exit_velocity': 87.0,
    'avg_bat_speed': 70.0, 'avg_attack_angle': 10.0, 'avg_launch_angle': 12.0,
}
LEAGUE_AVG_PIT = {
    'K_pct': 0.224, 'BB_pct': 0.083, 'opp_AVG': 0.243, 'opp_SLG': 0.400,
    'ISO': 0.157, 'opp_wOBA': 0.310, 'WHIP': 1.30, 'FIP': 4.00,
    'HR_per_9': 1.2, 'BB_per_9': 3.2,
    'whiff_rate': 0.20, 'chase_rate': 0.24,
}


def _batter_pitch_group_agg(vpt: dict, pitch_types: set, pitcher_throws: str,
                            reg_pa: int = 50) -> dict:
    """PA-weighted batter performance vs a pitch group, with Bayesian shrinkage.

    Returns expanded metrics: AVG, ISO, wOBA, K_pct, BB_pct, whiff_rate,
    chase_rate, contact_rate, zone_rate, avg_exit_velocity, avg_launch_angle,
    avg_bat_speed, PA.
    """
    hand_key = f'vs_{pitcher_throws}HP'
    metrics = ['AVG', 'ISO', 'wOBA', 'K_pct', 'BB_pct', 'whiff_rate', 'chase_rate',
               'contact_rate', 'zone_rate', 'avg_exit_velocity', 'avg_launch_angle', 'avg_bat_speed']
    league = LEAGUE_AVG_BAT
    league_defaults = {
        'AVG': league['AVG'], 'ISO': league['ISO'], 'wOBA': league['wOBA'],
        'K_pct': league['K_pct'], 'BB_pct': league['BB_pct'],
        'whiff_rate': league['whiff_rate'], 'chase_rate': league['chase_rate'],
        'contact_rate': 0.75, 'zone_rate': 0.45,
        'avg_exit_velocity': league['avg_exit_velocity'],
        'avg_launch_angle': league['avg_launch_angle'],
        'avg_bat_speed': league['avg_bat_speed'],
    }
    total_pa = 0
    weighted = {m: 0.0 for m in metrics}

    for pt in pitch_types:
        pt_data = vpt.get(pt, {})
        pa = pt_data.get('PA', 0)
        if pa == 0:
            continue
        vs = pt_data.get(hand_key, pt_data)
        total_pa += pa
        weighted['AVG'] += pa * _safe(vs.get('AVG', pt_data.get('AVG')), league_defaults['AVG'])
        weighted['ISO'] += pa * _safe(vs.get('ISO', pt_data.get('ISO')), league_defaults['ISO'])
        weighted['wOBA'] += pa * _safe(vs.get('wOBA', pt_data.get('wOBA')), league_defaults['wOBA'])
        weighted['K_pct'] += pa * _safe(vs.get('K_pct', pt_data.get('K_pct')), league_defaults['K_pct'])
        weighted['BB_pct'] += pa * _safe(vs.get('BB_pct', pt_data.get('BB_pct')), league_defaults['BB_pct'])
        weighted['whiff_rate'] += pa * _safe(pt_data.get('whiff_rate'), league_defaults['whiff_rate'])
        weighted['chase_rate'] += pa * _safe(pt_data.get('chase_rate'), league_defaults['chase_rate'])
        weighted['contact_rate'] += pa * _safe(pt_data.get('contact_rate'), league_defaults['contact_rate'])
        weighted['zone_rate'] += pa * _safe(pt_data.get('zone_rate'), league_defaults['zone_rate'])
        weighted['avg_exit_velocity'] += pa * _safe(pt_data.get('avg_exit_velocity'), league_defaults['avg_exit_velocity'])
        weighted['avg_launch_angle'] += pa * _safe(pt_data.get('avg_launch_angle'), league_defaults['avg_launch_angle'])
        weighted['avg_bat_speed'] += pa * _safe(pt_data.get('avg_bat_speed'), league_defaults['avg_bat_speed'])

    result = {}
    for m in metrics:
        if total_pa > 0:
            result[m] = _shrink(weighted[m] / total_pa, league_defaults[m], total_pa, reg_pa)
        else:
            result[m] = league_defaults[m]
    result['PA'] = total_pa
    return result


def _batter_vulnerability_composites(vpt: dict, pitcher_throws: str) -> dict:
    """Compute cross-pitch-type vulnerability composites for a batter.

    These capture patterns that can't be seen from group averages:
    - Which specific pitch types the batter is worst/best against
    - How much their performance varies across pitch types (adaptability)
    - Specific weakness magnitudes
    """
    hand_key = f'vs_{pitcher_throws}HP'
    league = LEAGUE_AVG_BAT

    # Collect per-pitch-type stats (only pitches with meaningful PA)
    pt_stats = []
    for pt in sorted(ALL_PITCH_TYPES):
        pt_data = vpt.get(pt, {})
        pa = pt_data.get('PA', 0)
        if pa < 10:
            continue
        vs = pt_data.get(hand_key, pt_data)
        pt_stats.append({
            'pt': pt,
            'pa': pa,
            'woba': _shrink(_safe(vs.get('wOBA', pt_data.get('wOBA')), league['wOBA']), league['wOBA'], pa, 50),
            'k_pct': _shrink(_safe(vs.get('K_pct', pt_data.get('K_pct')), league['K_pct']), league['K_pct'], pa, 50),
            'whiff': _shrink(_safe(pt_data.get('whiff_rate'), league['whiff_rate']), league['whiff_rate'], pa, 50),
            'chase': _shrink(_safe(pt_data.get('chase_rate'), league['chase_rate']), league['chase_rate'], pa, 50),
            'ev': _shrink(_safe(pt_data.get('avg_exit_velocity'), league['avg_exit_velocity']),
                          league['avg_exit_velocity'], pa, 50),
            'iso': _shrink(_safe(vs.get('ISO', pt_data.get('ISO')), league['ISO']), league['ISO'], pa, 50),
        })

    feats = {}
    if not pt_stats:
        feats['bat_vuln_worst_woba'] = league['wOBA']
        feats['bat_vuln_best_woba'] = league['wOBA']
        feats['bat_vuln_woba_spread'] = 0.0
        feats['bat_vuln_worst_whiff'] = league['whiff_rate']
        feats['bat_vuln_best_whiff'] = league['whiff_rate']
        feats['bat_vuln_worst_k_pct'] = league['K_pct']
        feats['bat_vuln_worst_chase'] = league['chase_rate']
        feats['bat_vuln_ev_spread'] = 0.0
        feats['bat_vuln_adaptability'] = 0.0
        feats['bat_vuln_n_pitch_types'] = 0
        return feats

    wobas = [s['woba'] for s in pt_stats]
    whiffs = [s['whiff'] for s in pt_stats]
    k_pcts = [s['k_pct'] for s in pt_stats]
    chases = [s['chase'] for s in pt_stats]
    evs = [s['ev'] for s in pt_stats]

    feats['bat_vuln_worst_woba'] = min(wobas)         # Weakest pitch type
    feats['bat_vuln_best_woba'] = max(wobas)          # Strongest pitch type
    feats['bat_vuln_woba_spread'] = max(wobas) - min(wobas)  # How variable across pitches
    feats['bat_vuln_worst_whiff'] = max(whiffs)       # Most whiff-prone pitch type
    feats['bat_vuln_best_whiff'] = min(whiffs)        # Most contact-resilient
    feats['bat_vuln_worst_k_pct'] = max(k_pcts)      # Most K-prone pitch type
    feats['bat_vuln_worst_chase'] = max(chases)       # Most chase-prone pitch type
    feats['bat_vuln_ev_spread'] = max(evs) - min(evs)  # EV consistency across pitches
    # Adaptability: std of wOBA across pitch types (lower = more consistent hitter)
    mean_woba = sum(wobas) / len(wobas)
    feats['bat_vuln_adaptability'] = (sum((w - mean_woba)**2 for w in wobas) / len(wobas)) ** 0.5
    feats['bat_vuln_n_pitch_types'] = len(pt_stats)

    return feats


def _pitcher_pitch_group_agg(arsenal: dict, pitch_types: set, hand_key: str,
                             reg_pa: int = 80) -> dict:
    """Usage-weighted pitcher effectiveness across a pitch group, with shrinkage.

    Returns expanded metrics: whiff_rate, chase_rate, avg_vs, iso_vs,
    zone_rate, stuff, command, velo, PA.
    """
    league = {'whiff_rate': 0.20, 'chase_rate': 0.24, 'avg_vs': 0.243,
              'iso_vs': 0.157, 'zone_rate': 0.45, 'stuff': 0.0,
              'command': 0.0, 'velo': 90.0}
    total_usage = 0.0
    total_pa = 0
    weighted = {m: 0.0 for m in league}

    for pt in pitch_types:
        pdata = arsenal.get(pt, {})
        if not isinstance(pdata, dict):
            continue
        usage = _safe(pdata.get('usage_rate', pdata.get('usage_pct', pdata.get('usage'))), 0)
        if usage < 0.01:
            continue
        vs_hand = pdata.get(hand_key, pdata)
        pa = pdata.get('PA', 0)
        total_usage += usage
        total_pa += pa
        weighted['whiff_rate'] += usage * _safe(pdata.get('whiff_rate', pdata.get('metrics_whiff_rate')), league['whiff_rate'])
        weighted['chase_rate'] += usage * _safe(pdata.get('chase_rate', pdata.get('metrics_chase_rate')), league['chase_rate'])
        weighted['avg_vs'] += usage * _safe(vs_hand.get('AVG', vs_hand.get('outcome_AVG',
                                            pdata.get('outcome_AVG'))), league['avg_vs'])
        weighted['iso_vs'] += usage * _safe(vs_hand.get('ISO', vs_hand.get('outcome_ISO',
                                            pdata.get('outcome_ISO'))), league['iso_vs'])
        weighted['zone_rate'] += usage * _safe(pdata.get('zone_rate', pdata.get('metrics_zone_rate')), league['zone_rate'])
        weighted['stuff'] += usage * _safe(pdata.get('movement_stuff_score'), league['stuff'])
        weighted['command'] += usage * _safe(pdata.get('movement_command_score'), league['command'])
        weighted['velo'] += usage * _safe(pdata.get('avg_velocity', pdata.get('avg_release_speed')), league['velo'])

    result = {}
    for m in league:
        if total_usage > 0:
            result[m] = _shrink(weighted[m] / total_usage, league[m], total_pa, reg_pa)
        else:
            result[m] = league[m]
    result['PA'] = total_pa
    return result


def _pitcher_arsenal_composites(arsenal: dict, hand_key: str) -> dict:
    """Compute overall arsenal quality composites for a pitcher.

    These capture the overall quality and diversity of the pitcher's arsenal
    without needing individual pitch-type features.
    """
    pitches = []
    for pt in sorted(ALL_PITCH_TYPES):
        pdata = arsenal.get(pt, {})
        if not isinstance(pdata, dict):
            continue
        usage = _safe(pdata.get('usage_rate', pdata.get('usage_pct', pdata.get('usage'))), 0)
        if usage < 0.03:
            continue
        vs_hand = pdata.get(hand_key, pdata)
        pitches.append({
            'pt': pt,
            'usage': usage,
            'whiff': _safe(pdata.get('whiff_rate', pdata.get('metrics_whiff_rate')), 0.20),
            'chase': _safe(pdata.get('chase_rate', pdata.get('metrics_chase_rate')), 0.24),
            'zone': _safe(pdata.get('zone_rate', pdata.get('metrics_zone_rate')), 0.45),
            'stuff': _safe(pdata.get('movement_stuff_score'), 0.0),
            'cmd': _safe(pdata.get('movement_command_score'), 0.0),
            'consist': _safe(pdata.get('movement_movement_consistency'), 0.0),
            'avg_vs': _safe(vs_hand.get('AVG', vs_hand.get('outcome_AVG',
                            pdata.get('outcome_AVG'))), 0.243),
            'iso_vs': _safe(vs_hand.get('ISO', vs_hand.get('outcome_ISO',
                            pdata.get('outcome_ISO'))), 0.157),
            'velo': _safe(pdata.get('avg_velocity', pdata.get('avg_release_speed')), 90.0),
            '2k_whiff': _safe(pdata.get('count_two_strike_whiff_rate'), 0.20),
        })

    feats = {}
    if not pitches:
        feats['pit_ars_n_pitches'] = 0
        feats['pit_ars_stuff_plus'] = 0.0
        feats['pit_ars_cmd_plus'] = 0.0
        feats['pit_ars_best_stuff'] = 0.0
        feats['pit_ars_best_whiff'] = 0.0
        feats['pit_ars_best_2k_whiff'] = 0.0
        feats['pit_ars_worst_avg_vs'] = 0.243
        feats['pit_ars_diversity'] = 0.0
        feats['pit_ars_avg_consist'] = 0.0
        feats['pit_ars_whiff_spread'] = 0.0
        feats['pit_ars_velo_range'] = 0.0
        return feats

    total_usage = sum(p['usage'] for p in pitches) or 1.0

    # Usage-weighted overall ratings
    feats['pit_ars_n_pitches'] = len(pitches)
    feats['pit_ars_stuff_plus'] = sum(p['usage'] * p['stuff'] for p in pitches) / total_usage
    feats['pit_ars_cmd_plus'] = sum(p['usage'] * p['cmd'] for p in pitches) / total_usage

    # Best weapon metrics (pitch-specific peaks without specifying which pitch)
    feats['pit_ars_best_stuff'] = max(p['stuff'] for p in pitches)
    feats['pit_ars_best_whiff'] = max(p['whiff'] for p in pitches)
    feats['pit_ars_best_2k_whiff'] = max(p['2k_whiff'] for p in pitches)

    # Worst vulnerability (highest opp AVG among meaningful pitches)
    feats['pit_ars_worst_avg_vs'] = max(p['avg_vs'] for p in pitches)

    # Arsenal diversity: usage entropy (higher = more balanced arsenal)
    import math
    entropy = 0.0
    for p in pitches:
        frac = p['usage'] / total_usage
        if frac > 0:
            entropy -= frac * math.log(frac + 1e-10)
    feats['pit_ars_diversity'] = entropy

    # Movement consistency across pitches
    feats['pit_ars_avg_consist'] = sum(p['usage'] * p['consist'] for p in pitches) / total_usage

    # Whiff spread (range of whiff rates across pitches — bigger = more varied arsenal)
    whiffs = [p['whiff'] for p in pitches]
    feats['pit_ars_whiff_spread'] = max(whiffs) - min(whiffs) if len(whiffs) > 1 else 0.0

    # Velocity range (bigger = more tunneling disruption potential)
    velos = [p['velo'] for p in pitches if p['velo'] > 0]
    feats['pit_ars_velo_range'] = (max(velos) - min(velos)) if len(velos) > 1 else 0.0

    return feats


def extract_batter_features_v2(profile: dict, pitcher_throws: str) -> dict:
    """Extract expanded features from a batter profile with Bayesian shrinkage.

    Includes season stats, swing mechanics, plate discipline, count leverage,
    pitch-group aggregates, platoon deltas, recent form, and momentum.
    """
    ss = profile.get('season_stats', {})
    pa = ss.get('PA', 0)

    # Platoon split
    split_key = 'vs_RHP' if pitcher_throws == 'R' else 'vs_LHP'
    sp = profile.get('splits', {}).get(split_key, {})

    # Swing metrics
    sw = profile.get('swing_metrics', {})

    # Strike zone discipline
    sz = profile.get('strike_zone', {})

    # Traditional stats
    trad = profile.get('traditional_stats', {})

    # Count performance
    cbp = profile.get('count_bin_performance', {})
    hc = cbp.get('hitters_count', {})
    pc = cbp.get('pitchers_count', {})
    nc = cbp.get('neutral_count', {})
    fc_count = cbp.get('full_count', {})

    # Platoon-adjusted rates (prefer splits, fall back to season)
    k_pct = sp.get('K_pct', ss.get('K_pct', 0.224))
    bb_pct = sp.get('BB_pct', ss.get('BB_pct', 0.083))
    avg = sp.get('AVG', ss.get('AVG', 0.243))
    slg = sp.get('SLG', ss.get('SLG', 0.400))
    iso = sp.get('ISO', ss.get('ISO', 0.157))
    woba = sp.get('wOBA', ss.get('wOBA', 0.310))
    obp = sp.get('OBP', ss.get('OBP', 0.316))

    # Recent performance (multiple windows)
    rp = profile.get('recent_performance', {})
    l7 = rp.get('L7', {})
    l15 = rp.get('L15', {})
    l30 = rp.get('L30', {})
    l7_vs = rp.get(f'L7_vs_{pitcher_throws}HP', {})
    l15_vs = rp.get(f'L15_vs_{pitcher_throws}HP', {})
    l30_vs = rp.get(f'L30_vs_{pitcher_throws}HP', {})
    l30_mom = rp.get('L30_momentum', {})

    # Situational
    sit = profile.get('situational_stats', {})

    feats = {
        # ── Season stats ──
        'bat_pa': pa,
        'bat_k_pct': k_pct,
        'bat_bb_pct': bb_pct,
        'bat_avg': avg,
        'bat_slg': slg,
        'bat_iso': iso,
        'bat_woba': woba,
        'bat_obp': obp,
        'bat_babip': trad.get('BABIP', ss.get('BABIP', 0.296)),
        'bat_power_factor': trad.get('power_factor', 1.0),

        # ── Swing mechanics (expanded) ──
        'bat_avg_ev': _safe(sw.get('avg_exit_velocity'), 87.0),
        'bat_avg_la': _safe(sw.get('avg_launch_angle'), 12.0),
        'bat_max_ev': _safe(sw.get('max_exit_velocity'), 95.0),
        'bat_ev_90th': _safe(sw.get('ev_90th_percentile')) or (_safe(sw.get('max_exit_velocity'), 95.0) * 0.95),
        'bat_ev_10th': _safe(sw.get('ev_10th_percentile'), 65.0),
        'bat_bat_speed': _safe(sw.get('avg_bat_speed'), 70.0),
        'bat_swing_tilt': _safe(sw.get('avg_swing_path_tilt'), 30.0),
        'bat_attack_angle': _safe(sw.get('avg_attack_angle'), 10.0),
        'bat_attack_dir': _safe(sw.get('avg_attack_direction'), 0.0),
        'bat_swing_length': _safe(sw.get('avg_swing_length'), 7.5),
        'bat_std_ev': _safe(sw.get('std_exit_velocity'), 12.0),
        'bat_std_la': _safe(sw.get('std_launch_angle'), 18.0),
        'bat_std_bat_speed': _safe(sw.get('std_bat_speed'), 5.0),
        'bat_spray_var': _safe(sw.get('spray_variance'), 40.0),
        'bat_la_90th': _safe(sw.get('la_90th_percentile'), 30.0),
        'bat_la_10th': _safe(sw.get('la_10th_percentile'), -10.0),
        'bat_contact_rate_swing': _safe(sw.get('contact_rate'), 0.75),

        # ── Plate discipline ──
        'bat_zone_swing': _safe(sz.get('zone_swing_rate'), 0.70),
        'bat_chase_rate': _safe(sz.get('chase_rate'), 0.28),
        'bat_zone_contact': _safe(sz.get('zone_contact_rate'), 0.82),
        'bat_whiff_rate': _safe(sz.get('whiff_rate', sw.get('whiff_rate')), 0.25),
        'bat_called_strike_rate': _safe(sz.get('called_strike_rate'), 0.15),
        'bat_f_strike_pct': _safe(sz.get('first_pitch_strike_pct'), 0.58),
        'bat_swing_rate': _safe(sz.get('swing_rate', sw.get('swing_rate')), 0.45),

        # ── Count leverage (kept as legacy names for backward compat) ──
        'bat_hc_ev': _safe(hc.get('avg_exit_velocity'), 89.0),
        'bat_pc_ev': _safe(pc.get('avg_exit_velocity'), 86.0),
        'bat_nc_ev': _safe(nc.get('avg_exit_velocity', sw.get('avg_exit_velocity')), 87.0),
        'bat_nc_hard_hit': _safe(nc.get('hard_hit_rate'), 0.35),
        'bat_nc_whiff': _safe(nc.get('whiff_rate'), 0.22),

        # ── Hit type rates ──
        'bat_hr_rate': ss.get('HR', 0) / pa if pa > 30 else 0.031,
        'bat_2b_rate': ss.get('2B', 0) / pa if pa > 30 else 0.044,
        'bat_3b_rate': ss.get('3B', 0) / pa if pa > 30 else 0.004,
        'bat_1b_rate': ss.get('1B', 0) / pa if pa > 30 else 0.147,

        # ── Recent form (legacy names, comprehensive extraction below) ──
        'bat_l30_vs_hand_avg': l30_vs.get('AVG', l30.get('AVG', avg)),
        'bat_l30_vs_hand_iso': l30_vs.get('ISO', l30.get('ISO', iso)),

        # ── Momentum (legacy names, full extraction below) ──

        # ── Situational ──
        'bat_risp_avg': sit.get('RISP_AVG', avg),
        'bat_risp_opps': sit.get('RISP_opportunities', 0),
        'bat_late_avg': sit.get('late_inning_AVG', avg),
        'bat_two_out_avg': sit.get('two_out_AVG', avg),
    }

    # ── Platoon deltas (how much split deviates from overall) ──
    ss_avg = ss.get('AVG', 0.243)
    ss_iso = ss.get('ISO', 0.157)
    ss_woba = ss.get('wOBA', 0.310)
    ss_k_pct = ss.get('K_pct', 0.224)
    ss_bb_pct = ss.get('BB_pct', 0.083)
    feats['bat_plat_delta_avg'] = avg - ss_avg
    feats['bat_plat_delta_iso'] = iso - ss_iso
    feats['bat_plat_delta_woba'] = woba - ss_woba
    feats['bat_plat_delta_k_pct'] = k_pct - ss_k_pct
    feats['bat_plat_delta_bb_pct'] = bb_pct - ss_bb_pct

    # ── Pitch group aggregates with shrinkage (expanded) ──
    vpt = profile.get('vs_pitch_type', {})
    for grp_name, grp_types in [('fb', FASTBALL_TYPES), ('brk', BREAKING_TYPES), ('off', OFFSPEED_TYPES)]:
        grp = _batter_pitch_group_agg(vpt, grp_types, pitcher_throws)
        feats[f'bat_grp_{grp_name}_avg'] = grp['AVG']
        feats[f'bat_grp_{grp_name}_iso'] = grp['ISO']
        feats[f'bat_grp_{grp_name}_woba'] = grp['wOBA']
        feats[f'bat_grp_{grp_name}_k_pct'] = grp['K_pct']
        feats[f'bat_grp_{grp_name}_bb_pct'] = grp['BB_pct']
        feats[f'bat_grp_{grp_name}_whiff'] = grp['whiff_rate']
        feats[f'bat_grp_{grp_name}_chase'] = grp['chase_rate']
        feats[f'bat_grp_{grp_name}_contact'] = grp['contact_rate']
        feats[f'bat_grp_{grp_name}_zone'] = grp['zone_rate']
        feats[f'bat_grp_{grp_name}_ev'] = grp['avg_exit_velocity']
        feats[f'bat_grp_{grp_name}_la'] = grp['avg_launch_angle']
        feats[f'bat_grp_{grp_name}_bat_speed'] = grp['avg_bat_speed']

    # ── Batter vulnerability composites (cross-pitch-type patterns) ──
    feats.update(_batter_vulnerability_composites(vpt, pitcher_throws))

    # ── Expanded count bin features ──
    for bin_name, bin_data in [('hc', hc), ('pc', pc), ('nc', nc), ('fc', fc_count)]:
        feats[f'bat_{bin_name}_avg'] = bin_data.get('AVG', 0.243)
        feats[f'bat_{bin_name}_slg'] = bin_data.get('SLG', 0.400)
        feats[f'bat_{bin_name}_iso'] = bin_data.get('ISO', 0.157)
        feats[f'bat_{bin_name}_obp'] = bin_data.get('OBP', 0.316)
        feats[f'bat_{bin_name}_woba'] = _safe(bin_data.get('wOBA'), 0.310)
        feats[f'bat_{bin_name}_k_pct'] = bin_data.get('K_pct', 0.224)
        feats[f'bat_{bin_name}_bb_pct'] = bin_data.get('BB_pct', 0.083)
        feats[f'bat_{bin_name}_ev'] = _safe(bin_data.get('avg_exit_velocity'), 87.0)
        feats[f'bat_{bin_name}_hard_hit'] = _safe(bin_data.get('hard_hit_rate'), 0.35)
        feats[f'bat_{bin_name}_whiff'] = _safe(bin_data.get('whiff_rate'), 0.25)
        feats[f'bat_{bin_name}_chase'] = _safe(bin_data.get('chase_rate', bin_data.get('contact_rate')), 0.28)
        feats[f'bat_{bin_name}_swing'] = _safe(bin_data.get('swing_rate'), 0.45)
        feats[f'bat_{bin_name}_contact'] = _safe(bin_data.get('contact_rate'), 0.75)
        feats[f'bat_{bin_name}_la'] = _safe(bin_data.get('avg_launch_angle'), 12.0)

    # ── Comprehensive recent performance (all windows × overall + vs hand) ──
    for win_name, win_data, win_vs in [('l7', l7, l7_vs), ('l15', l15, l15_vs), ('l30', l30, l30_vs)]:
        for stat, default in [('AVG', avg), ('OBP', obp), ('SLG', slg),
                              ('ISO', iso), ('wOBA', woba), ('K_pct', k_pct), ('BB_pct', bb_pct)]:
            feats[f'bat_{win_name}_{stat.lower()}'] = win_data.get(stat, default)
            feats[f'bat_{win_name}_vs_{stat.lower()}'] = win_vs.get(stat, win_data.get(stat, default))

    # ── Full L30 momentum ──
    for stat in ['AVG', 'SLG', 'ISO', 'wOBA', 'K_pct', 'BB_pct', 'OBP', 'OPS']:
        ratio_key = f'L30_momentum_{stat}_ratio'
        diff_key = f'L30_momentum_{stat}_diff'
        feats[f'bat_mom_{stat.lower()}_ratio'] = _safe(l30_mom.get(ratio_key), 1.0)
        feats[f'bat_mom_{stat.lower()}_diff'] = _safe(l30_mom.get(diff_key), 0.0)

    # ── L30 splits momentum (vs current hand) ──
    l30_smom = rp.get('L30_splits_momentum', {})
    hand_prefix = f'vs_{pitcher_throws}HP'
    for stat in ['AVG', 'ISO', 'SLG', 'wOBA', 'K_pct', 'BB_pct']:
        ratio_key = f'{hand_prefix}_L30_momentum_{stat}_ratio'
        diff_key = f'{hand_prefix}_L30_momentum_{stat}_diff'
        feats[f'bat_smom_{stat.lower()}_ratio'] = _safe(l30_smom.get(ratio_key), 1.0)
        feats[f'bat_smom_{stat.lower()}_diff'] = _safe(l30_smom.get(diff_key), 0.0)

    # ── Streak regression features (xStats, trend acceleration, regime change) ──
    from streak_regression_analyzer import extract_batter_streak_features
    feats.update(extract_batter_streak_features(profile))

    return feats


def _get_pitcher_pitch_features(pitch_data: dict, hand_key: str, pitch_label: str) -> dict:
    """Extract features for a single pitch type from a pitcher's arsenal."""
    vs_hand = pitch_data.get(hand_key, pitch_data)

    return {
        # Movement & velocity
        f'pit_{pitch_label}_velo': _safe(pitch_data.get('avg_velocity', pitch_data.get('avg_release_speed')), 90.0),
        f'pit_{pitch_label}_max_velo': _safe(pitch_data.get('max_velocity'), 95.0),
        f'pit_{pitch_label}_spin': _safe(pitch_data.get('avg_release_spin_rate', pitch_data.get('spin_rate')), 2200),
        f'pit_{pitch_label}_ivb': _safe(pitch_data.get('avg_pfx_z', pitch_data.get('location_induced_vertical_break')), 0.0),
        f'pit_{pitch_label}_hmov': abs(_safe(pitch_data.get('avg_pfx_x', pitch_data.get('location_horizontal_break')), 0.0)),
        f'pit_{pitch_label}_ext': _safe(pitch_data.get('avg_release_extension', pitch_data.get('release_extension')), 6.0),

        # Usage
        f'pit_{pitch_label}_usage': _safe(pitch_data.get('usage_rate', pitch_data.get('usage_pct', pitch_data.get('usage'))), 0.0),

        # Overall effectiveness
        f'pit_{pitch_label}_whiff': _safe(pitch_data.get('whiff_rate', pitch_data.get('metrics_whiff_rate')), 0.20),
        f'pit_{pitch_label}_chase': _safe(pitch_data.get('chase_rate', pitch_data.get('metrics_chase_rate')), 0.24),
        f'pit_{pitch_label}_zone': _safe(pitch_data.get('zone_rate', pitch_data.get('metrics_zone_rate')), 0.45),
        f'pit_{pitch_label}_csw': (_safe(pitch_data.get('called_strike_rate'), 0.15)
                                   + _safe(pitch_data.get('whiff_rate', pitch_data.get('metrics_whiff_rate')), 0.20)),

        # Vs handedness effectiveness
        f'pit_{pitch_label}_whiff_vs': _safe(vs_hand.get('whiff_rate', vs_hand.get('metrics_whiff_rate')),
                                              _safe(pitch_data.get('whiff_rate'), 0.20)),
        f'pit_{pitch_label}_avg_vs': _safe(vs_hand.get('AVG', vs_hand.get('outcome_AVG')),
                                            pitch_data.get('outcome_AVG', 0.243)),
        f'pit_{pitch_label}_iso_vs': _safe(vs_hand.get('ISO', vs_hand.get('outcome_ISO')),
                                            pitch_data.get('outcome_ISO', 0.157)),

        # Stuff & command scores
        f'pit_{pitch_label}_stuff': _safe(pitch_data.get('movement_stuff_score'), 0.0),
        f'pit_{pitch_label}_cmd': _safe(pitch_data.get('movement_command_score'), 0.0),
        f'pit_{pitch_label}_consist': _safe(pitch_data.get('movement_movement_consistency'), 0.0),

        # Location command
        f'pit_{pitch_label}_plate_x_std': _safe(pitch_data.get('plate_x_std', pitch_data.get('location_plate_x_std')), 0.7),
        f'pit_{pitch_label}_plate_z_std': _safe(pitch_data.get('plate_z_std', pitch_data.get('location_plate_z_std')), 0.7),

        # Count-specific effectiveness
        f'pit_{pitch_label}_2strike_whiff': _safe(pitch_data.get('count_two_strike_whiff_rate'), 0.30),
        f'pit_{pitch_label}_2strike_usage': _safe(pitch_data.get('count_two_strike_usage_rate'), 0.20),
        f'pit_{pitch_label}_ahead_usage': _safe(pitch_data.get('count_ahead_usage_rate'), 0.20),
        f'pit_{pitch_label}_behind_usage': _safe(pitch_data.get('count_behind_usage_rate'), 0.15),
    }


def _get_batter_vs_pitch_features(vpt: dict, pitch_type: str, pitcher_throws: str, pitch_label: str) -> dict:
    """Extract batter's stats vs a specific pitch type with Bayesian shrinkage."""
    pt_data = vpt.get(pitch_type, {})
    hand_key = f'vs_{pitcher_throws}HP'
    vs_hand = pt_data.get(hand_key, pt_data)

    pa = pt_data.get('PA', 0)

    return {
        f'bat_vs_{pitch_label}_avg': _shrink(_safe(vs_hand.get('AVG', pt_data.get('AVG')), 0.243), 0.243, pa, 50),
        f'bat_vs_{pitch_label}_iso': _shrink(_safe(vs_hand.get('ISO', pt_data.get('ISO')), 0.157), 0.157, pa, 50),
        f'bat_vs_{pitch_label}_whiff': _shrink(_safe(vs_hand.get('whiff_rate', pt_data.get('whiff_rate')), 0.25), 0.25, pa, 50),
        f'bat_vs_{pitch_label}_k_pct': _shrink(_safe(vs_hand.get('K_pct', pt_data.get('K_pct')), 0.224), 0.224, pa, 50),
        f'bat_vs_{pitch_label}_slg': _shrink(_safe(vs_hand.get('SLG', pt_data.get('SLG')), 0.400), 0.400, pa, 50),
        f'bat_vs_{pitch_label}_chase': _shrink(_safe(pt_data.get('chase_rate'), 0.28), 0.28, pa, 50),
        f'bat_vs_{pitch_label}_ev': _shrink(_safe(pt_data.get('avg_exit_velocity'), 87.0), 87.0, pa, 50),
        f'bat_vs_{pitch_label}_pa': pa,
    }


def extract_pitcher_features_v2(profile: dict, batter_bats: str) -> dict:
    """
    Extract ~100+ features from a pitcher profile.

    Major improvement: extracts detailed per-pitch features for
    primary FB, primary BRK, and primary OFF, plus arsenal summary.
    """
    ss = profile.get('season_stats', {})
    pa = ss.get('PA', 0)

    # Vs handedness split
    hand_key = 'vs_LHB' if batter_bats == 'L' else 'vs_RHB'
    vh = profile.get('splits', {}).get(hand_key,
         profile.get('vs_handedness', {}).get(hand_key, {}))

    # Pitch arsenal
    arsenal = profile.get('pitch_arsenal', {})

    # Find pitches by category, sorted by usage
    def _top_pitch(types):
        best, best_usage = None, -1
        for t in types:
            if t in arsenal and isinstance(arsenal[t], dict):
                u = _safe(arsenal[t].get('usage_rate', arsenal[t].get('usage_pct', arsenal[t].get('usage'))), 0)
                if u > best_usage:
                    best, best_usage = t, u
        return best

    def _second_pitch(types, exclude):
        best, best_usage = None, -1
        for t in types:
            if t == exclude:
                continue
            if t in arsenal and isinstance(arsenal[t], dict):
                u = _safe(arsenal[t].get('usage_rate', arsenal[t].get('usage_pct', arsenal[t].get('usage'))), 0)
                if u > best_usage:
                    best, best_usage = t, u
        return best

    primary_fb_type = _top_pitch(FASTBALL_TYPES) or 'FF'
    primary_brk_type = _top_pitch(BREAKING_TYPES) or 'SL'
    primary_off_type = _top_pitch(OFFSPEED_TYPES) or 'CH'
    secondary_fb_type = _second_pitch(FASTBALL_TYPES, primary_fb_type)
    secondary_brk_type = _second_pitch(BREAKING_TYPES, primary_brk_type)

    primary_fb = arsenal.get(primary_fb_type, {})
    primary_brk = arsenal.get(primary_brk_type, {})
    primary_off = arsenal.get(primary_off_type, {})

    # Fatigue (TTO)
    fat = profile.get('fatigue_patterns', {})
    tto1 = fat.get('times_through_first_time', {})
    tto2 = fat.get('times_through_second_time', {})
    tto3 = fat.get('times_through_third_time_plus', {})
    pc_early = fat.get('pitch_count_early', {})

    # Count performance
    cbp = profile.get('count_bin_performance', {})
    p_ahead = cbp.get('pitchers_count', {})
    h_ahead = cbp.get('hitters_count', {})
    n_count = cbp.get('neutral_count', {})
    f_count = cbp.get('full_count', {})

    # Strike zone command
    szp = profile.get('strike_zone', {})

    # Traditional stats
    trad = profile.get('traditional_stats', {})

    # Recent performance
    rp = profile.get('recent_performance', {})
    l7 = rp.get('L7', {})
    l15 = rp.get('L15', {})
    l30 = rp.get('L30', {})
    l7_vs = rp.get(f'L7_{hand_key}', {})
    l15_vs = rp.get(f'L15_{hand_key}', {})
    l30_vs = rp.get(f'L30_{hand_key}', {})
    l30_mom = rp.get('L30_momentum', {})
    l15_mom = rp.get('L15_momentum', {})

    # Situational
    sit = profile.get('situational_stats', {})

    feats = {
        # ── Season stats ──
        'pit_pa': pa,
        'pit_k_pct': ss.get('K_pct', vh.get('K_pct', 0.224)),
        'pit_bb_pct': ss.get('BB_pct', vh.get('BB_pct', 0.083)),
        'pit_opp_avg': ss.get('opp_AVG', 0.243),
        'pit_opp_slg': ss.get('opp_SLG', 0.400),
        'pit_opp_iso': ss.get('ISO', max(ss.get('opp_SLG', 0.400) - ss.get('opp_AVG', 0.243), 0.0)),
        'pit_opp_woba': ss.get('opp_wOBA', ss.get('wOBA', 0.310)),
        'pit_whip': ss.get('WHIP', 1.30),
        'pit_fip': ss.get('FIP', 4.00),
        'pit_hr_per_9': ss.get('HR_per_9', 1.2),
        'pit_bb_per_9': ss.get('BB_per_9', 3.2),

        # ── Vs handedness (expanded) ──
        'pit_vs_hand_k_pct': vh.get('K_pct', ss.get('K_pct', 0.224)),
        'pit_vs_hand_bb_pct': vh.get('BB_pct', ss.get('BB_pct', 0.083)),
        'pit_vs_hand_opp_avg': vh.get('opp_AVG', ss.get('opp_AVG', 0.243)),
        'pit_vs_hand_opp_slg': vh.get('opp_SLG', ss.get('opp_SLG', 0.400)),
        'pit_vs_hand_hr_per_9': vh.get('HR_per_9', ss.get('HR_per_9', 1.2)),
        'pit_vs_hand_iso': vh.get('ISO', max(vh.get('opp_SLG', ss.get('opp_SLG', 0.400))
                                              - vh.get('opp_AVG', ss.get('opp_AVG', 0.243)), 0.0)),
        'pit_vs_hand_woba': vh.get('wOBA', vh.get('opp_wOBA', ss.get('opp_wOBA', 0.310))),
        'pit_vs_hand_fip': vh.get('FIP', ss.get('FIP', 4.00)),

        # ── Arsenal summary ──
        'pit_n_pitches': sum(1 for p in arsenal.values()
                            if isinstance(p, dict) and
                            _safe(p.get('usage_rate', p.get('usage_pct', p.get('usage')))) > 0.05),
        'pit_fb_pct_total': sum(_safe(arsenal.get(t, {}).get('usage_rate', arsenal.get(t, {}).get('usage_pct', arsenal.get(t, {}).get('usage')))) for t in FASTBALL_TYPES if t in arsenal),
        'pit_brk_pct_total': sum(_safe(arsenal.get(t, {}).get('usage_rate', arsenal.get(t, {}).get('usage_pct', arsenal.get(t, {}).get('usage')))) for t in BREAKING_TYPES if t in arsenal),
        'pit_off_pct_total': sum(_safe(arsenal.get(t, {}).get('usage_rate', arsenal.get(t, {}).get('usage_pct', arsenal.get(t, {}).get('usage')))) for t in OFFSPEED_TYPES if t in arsenal),
        'pit_velo_spread': (_safe(primary_fb.get('avg_velocity', primary_fb.get('avg_release_speed')), 93.0)
                           - _safe(primary_off.get('avg_velocity', primary_off.get('avg_release_speed')), 85.0)),

        # ── Strike zone command ──
        'pit_zone_pct': _safe(szp.get('zone_pct'), 0.45),
        'pit_f_strike_pct': _safe(szp.get('first_pitch_strike_pct'), 0.60),
        'pit_edge_pct': _safe(szp.get('edge_pct'), 0.30),

        # ── Traditional stats ──
        'pit_gb_fb_ratio': trad.get('GB_FB_ratio', 1.0),
        'pit_k_bb_ratio': trad.get('K_BB_ratio', ss.get('K_pct', 0.224) / max(ss.get('BB_pct', 0.083), 0.01)),

        # ── TTO degradation ──
        'pit_tto1_k_pct': tto1.get('K_pct', ss.get('K_pct', 0.224)),
        'pit_tto1_opp_avg': tto1.get('opp_AVG', tto1.get('AVG', ss.get('opp_AVG', 0.230))),
        'pit_tto1_opp_slg': tto1.get('opp_SLG', tto1.get('SLG', ss.get('opp_SLG', 0.380))),
        'pit_tto2_k_pct': tto2.get('K_pct', ss.get('K_pct', 0.210)),
        'pit_tto2_opp_avg': tto2.get('opp_AVG', tto2.get('AVG', ss.get('opp_AVG', 0.250))),
        'pit_tto3_k_pct': tto3.get('K_pct', ss.get('K_pct', 0.200)),
        'pit_tto3_hr_per_9': tto3.get('HR_per_9', ss.get('HR_per_9', 1.4)),
        'pit_tto3_opp_slg': tto3.get('opp_SLG', tto3.get('SLG', ss.get('opp_SLG', 0.430))),
        'pit_tto3_opp_avg': tto3.get('opp_AVG', tto3.get('AVG', ss.get('opp_AVG', 0.260))),
        'pit_tto_k_dropoff': (tto1.get('K_pct', 0.24) - tto3.get('K_pct', 0.20)),
        'pit_tto_slg_rise': (tto3.get('opp_SLG', tto3.get('SLG', 0.43))
                             - tto1.get('opp_SLG', tto1.get('SLG', 0.38))),

        # ── Pitch count fatigue ──
        'pit_early_k_pct': pc_early.get('K_pct', ss.get('K_pct', 0.224)),
        'pit_early_velo': _safe(pc_early.get('avg_velocity'), 93.0),

        # ── Count leverage ──
        'pit_ahead_k_pct': p_ahead.get('K_pct', 0.35),
        'pit_ahead_opp_avg': p_ahead.get('opp_AVG', p_ahead.get('AVG', 0.200)),
        'pit_ahead_whiff': _safe(p_ahead.get('whiff_rate'), 0.30),
        'pit_behind_opp_avg': h_ahead.get('opp_AVG', h_ahead.get('AVG', 0.280)),
        'pit_behind_bb_pct': h_ahead.get('BB_pct', 0.15),
        'pit_behind_opp_slg': h_ahead.get('opp_SLG', h_ahead.get('SLG', 0.500)),

        # ── Hard contact ──
        'pit_hard_hit_rate': _safe(n_count.get('hard_hit_rate', p_ahead.get('hard_hit_rate')), 0.35),
        'pit_hr_rate': ss.get('HR', 0) / pa if pa > 30 else 0.031,

        # ── Situational ──
        'pit_risp_avg': sit.get('RISP_hit_rate_against', 0.243),
    }

    # ── Expanded count bins (all 4 bins × comprehensive metrics) ──
    for bin_name, bin_data in [('pa', p_ahead), ('ha', h_ahead), ('nc', n_count), ('fc', f_count)]:
        feats[f'pit_{bin_name}_avg'] = bin_data.get('opp_AVG', bin_data.get('AVG', 0.243))
        feats[f'pit_{bin_name}_slg'] = bin_data.get('opp_SLG', bin_data.get('SLG', 0.400))
        feats[f'pit_{bin_name}_iso'] = bin_data.get('ISO', 0.157)
        feats[f'pit_{bin_name}_woba'] = _safe(bin_data.get('wOBA', bin_data.get('opp_wOBA')), 0.310)
        feats[f'pit_{bin_name}_k_pct'] = bin_data.get('K_pct', 0.224)
        feats[f'pit_{bin_name}_bb_pct'] = bin_data.get('BB_pct', 0.083)
        feats[f'pit_{bin_name}_ev'] = _safe(bin_data.get('avg_exit_velocity'), 87.0)
        feats[f'pit_{bin_name}_hard_hit'] = _safe(bin_data.get('hard_hit_rate'), 0.35)
        feats[f'pit_{bin_name}_whiff'] = _safe(bin_data.get('whiff_rate'), 0.25)
        feats[f'pit_{bin_name}_swing'] = _safe(bin_data.get('swing_rate'), 0.45)
        feats[f'pit_{bin_name}_contact'] = _safe(bin_data.get('contact_rate'), 0.75)

    # ── Comprehensive recent form (all windows × overall + vs hand) ──
    pit_def = {
        'K_pct': ss.get('K_pct', 0.224), 'BB_pct': ss.get('BB_pct', 0.083),
        'opp_AVG': ss.get('opp_AVG', 0.243), 'opp_SLG': ss.get('opp_SLG', 0.400),
        'ISO': ss.get('ISO', 0.157), 'WHIP': ss.get('WHIP', 1.30),
        'FIP': ss.get('FIP', 4.00), 'HR_per_9': ss.get('HR_per_9', 1.2),
        'BB_per_9': ss.get('BB_per_9', 3.2), 'opp_wOBA': ss.get('opp_wOBA', ss.get('wOBA', 0.310)),
    }
    for win_name, win_data, win_vs in [('l7', l7, l7_vs), ('l15', l15, l15_vs), ('l30', l30, l30_vs)]:
        for stat, default in pit_def.items():
            skey = stat.lower().replace('opp_', '')
            feats[f'pit_{win_name}_{skey}'] = win_data.get(stat, win_data.get(stat.replace('opp_', ''), default))
            feats[f'pit_{win_name}_vs_{skey}'] = win_vs.get(stat, win_vs.get(stat.replace('opp_', ''),
                                                   win_data.get(stat, default)))

    # ── Full L30 momentum ──
    for stat in ['K_pct', 'BB_pct', 'opp_AVG', 'opp_SLG', 'WHIP', 'FIP', 'HR_per_9', 'opp_wOBA', 'ISO']:
        r_key = f'L30_momentum_{stat}_ratio'
        d_key = f'L30_momentum_{stat}_diff'
        skey = stat.lower().replace('opp_', '')
        feats[f'pit_mom_{skey}_ratio'] = _safe(l30_mom.get(r_key), 1.0)
        feats[f'pit_mom_{skey}_diff'] = _safe(l30_mom.get(d_key), 0.0)

    # ── L15 momentum for shorter trends ──
    for stat in ['K_pct', 'FIP', 'WHIP', 'HR_per_9']:
        r_key = f'L15_momentum_{stat}_ratio'
        skey = stat.lower().replace('opp_', '')
        feats[f'pit_mom15_{skey}_ratio'] = _safe(l15_mom.get(r_key), 1.0)

    # ── Expanded fatigue patterns ──
    pc_mid = fat.get('pitch_count_middle', {})
    pc_late = fat.get('pitch_count_late', {})
    feats['pit_mid_k_pct'] = pc_mid.get('K_pct', ss.get('K_pct', 0.224))
    feats['pit_mid_velo'] = _safe(pc_mid.get('avg_velocity'), 93.0)
    feats['pit_late_k_pct'] = pc_late.get('K_pct', ss.get('K_pct', 0.200))
    feats['pit_late_velo'] = _safe(pc_late.get('avg_velocity'), 91.0)
    feats['pit_velo_decay'] = _safe(pc_early.get('avg_velocity'), 93.0) - _safe(pc_late.get('avg_velocity'), 91.0)

    # ── Per-pitch features (primary FB, BRK, OFF) ──
    feats.update(_get_pitcher_pitch_features(primary_fb, hand_key, 'fb'))
    feats.update(_get_pitcher_pitch_features(primary_brk, hand_key, 'brk'))
    feats.update(_get_pitcher_pitch_features(primary_off, hand_key, 'off'))

    # ── Secondary pitch (if exists) ──
    if secondary_brk_type and secondary_brk_type in arsenal:
        sec_brk = arsenal[secondary_brk_type]
        feats['pit_brk2_velo'] = _safe(sec_brk.get('avg_velocity', sec_brk.get('avg_release_speed')), 83.0)
        feats['pit_brk2_usage'] = _safe(sec_brk.get('usage_rate', sec_brk.get('usage_pct', sec_brk.get('usage'))), 0.0)
        feats['pit_brk2_whiff'] = _safe(sec_brk.get('whiff_rate', sec_brk.get('metrics_whiff_rate')), 0.25)
        feats['pit_brk2_stuff'] = _safe(sec_brk.get('movement_stuff_score'), 0.0)
    else:
        feats['pit_brk2_velo'] = 0.0
        feats['pit_brk2_usage'] = 0.0
        feats['pit_brk2_whiff'] = 0.0
        feats['pit_brk2_stuff'] = 0.0

    if secondary_fb_type and secondary_fb_type in arsenal:
        sec_fb = arsenal[secondary_fb_type]
        feats['pit_fb2_velo'] = _safe(sec_fb.get('avg_velocity', sec_fb.get('avg_release_speed')), 90.0)
        feats['pit_fb2_usage'] = _safe(sec_fb.get('usage_rate', sec_fb.get('usage_pct', sec_fb.get('usage'))), 0.0)
        feats['pit_fb2_hmov'] = abs(_safe(sec_fb.get('avg_pfx_x', sec_fb.get('location_horizontal_break')), 0.0))
    else:
        feats['pit_fb2_velo'] = 0.0
        feats['pit_fb2_usage'] = 0.0
        feats['pit_fb2_hmov'] = 0.0

    # ── Platoon deltas ──
    pit_ss_k = ss.get('K_pct', 0.224)
    pit_ss_avg = ss.get('opp_AVG', 0.243)
    pit_ss_iso = ss.get('ISO', max(ss.get('opp_SLG', 0.400) - ss.get('opp_AVG', 0.243), 0.0))
    pit_ss_woba = ss.get('opp_wOBA', ss.get('wOBA', 0.310))
    feats['pit_plat_delta_k_pct'] = vh.get('K_pct', pit_ss_k) - pit_ss_k
    feats['pit_plat_delta_opp_avg'] = vh.get('opp_AVG', pit_ss_avg) - pit_ss_avg
    feats['pit_plat_delta_iso'] = vh.get('ISO', pit_ss_iso) - pit_ss_iso
    feats['pit_plat_delta_woba'] = vh.get('wOBA', vh.get('opp_wOBA', pit_ss_woba)) - pit_ss_woba

    # ── Pitch group aggregate effectiveness with shrinkage (expanded) ──
    for grp_name, grp_types in [('fb', FASTBALL_TYPES), ('brk', BREAKING_TYPES), ('off', OFFSPEED_TYPES)]:
        grp = _pitcher_pitch_group_agg(arsenal, grp_types, hand_key)
        feats[f'pit_grp_{grp_name}_whiff'] = grp['whiff_rate']
        feats[f'pit_grp_{grp_name}_chase'] = grp['chase_rate']
        feats[f'pit_grp_{grp_name}_avg_vs'] = grp['avg_vs']
        feats[f'pit_grp_{grp_name}_iso_vs'] = grp['iso_vs']
        feats[f'pit_grp_{grp_name}_zone'] = grp['zone_rate']
        feats[f'pit_grp_{grp_name}_stuff'] = grp['stuff']
        feats[f'pit_grp_{grp_name}_cmd'] = grp['command']
        feats[f'pit_grp_{grp_name}_velo'] = grp['velo']

    # ── Pitcher arsenal composites (overall quality ratings) ──
    feats.update(_pitcher_arsenal_composites(arsenal, hand_key))

    # ── Streak regression features (xStats-against, velo trends, regime) ──
    from streak_regression_analyzer import extract_pitcher_streak_features
    feats.update(extract_pitcher_streak_features(profile))

    return feats


def extract_arsenal_matchup_features(batter_profile: dict, pitcher_profile: dict,
                                      pitcher_throws: str) -> dict:
    """
    Dynamic pitch-specific matchup system.

    Cross-references the pitcher's actual arsenal with the batter's
    pitch-type-specific stats. For each of the pitcher's top 5 pitches
    (by usage), extract the batter's performance against that specific
    pitch type with Bayesian shrinkage.

    This is the primary mechanism for pitch-specific signal: if a batter
    struggles against sinkers and the pitcher is a sinkerballer, this
    captures that matchup directly — even if the batter doesn't have data
    for every pitch type the pitcher throws.
    """
    arsenal = pitcher_profile.get('pitch_arsenal', {})
    vpt = batter_profile.get('vs_pitch_type', {})

    # Get all pitches with meaningful usage
    pitches = []
    for pt, pdata in arsenal.items():
        if not isinstance(pdata, dict):
            continue
        usage = _safe(pdata.get('usage_rate', pdata.get('usage_pct', pdata.get('usage'))), 0)
        if usage >= 0.05 and pt in ALL_PITCH_TYPES:
            pitches.append((pt, usage, pdata))

    # Sort by usage
    pitches.sort(key=lambda x: -x[1])

    # Extract batter vs each pitch, then compute usage-weighted matchup
    total_usage = sum(u for _, u, _ in pitches) or 1.0
    weighted_avg = 0.0
    weighted_iso = 0.0
    weighted_whiff = 0.0
    weighted_k = 0.0
    weighted_ev = 0.0
    weighted_chase = 0.0
    weighted_woba = 0.0
    weighted_contact = 0.0
    best_whiff = 0.0
    worst_avg = 1.0
    best_ev = 0.0
    worst_woba = 1.0

    feats = {}

    for i, (pt, usage, pdata) in enumerate(pitches[:5]):
        w = usage / total_usage
        hand_key = f'vs_{pitcher_throws}HP'
        pt_data = vpt.get(pt, {})
        pt_vs = pt_data.get(hand_key, pt_data)
        pt_pa = pt_data.get('PA', 0)

        # Bayesian shrinkage
        bat_avg = _shrink(_safe(pt_vs.get('AVG', pt_data.get('AVG')), 0.243), 0.243, pt_pa, 50)
        bat_iso = _shrink(_safe(pt_vs.get('ISO', pt_data.get('ISO')), 0.157), 0.157, pt_pa, 50)
        bat_woba = _shrink(_safe(pt_vs.get('wOBA', pt_data.get('wOBA')), 0.310), 0.310, pt_pa, 50)
        bat_whiff = _shrink(_safe(pt_data.get('whiff_rate'), 0.25), 0.25, pt_pa, 50)
        bat_k = _shrink(_safe(pt_vs.get('K_pct', pt_data.get('K_pct')), 0.224), 0.224, pt_pa, 50)
        bat_ev = _shrink(_safe(pt_data.get('avg_exit_velocity'), 87.0), 87.0, pt_pa, 50)
        bat_chase = _shrink(_safe(pt_data.get('chase_rate'), 0.28), 0.28, pt_pa, 50)
        bat_contact = _shrink(_safe(pt_data.get('contact_rate'), 0.75), 0.75, pt_pa, 50)

        weighted_avg += w * bat_avg
        weighted_iso += w * bat_iso
        weighted_woba += w * bat_woba
        weighted_whiff += w * bat_whiff
        weighted_k += w * bat_k
        weighted_ev += w * bat_ev
        weighted_chase += w * bat_chase
        weighted_contact += w * bat_contact

        pit_whiff = _safe(pdata.get('whiff_rate', pdata.get('metrics_whiff_rate')), 0.20)
        pit_stuff = _safe(pdata.get('movement_stuff_score'), 0.0)
        if pit_whiff > best_whiff:
            best_whiff = pit_whiff
        if bat_avg < worst_avg and pt_pa >= 5:
            worst_avg = bat_avg
        if bat_ev > best_ev:
            best_ev = bat_ev
        if bat_woba < worst_woba and pt_pa >= 5:
            worst_woba = bat_woba

        # Top 5 individual pitch matchup features
        if i < 5:
            label = ['p1', 'p2', 'p3', 'p4', 'p5'][i]
            feats[f'mx_{label}_type_fb'] = 1.0 if pt in FASTBALL_TYPES else 0.0
            feats[f'mx_{label}_type_brk'] = 1.0 if pt in BREAKING_TYPES else 0.0
            feats[f'mx_{label}_usage'] = usage
            feats[f'mx_{label}_bat_avg'] = bat_avg
            feats[f'mx_{label}_bat_iso'] = bat_iso
            feats[f'mx_{label}_bat_woba'] = bat_woba
            feats[f'mx_{label}_bat_whiff'] = bat_whiff
            feats[f'mx_{label}_bat_k'] = bat_k
            feats[f'mx_{label}_bat_ev'] = bat_ev
            feats[f'mx_{label}_bat_chase'] = bat_chase
            feats[f'mx_{label}_bat_contact'] = bat_contact
            feats[f'mx_{label}_pit_whiff'] = pit_whiff
            feats[f'mx_{label}_pit_stuff'] = pit_stuff

    # Pad missing pitches (pitcher has fewer than 5 meaningful pitches)
    for i in range(len(pitches), 5):
        label = ['p1', 'p2', 'p3', 'p4', 'p5'][i]
        feats[f'mx_{label}_type_fb'] = 0.0
        feats[f'mx_{label}_type_brk'] = 0.0
        feats[f'mx_{label}_usage'] = 0.0
        feats[f'mx_{label}_bat_avg'] = 0.243
        feats[f'mx_{label}_bat_iso'] = 0.157
        feats[f'mx_{label}_bat_woba'] = 0.310
        feats[f'mx_{label}_bat_whiff'] = 0.25
        feats[f'mx_{label}_bat_k'] = 0.224
        feats[f'mx_{label}_bat_ev'] = 87.0
        feats[f'mx_{label}_bat_chase'] = 0.28
        feats[f'mx_{label}_bat_contact'] = 0.75
        feats[f'mx_{label}_pit_whiff'] = 0.20
        feats[f'mx_{label}_pit_stuff'] = 0.0

    feats.update({
        # Usage-weighted batter matchup vs this pitcher's arsenal
        'mx_wtd_avg': weighted_avg,
        'mx_wtd_iso': weighted_iso,
        'mx_wtd_woba': weighted_woba,
        'mx_wtd_whiff': weighted_whiff,
        'mx_wtd_k': weighted_k,
        'mx_wtd_ev': weighted_ev,
        'mx_wtd_chase': weighted_chase,
        'mx_wtd_contact': weighted_contact,

        # Extremes
        'mx_best_pit_whiff': best_whiff,
        'mx_worst_bat_avg': worst_avg if worst_avg < 1.0 else 0.243,
        'mx_best_bat_ev': best_ev if best_ev > 0 else 87.0,
        'mx_worst_bat_woba': worst_woba if worst_woba < 1.0 else 0.310,
    })

    return feats


def extract_interaction_features_v2(bat_feats: dict, pit_feats: dict,
                                     batter_bats: str, pitcher_throws: str) -> dict:
    """Compute ~20 explicit interaction features."""
    return {
        'platoon_adv': 1.0 if batter_bats != pitcher_throws else 0.0,
        'k_mismatch': pit_feats.get('pit_k_pct', 0.224) - bat_feats.get('bat_k_pct', 0.224),
        'power_stuff': bat_feats.get('bat_iso', 0.157) * pit_feats.get('pit_hr_per_9', 1.2),
        'ev90_x_hr_rate': bat_feats.get('bat_ev_90th', 100.0) * pit_feats.get('pit_hr_rate', 0.031),
        'bat_speed_x_velo': bat_feats.get('bat_bat_speed', 70.0) * pit_feats.get('pit_fb_velo', 93.0) / 10000.0,
        'discipline_gap': bat_feats.get('bat_chase_rate', 0.28) - (1.0 - pit_feats.get('pit_vs_hand_bb_pct', 0.08)),
        'ev_velo_ratio': bat_feats.get('bat_avg_ev', 87.0) / max(pit_feats.get('pit_fb_velo', 93.0), 80.0),
        'contact_whiff': bat_feats.get('bat_zone_contact', 0.82) - pit_feats.get('pit_fb_whiff_vs', 0.20),
        'iso_matchup': bat_feats.get('bat_iso', 0.157) + pit_feats.get('pit_opp_iso', 0.157),
        'whiff_vs_stuff': bat_feats.get('bat_nc_whiff', 0.22) * pit_feats.get('pit_fb_stuff', 0.0),
        'bat_whiff_x_brk_stuff': bat_feats.get('bat_nc_whiff', 0.22) * pit_feats.get('pit_brk_stuff', 0.0),
        'zone_cmd_vs_discipline': pit_feats.get('pit_zone_pct', 0.45) - bat_feats.get('bat_chase_rate', 0.28),
        'fstrike_vs_swing': pit_feats.get('pit_f_strike_pct', 0.60) * bat_feats.get('bat_zone_swing', 0.70),
        'gb_fb_vs_la': pit_feats.get('pit_gb_fb_ratio', 1.0) * bat_feats.get('bat_la_10th', -10.0),
        'form_momentum': bat_feats.get('bat_mom_avg_ratio', 1.0) * pit_feats.get('pit_mom_k_pct_ratio', 1.0),
        'velo_diff_impact': pit_feats.get('pit_velo_spread', 8.0) * (1.0 - bat_feats.get('bat_zone_contact', 0.82)),
        'hard_hit_matchup': bat_feats.get('bat_nc_hard_hit', 0.35) - pit_feats.get('pit_hard_hit_rate', 0.35),
        'walk_matchup': bat_feats.get('bat_bb_pct', 0.083) * pit_feats.get('pit_bb_pct', 0.083),
        'woba_gap': bat_feats.get('bat_woba', 0.310) - pit_feats.get('pit_opp_woba', 0.310),
        'vs_hand_iso_mx': bat_feats.get('bat_iso', 0.157) * pit_feats.get('pit_vs_hand_iso', 0.157),

        # ── Pitch group cross-matchup ──
        'grp_fb_ev_x_whiff': bat_feats.get('bat_grp_fb_ev', 87.0) * pit_feats.get('pit_grp_fb_whiff', 0.20) / 100.0,
        'grp_brk_whiff_mx': bat_feats.get('bat_grp_brk_whiff', 0.25) * pit_feats.get('pit_grp_brk_whiff', 0.20),
        'grp_off_chase_mx': bat_feats.get('bat_grp_off_chase', 0.28) - pit_feats.get('pit_grp_off_chase', 0.24),
        'plat_delta_avg_mx': bat_feats.get('bat_plat_delta_avg', 0.0) - pit_feats.get('pit_plat_delta_opp_avg', 0.0),
        'split_woba_gap': (bat_feats.get('bat_woba', 0.310) + bat_feats.get('bat_plat_delta_woba', 0.0)
                          - pit_feats.get('pit_opp_woba', 0.310) - pit_feats.get('pit_plat_delta_woba', 0.0)),
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  V3 Feature Extraction — Lean ~120 features
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Park factors (moved INTO features for V3 — no post-hoc application)
from constants import PARK_HR_FACTORS
_PARK_RUN_FACTORS = {
    'ARI': 1.04, 'ATL': 1.02, 'BAL': 1.05, 'BOS': 1.06, 'CHC': 1.02,
    'CWS': 1.04, 'CIN': 1.10, 'CLE': 0.97, 'COL': 1.18, 'DET': 0.97,
    'HOU': 1.00, 'KC': 0.97, 'LAA': 0.98, 'LAD': 0.96, 'MIA': 0.92,
    'MIL': 1.04, 'MIN': 1.02, 'NYM': 0.96, 'NYY': 1.05, 'OAK': 0.92,
    'PHI': 1.06, 'PIT': 0.92, 'SD': 0.93, 'SEA': 0.95, 'SF': 0.92,
    'STL': 0.98, 'TB': 0.96, 'TEX': 1.08, 'TOR': 1.01, 'WSN': 0.97,
    'MLB': 1.00,
}


def extract_batter_features_v3(profile: dict, pitcher_throws: str) -> dict:
    """V3 lean batter features: ~35 features (down from ~200).

    Philosophy: one stat per concept, L30 delta only, no redundancy.
    """
    ss = profile.get('season_stats', {})
    pa = ss.get('PA', 0)

    split_key = 'vs_RHP' if pitcher_throws == 'R' else 'vs_LHP'
    sp = profile.get('splits', {}).get(split_key, {})
    sw = profile.get('swing_metrics', {})
    sz = profile.get('strike_zone', {})
    rp = profile.get('recent_performance', {})
    l30 = rp.get('L30', {})
    l30_vs = rp.get(f'L30_vs_{pitcher_throws}HP', {})
    vpt = profile.get('vs_pitch_type', {})
    cbp = profile.get('count_bin_performance', {})
    l7 = rp.get('L7', {})
    hc_bin = cbp.get('hitters_count', {})
    nc_bin = cbp.get('neutral_count', {})

    avg_ev = _safe(sw.get('avg_exit_velocity'), 87.0)
    avg_la = _safe(sw.get('avg_launch_angle'), 12.0)
    hard_hit = _safe(hc_bin.get('hard_hit_rate', nc_bin.get('hard_hit_rate')), 0.35)

    # Platoon-adjusted rates, lightly shrunk for sparse PIT profiles.
    k_pct_raw = _safe(sp.get('K_pct', ss.get('K_pct', 0.224)), 0.224)
    bb_pct_raw = _safe(sp.get('BB_pct', ss.get('BB_pct', 0.083)), 0.083)
    woba_raw = _safe(sp.get('wOBA', ss.get('wOBA', 0.310)), 0.310)
    iso_raw = _safe(sp.get('ISO', ss.get('ISO', 0.157)), 0.157)
    k_pct = _shrink(k_pct_raw, 0.224, pa, reg_pa=80)
    bb_pct = _shrink(bb_pct_raw, 0.083, pa, reg_pa=80)
    woba = _shrink(woba_raw, 0.310, pa, reg_pa=100)
    iso = _shrink(iso_raw, 0.157, pa, reg_pa=100)

    # xwOBA / barrel proxies from available profile fields.
    xwoba_proxy = np.clip(
        0.310
        + 0.55 * (woba - 0.310)
        + 0.20 * (hard_hit - 0.35)
        + 0.15 * ((avg_ev - 87.0) / 30.0)
        + 0.10 * ((avg_la - 12.0) / 25.0),
        0.220, 0.450,
    )
    barrel_proxy = np.clip(
        np.clip((avg_ev - 92.0) / 20.0, 0.0, 1.0)
        * np.clip(1.0 - abs(avg_la - 26.0) / 20.0, 0.0, 1.0)
        * 0.20,
        0.0, 0.20,
    )

    feats = {
        # ── Core rates (4) ──
        'bat_pa': pa,
        'bat_low_pa_flag': 1.0 if pa < 15 else 0.0,
        'bat_k_pct': k_pct,
        'bat_bb_pct': bb_pct,
        'bat_woba': woba,
        'bat_iso': iso,
        'bat_babip': ss.get('BABIP', 0.296),
        'bat_xwoba_proxy': xwoba_proxy,
        'bat_barrel_proxy': barrel_proxy,

        # ── Swing mechanics (5) ──
        'bat_avg_ev': avg_ev,
        'bat_max_ev': _safe(sw.get('max_exit_velocity'), 95.0),
        'bat_avg_la': avg_la,
        'bat_spray_var': _safe(sw.get('spray_variance'), 40.0),
        'bat_hard_hit_rate': hard_hit,

        # ── Plate discipline (5) ──
        'bat_whiff_rate': _safe(sz.get('whiff_rate', sw.get('whiff_rate')), 0.25),
        'bat_chase_rate': _safe(sz.get('chase_rate'), 0.28),
        'bat_zone_contact': _safe(sz.get('zone_contact_rate'), 0.82),
        'bat_zone_swing': _safe(sz.get('zone_swing_rate'), 0.70),
        'bat_f_strike_pct': _safe(sz.get('first_pitch_strike_pct'), 0.58),

        # ── Hit type rates (3) ──
        'bat_hr_rate': ss.get('HR', 0) / pa if pa > 30 else 0.031,
        'bat_2b_rate': ss.get('2B', 0) / pa if pa > 30 else 0.044,
        'bat_1b_rate': ss.get('1B', 0) / pa if pa > 30 else 0.147,

        # ── Platoon deltas (2) ──
        'bat_plat_delta_woba': woba - ss.get('wOBA', 0.310),
        'bat_plat_delta_k_pct': k_pct - ss.get('K_pct', 0.224),

        # ── Count bins — just wOBA in hitter's and pitcher's counts (2) ──
        'bat_hc_woba': _safe(cbp.get('hitters_count', {}).get('wOBA'), 0.380),
        'bat_pc_woba': _safe(cbp.get('pitchers_count', {}).get('wOBA'), 0.240),
        'bat_hc_hard_hit': _safe(cbp.get('hitters_count', {}).get('hard_hit_rate'), 0.38),
        'bat_pc_hard_hit': _safe(cbp.get('pitchers_count', {}).get('hard_hit_rate'), 0.32),

        # ── L7 recency (4) ──
        'bat_l7_woba': _safe(l7.get('wOBA'), woba),
        'bat_l7_k_pct': _safe(l7.get('K_pct'), k_pct),
        'bat_l7_woba_delta': _safe(l7.get('wOBA'), woba) - woba,
        'bat_l7_k_delta': _safe(l7.get('K_pct'), k_pct) - k_pct,
    }

    # ── Pitch group aggregates: just wOBA + whiff per group (6) ──
    for grp_name, grp_types in [('fb', FASTBALL_TYPES), ('brk', BREAKING_TYPES), ('off', OFFSPEED_TYPES)]:
        grp = _batter_pitch_group_agg(vpt, grp_types, pitcher_throws)
        feats[f'bat_grp_{grp_name}_woba'] = grp['wOBA']
        feats[f'bat_grp_{grp_name}_whiff'] = grp['whiff_rate']

    # ── NEW: streak_regression-derived features (real xstats, contact quality, regime) ──
    sr = profile.get('streak_regression', {})
    xs_season = sr.get('xstats_season', {})
    xs_l15 = sr.get('xstats_l15', {})
    cq_season = sr.get('contact_quality_season', {})
    cq_l15 = sr.get('contact_quality_l15', {})
    proc_div = sr.get('process_divergence', {})
    regime = sr.get('regime', {})
    reg_pres = sr.get('regression_pressure', {})
    l15 = rp.get('L15', {})

    feats.update({
        # Real xstats (replaces proxy with truth)
        'bat_xwoba_real':       _safe(xs_season.get('xwOBA'), woba),
        'bat_xba_real':         _safe(xs_season.get('xBA'), ss.get('AVG', 0.243)),
        'bat_xslg_real':        _safe(xs_season.get('xSLG'), ss.get('SLG', 0.400)),
        'bat_xwoba_l15':        _safe(xs_l15.get('xwOBA', xs_season.get('xwOBA')), woba),
        'bat_xwoba_minus_woba': _safe(proc_div.get('xwoba_minus_woba'), 0.0),
        'bat_xba_minus_ba':     _safe(proc_div.get('xba_minus_ba'), 0.0),
        # Real contact quality
        'bat_hard_hit_real':    _safe(cq_season.get('hard_hit_rate'), hard_hit),
        'bat_barrel_real':      _safe(cq_season.get('barrel_rate'), 0.06),
        'bat_ev90':             _safe(cq_season.get('ev_90th'), avg_ev + 12.0),
        'bat_ev90_l15':         _safe(cq_l15.get('ev_90th', cq_season.get('ev_90th')), avg_ev + 12.0),
        'bat_barrel_l15':       _safe(cq_l15.get('barrel_rate', cq_season.get('barrel_rate')), 0.06),
        # L15 deltas (recent form)
        'bat_l15_woba':         _safe(l15.get('wOBA'), woba),
        'bat_l15_woba_delta':   _safe(l15.get('wOBA'), woba) - woba,
        'bat_l15_iso_delta':    _safe(l15.get('ISO'), iso) - iso,
        'bat_l15_k_delta':      _safe(l15.get('K_pct'), k_pct) - k_pct,
        # Regime / regression pressure
        'bat_regime_score':     _safe(regime.get('regime_score'), 0.0),
        'bat_woba_pressure':    _safe(reg_pres.get('wOBA_pressure', reg_pres.get('AVG_pressure')), 0.0),
    })

    return feats  # ~52 features


def extract_pitcher_features_v3(profile: dict, batter_bats: str) -> dict:
    """V3 lean pitcher features: ~36 features (down from ~150).

    One stat per concept, L30 delta only, per-pitch trimmed to essentials.
    """
    ss = profile.get('season_stats', {})
    pa = ss.get('PA', 0)

    hand_key = 'vs_LHB' if batter_bats == 'L' else 'vs_RHB'
    vh = profile.get('splits', {}).get(hand_key,
         profile.get('vs_handedness', {}).get(hand_key, {}))

    arsenal = profile.get('pitch_arsenal', {})
    fat = profile.get('fatigue_patterns', {})
    szp = profile.get('strike_zone', {})
    rp = profile.get('recent_performance', {})
    l30 = rp.get('L30', {})
    cbp = profile.get('count_bin_performance', {})
    l7 = rp.get('L7', {})
    l15 = rp.get('L15', {})
    nc_bin = cbp.get('neutral_count', {})

    # Season baseline rates, lightly shrunk for sparse PIT profiles.
    k_pct_raw = _safe(ss.get('K_pct'), 0.224)
    bb_pct_raw = _safe(ss.get('BB_pct'), 0.083)
    opp_woba_raw = _safe(ss.get('opp_wOBA', ss.get('wOBA', 0.310)), 0.310)
    opp_iso_raw = _safe(ss.get('ISO', max(_safe(ss.get('opp_SLG'), 0.400) - _safe(ss.get('opp_AVG'), 0.243), 0.0)), 0.157)
    k_pct = _shrink(k_pct_raw, 0.224, pa, reg_pa=80)
    bb_pct = _shrink(bb_pct_raw, 0.083, pa, reg_pa=80)
    opp_woba = _shrink(opp_woba_raw, 0.310, pa, reg_pa=100)
    opp_iso = _shrink(opp_iso_raw, 0.157, pa, reg_pa=100)
    opp_avg = _shrink(_safe(ss.get('opp_AVG'), 0.243), 0.243, pa, reg_pa=100)
    hr_per_pa = _safe(ss.get('HR'), 0.0) / pa if pa > 0 else 0.031
    fip = _safe(ss.get('FIP'), 4.00)

    hard_hit_allowed = _safe(nc_bin.get('hard_hit_rate'), 0.35)
    avg_ev_allowed = _safe(nc_bin.get('avg_exit_velocity'), 88.0)
    xwoba_allowed_proxy = np.clip(
        0.310
        + 0.60 * (opp_woba - 0.310)
        + 0.20 * (hard_hit_allowed - 0.35)
        + 0.20 * ((avg_ev_allowed - 88.0) / 30.0),
        0.220, 0.450,
    )

    # Find primary pitches
    def _top_pitch(types):
        best, best_usage = None, -1
        for t in types:
            if t in arsenal and isinstance(arsenal[t], dict):
                u = _safe(arsenal[t].get('usage_rate', arsenal[t].get('usage_pct', arsenal[t].get('usage'))), 0)
                if u > best_usage:
                    best, best_usage = t, u
        return best

    primary_fb_type = _top_pitch(FASTBALL_TYPES) or 'FF'
    primary_brk_type = _top_pitch(BREAKING_TYPES) or 'SL'
    primary_off_type = _top_pitch(OFFSPEED_TYPES) or 'CH'
    primary_fb = arsenal.get(primary_fb_type, {})
    primary_brk = arsenal.get(primary_brk_type, {})
    primary_off = arsenal.get(primary_off_type, {})

    # TTO
    tto1 = fat.get('times_through_first_time', {})
    tto3 = fat.get('times_through_third_time_plus', {})

    feats = {
        # ── Core rates (6) ──
        'pit_pa': pa,
        'pit_low_pa_flag': 1.0 if pa < 15 else 0.0,
        'pit_k_pct': k_pct,
        'pit_bb_pct': bb_pct,
        'pit_hr_per_pa': hr_per_pa,
        'pit_opp_avg': opp_avg,
        'pit_opp_woba': opp_woba,
        'pit_opp_iso': opp_iso,
        'pit_whip': ss.get('WHIP', 1.30),
        'pit_fip': fip,
        'pit_hard_hit_rate': hard_hit_allowed,
        'pit_xwoba_allowed_proxy': xwoba_allowed_proxy,

        # ── Vs handedness (3) ──
        'pit_vs_hand_k_pct': vh.get('K_pct', k_pct),
        'pit_vs_hand_woba': vh.get('wOBA', vh.get('opp_wOBA', opp_woba)),
        'pit_vs_hand_iso': vh.get('ISO', opp_iso),

        # ── Arsenal summary (4) ──
        'pit_n_pitches': sum(1 for p in arsenal.values()
                            if isinstance(p, dict) and
                            _safe(p.get('usage_rate', p.get('usage_pct', p.get('usage')))) > 0.05),
        'pit_fb_pct_total': sum(_safe(arsenal.get(t, {}).get('usage_rate', arsenal.get(t, {}).get('usage_pct', arsenal.get(t, {}).get('usage')))) for t in FASTBALL_TYPES if t in arsenal),
        'pit_brk_pct_total': sum(_safe(arsenal.get(t, {}).get('usage_rate', arsenal.get(t, {}).get('usage_pct', arsenal.get(t, {}).get('usage')))) for t in BREAKING_TYPES if t in arsenal),
        'pit_off_pct_total': sum(_safe(arsenal.get(t, {}).get('usage_rate', arsenal.get(t, {}).get('usage_pct', arsenal.get(t, {}).get('usage')))) for t in OFFSPEED_TYPES if t in arsenal),

        # ── Zone command (2) ──
        'pit_zone_pct': _safe(szp.get('zone_pct'), 0.45),
        'pit_f_strike_pct': _safe(szp.get('first_pitch_strike_pct'), 0.60),

        # ── Primary pitches: velo, usage, whiff, stuff only (12) ──
        'pit_fb_velo': _safe(primary_fb.get('avg_velocity', primary_fb.get('avg_release_speed')), 93.0),
        'pit_fb_usage': _safe(primary_fb.get('usage_rate', primary_fb.get('usage_pct', primary_fb.get('usage'))), 0.50),
        'pit_fb_whiff': _safe(primary_fb.get('whiff_rate', primary_fb.get('metrics_whiff_rate')), 0.18),
        'pit_fb_stuff': _safe(primary_fb.get('movement_stuff_score'), 0.0),
        'pit_fb_spin': _safe(primary_fb.get('avg_release_spin_rate', primary_fb.get('metrics_spin_rate')), 2200.0),
        'pit_fb_pfx_x': _safe(primary_fb.get('avg_pfx_x', primary_fb.get('metrics_pfx_x')), 0.0),
        'pit_fb_pfx_z': _safe(primary_fb.get('avg_pfx_z', primary_fb.get('metrics_pfx_z')), 0.0),
        'pit_brk_velo': _safe(primary_brk.get('avg_velocity', primary_brk.get('avg_release_speed')), 84.0),
        'pit_brk_usage': _safe(primary_brk.get('usage_rate', primary_brk.get('usage_pct', primary_brk.get('usage'))), 0.25),
        'pit_brk_whiff': _safe(primary_brk.get('whiff_rate', primary_brk.get('metrics_whiff_rate')), 0.28),
        'pit_brk_stuff': _safe(primary_brk.get('movement_stuff_score'), 0.0),
        'pit_brk_spin': _safe(primary_brk.get('avg_release_spin_rate', primary_brk.get('metrics_spin_rate')), 2400.0),
        'pit_brk_pfx_x': _safe(primary_brk.get('avg_pfx_x', primary_brk.get('metrics_pfx_x')), 0.0),
        'pit_brk_pfx_z': _safe(primary_brk.get('avg_pfx_z', primary_brk.get('metrics_pfx_z')), 0.0),
        'pit_off_velo': _safe(primary_off.get('avg_velocity', primary_off.get('avg_release_speed')), 85.0),
        'pit_off_usage': _safe(primary_off.get('usage_rate', primary_off.get('usage_pct', primary_off.get('usage'))), 0.15),
        'pit_off_whiff': _safe(primary_off.get('whiff_rate', primary_off.get('metrics_whiff_rate')), 0.22),
        'pit_off_stuff': _safe(primary_off.get('movement_stuff_score'), 0.0),
        'pit_off_spin': _safe(primary_off.get('avg_release_spin_rate', primary_off.get('metrics_spin_rate')), 1900.0),
        'pit_off_pfx_x': _safe(primary_off.get('avg_pfx_x', primary_off.get('metrics_pfx_x')), 0.0),
        'pit_off_pfx_z': _safe(primary_off.get('avg_pfx_z', primary_off.get('metrics_pfx_z')), 0.0),

        # ── TTO dropoff (2) ──
        'pit_tto_k_dropoff': tto1.get('K_pct', 0.24) - tto3.get('K_pct', 0.20),
        'pit_tto_slg_rise': (tto3.get('opp_SLG', tto3.get('SLG', 0.43))
                             - tto1.get('opp_SLG', tto1.get('SLG', 0.38))),

        # ── Count leverage (2) ──
        'pit_ahead_k_pct': cbp.get('pitchers_count', {}).get('K_pct', 0.35),
        'pit_behind_bb_pct': cbp.get('hitters_count', {}).get('BB_pct', 0.15),
    }

    # ── L7 recency, BF-weighted Bayesian-shrunk toward season ──
    # Pitcher L15/L7 are dominated by single-start variance: a Cy-Young
    # pitcher with one bad outing vs a tomato-can lineup can show a +100-pt
    # wOBA delta that compounds across all 24+ batter PAs in the next start.
    # We shrink raw deltas by w = BF / (BF + K_PIT_FORM) where BF is
    # estimated from IP (3 PA per IP per profile builder convention).
    # K_PIT_FORM=200 means 1 start (~25 BF) gets ~11% weight, 3 starts
    # (~75 BF) gets ~27% weight, full month (~120 BF) gets ~38% weight.
    # Override via env var K_PIT_FORM for sweeps.
    import os as _os
    K_PIT_FORM = float(_os.environ.get('K_PIT_FORM', '200.0'))
    bf_l7 = max(0.0, _safe(l7.get('IP'), 0.0)) * 3.0
    bf_l15 = max(0.0, _safe(l15.get('IP'), 0.0)) * 3.0
    w_l7 = bf_l7 / (bf_l7 + K_PIT_FORM) if bf_l7 > 0 else 0.0
    w_l15 = bf_l15 / (bf_l15 + K_PIT_FORM) if bf_l15 > 0 else 0.0

    raw_l7_k = _safe(l7.get('K_pct'), k_pct)
    raw_l7_woba = _safe(l7.get('opp_wOBA', l7.get('wOBA')), opp_woba)
    feats['pit_l7_k_pct'] = w_l7 * raw_l7_k + (1.0 - w_l7) * k_pct
    feats['pit_l7_opp_woba'] = w_l7 * raw_l7_woba + (1.0 - w_l7) * opp_woba
    feats['pit_l7_k_delta'] = w_l7 * (raw_l7_k - k_pct)
    feats['pit_l7_woba_delta'] = w_l7 * (raw_l7_woba - opp_woba)
    feats['pit_bf_in_l7'] = bf_l7

    # ── NEW: streak_regression-derived features (real xstats, contact quality, velo) ──
    sr = profile.get('streak_regression', {})
    xs_season = sr.get('xstats_against_season', {})
    xs_l15 = sr.get('xstats_against_l15', {})
    cq_season = sr.get('contact_quality_against_season', {})
    cq_l15 = sr.get('contact_quality_against_l15', {})
    reg_pres = sr.get('regression_pressure', {})

    # Pre-compute season-vs-L15 BF-shrunk versions of xwOBA-against and
    # barrel-against. Same w_l15 as the simple rate stats above. Velo is
    # NOT shrunk: every pitch yields a velo measurement (~95/start), so
    # sample noise is small AND velo decline IS the injury signal we want
    # the model to react to.
    _xwoba_season_against = _safe(xs_season.get('xwOBA'), opp_woba)
    _xwoba_l15_raw = _safe(xs_l15.get('xwOBA', xs_season.get('xwOBA')), opp_woba)
    _xwoba_l15_shrunk = w_l15 * _xwoba_l15_raw + (1.0 - w_l15) * _xwoba_season_against

    _barrel_season_against = _safe(cq_season.get('barrel_rate'), 0.06)
    _barrel_l15_raw = _safe(cq_l15.get('barrel_rate', cq_season.get('barrel_rate')), 0.06)
    _barrel_l15_shrunk = w_l15 * _barrel_l15_raw + (1.0 - w_l15) * _barrel_season_against

    feats.update({
        # Real xstats against
        'pit_xwoba_against_real':       _xwoba_season_against,
        'pit_xba_against_real':         _safe(xs_season.get('xBA'), opp_avg),
        'pit_xwoba_against_l15':        _xwoba_l15_shrunk,
        'pit_xwoba_divergence':         _safe(sr.get('xwoba_divergence'), 0.0),
        # Real contact quality against
        'pit_hard_hit_against_real':    _safe(cq_season.get('hard_hit_rate'), 0.35),
        'pit_barrel_against_real':      _barrel_season_against,
        'pit_ev90_against':             _safe(cq_season.get('ev_90th'), 99.0),
        'pit_barrel_against_l15':       _barrel_l15_shrunk,
        'pit_hard_hit_trend':           _safe(sr.get('hard_hit_trend'), 0.0),
        # Velo trajectory (fatigue / injury signal — intentionally NOT shrunk)
        'pit_velo_l15':                 _safe(sr.get('avg_velo_l15'), 92.0),
        'pit_velo_l15_vs_season':       _safe(sr.get('avg_velo_l15'), 92.0)
                                         - _safe(sr.get('avg_velo_season',
                                                        sr.get('avg_velo_l30',
                                                               sr.get('avg_velo_l15', 92.0))), 92.0),
        'pit_velo_d1':                  _safe(sr.get('velo_d1'), 0.0),
        'pit_velo_d2':                  _safe(sr.get('velo_d2'), 0.0),
        # L15 deltas (BF-weighted Bayesian shrinkage; see L7 block above for rationale)
        'pit_l15_k_delta':              w_l15 * (_safe(l15.get('K_pct'), k_pct) - k_pct),
        'pit_l15_bb_delta':             w_l15 * (_safe(l15.get('BB_pct'), bb_pct) - bb_pct),
        'pit_l15_woba_delta':           w_l15 * (_safe(l15.get('opp_wOBA', l15.get('wOBA')), opp_woba) - opp_woba),
        'pit_bf_in_l15':                bf_l15,
        # Regression pressure (Bayesian "due" signal)
        'pit_k_pressure':               _safe(reg_pres.get('K_pct_pressure'), 0.0),
        'pit_bb_pressure':              _safe(reg_pres.get('BB_pct_pressure'), 0.0),
    })

    return feats  # ~54 features


def extract_arsenal_matchup_features_v3(batter_profile: dict, pitcher_profile: dict,
                                         pitcher_throws: str) -> dict:
    """V3 lean arsenal matchup: top 3 pitches, key metrics only (~23 features).

    Down from ~67 in V2. Keeps the genuine edge (batter vs specific pitch type)
    while removing padding and redundant per-pitch metrics.
    """
    arsenal = pitcher_profile.get('pitch_arsenal', {})
    vpt = batter_profile.get('vs_pitch_type', {})

    pitches = []
    for pt, pdata in arsenal.items():
        if not isinstance(pdata, dict):
            continue
        usage = _safe(pdata.get('usage_rate', pdata.get('usage_pct', pdata.get('usage'))), 0)
        if usage >= 0.05 and pt in ALL_PITCH_TYPES:
            pitches.append((pt, usage, pdata))
    pitches.sort(key=lambda x: -x[1])

    total_usage = sum(u for _, u, _ in pitches) or 1.0
    weighted_woba = 0.0
    weighted_whiff = 0.0
    weighted_k = 0.0
    best_whiff = 0.0
    worst_woba = 1.0

    feats = {}
    hand_key = f'vs_{pitcher_throws}HP'

    for i, (pt, usage, pdata) in enumerate(pitches[:3]):
        w = usage / total_usage
        pt_data = vpt.get(pt, {})
        pt_vs = pt_data.get(hand_key, pt_data)
        pt_pa = pt_data.get('PA', 0)

        bat_woba = _shrink(_safe(pt_vs.get('wOBA', pt_data.get('wOBA')), 0.310), 0.310, pt_pa, 50)
        bat_whiff = _shrink(_safe(pt_data.get('whiff_rate'), 0.25), 0.25, pt_pa, 50)
        pit_whiff = _safe(pdata.get('whiff_rate', pdata.get('metrics_whiff_rate')), 0.20)
        pit_stuff = _safe(pdata.get('movement_stuff_score'), 0.0)

        weighted_woba += w * bat_woba
        weighted_whiff += w * bat_whiff
        weighted_k += w * _shrink(_safe(pt_vs.get('K_pct', pt_data.get('K_pct')), 0.224), 0.224, pt_pa, 50)
        if pit_whiff > best_whiff:
            best_whiff = pit_whiff
        if bat_woba < worst_woba and pt_pa >= 5:
            worst_woba = bat_woba

        label = ['p1', 'p2', 'p3'][i]
        feats[f'mx_{label}_type_fb'] = 1.0 if pt in FASTBALL_TYPES else 0.0
        feats[f'mx_{label}_type_brk'] = 1.0 if pt in BREAKING_TYPES else 0.0
        feats[f'mx_{label}_bat_woba'] = bat_woba
        feats[f'mx_{label}_bat_whiff'] = bat_whiff
        feats[f'mx_{label}_pit_whiff'] = pit_whiff
        feats[f'mx_{label}_pit_stuff'] = pit_stuff

    # Pad missing pitches
    for i in range(len(pitches), 3):
        label = ['p1', 'p2', 'p3'][i]
        feats[f'mx_{label}_type_fb'] = 0.0
        feats[f'mx_{label}_type_brk'] = 0.0
        feats[f'mx_{label}_bat_woba'] = 0.310
        feats[f'mx_{label}_bat_whiff'] = 0.25
        feats[f'mx_{label}_pit_whiff'] = 0.20
        feats[f'mx_{label}_pit_stuff'] = 0.0

    feats['mx_wtd_woba'] = weighted_woba
    feats['mx_wtd_whiff'] = weighted_whiff
    feats['mx_wtd_k'] = weighted_k
    feats['mx_best_pit_whiff'] = best_whiff
    feats['mx_worst_bat_woba'] = worst_woba if worst_woba < 1.0 else 0.310

    return feats  # ~23 features


def extract_interaction_features_v3(bat_feats: dict, pit_feats: dict,
                                     batter_bats: str, pitcher_throws: str) -> dict:
    """V3 lean interactions: 10 features (down from 25).

    Only interactions that encode genuinely cross-domain signal the model
    can't learn from individual feature columns alone.
    """
    lg_k = LEAGUE_AVG_BAT['K_pct']
    lg_bb = LEAGUE_AVG_BAT['BB_pct']
    lg_hr = 0.031
    lg_hit = LEAGUE_AVG_BAT['AVG']

    return {
        'platoon_adv': 1.0 if batter_bats != pitcher_throws else 0.0,
        'k_mismatch': pit_feats.get('pit_k_pct', 0.224) - bat_feats.get('bat_k_pct', 0.224),
        'power_stuff': bat_feats.get('bat_iso', 0.157) * pit_feats.get('pit_fb_stuff', 0.0),
        'discipline_gap': bat_feats.get('bat_chase_rate', 0.28) - (1.0 - pit_feats.get('pit_vs_hand_k_pct', 0.224)),
        'woba_gap': bat_feats.get('bat_woba', 0.310) - pit_feats.get('pit_opp_woba', 0.310),
        'contact_whiff': bat_feats.get('bat_zone_contact', 0.82) - pit_feats.get('pit_fb_whiff', 0.18),
        'ev_velo_ratio': bat_feats.get('bat_avg_ev', 87.0) / max(pit_feats.get('pit_fb_velo', 93.0), 80.0),
        'walk_matchup': bat_feats.get('bat_bb_pct', 0.083) * pit_feats.get('pit_bb_pct', 0.083),
        'zone_cmd_vs_discipline': pit_feats.get('pit_zone_pct', 0.45) - bat_feats.get('bat_chase_rate', 0.28),
        'fstrike_vs_swing': pit_feats.get('pit_f_strike_pct', 0.60) * bat_feats.get('bat_zone_swing', 0.70),
        'xwoba_gap_proxy': bat_feats.get('bat_xwoba_proxy', 0.310) - pit_feats.get('pit_xwoba_allowed_proxy', 0.310),
        'hard_hit_gap': bat_feats.get('bat_hard_hit_rate', 0.35) - pit_feats.get('pit_hard_hit_rate', 0.35),
        'barrel_vs_spin': bat_feats.get('bat_barrel_proxy', 0.06) * pit_feats.get('pit_fb_spin', 2200.0),
        'l7_form_tug': bat_feats.get('bat_l7_woba_delta', 0.0) - pit_feats.get('pit_l7_woba_delta', 0.0),
        'log5_k': _log5_rate(bat_feats.get('bat_k_pct', lg_k), pit_feats.get('pit_k_pct', lg_k), lg_k),
        'log5_bb': _log5_rate(bat_feats.get('bat_bb_pct', lg_bb), pit_feats.get('pit_bb_pct', lg_bb), lg_bb),
        'log5_hr': _log5_rate(bat_feats.get('bat_hr_rate', lg_hr), pit_feats.get('pit_hr_per_pa', lg_hr), lg_hr),
        'log5_hit': _log5_rate(bat_feats.get('bat_babip', lg_hit), pit_feats.get('pit_opp_avg', lg_hit), lg_hit),

        # ── NEW: real-xstat interactions (replace proxies) ──
        'mx_xwoba_real': bat_feats.get('bat_xwoba_real', 0.310)
                       - pit_feats.get('pit_xwoba_against_real', 0.310),
        'mx_xwoba_real_l15': bat_feats.get('bat_xwoba_l15', 0.310)
                           - pit_feats.get('pit_xwoba_against_l15', 0.310),
        'mx_barrel_real': bat_feats.get('bat_barrel_real', 0.06)
                        * pit_feats.get('pit_barrel_against_real', 0.06) / 0.06,
        'mx_hard_hit_real': bat_feats.get('bat_hard_hit_real', 0.35)
                          * pit_feats.get('pit_hard_hit_against_real', 0.35) / 0.35,
        'mx_velo_chase': pit_feats.get('pit_fb_velo', 93.0)
                       * bat_feats.get('bat_chase_rate', 0.28),
        'mx_velo_decline_vs_disc': pit_feats.get('pit_velo_l15_vs_season', 0.0)
                                  * bat_feats.get('bat_chase_rate', 0.28),
        'mx_form_imbalance': bat_feats.get('bat_l15_woba_delta', 0.0)
                           - pit_feats.get('pit_l15_woba_delta', 0.0),
    }


def extract_context_features_v3(home_team: str, is_home: bool) -> dict:
    """V3 game context features: park factors + home field advantage.

    These replace the post-hoc adjustments — the model learns their weight.
    """
    pk = home_team.upper() if home_team else 'MLB'
    return {
        'ctx_park_hr_factor': PARK_HR_FACTORS.get(pk, 1.0),
        'ctx_park_run_factor': _PARK_RUN_FACTORS.get(pk, 1.0),
        'ctx_is_home': 1.0 if is_home else 0.0,
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Build training datasets (Stage A + Stage B)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def load_profiles():
    with open(PROFILES_DIR / 'final_batter_profiles.json') as f:
        bd = json.load(f)
        bd = bd.get('batter_profiles', bd)
    with open(PROFILES_DIR / 'final_pitcher_profiles.json') as f:
        pd_data = json.load(f)
        pd_data = pd_data.get('pitcher_profiles', pd_data)
    log.info(f"Loaded {len(bd)} batter profiles, {len(pd_data)} pitcher profiles")
    return bd, pd_data


# ── Point-in-Time (PIT) profile loading ──────────────────────────────────────

PIT_DIR = DATA_DIR / 'data' / 'pit_profiles'


def _load_pit_profiles() -> Dict[str, Tuple[dict, dict]]:
    """Load all monthly PIT profile snapshots.

    Returns dict: {'YYYY-MM': (batter_profiles, pitcher_profiles), ...}
    sorted chronologically.
    """
    snapshots = {}
    if not PIT_DIR.exists():
        return snapshots

    for snap_dir in sorted(PIT_DIR.iterdir()):
        if not snap_dir.is_dir():
            continue
        bp_file = snap_dir / 'final_batter_profiles.json'
        pp_file = snap_dir / 'final_pitcher_profiles.json'
        if not bp_file.exists() or not pp_file.exists():
            continue

        month_key = snap_dir.name.replace('_', '-')
        with open(bp_file) as f:
            bd = json.load(f)
            bd = bd.get('batter_profiles', bd)
        with open(pp_file) as f:
            pd_data = json.load(f)
            pd_data = pd_data.get('pitcher_profiles', pd_data)
        snapshots[month_key] = (bd, pd_data)

    return snapshots


def _assign_snapshot_month(game_date: str, available_months: List[str]) -> str | None:
    """Find the most recent PIT snapshot that predates this game_date.

    Snapshot for month M contains data strictly before M, so a PA on
    2024-06-15 should use the '2024-06' snapshot (data through May 31).
    """
    if not available_months:
        return None
    pa_month = game_date[:7]  # 'YYYY-MM'
    # Find the latest available month <= pa_month
    best = None
    for m in available_months:
        if m <= pa_month:
            best = m
        else:
            break
    return best


def build_training_data(bd: dict, pd_data: dict,
                        date_start: str = None, date_end: str = None,
                        emb_provider: EmbeddingProvider = None):
    """
    Build feature matrices for both stages.

    Uses per-PA Point-in-Time (PIT) cumulative features computed directly
    from the Statcast data.  Each PA's features only reflect stats
    accumulated BEFORE that PA occurred — no look-ahead bias.

    Complex features (pitch arsenal movement, vulnerability composites) are
    merged from the static end-of-window profiles — these represent stable
    physical properties that don't suffer from look-ahead bias.

    Returns:
        X: DataFrame of all features
        y_a: np.array of Stage A labels (K/BB/HBP/BIP)
        y_b: np.array of Stage B labels (HR/XBH/1B/Out), -1 for non-BIP
        bip_mask: boolean array where True = this sample is a BIP
    """
    from pit_feature_computer import PITFeatureComputer

    log.info("Loading full Statcast data for PIT feature computation...")
    df_full = pd.read_csv(
        DATA_DIR / 'combined_statcast_2024_2025.csv',
        low_memory=False,
    )
    log.info(f"Loaded {len(df_full):,} pitch rows")

    if date_start or date_end:
        before = len(df_full)
        if date_start:
            df_full = df_full[df_full['game_date'] >= date_start]
        if date_end:
            df_full = df_full[df_full['game_date'] <= date_end]
        log.info(f"Date filter [{date_start or '...'} — {date_end or '...'}]: "
                 f"{before:,} → {len(df_full):,} rows")

    # Build PIT cumulative features
    log.info("Building per-PA PIT cumulative features...")
    pit = PITFeatureComputer(df_full,
                             static_batter_profiles=bd,
                             static_pitcher_profiles=pd_data)
    pit.compute()

    # Get PA rows with valid events (only keep columns we need)
    valid_events = set(STAGE_A_MAP.keys())
    pa_df = df_full[df_full['events'].isin(valid_events)][
        ['batter', 'pitcher', 'game_date', 'game_pk', 'at_bat_number',
         'stand', 'p_throws', 'events']].copy()
    pa_df['label_a'] = pa_df['events'].map(STAGE_A_MAP)
    pa_df['label_b'] = pa_df['events'].map(STAGE_B_MAP).fillna(-1).astype(int)
    pa_df = pa_df.sort_values(['game_date', 'game_pk', 'at_bat_number']).reset_index(drop=True)
    log.info(f"Valid PA events: {len(pa_df):,}")

    # Free the full Statcast DataFrame (PIT computer already freed its copy)
    del df_full
    import gc; gc.collect()

    # Build features per PA using PIT profiles
    rows = []
    labels_a = []
    labels_b = []
    skipped = 0

    # Minimum PA threshold for PIT profiles (too few PAs = unreliable)
    MIN_PA_PIT = 15

    # Cache keys track (player_id, game_date) → features
    batter_feat_cache = {}
    pitcher_feat_cache = {}
    arsenal_mx_cache = {}

    n_total = len(pa_df)
    for i, row in enumerate(pa_df.itertuples(index=False)):
        if i > 0 and i % 50000 == 0:
            log.info(f"  Processing PA {i:,}/{n_total:,} "
                     f"({i/n_total*100:.0f}%) — {len(rows):,} built")

        bid = int(row.batter)
        pid = int(row.pitcher)
        gd = str(row.game_date)
        stand = getattr(row, 'stand', 'R') or 'R'
        p_throws = getattr(row, 'p_throws', 'R') or 'R'
        if stand == 'S':
            stand = 'L' if p_throws == 'R' else 'R'

        # Get PIT batter profile
        bkey = (bid, gd, p_throws)
        if bkey not in batter_feat_cache:
            bprof = pit.get_batter_profile(bid, gd, p_throws)
            bpa = bprof.get('season_stats', {}).get('PA', 0)
            if bpa < MIN_PA_PIT:
                # Skip — no static fallback to avoid temporal leakage
                batter_feat_cache[bkey] = None
            else:
                batter_feat_cache[bkey] = extract_batter_features_v2(
                    bprof, p_throws)

        bat_feats = batter_feat_cache[bkey]
        if bat_feats is None:
            skipped += 1
            continue

        # Get PIT pitcher profile
        pkey = (pid, gd, stand)
        if pkey not in pitcher_feat_cache:
            pprof = pit.get_pitcher_profile(pid, gd, stand)
            ppa = pprof.get('season_stats', {}).get('PA', 0)
            if ppa < MIN_PA_PIT:
                # Skip — no static fallback to avoid temporal leakage
                pitcher_feat_cache[pkey] = None
            else:
                pitcher_feat_cache[pkey] = extract_pitcher_features_v2(
                    pprof, stand)

        pit_feats = pitcher_feat_cache[pkey]
        if pit_feats is None:
            skipped += 1
            continue

        # Arsenal matchup uses PIT batter + static pitcher arsenal
        mkey = (bid, pid, gd, p_throws)
        if mkey not in arsenal_mx_cache:
            bprof_mx = pit.get_batter_profile(bid, gd, p_throws)
            # Use static pitcher for arsenal (movement / usage = stable)
            spid = str(pid)
            pprof_mx = pd_data.get(spid, pit.get_pitcher_profile(pid, gd, stand))
            arsenal_mx_cache[mkey] = extract_arsenal_matchup_features(
                bprof_mx, pprof_mx, p_throws)
        mx_feats = arsenal_mx_cache[mkey]

        int_feats = extract_interaction_features_v2(
            bat_feats, pit_feats, stand, p_throws)

        combined = {**bat_feats, **pit_feats, **mx_feats, **int_feats}

        if emb_provider and emb_provider.is_loaded:
            combined.update(emb_provider.get_batter_features(str(bid)))
            combined.update(emb_provider.get_pitcher_features(str(pid)))

        rows.append(combined)
        labels_a.append(row.label_a)
        labels_b.append(row.label_b)

    log.info(f"Built {len(rows):,} samples ({skipped:,} skipped)")

    # Build DataFrame in chunks to avoid 3+ GiB intermediate object array
    log.info("  Converting to DataFrame (chunked)...")
    CHUNK = 50_000
    chunks = []
    while rows:
        batch = rows[:CHUNK]
        del rows[:CHUNK]
        chunks.append(pd.DataFrame(batch))
        del batch
    X = pd.concat(chunks, ignore_index=True).fillna(0.0)
    del chunks
    import gc; gc.collect()

    y_a = np.array(labels_a, dtype=np.int32)
    y_b = np.array(labels_b, dtype=np.int32)
    bip_mask = (y_a == 3)  # BIP samples

    log.info(f"Features: {X.shape[1]}")
    log.info(f"Stage A classes: {dict(zip(STAGE_A_NAMES, np.bincount(y_a, minlength=4)))}")
    log.info(f"Stage B classes (BIP only): {dict(zip(STAGE_B_NAMES, np.bincount(y_b[bip_mask], minlength=4)))}")

    return X, y_a, y_b, bip_mask


def _extract_season_samples_v3(csv_path, bd, pd_data, date_start=None, date_end=None):
    """Extract V3 training samples from a single season CSV.

    Loads one season into memory, computes PIT features, extracts samples,
    then frees everything. This keeps peak memory at ~1 season of data.
    Returns (rows: list[dict], labels: list[int], n_skipped: int).
    """
    from pit_feature_computer import PITFeatureComputer
    import gc

    log.info(f"[V3] Loading {csv_path.name}...")
    df_full = pd.read_csv(csv_path, low_memory=False)
    log.info(f"[V3]   {len(df_full):,} pitch rows")

    if date_start or date_end:
        before = len(df_full)
        if date_start:
            df_full = df_full[df_full['game_date'] >= date_start]
        if date_end:
            df_full = df_full[df_full['game_date'] <= date_end]
        if len(df_full) < before:
            log.info(f"[V3]   Date filter: {before:,} -> {len(df_full):,} rows")

    if len(df_full) == 0:
        return [], [], 0

    log.info(f"[V3]   Computing PIT cumulative features...")
    pit = PITFeatureComputer(df_full,
                             static_batter_profiles=bd,
                             static_pitcher_profiles=pd_data)
    pit.compute()

    valid_events = set(V3_LABEL_MAP.keys())
    keep_cols = ['batter', 'pitcher', 'game_date', 'game_pk', 'at_bat_number',
                 'stand', 'p_throws', 'events', 'home_team', 'inning_topbot']
    pa_df = df_full[df_full['events'].isin(valid_events)][keep_cols].copy()
    pa_df['label'] = pa_df['events'].map(V3_LABEL_MAP)
    pa_df = pa_df.sort_values(['game_date', 'game_pk', 'at_bat_number']).reset_index(drop=True)
    log.info(f"[V3]   Valid PA events: {len(pa_df):,}")

    del df_full
    gc.collect()

    rows = []
    labels = []
    skipped = 0
    MIN_PA_PIT = 15

    batter_feat_cache = {}
    pitcher_feat_cache = {}
    arsenal_mx_cache = {}

    n_total = len(pa_df)
    for i, row in enumerate(pa_df.itertuples(index=False)):
        if i > 0 and i % 50000 == 0:
            log.info(f"    [V3] PA {i:,}/{n_total:,} ({i/n_total*100:.0f}%) — {len(rows):,} built")

        bid = int(row.batter)
        pid = int(row.pitcher)
        gd = str(row.game_date)
        stand = getattr(row, 'stand', 'R') or 'R'
        p_throws = getattr(row, 'p_throws', 'R') or 'R'
        home_team = getattr(row, 'home_team', '') or ''
        inning_topbot = getattr(row, 'inning_topbot', 'Top') or 'Top'
        if stand == 'S':
            stand = 'L' if p_throws == 'R' else 'R'

        batter_is_home = (inning_topbot == 'Bot')

        bkey = (bid, gd, p_throws)
        if bkey not in batter_feat_cache:
            bprof = pit.get_batter_profile(bid, gd, p_throws)
            bpa = bprof.get('season_stats', {}).get('PA', 0)
            if bpa < MIN_PA_PIT:
                bat_fallback = extract_batter_features_v3({}, p_throws)
                bat_fallback['bat_low_pa_flag'] = 1.0
                batter_feat_cache[bkey] = bat_fallback
            else:
                bat_real = extract_batter_features_v3(bprof, p_throws)
                bat_real['bat_low_pa_flag'] = 0.0
                batter_feat_cache[bkey] = bat_real
        bat_feats = batter_feat_cache[bkey]

        pkey = (pid, gd, stand)
        if pkey not in pitcher_feat_cache:
            pprof = pit.get_pitcher_profile(pid, gd, stand)
            ppa = pprof.get('season_stats', {}).get('PA', 0)
            if ppa < MIN_PA_PIT:
                pit_fallback = extract_pitcher_features_v3({}, stand)
                pit_fallback['pit_low_pa_flag'] = 1.0
                pitcher_feat_cache[pkey] = pit_fallback
            else:
                pit_real = extract_pitcher_features_v3(pprof, stand)
                pit_real['pit_low_pa_flag'] = 0.0
                pitcher_feat_cache[pkey] = pit_real
        pit_feats = pitcher_feat_cache[pkey]

        mkey = (bid, pid, gd, p_throws)
        if mkey not in arsenal_mx_cache:
            bprof_mx = pit.get_batter_profile(bid, gd, p_throws)
            spid = str(pid)
            pprof_mx = pd_data.get(spid, pit.get_pitcher_profile(pid, gd, stand))
            arsenal_mx_cache[mkey] = extract_arsenal_matchup_features_v3(
                bprof_mx, pprof_mx, p_throws)
        mx_feats = arsenal_mx_cache[mkey]

        int_feats = extract_interaction_features_v3(bat_feats, pit_feats, stand, p_throws)
        ctx_feats = extract_context_features_v3(home_team, batter_is_home)

        combined = {**bat_feats, **pit_feats, **mx_feats, **int_feats, **ctx_feats}
        rows.append(combined)
        labels.append(row.label)

    log.info(f"[V3]   Built {len(rows):,} samples ({skipped:,} skipped)")

    del pit, pa_df, batter_feat_cache, pitcher_feat_cache, arsenal_mx_cache
    gc.collect()

    return rows, labels, skipped


def build_training_data_v3(bd: dict, pd_data: dict,
                           date_start: str = None, date_end: str = None):
    """
    V3 lean feature set: ~106 features with park/HFA baked in.

    Processes each season CSV independently to keep peak memory low.
    """
    import gc

    # Discover all season CSVs
    season_csvs = sorted(DATA_DIR.glob('fetched_statcast_20*.csv'))
    if not season_csvs:
        # Fallback to combined CSV
        combined = DATA_DIR / 'combined_statcast_2024_2025.csv'
        if combined.exists():
            season_csvs = [combined]
        else:
            raise FileNotFoundError("No Statcast CSV files found")

    log.info(f"[V3] Found {len(season_csvs)} season CSV(s): "
             f"{', '.join(p.name for p in season_csvs)}")

    all_rows = []
    all_labels = []
    total_skipped = 0

    for csv_path in season_csvs:
        rows, labels, skipped = _extract_season_samples_v3(
            csv_path, bd, pd_data, date_start, date_end)
        all_rows.extend(rows)
        all_labels.extend(labels)
        total_skipped += skipped
        gc.collect()

    log.info(f"[V3] Total: {len(all_rows):,} samples across {len(season_csvs)} seasons "
             f"({total_skipped:,} skipped)")

    log.info("  [V3] Converting to DataFrame (chunked)...")
    CHUNK = 50_000
    chunks = []
    while all_rows:
        batch = all_rows[:CHUNK]
        del all_rows[:CHUNK]
        chunks.append(pd.DataFrame(batch))
        del batch
    X = pd.concat(chunks, ignore_index=True).fillna(0.0)
    del chunks
    gc.collect()

    y = np.array(all_labels, dtype=np.int32)

    log.info(f"[V3] Features: {X.shape[1]}")
    log.info(f"[V3] 7-class distribution: {dict(zip(V3_LABEL_NAMES, np.bincount(y, minlength=7)))}")

    return X, y


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Train two-stage model
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _train_lgb(X_train, y_train, X_val, y_val, n_classes, stage_name,
               class_names, params_override=None):
    """Train a single LightGBM model with proper hyperparameters."""

    dtrain = lgb.Dataset(X_train, label=y_train)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

    params = {
        'objective': 'multiclass',
        'num_class': n_classes,
        'metric': 'multi_logloss',
        'learning_rate': 0.01,       # Slower learning for better generalization
        'num_leaves': 31,            # Conservative tree complexity
        'max_depth': 6,              # Prevent deep overfitting paths
        'min_child_samples': 100,    # Require more evidence per leaf
        'feature_fraction': 0.5,     # Aggressive column subsampling
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'lambda_l1': 5.0,            # Strong L1 for implicit feature selection
        'lambda_l2': 10.0,           # Strong L2 to prevent extreme weights
        'min_gain_to_split': 0.5,    # Require meaningful gain for splits
        'verbose': -1,
        'seed': 42,
        # No is_unbalance — learn natural class rates for calibrated probabilities
    }
    if params_override:
        params.update(params_override)

    callbacks = [
        lgb.early_stopping(50),      # Tighter early stopping to prevent overfit
        lgb.log_evaluation(50),
    ]

    model = lgb.train(
        params, dtrain,
        num_boost_round=3000,        # Sufficient with slow LR
        valid_sets=[dval],
        valid_names=['val'],
        callbacks=callbacks,
    )

    # Evaluate
    val_probs = model.predict(X_val)
    val_pred = val_probs.argmax(axis=1)
    ll = log_loss(y_val, val_probs, labels=list(range(n_classes)))

    log.info(f"\n{'='*60}")
    log.info(f"  {stage_name} Results")
    log.info(f"{'='*60}")
    log.info(f"  Best iteration: {model.best_iteration}")
    log.info(f"  Validation log-loss: {ll:.4f}")
    log.info(f"\n{classification_report(y_val, val_pred, target_names=class_names, digits=3)}")

    # Feature importance
    imp = model.feature_importance(importance_type='gain')
    feat_names = X_train.columns
    top_feats = sorted(zip(feat_names, imp), key=lambda x: -x[1])[:25]
    log.info(f"Top 25 features by gain ({stage_name}):")
    for name, gain in top_feats:
        log.info(f"  {name:<35s} {gain:>10.1f}")

    # Calibration check
    all_probs = model.predict(pd.concat([X_train, X_val]))
    mean_probs = all_probs.mean(axis=0)
    all_y = np.concatenate([y_train, y_val])
    actual_rates = np.bincount(all_y, minlength=n_classes) / len(all_y)
    log.info(f"\n{'Class':<15s} {'Predicted':>10s} {'Actual':>10s} {'Ratio':>8s}")
    for i, name in enumerate(class_names):
        ratio = mean_probs[i] / actual_rates[i] if actual_rates[i] > 0 else 0
        log.info(f"  {name:<15s} {mean_probs[i]:10.4f} {actual_rates[i]:10.4f} {ratio:8.3f}")

    # Prediction spread
    log.info(f"\n{'Class':<15s} {'p5':>8s} {'p25':>8s} {'p50':>8s} {'p75':>8s} {'p95':>8s}")
    for i, name in enumerate(class_names):
        p5, p25, p50, p75, p95 = np.percentile(all_probs[:, i], [5, 25, 50, 75, 95])
        log.info(f"  {name:<15s} {p5:8.4f} {p25:8.4f} {p50:8.4f} {p75:8.4f} {p95:8.4f}")

    return model, feat_names.tolist(), val_probs


def _calibrate_probs(val_probs: np.ndarray, y_val: np.ndarray,
                     n_classes: int, class_names: list) -> list:
    """
    Train isotonic regression calibrators per class.
    Returns list of IsotonicRegression objects.
    """
    calibrators = []
    for i in range(n_classes):
        binary_y = (y_val == i).astype(float)
        ir = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds='clip')
        ir.fit(val_probs[:, i], binary_y)
        calibrators.append(ir)
        # Report calibration improvement
        raw_mean = val_probs[:, i].mean()
        actual_mean = binary_y.mean()
        cal_mean = ir.predict(val_probs[:, i]).mean()
        log.info(f"  Calibrator {class_names[i]}: raw={raw_mean:.4f} → cal={cal_mean:.4f} (actual={actual_mean:.4f})")
    return calibrators


def train_two_stage(X, y_a, y_b, bip_mask):
    """Train Stage A and Stage B models with calibration."""

    # 3-way split: train 70%, val 15%, calibration 15%
    # val = early stopping, cal = isotonic calibrator fitting (avoids leakage)
    indices = np.arange(len(X))
    idx_trainval, idx_cal = train_test_split(
        indices, test_size=0.15, random_state=42, stratify=y_a,
    )
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.176, random_state=42,
        stratify=y_a[idx_trainval],
    )  # 0.176 of 85% ≈ 15%

    X_train, X_val = X.iloc[idx_train], X.iloc[idx_val]
    X_cal = X.iloc[idx_cal]
    ya_train, ya_val = y_a[idx_train], y_a[idx_val]
    ya_cal = y_a[idx_cal]
    yb_train, yb_val = y_b[idx_train], y_b[idx_val]
    yb_cal = y_b[idx_cal]
    bip_train = bip_mask[idx_train]
    bip_val = bip_mask[idx_val]
    bip_cal = bip_mask[idx_cal]

    log.info(f"Train: {len(X_train):,}  Val: {len(X_val):,}  Cal: {len(X_cal):,}")
    log.info(f"Features: {X_train.shape[1]}")

    # ── Stage A: K / BB / HBP / BIP ──
    log.info("\n" + "="*60)
    log.info("  TRAINING STAGE A: K / BB / HBP / BIP")
    log.info("="*60)

    model_a, feat_names, val_probs_a = _train_lgb(
        X_train, ya_train, X_val, ya_val,
        n_classes=4, stage_name="Stage A", class_names=STAGE_A_NAMES,
    )

    log.info("\nCalibrating Stage A on held-out calibration fold...")
    cal_probs_a = model_a.predict(X_cal)
    cal_a = _calibrate_probs(cal_probs_a, ya_cal, 4, STAGE_A_NAMES)

    # ── Stage B: HR / XBH / 1B / Out (BIP only) ──
    log.info("\n" + "="*60)
    log.info("  TRAINING STAGE B: HR / XBH / 1B / Out (BIP only)")
    log.info("="*60)

    X_train_b = X_train[bip_train]
    yb_train_b = yb_train[bip_train]
    X_val_b = X_val[bip_val]
    yb_val_b = yb_val[bip_val]

    log.info(f"BIP samples — Train: {len(X_train_b):,}  Val: {len(X_val_b):,}")

    model_b, _, val_probs_b = _train_lgb(
        X_train_b, yb_train_b, X_val_b, yb_val_b,
        n_classes=4, stage_name="Stage B", class_names=STAGE_B_NAMES,
    )

    log.info("\nCalibrating Stage B on held-out calibration fold...")
    X_cal_b = X_cal[bip_cal]
    yb_cal_b = yb_cal[bip_cal]
    cal_probs_b = model_b.predict(X_cal_b)
    cal_b = _calibrate_probs(cal_probs_b, yb_cal_b, 4, STAGE_B_NAMES)

    # ── Combined evaluation ──
    log.info("\n" + "="*60)
    log.info("  COMBINED TWO-STAGE EVALUATION")
    log.info("="*60)

    # Reconstruct 8-class probs from the cascade
    probs_a_cal = _apply_calibrators(val_probs_a, cal_a)
    probs_b_raw = model_b.predict(X_val)
    probs_b_cal = _apply_calibrators(probs_b_raw, cal_b)

    # 8-class: [K, BB, HBP, HR, triple(from XBH), double(from XBH), single, field_out]
    # XBH splits into triple (~6%) and double (~94%) based on league ratio
    TRIPLE_XBH_RATIO = 0.06  # ~4% of XBH are triples

    combined_8 = np.zeros((len(X_val), 8))
    combined_8[:, 0] = probs_a_cal[:, 0]  # K
    combined_8[:, 1] = probs_a_cal[:, 1]  # BB
    combined_8[:, 2] = probs_a_cal[:, 2]  # HBP
    bip_prob = probs_a_cal[:, 3]
    combined_8[:, 3] = bip_prob * probs_b_cal[:, 0]  # HR
    combined_8[:, 4] = bip_prob * probs_b_cal[:, 1] * TRIPLE_XBH_RATIO  # Triple
    combined_8[:, 5] = bip_prob * probs_b_cal[:, 1] * (1 - TRIPLE_XBH_RATIO)  # Double
    combined_8[:, 6] = bip_prob * probs_b_cal[:, 2]  # Single
    combined_8[:, 7] = bip_prob * probs_b_cal[:, 3]  # Field out

    # Normalize
    row_sums = combined_8.sum(axis=1, keepdims=True)
    combined_8 = combined_8 / row_sums

    # Map val labels to 8-class
    y_8_val = np.array([
        OUTCOME_MAP_8.get(pa_df_row, 7)
        for pa_df_row in ['?']  # placeholder
    ])
    # Actually need original events... use ya_val + yb_val to reconstruct
    y_8_val = np.zeros(len(ya_val), dtype=int)
    for i in range(len(ya_val)):
        if ya_val[i] == 0:
            y_8_val[i] = 0  # K
        elif ya_val[i] == 1:
            y_8_val[i] = 1  # BB
        elif ya_val[i] == 2:
            y_8_val[i] = 2  # HBP
        else:  # BIP
            if yb_val[i] == 0:
                y_8_val[i] = 3  # HR
            elif yb_val[i] == 1:
                # XBH - can't distinguish triple vs double here, use field_out-adjacent class
                y_8_val[i] = 5  # double (most common XBH)
            elif yb_val[i] == 2:
                y_8_val[i] = 6  # single
            else:
                y_8_val[i] = 7  # field_out

    ll_8 = log_loss(y_8_val, combined_8, labels=list(range(8)))
    pred_8 = combined_8.argmax(axis=1)
    log.info(f"Combined 8-class log-loss: {ll_8:.4f}")
    log.info(classification_report(y_8_val, pred_8, labels=list(range(8)),
                                  target_names=CLASS_NAMES_8, digits=3, zero_division=0))

    # Calibration comparison
    log.info("\n=== Final 8-class calibration ===")
    mean_probs = combined_8.mean(axis=0)
    actual_rates = np.bincount(y_8_val, minlength=8) / len(y_8_val)
    log.info(f"{'Class':<15s} {'Predicted':>10s} {'Actual':>10s} {'Ratio':>8s}")
    for i, name in enumerate(CLASS_NAMES_8):
        ratio = mean_probs[i] / actual_rates[i] if actual_rates[i] > 0 else 0
        log.info(f"  {name:<15s} {mean_probs[i]:10.4f} {actual_rates[i]:10.4f} {ratio:8.3f}")

    # Prediction spread
    log.info(f"\n{'Class':<15s} {'p5':>8s} {'p25':>8s} {'p50':>8s} {'p75':>8s} {'p95':>8s}")
    for i, name in enumerate(CLASS_NAMES_8):
        p5, p25, p50, p75, p95 = np.percentile(combined_8[:, i], [5, 25, 50, 75, 95])
        log.info(f"  {name:<15s} {p5:8.4f} {p25:8.4f} {p50:8.4f} {p75:8.4f} {p95:8.4f}")

    return model_a, model_b, cal_a, cal_b, feat_names


def train_v3_single(X, y):
    """Train single 7-class multinomial model (V3 — no cascade)."""

    n_classes = 7

    # 3-way split: train 70%, val 15%, calibration 15%
    indices = np.arange(len(X))
    idx_trainval, idx_cal = train_test_split(
        indices, test_size=0.15, random_state=42, stratify=y,
    )
    y_trainval = y[idx_trainval]
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.176, random_state=42, stratify=y_trainval,
    )  # 0.176 of 85% ≈ 15% overall

    X_train, y_train = X.iloc[idx_train], y[idx_train]
    X_val, y_val = X.iloc[idx_val], y[idx_val]
    X_cal, y_cal = X.iloc[idx_cal], y[idx_cal]

    log.info(f"\n  Split: train={len(X_train):,}  val={len(X_val):,}  cal={len(X_cal):,}")

    # Train single 7-class model
    model, feat_names, val_probs = _train_lgb(
        X_train, y_train, X_val, y_val,
        n_classes=n_classes, stage_name='V3 Single 7-class',
        class_names=V3_LABEL_NAMES,
    )

    # Calibrate on held-out calibration fold
    log.info("\n=== Isotonic calibration (7-class, held-out cal fold) ===")
    cal_probs_raw = model.predict(X_cal)
    calibrators = _calibrate_probs(cal_probs_raw, y_cal, n_classes, V3_LABEL_NAMES)

    # Evaluate calibrated predictions on cal fold
    cal_probs = _apply_calibrators(cal_probs_raw, calibrators)
    ll_cal = log_loss(y_cal, cal_probs, labels=list(range(n_classes)))
    pred_cal = cal_probs.argmax(axis=1)
    log.info(f"\n=== Calibrated 7-class evaluation (cal fold) ===")
    log.info(f"  Calibrated log-loss: {ll_cal:.4f}")
    log.info(classification_report(y_cal, pred_cal, target_names=V3_LABEL_NAMES,
                                   digits=3, zero_division=0))

    # Calibration check
    log.info("\n=== Final 7-class calibration ===")
    mean_probs = cal_probs.mean(axis=0)
    actual_rates = np.bincount(y_cal, minlength=n_classes) / len(y_cal)
    log.info(f"{'Class':<15s} {'Predicted':>10s} {'Actual':>10s} {'Ratio':>8s}")
    for i, name in enumerate(V3_LABEL_NAMES):
        ratio = mean_probs[i] / actual_rates[i] if actual_rates[i] > 0 else 0
        log.info(f"  {name:<15s} {mean_probs[i]:10.4f} {actual_rates[i]:10.4f} {ratio:8.3f}")

    # Prediction spread
    log.info(f"\n{'Class':<15s} {'p5':>8s} {'p25':>8s} {'p50':>8s} {'p75':>8s} {'p95':>8s}")
    for i, name in enumerate(V3_LABEL_NAMES):
        p5, p25, p50, p75, p95 = np.percentile(cal_probs[:, i], [5, 25, 50, 75, 95])
        log.info(f"  {name:<15s} {p5:8.4f} {p25:8.4f} {p50:8.4f} {p75:8.4f} {p95:8.4f}")

    return model, calibrators, feat_names


def _apply_calibrators(probs: np.ndarray, calibrators: list) -> np.ndarray:
    """Apply isotonic calibrators and re-normalize."""
    cal_probs = np.column_stack([
        calibrators[i].predict(probs[:, i]) for i in range(probs.shape[1])
    ])
    # Re-normalize rows
    row_sums = cal_probs.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)
    return cal_probs / row_sums


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Save / Load
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def save_models(model_a, model_b, cal_a, cal_b, feat_names, version=2):
    """Save both models, calibrators, and metadata (V2 two-stage)."""
    import pickle

    prefix = f'matchup_v{version}'
    model_a.save_model(str(DATA_DIR / f'{prefix}_stage_a.txt'))
    model_b.save_model(str(DATA_DIR / f'{prefix}_stage_b.txt'))

    cal_path = DATA_DIR / f'{prefix}_calibrators.pkl'
    with open(cal_path, 'wb') as f:
        pickle.dump({'stage_a': cal_a, 'stage_b': cal_b}, f)

    meta = {
        'version': version,
        'feature_names': feat_names,
        'stage_a_classes': STAGE_A_NAMES,
        'stage_b_classes': STAGE_B_NAMES,
        'class_names_8': CLASS_NAMES_8,
        'n_features': len(feat_names),
        'trained': time.strftime('%Y-%m-%d %H:%M'),
    }
    with open(DATA_DIR / f'{prefix}_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)

    log.info(f"\nSaved: {prefix}_stage_a.txt, {prefix}_stage_b.txt, "
             f"{prefix}_calibrators.pkl, {prefix}_meta.json")


def save_v3_model(model, calibrators, feat_names):
    """Save single V3 7-class model, calibrators, and metadata."""
    import pickle

    prefix = 'matchup_v3'
    model.save_model(str(DATA_DIR / f'{prefix}_model.txt'))

    cal_path = DATA_DIR / f'{prefix}_calibrators.pkl'
    with open(cal_path, 'wb') as f:
        pickle.dump({'calibrators': calibrators}, f)

    meta = {
        'version': 3,
        'architecture': 'single_7class',
        'feature_names': feat_names,
        'class_names': V3_LABEL_NAMES,
        'n_classes': 7,
        'n_features': len(feat_names),
        'trained': time.strftime('%Y-%m-%d %H:%M'),
    }
    with open(DATA_DIR / f'{prefix}_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)

    log.info(f"\nSaved: {prefix}_model.txt, {prefix}_calibrators.pkl, {prefix}_meta.json")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Main
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == '__main__':
    import sys
    use_v3 = '--v3' in sys.argv

    # Optional --whitelist <path> to JSON list of feature names. When set,
    # the V3 training matrix is filtered to that exact column set (in order).
    # Missing features are added as zeros so a saved baseline whitelist still
    # works after extractor changes. Used for feature pruning experiments.
    _whitelist_features = None
    if '--whitelist' in sys.argv:
        _wi = sys.argv.index('--whitelist')
        _wpath = sys.argv[_wi + 1]
        with open(_wpath) as _wf:
            _whitelist_features = json.load(_wf)
        log.info(f"Feature whitelist: {_wpath} ({len(_whitelist_features)} features)")

    t0 = time.time()

    # Read training date range from pipeline config
    _cfg_path = DATA_DIR / 'pipeline_config.json'
    _date_start, _date_end = None, None
    if _cfg_path.exists():
        with open(_cfg_path) as _f:
            _cfg = json.load(_f).get('training', {})
            _date_start = _cfg.get('start')
            _date_end = _cfg.get('end')
            if _date_start:
                log.info(f"Config: training date range [{_date_start} — {_date_end or '...'}]")

    # Load static profiles
    bd, pd_data = load_profiles()

    if use_v3:
        log.info("=" * 60)
        log.info("  V3 LEAN MODEL — 7-class single multinomial, no cascade")
        log.info("=" * 60)
        X, y = build_training_data_v3(
            bd, pd_data, date_start=_date_start, date_end=_date_end)

        if _whitelist_features is not None:
            # Add any missing whitelist columns as zeros, then select in order.
            missing = [f for f in _whitelist_features if f not in X.columns]
            for f in missing:
                X[f] = 0.0
            extra = [c for c in X.columns if c not in _whitelist_features]
            X = X[_whitelist_features]
            log.info(f"Whitelist applied: kept {X.shape[1]} cols, "
                     f"dropped {len(extra)} extras, filled {len(missing)} missing")

        log.info(f"\nDataset built in {time.time() - t0:.1f}s")
        log.info(f"Shape: {X.shape}")

        t1 = time.time()
        model, calibrators, feat_names = train_v3_single(X, y)
        log.info(f"\nTraining completed in {time.time() - t1:.1f}s")

        save_v3_model(model, calibrators, feat_names)
    else:
        # V2 path (legacy)
        _emb = EmbeddingProvider()
        if _emb.load():
            log.info(f"Embedding features enabled (+{_emb.total_dim()} features)")
        else:
            log.info("No embeddings found — training without embedding features")
            _emb = None
        X, y_a, y_b, bip_mask = build_training_data(
            bd, pd_data, date_start=_date_start, date_end=_date_end,
            emb_provider=_emb)

        log.info(f"\nDataset built in {time.time() - t0:.1f}s")
        log.info(f"Shape: {X.shape}")

        t1 = time.time()
        model_a, model_b, cal_a, cal_b, feat_names = train_two_stage(X, y_a, y_b, bip_mask)
        log.info(f"\nTraining completed in {time.time() - t1:.1f}s")

        save_models(model_a, model_b, cal_a, cal_b, feat_names, version=2)

    log.info(f"\nTotal time: {time.time() - t0:.1f}s")
