"""
PA-Outcome Simulation Pipeline
================================
Replaces the pitch-by-pitch ML pipeline with a direct plate-appearance outcome
approach.  For each batter–pitcher matchup we compute a probability distribution
over {K, BB, HBP, 1B, 2B, 3B, HR, field_out} using:

  1. Batter true-talent rates  (from season stats, regressed to league mean)
  2. Pitcher true-talent rates  (from season stats, regressed to league mean)
  3. Log5 matchup adjustment    (odds-ratio combining batter + pitcher + league)
  4. Platoon adjustment         (L/R splits when available)

The game simulator still calls the 4-method pipeline interface
(predict_pitch_characteristics → predict_plate_discipline →
 predict_batted_ball_physics → predict_final_outcome), but this pipeline
drives the count artificially: on each "pitch" it either advances the count
toward the predetermined outcome or produces a foul ball.

Speed: ~0.001 s per simulated game (vs ~50 s for full ML pipeline).
"""

from __future__ import annotations
import json, math, logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import lightgbm as lgb

from embedding_features import EmbeddingProvider

# ── Imports from existing codebase ───────────────────────────────────────────
from comprehensive_generative_pipeline import (
    GameContext,
    ComprehensivePitchPrediction,
    PlateDisciplinePrediction,
    ComprehensivePhysicsPrediction,
    ComprehensiveFinalOutcome,
)
from train_matchup_model import (
    extract_batter_features,
    extract_pitcher_features,
    extract_interaction_features,
    CLASS_NAMES,
)
from train_matchup_model_v2 import (
    extract_batter_features_v2,
    extract_pitcher_features_v2,
    extract_arsenal_matchup_features,
    extract_interaction_features_v2,
    extract_batter_features_v3,
    extract_pitcher_features_v3,
    extract_arsenal_matchup_features_v3,
    extract_interaction_features_v3,
    extract_context_features_v3,
    CLASS_NAMES_8 as V2_CLASS_NAMES,
    STAGE_A_NAMES,
    STAGE_B_NAMES,
    V3_LABEL_NAMES,
)
from constants import PARK_HR_FACTORS

logger = logging.getLogger(__name__)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  League-average constants (2024 MLB)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  League-average constants (2025 MLB environment)
#  Calibrated to match 2025's lower-offence run environment (~3.8 R/TG).
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LG_PA    = 1.0          # per-PA basis
LG_K     = 0.224        # K per PA
LG_BB    = 0.071        # BB per PA
LG_HBP   = 0.012        # HBP per PA
LG_HR    = 0.032        # HR per PA
LG_3B    = 0.004        # 3B per PA
LG_2B    = 0.040        # 2B per PA
LG_1B    = 0.126        # 1B per PA
LG_BIP   = 1.0 - LG_K - LG_BB - LG_HBP   # ~0.690
LG_AVG   = 0.234
LG_SLG   = 0.378
LG_BABIP = 0.286
LG_ISO   = LG_SLG - LG_AVG  # ~0.144

# ── Matchup probability guardrails ──────────────────────────────────────────
# The V2 model can produce extreme probabilities for rare feature combos.
# These clamps keep outcomes within physically plausible MLB ranges.
# Stage A (K / BB / HBP / BIP):
MIN_K_RATE   = 0.08    # No batter has <8% K rate (Luis Arraez ~10%)
MAX_BB_RATE  = 0.22    # No batter walks >22% of PAs
MAX_HBP_RATE = 0.04    # Cap HBP at 4%
# Stage B (HR / XBH / 1B / Out, conditional on BIP):
MIN_BIP_OUT  = 0.48    # Max BABIP ~.520 (real MLB avg is .300)
MAX_BIP_1B   = 0.48    # No batter singles on >48% of BIP
MAX_BIP_HR   = 0.15    # Even elite power: <15% HR on BIP
# Final safety net: minimum total out rate after all adjustments
MIN_OUT_RATE = 0.55    # Max OBP .450 — still very generous

# Regression sample sizes (PA) — how quickly we trust player data vs league avg
# Stat-specific: based on empirical stabilization rates (PA to 50% reliability)
# K% stabilizes fastest (~60 PA), BABIP/hits slowest (~500+ PA)
REG_PA_BATTER  = {'k': 60, 'bb': 120, 'hr': 170, 'hit': 350}
REG_PA_PITCHER = {'k': 120, 'bb': 170, 'hr': 250, 'hit': 400}

# HR calibration: simulated HR/TG was ~1.20 vs ~1.46 actual (~18% gap)
# This multiplier closes the gap by boosting all HR probabilities
HR_CALIBRATION_MULT = 1.18

# Park adjustment strengths (1.0 = full park factor effect)
PARK_HR_STRENGTH = 0.80
PARK_HIT_STRENGTH = 0.70

# Home-field advantage: MLB empirical HFA ~53.5%
# Applied as a small boost to home-team hit/HR rates and nerf to away
# Reduced for V2: model features partially capture home/away context
HFA_HIT_BOOST = 0.008    # +0.8% to home-team hit probabilities
HFA_HR_BOOST  = 0.010    # +1.0% to home-team HR probability

# Team abbreviation mapping (slate → park factors)
TEAM_ABBR_MAP = {
    'ATH': 'OAK', 'AZ': 'ARI', 'WSH': 'WSN',
    'ARI': 'ARI', 'OAK': 'OAK', 'WSN': 'WSN',
}

# Park run-environment factors (overall, not just HR)
# Derived from multi-year park factor data; 1.0 = neutral
PARK_RUN_FACTORS = {
    'ARI': 1.04, 'ATL': 1.02, 'BAL': 1.05, 'BOS': 1.06, 'CHC': 1.02,
    'CWS': 1.04, 'CIN': 1.10, 'CLE': 0.97, 'COL': 1.18, 'DET': 0.97,
    'HOU': 1.00, 'KC': 0.97, 'LAA': 0.98, 'LAD': 0.96, 'MIA': 0.92,
    'MIL': 1.04, 'MIN': 1.02, 'NYM': 0.96, 'NYY': 1.05, 'OAK': 0.92,
    'PHI': 1.06, 'PIT': 0.92, 'SD': 0.93, 'SEA': 0.95, 'SF': 0.92,
    'STL': 0.98, 'TB': 0.96, 'TEX': 1.08, 'TOR': 1.01, 'WSN': 0.97,
    'MLB': 1.00,
}

# Average pitches per PA by outcome type (for realistic pitch count tracking)

# Cold-start: league-average outcome distribution for players with no profile
# Used instead of passing all-zero features to the ML model, which produces
# unreliable predictions (e.g., .322 single rate, .086 K%)
LEAGUE_AVG_PROBS = {
    'strikeout': LG_K,     # 0.224
    'walk':      LG_BB,    # 0.071
    'hbp':       LG_HBP,   # 0.012
    'home_run':  LG_HR,    # 0.032
    'triple':    LG_3B,    # 0.004
    'double':    LG_2B,    # 0.040
    'single':    LG_1B,    # 0.126
    'field_out': 1.0 - LG_K - LG_BB - LG_HBP - LG_HR - LG_3B - LG_2B - LG_1B,  # ~0.491
}

# Synthetic league-average profiles for V3 cold-start.
# Instead of bypassing the ML model, feed these so the KNOWN player's
# features still differentiate (e.g., rookie vs Burnes ≠ rookie vs #5 SP).
_COLD_START_BATTER_PROFILE = {
    'bats': 'R',
    'season_stats': {
        'PA': 200, 'K_pct': 0.224, 'BB_pct': 0.083, 'wOBA': 0.310,
        'ISO': 0.157, 'BABIP': 0.296, 'HR': 6, '2B': 9, '1B': 29,
    },
    'splits': {},
    'swing_metrics': {},
    'strike_zone': {},
    'recent_performance': {},
    'vs_pitch_type': {},
    'count_bin_performance': {},
}

_COLD_START_PITCHER_PROFILE = {
    'throws': 'R',
    'season_stats': {
        'PA': 200, 'K_pct': 0.224, 'BB_pct': 0.083,
        'opp_wOBA': 0.310, 'wOBA': 0.310, 'ISO': 0.157,
        'opp_SLG': 0.400, 'opp_AVG': 0.243,
        'WHIP': 1.30, 'FIP': 4.00,
    },
    'splits': {},
    'pitch_arsenal': {'FF': {'usage_rate': 0.55, 'avg_velocity': 93.0,
                             'whiff_rate': 0.18, 'movement_stuff_score': 0.0},
                      'SL': {'usage_rate': 0.25, 'avg_velocity': 84.0,
                             'whiff_rate': 0.28, 'movement_stuff_score': 0.0},
                      'CH': {'usage_rate': 0.15, 'avg_velocity': 85.0,
                             'whiff_rate': 0.22, 'movement_stuff_score': 0.0}},
    'fatigue_patterns': {},
    'strike_zone': {},
    'recent_performance': {},
    'count_bin_performance': {},
}
AVG_PITCHES = {
    'strikeout': 5.3,
    'walk': 5.8,
    'hbp': 1.8,
    'home_run': 3.2,
    'triple': 3.2,
    'double': 3.4,
    'single': 3.3,
    'field_out': 3.5,
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Helper: regress a rate toward the league mean
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def _regress(observed: float, league: float, pa: int, reg_pa: int) -> float:
    """Bayes-style shrinkage: weight observed rate by sample size."""
    weight = pa / (pa + reg_pa)
    return weight * observed + (1.0 - weight) * league


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Helper: Log5 odds-ratio matchup
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def _log5(batter_rate: float, pitcher_rate: float, league_rate: float) -> float:
    """
    Bill James' Log5 formula.
    Given batter's true-talent rate *for* an event, pitcher's true-talent rate
    *allowing* that event, and the league average, returns the matchup-adjusted
    probability.
    """
    # Clamp to avoid division by zero / log(0)
    b = np.clip(batter_rate, 0.001, 0.999)
    p = np.clip(pitcher_rate, 0.001, 0.999)
    lg = np.clip(league_rate, 0.001, 0.999)
    num = b * p / lg
    den = num + (1 - b) * (1 - p) / (1 - lg)
    return num / den


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Regression-toward-expected adjustments
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# These pull observed rates toward "expected" metrics (xERA, xwOBA, xBA, LOB%,
# BABIP) to correct for luck.  Strength is capped so that one fluky month
# can't invert a projection — max ~7 % swing on any single rate.

_REGRESSION_STRENGTH = 0.40   # how much of the gap to close (0 → ignore, 1 → full)

# ── Recent-form adjustment constants ────────────────────────────────────────
# How much recent momentum shifts the projection away from season baseline.
# 0.30 = 30 % of (L7/L15/L30 deviation) is applied.  Capped at ±12 %.
_FORM_WEIGHT = 0.30
_FORM_CAP    = 0.12           # max ±12 % swing from form alone
_VELO_WEIGHT = 0.004          # per-mph velocity-trend bonus on K rate


def _pitcher_recent_form_adj(profile: dict) -> dict:
    """Return multipliers (centered on 1.0) for K, BB, hit, HR rates based on
    L7 / L15 / L30 momentum data in the pitcher profile.

    Momentum ratios compare the pitcher's recent window to their season average.
    A ratio of 0.90 for K_pct means L7 K% is 90 % of season K% (worse).

    Velocity trend (velo_d1 = mph per-start delta) is an independent signal:
    rising velo -> slight K-rate boost, falling velo -> slight K-rate penalty.
    """
    rp = profile.get('recent_performance', {})
    sr = profile.get('streak_regression', {})

    adj = {'k': 1.0, 'bb': 1.0, 'hit': 1.0, 'hr': 1.0}
    if not rp:
        return adj

    # ── 1. Blended momentum ratios (L7=0.50, L15=0.35, L30=0.15) ───────
    weights = [(rp.get('L7_momentum', {}),  'L7_momentum_',  0.50),
               (rp.get('L15_momentum', {}), 'L15_momentum_', 0.35),
               (rp.get('L30_momentum', {}), 'L30_momentum_', 0.15)]

    def _blend(stat_suffix: str) -> float:
        """Weighted-average momentum ratio for *stat_suffix* across windows."""
        total_w, total_v = 0.0, 0.0
        for bucket, prefix, w in weights:
            val = bucket.get(f'{prefix}{stat_suffix}', None)
            if val is not None:
                total_w += w
                total_v += w * val
        return total_v / total_w if total_w > 0 else 1.0

    k_mom  = _blend('K_pct_ratio')
    bb_mom = _blend('BB_pct_ratio')
    avg_mom = _blend('opp_AVG_ratio')          # opponent batting avg
    hr_mom = _blend('HR_per_9_ratio')

    # ── 2. Convert momentum to capped multiplier ───────────────────────
    def _to_mult(mom_ratio: float) -> float:
        shift = _FORM_WEIGHT * (mom_ratio - 1.0)
        return 1.0 + max(-_FORM_CAP, min(_FORM_CAP, shift))

    adj['k']   = _to_mult(k_mom)
    adj['bb']  = _to_mult(bb_mom)
    adj['hit'] = _to_mult(avg_mom)
    adj['hr']  = _to_mult(hr_mom)

    # ── 3. Velocity-trend bonus (applied to K rate only) ───────────────
    velo_d1 = sr.get('velo_d1', 0.0)
    if velo_d1 is not None and isinstance(velo_d1, (int, float)):
        # Positive velo_d1 → gaining velo → more Ks
        velo_bonus = 1.0 + _VELO_WEIGHT * max(-2.0, min(2.0, velo_d1))
        adj['k'] *= velo_bonus

    # Final clamp to avoid runaway effects
    for key in adj:
        adj[key] = max(1.0 - _FORM_CAP, min(1.0 + _FORM_CAP, adj[key]))

    return adj


def _pitcher_regression_adj(profile: dict) -> dict:
    """Compute multipliers for pitcher event rates based on luck indicators.

    Returns dict of {rate_name: multiplier} to apply AFTER raw rates are
    extracted but BEFORE Bayesian regression.  Multiplier > 1 means the
    pitcher has been LUCKY and rates should move toward allowing more events.
    """
    ss = profile.get('season_stats', {})
    sr = profile.get('streak_regression', {})
    pa = ss.get('PA', 0)

    adj = {'hr': 1.0, 'hit': 1.0, 'k': 1.0, 'bb': 1.0}
    if pa < 100:           # not enough data to detect luck
        return adj

    # 1. BABIP regression: pitcher BABIP < .280 = lucky on balls in play
    babip = ss.get('BABIP', LG_BABIP)
    if babip > 0:
        babip_gap = babip - LG_BABIP   # negative = pitcher lucky
        # Lucky pitcher (low BABIP) should allow MORE hits → multiplier > 1
        adj['hit'] += babip_gap * -_REGRESSION_STRENGTH * 0.8
        adj['hit'] = max(0.93, min(1.07, adj['hit']))

    # 2. LOB% regression: LOB% > 75% is unsustainable (league avg ~72%)
    lob_pct = ss.get('LOB_pct', 0.72)
    if lob_pct > 0.50:
        lob_gap = lob_pct - 0.72
        # High LOB% pitcher is stranding lucky runners → hits should go up
        adj['hit'] += lob_gap * _REGRESSION_STRENGTH * 0.5
        adj['hit'] = max(0.93, min(1.07, adj['hit']))

    # 3. HR/FB regression: low HR/FB ratio = lucky on fly balls
    hr_fb = ss.get('HR_FB_pct', ss.get('HR_per_FB', 0.12))
    if hr_fb > 0:
        hrfb_gap = hr_fb - 0.12   # negative = lucky
        adj['hr'] += hrfb_gap * -_REGRESSION_STRENGTH
        adj['hr'] = max(0.93, min(1.10, adj['hr']))

    # 4. xERA - ERA: positive = pitcher has been lucky
    xera = ss.get('xERA', 0)
    era = ss.get('ERA', 0)
    if xera > 0 and era > 0:
        era_gap = xera - era   # positive = was lucky
        # Convert ERA gap to rough hit-rate adjustment (~0.015 per 0.50 ERA)
        era_adj = era_gap * 0.015 * _REGRESSION_STRENGTH
        adj['hit'] += era_adj
        adj['hit'] = max(0.93, min(1.07, adj['hit']))

    # 5. xwOBA divergence from streak_regression data
    pd_ = sr.get('process_divergence', {})
    xwoba_gap = pd_.get('xwoba_minus_woba', 0)
    if abs(xwoba_gap) > 0.005:
        # Positive xwoba_gap = pitcher allowing worse contact than results show (lucky)
        adj['hit'] += xwoba_gap * _REGRESSION_STRENGTH * 0.6
        adj['hit'] = max(0.93, min(1.07, adj['hit']))

    return adj


def _batter_regression_adj(profile: dict) -> dict:
    """Compute multipliers for batter event rates based on luck indicators.

    Multiplier > 1 means the batter has been UNLUCKY and should be hitting better.
    """
    ss = profile.get('season_stats', {})
    sr = profile.get('streak_regression', {})
    pa = ss.get('PA', 0)

    adj = {'hr': 1.0, 'hit': 1.0, 'k': 1.0, 'bb': 1.0}
    if pa < 100:
        return adj

    # 1. BABIP regression: batter BABIP > .310 = lucky, < .270 = unlucky
    babip = ss.get('BABIP', LG_BABIP)
    if babip > 0:
        babip_gap = babip - LG_BABIP   # positive = lucky batter
        # Lucky batter (high BABIP) should have hits regress DOWN → multiplier < 1
        adj['hit'] -= babip_gap * _REGRESSION_STRENGTH * 0.7
        adj['hit'] = max(0.93, min(1.07, adj['hit']))

    # 2. xwOBA - wOBA from streak regression
    pd_ = sr.get('process_divergence', {})
    xwoba_gap = pd_.get('xwoba_minus_woba', 0)
    if abs(xwoba_gap) > 0.005:
        # Positive = batter's expected performance EXCEEDS actual (unlucky)
        adj['hit'] += xwoba_gap * _REGRESSION_STRENGTH * 0.5
        adj['hr'] += xwoba_gap * _REGRESSION_STRENGTH * 0.3
        adj['hit'] = max(0.93, min(1.07, adj['hit']))
        adj['hr'] = max(0.93, min(1.10, adj['hr']))

    # 3. xBA - BA: direct batting average luck measure
    xba_gap = pd_.get('xba_minus_ba', 0)
    if abs(xba_gap) > 0.005:
        adj['hit'] += xba_gap * _REGRESSION_STRENGTH * 0.4
        adj['hit'] = max(0.93, min(1.07, adj['hit']))

    return adj


def _batter_recent_form_adj(profile: dict) -> dict:
    """Return multipliers (centered on 1.0) for K, BB, hit, HR rates based on
    L7 / L15 / L30 recent stats vs season baseline.

    Batters don't have pre-computed L7_momentum in the same format as pitchers,
    so we compute ratios on the fly from L7/L15/L30 raw stats vs season_stats.
    For batters, higher AVG/ISO = BETTER hitting = more hits/HRs allowed.
    """
    rp = profile.get('recent_performance', {})
    ss = profile.get('season_stats', {})

    adj = {'k': 1.0, 'bb': 1.0, 'hit': 1.0, 'hr': 1.0}
    if not rp or not ss:
        return adj

    # ── 1. Compute momentum ratios from raw L7/L15/L30 vs season ────────
    windows = [('L7', 0.50), ('L15', 0.35), ('L30', 0.15)]

    def _blend_ratio(recent_key: str, season_key: str) -> float:
        season_val = ss.get(season_key, 0)
        if not season_val or season_val <= 0:
            return 1.0
        total_w, total_v = 0.0, 0.0
        for win_name, w in windows:
            win_data = rp.get(win_name, {})
            rval = win_data.get(recent_key)
            if rval is not None:
                total_w += w
                total_v += w * (rval / season_val)
        return total_v / total_w if total_w > 0 else 1.0

    k_mom   = _blend_ratio('K_pct', 'K_pct')
    bb_mom  = _blend_ratio('BB_pct', 'BB_pct')
    avg_mom = _blend_ratio('AVG', 'AVG')
    iso_mom = _blend_ratio('ISO', 'ISO')

    # ── 2. Convert to capped multiplier ─────────────────────────────────
    def _to_mult(mom_ratio: float) -> float:
        shift = _FORM_WEIGHT * (mom_ratio - 1.0)
        return 1.0 + max(-_FORM_CAP, min(_FORM_CAP, shift))

    adj['k']   = _to_mult(k_mom)
    adj['bb']  = _to_mult(bb_mom)
    adj['hit'] = _to_mult(avg_mom)
    adj['hr']  = _to_mult(iso_mom)     # ISO momentum drives HR adjustment

    # Final clamp
    for key in adj:
        adj[key] = max(1.0 - _FORM_CAP, min(1.0 + _FORM_CAP, adj[key]))

    return adj


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Player projection
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@dataclass
class PlayerProjection:
    """Projected per-PA rates for one player."""
    k: float = LG_K
    bb: float = LG_BB
    hbp: float = LG_HBP
    hr: float = LG_HR
    triple: float = LG_3B
    double: float = LG_2B
    single: float = LG_1B
    field_out: float = 0.0   # computed as remainder
    pa: int = 0              # observed PA count (for regression weighting)

    def __post_init__(self):
        self._normalise()

    def _normalise(self):
        """Ensure probabilities sum to 1, with field_out as the residual."""
        used = self.k + self.bb + self.hbp + self.hr + self.triple + self.double + self.single
        self.field_out = max(1.0 - used, 0.0)


def _project_batter(profile: dict, pitcher_throws: str = 'R') -> PlayerProjection:
    """
    Build a batter projection from profile data.
    Uses direct counting stats (HR, 2B, 3B, K, BB) when available,
    with platoon-split adjustments and regression toward league mean.
    """
    ss = profile.get('season_stats', {})
    pa = ss.get('PA', 0)

    # Try platoon splits for rate stats (K_pct, BB_pct, ISO, AVG)
    splits = profile.get('splits', {})
    split_key = 'vs_RHP' if pitcher_throws == 'R' else 'vs_LHP'
    sp = splits.get(split_key, {})

    # ── Raw per-PA rates from counting stats ─────────────────────────────
    # Direct counting stats are best when available
    raw_k = ss.get('K_pct', ss.get('K', 0) / pa if pa > 30 else LG_K)
    raw_bb = ss.get('BB_pct', ss.get('BB', 0) / pa if pa > 30 else LG_BB)

    # HR, 2B, 3B rates directly from counting stats
    if pa > 30 and 'HR' in ss:
        raw_hr  = ss['HR'] / pa
        raw_2b  = ss.get('2B', 0) / pa
        raw_3b  = ss.get('3B', 0) / pa
        raw_1b  = ss.get('1B', 0) / pa
    else:
        # Fall back to ISO-based estimation
        iso = ss.get('ISO', max(ss.get('SLG', LG_SLG) - ss.get('AVG', LG_AVG), 0.0))
        raw_hr = iso / 2.8
        raw_2b = LG_2B
        raw_3b = LG_3B
        raw_1b = LG_1B

    # Apply platoon adjustment if splits available
    if sp:
        # Adjust rates using split vs season ratio
        season_avg = ss.get('AVG', LG_AVG)
        split_avg = sp.get('AVG', season_avg)
        split_iso = sp.get('ISO', ss.get('ISO', LG_ISO))
        season_iso = ss.get('ISO', LG_ISO)

        if season_avg > 0:
            avg_ratio = split_avg / season_avg
        else:
            avg_ratio = 1.0
        if season_iso > 0:
            iso_ratio = split_iso / season_iso
        else:
            iso_ratio = 1.0

        # Scale hit rates by platoon ratio (capped to avoid extremes)
        avg_ratio = np.clip(avg_ratio, 0.7, 1.3)
        iso_ratio = np.clip(iso_ratio, 0.6, 1.5)
        raw_1b *= avg_ratio
        raw_2b *= avg_ratio * (iso_ratio ** 0.3)  # XBH more ISO-sensitive
        raw_3b *= avg_ratio
        raw_hr *= iso_ratio

        # K% and BB% from splits
        raw_k = sp.get('K_pct', raw_k)
        raw_bb = sp.get('BB_pct', raw_bb)

    # ── Regression-toward-expected adjustments ──────────────────────────
    radj = _batter_regression_adj(profile)
    raw_hr *= radj['hr']
    raw_1b *= radj['hit']
    raw_2b *= radj['hit']
    raw_3b *= radj['hit']

    # ── Recent-form adjustments (L7/L15/L30 momentum) ───────────────────
    fadj = _batter_recent_form_adj(profile)
    raw_k  *= fadj['k']
    raw_bb *= fadj['bb']
    raw_hr *= fadj['hr']
    raw_1b *= fadj['hit']
    raw_2b *= fadj['hit']
    raw_3b *= fadj['hit']

    # ── Regress toward league mean (stat-specific regression constants) ──
    k_proj  = _regress(raw_k,  LG_K,  pa, REG_PA_BATTER['k'])
    bb_proj = _regress(raw_bb, LG_BB, pa, REG_PA_BATTER['bb'])
    hr_proj = _regress(raw_hr, LG_HR, pa, REG_PA_BATTER['hr'])
    b2_proj = _regress(raw_2b, LG_2B, pa, REG_PA_BATTER['hit'])
    b3_proj = _regress(raw_3b, LG_3B, pa, REG_PA_BATTER['hit'])
    b1_proj = _regress(raw_1b, LG_1B, pa, REG_PA_BATTER['hit'])

    return PlayerProjection(
        k=k_proj, bb=bb_proj, hbp=LG_HBP,
        hr=hr_proj, triple=b3_proj, double=b2_proj, single=b1_proj,
        pa=pa,
    )


def _project_pitcher(profile: dict, batter_bats: str = 'R') -> PlayerProjection:
    """
    Build a pitcher projection from profile data (rates of ALLOWING events).
    Uses direct counting stats when available.
    """
    ss = profile.get('season_stats', {})
    pa = ss.get('PA', 0)

    # ── Raw per-PA rates from counting stats ─────────────────────────────
    raw_k  = ss.get('K_pct', ss.get('K', 0) / pa if pa > 30 else LG_K)
    raw_bb = ss.get('BB_pct', ss.get('BB', 0) / pa if pa > 30 else LG_BB)

    if pa > 30 and 'HR' in ss:
        raw_hr = ss['HR'] / pa
        raw_2b = ss.get('2B', 0) / pa
        raw_3b = ss.get('3B', 0) / pa
        raw_1b = ss.get('1B', 0) / pa
    else:
        iso = ss.get('ISO', max(ss.get('SLG', LG_SLG) - ss.get('AVG', LG_AVG), 0.0))
        raw_hr = iso / 2.8
        raw_2b = LG_2B
        raw_3b = LG_3B
        raw_1b = LG_1B

    # ── Pitcher platoon splits (vs LHB / vs RHB) ───────────────────────
    # Apply split ratios to hit quality (AVG/ISO) and direct K/BB split rates.
    splits = profile.get('splits', {})
    split_key = 'vs_LHB' if batter_bats == 'L' else 'vs_RHB'
    sp = splits.get(split_key, {})
    if sp and sp.get('PA', 0) > 20:
        split_avg = sp.get('opp_AVG', ss.get('opp_AVG', LG_AVG))
        season_avg = ss.get('opp_AVG', LG_AVG)
        split_iso = sp.get('ISO', ss.get('ISO', LG_ISO))
        season_iso = ss.get('ISO', LG_ISO)

        if season_avg > 0:
            avg_ratio = split_avg / season_avg
        else:
            avg_ratio = 1.0
        if season_iso > 0:
            iso_ratio = split_iso / season_iso
        else:
            iso_ratio = 1.0

        # Keep platoon multipliers bounded to avoid extreme small-sample swings.
        avg_ratio = np.clip(avg_ratio, 0.7, 1.3)
        iso_ratio = np.clip(iso_ratio, 0.6, 1.5)
        raw_1b *= avg_ratio
        raw_2b *= avg_ratio * (iso_ratio ** 0.3)
        raw_3b *= avg_ratio
        raw_hr *= iso_ratio

        raw_k = sp.get('K_pct', raw_k)
        raw_bb = sp.get('BB_pct', raw_bb)

    # ── Regression-toward-expected adjustments ──────────────────────────
    radj = _pitcher_regression_adj(profile)
    raw_hr *= radj['hr']
    raw_1b *= radj['hit']
    raw_2b *= radj['hit']
    raw_3b *= radj['hit']

    # ── Recent-form adjustments (L7/L15/L30 momentum) ───────────────────
    fadj = _pitcher_recent_form_adj(profile)
    raw_k  *= fadj['k']
    raw_bb *= fadj['bb']
    raw_hr *= fadj['hr']
    raw_1b *= fadj['hit']
    raw_2b *= fadj['hit']
    raw_3b *= fadj['hit']

    # ── Regress toward league mean (stat-specific regression constants) ──
    k_proj  = _regress(raw_k,  LG_K,  pa, REG_PA_PITCHER['k'])
    bb_proj = _regress(raw_bb, LG_BB, pa, REG_PA_PITCHER['bb'])
    hr_proj = _regress(raw_hr, LG_HR, pa, REG_PA_PITCHER['hr'])
    b2_proj = _regress(raw_2b, LG_2B, pa, REG_PA_PITCHER['hit'])
    b3_proj = _regress(raw_3b, LG_3B, pa, REG_PA_PITCHER['hit'])
    b1_proj = _regress(raw_1b, LG_1B, pa, REG_PA_PITCHER['hit'])

    return PlayerProjection(
        k=k_proj, bb=bb_proj, hbp=LG_HBP,
        hr=hr_proj, triple=b3_proj, double=b2_proj, single=b1_proj,
        pa=pa,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Park-factor & context adjustments
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def _resolve_park_team(venue_team: str) -> str:
    """Map a slate team abbreviation to the park-factor key."""
    return TEAM_ABBR_MAP.get(venue_team, venue_team)


def apply_park_and_context(
    probs: Dict[str, float],
    venue_team: str | None = None,
    is_home_team: bool = False,
    hr_calibration_mult: float = HR_CALIBRATION_MULT,
    defense_factor: float = 1.0,
    environment: dict | None = None,
) -> Dict[str, float]:
    """
    Post-hoc adjustments to matchup probabilities:
      1. Park HR factor (venue-specific)
      2. Park run factor (overall hit environment)
      3. HR calibration (close simulated HR/TG gap)
      4. Home-field advantage (small hit/HR boost for home team)
      5. Fielding team defense (OAA-based field_out adjustment)
      6. Weather factors (temperature, wind → HR/hit adjustment)
      7. Umpire factors (HP umpire K%/BB% tendencies)
      8. Travel penalty (away team long-distance travel)
    """
    p = dict(probs)  # copy

    # ── Park factors ─────────────────────────────────────────────────
    pk = _resolve_park_team(venue_team) if venue_team else None
    hr_park = PARK_HR_FACTORS.get(pk, 1.0) if pk else 1.0
    run_park = PARK_RUN_FACTORS.get(pk, 1.0) if pk else 1.0

    # Scale HR probability by park HR factor
    # V2 model already partially captures park via pitcher/batter context,
    # so dampen the adjustment to avoid double-counting
    p['home_run'] *= (1.0 + (hr_park - 1.0) * PARK_HR_STRENGTH)

    # Scale non-HR hits by park run factor (partial — HR already adjusted)
    hit_scale = 1.0 + (run_park - 1.0) * PARK_HIT_STRENGTH
    for k in ('single', 'double', 'triple'):
        p[k] *= hit_scale

    # ── HR calibration ───────────────────────────────────────────────
    p['home_run'] *= hr_calibration_mult

    # ── Home-field advantage ─────────────────────────────────────────
    if is_home_team:
        for k in ('single', 'double', 'triple'):
            p[k] *= (1.0 + HFA_HIT_BOOST)
        p['home_run'] *= (1.0 + HFA_HR_BOOST)

    # ── Team defense adjustment ──────────────────────────────────────
    # defense_factor > 1.0 = good defense (more outs, fewer hits on BIP)
    # defense_factor < 1.0 = bad defense (fewer outs, more hits on BIP)
    if defense_factor != 1.0:
        p['field_out'] *= (1.0 + (defense_factor - 1.0) * 0.5)  # half-strength
        # Offset: distribute the change across BIP hit outcomes
        hit_adj = (1.0 - defense_factor) * 0.25  # reduced inverse
        for k in ('single', 'double', 'triple'):
            p[k] *= (1.0 + hit_adj)

    # ── Weather factors ──────────────────────────────────────────────
    if environment:
        env_factors = environment.get('factors', {})
        w_hr = env_factors.get('hr_factor', 1.0)
        w_hit = env_factors.get('hit_factor', 1.0)
        if w_hr != 1.0:
            p['home_run'] *= w_hr
        if w_hit != 1.0:
            for k in ('single', 'double', 'triple'):
                p[k] *= w_hit

    # ── Umpire K/BB zone factors ─────────────────────────────────────
    if environment:
        umpire = environment.get('umpire', {})
        k_factor = umpire.get('k_zone_factor', 1.0)
        bb_factor = umpire.get('bb_zone_factor', 1.0)
        if k_factor != 1.0:
            p['strikeout'] *= k_factor
        if bb_factor != 1.0:
            p['walk'] *= bb_factor

    # ── Travel penalty (away team only) ──────────────────────────────
    if environment and not is_home_team:
        travel_pen = environment.get('factors', {}).get('away_travel_penalty', 0)
        if travel_pen > 0:
            # Minor hit-rate reduction for fatigued travelers
            for k in ('single', 'double', 'triple', 'home_run'):
                p[k] *= (1.0 - travel_pen)

    # ── Re-normalise (field_out absorbs residual) ────────────────────
    non_fo = sum(p[k] for k in p if k != 'field_out')
    p['field_out'] = max(1.0 - non_fo, 0.01)
    # If adjustments pushed total > 1, scale everything down
    total = sum(p.values())
    if total > 1.0:
        for k in p:
            p[k] /= total

    return p


def apply_tto_adjustment(probs: Dict[str, float], times_through_order: int) -> Dict[str, float]:
    """Apply starter degradation by times-through-order (TTO).

    TTO is 1-indexed in the simulator (1st, 2nd, 3rd+ look).
    We apply no change on first pass, mild degradation on second,
    and stronger degradation on third+.
    """
    if times_through_order <= 1:
        return probs

    p = dict(probs)
    if times_through_order == 2:
        # Second look: slight contact/power increase against pitcher.
        k_mult = 0.97
        bb_mult = 1.03
        hr_mult = 1.06
        hit_mult = 1.03
    else:
        # Third+ look: clear pitcher penalty.
        k_mult = 0.92
        bb_mult = 1.08
        hr_mult = 1.15
        hit_mult = 1.06

    p['strikeout'] *= k_mult
    p['walk'] *= bb_mult
    p['home_run'] *= hr_mult
    for k in ('single', 'double', 'triple'):
        p[k] *= hit_mult

    non_fo = sum(p[k] for k in p if k != 'field_out')
    p['field_out'] = max(1.0 - non_fo, 0.01)
    total = sum(p.values())
    if total > 1.0:
        for k in p:
            p[k] /= total

    return p


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Matchup engine
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def compute_matchup_probs(batter_proj: PlayerProjection,
                          pitcher_proj: PlayerProjection) -> Dict[str, float]:
    """
    Combine batter and pitcher projections using Log5/additive blend.

    Each outcome uses a blend of Log5 (preserves extremes) and additive
    (stable aggregates).  Log5 is weighted higher (60-70%) to widen the
    probability spread on lopsided matchups while the additive component
    prevents runaway rates when both players deviate in the same direction.

    Blend weights (Log5 / additive):
      - K%:  60 / 40   (batter 60%, pitcher 40% in additive leg)
      - BB%: 60 / 40   (batter 40%, pitcher 50% in additive leg)
      - HR:  60 / 40   (batter 55%, pitcher 45% in additive leg)
      - Hits: 60 / 40  (batter 55%, pitcher 45% in additive leg)
    """
    # ── K: Log5 matchup ──────────────────────────────────────────────────
    k = _log5(batter_proj.k, pitcher_proj.k, LG_K)

    # ── BB: Log5 matchup ─────────────────────────────────────────────────
    bb = _log5(batter_proj.bb, pitcher_proj.bb, LG_BB)

    hbp = LG_HBP

    # ── HR: Log5 matchup ─────────────────────────────────────────────────
    hr = _log5(batter_proj.hr, pitcher_proj.hr, LG_HR)

    # ── Non-HR hits: Log5 on aggregate, then split by batter ─────────
    bat_hit = batter_proj.single + batter_proj.double + batter_proj.triple
    pit_hit = pitcher_proj.single + pitcher_proj.double + pitcher_proj.triple
    lg_hit  = LG_1B + LG_2B + LG_3B
    non_hr_hit = _log5(bat_hit, pit_hit, lg_hit)

    # Clamp to valid ranges
    k   = np.clip(k,   0.05, 0.45)
    bb  = np.clip(bb,  0.02, 0.20)
    hr  = np.clip(hr,  0.003, 0.10)
    non_hr_hit = np.clip(non_hr_hit, 0.05, 0.40)

    # Distribute non-HR hits using batter's split ratios
    if bat_hit > 0.001:
        s_share = batter_proj.single / bat_hit
        d_share = batter_proj.double / bat_hit
        t_share = batter_proj.triple / bat_hit
    else:
        s_share, d_share, t_share = 0.70, 0.25, 0.05

    single = non_hr_hit * s_share
    double = non_hr_hit * d_share
    triple = non_hr_hit * t_share

    # ── Normalise ────────────────────────────────────────────────────────
    total = k + bb + hbp + hr + single + double + triple
    field_out = max(1.0 - total, 0.0)

    if total > 0.95:
        scale = 0.95 / total
        k *= scale; bb *= scale; hr *= scale
        single *= scale; double *= scale; triple *= scale
        field_out = 1.0 - (k + bb + hbp + hr + single + double + triple)

    return {
        'strikeout': k,
        'walk': bb,
        'hbp': hbp,
        'home_run': hr,
        'triple': triple,
        'double': double,
        'single': single,
        'field_out': max(field_out, 0.0),
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PA-Outcome Pipeline  (implements the 4-method pipeline interface)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class PAOutcomePipeline:
    """
    Drop-in replacement for ComprehensiveGenerativeStatcastPipeline.

    On the *first* pitch of each PA (pitch_count_in_at_bat == 0) we:
      1. Look up / compute the matchup probability distribution
      2. Draw the PA outcome (K, BB, HR, single, …)
      3. Draw a realistic pitch count for that outcome type
      4. Plan a pitch-by-pitch "script" that reaches the outcome in
         that many pitches (alternating balls, strikes, fouls to reach
         the right terminal count).

    Subsequent pitches just read the next event off the script.
    """

    def __init__(self, use_ml_model: bool = True):
        """
        Args:
            use_ml_model: If True, use the trained LightGBM model for matchup
                probabilities.  If False, use the hand-tuned statistical model.
        """
        self._matchup_cache: Dict[Tuple[str, str, str, bool], Dict[str, float]] = {}
        self._batter_proj_cache: Dict[str, PlayerProjection] = {}
        self._pitcher_proj_cache: Dict[str, PlayerProjection] = {}
        self._pa_script: Dict[Tuple[int, int], list] = {}

        # Game-level context (set before each game via set_game_context)
        self._venue_team: str | None = None
        self._is_home_team: bool = False
        self._defense_factor: float = 1.0
        self._environment: dict | None = None
        self._pitcher_offsets: dict = {}   # per-sim pitcher ability offsets

        # ── Fielder profiles (for team defense adjustments) ─────────────
        self._fielder_profiles: dict = {}
        fielder_path = Path(__file__).parent / 'data' / 'fielder_profiles.json'
        if fielder_path.exists():
            with open(fielder_path) as f:
                self._fielder_profiles = json.load(f)
            logger.info("Fielder profiles loaded (%d players)", len(self._fielder_profiles))

        # ── ML model ────────────────────────────────────────────────────
        self._ml_model = None
        self._ml_feature_names = None
        self._use_ml = use_ml_model
        self._use_v2 = False
        self._use_v3 = False

        # Try V2 two-stage model first
        self._ml_model_a = None
        self._ml_model_b = None
        self._ml_cal_a = None
        self._ml_cal_b = None
        # V3 single-model fields
        self._ml_model = None
        self._ml_calibrators = None

        if use_ml_model:
            # Trained model artefacts live in data/models/ at the repo
            # root (sibling of src/).  Falls back to script-local files
            # for legacy in-tree layouts where the artefacts sit next to
            # the source.
            _repo_root = Path(__file__).resolve().parent.parent
            _models_dir = _repo_root / 'data' / 'models'
            _here = Path(__file__).parent
            _candidates = [_models_dir, _here]

            def _first_existing(filename: str) -> Path:
                for d in _candidates:
                    p = d / filename
                    if p.exists():
                        return p
                return _candidates[0] / filename

            # Try V3 single 7-class model first.  Prefer the "full" variant
            # (174 features) when present, falling back to the original
            # 60-feature build.
            v3_full_model = _first_existing('matchup_v3_full_model.txt')
            v3_full_cal = _first_existing('matchup_v3_full_calibrators.pkl')
            v3_full_meta = _first_existing('matchup_v3_full_meta.json')
            if all(p.exists() for p in [v3_full_model, v3_full_cal, v3_full_meta]):
                v3_model_path = v3_full_model
                v3_cal_path = v3_full_cal
                v3_meta_path = v3_full_meta
            else:
                v3_model_path = _first_existing('matchup_v3_model.txt')
                v3_cal_path = _first_existing('matchup_v3_calibrators.pkl')
                v3_meta_path = _first_existing('matchup_v3_meta.json')

            if all(p.exists() for p in [v3_model_path, v3_cal_path, v3_meta_path]):
                import pickle
                self._ml_model = lgb.Booster(model_file=str(v3_model_path))
                with open(v3_cal_path, 'rb') as f:
                    cals = pickle.load(f)
                self._ml_calibrators = cals['calibrators']
                with open(v3_meta_path) as f:
                    meta = json.load(f)
                self._ml_feature_names = meta['feature_names']
                self._use_v3 = True
                self._use_v2 = True  # V3 still uses ML path
                logger.info("ML matchup V3 single 7-class model loaded (%d features)",
                            len(self._ml_feature_names))
            else:
                # Fall back to V2
                v2_a_path = _first_existing('matchup_v2_stage_a.txt')
                v2_b_path = _first_existing('matchup_v2_stage_b.txt')
                v2_cal_path = _first_existing('matchup_v2_calibrators.pkl')
                v2_meta_path = _first_existing('matchup_v2_meta.json')

                if all(p.exists() for p in [v2_a_path, v2_b_path, v2_cal_path, v2_meta_path]):
                    import pickle
                    self._ml_model_a = lgb.Booster(model_file=str(v2_a_path))
                    self._ml_model_b = lgb.Booster(model_file=str(v2_b_path))
                    with open(v2_cal_path, 'rb') as f:
                        cals = pickle.load(f)
                    self._ml_cal_a = cals['stage_a']
                    self._ml_cal_b = cals['stage_b']
                    with open(v2_meta_path) as f:
                        meta = json.load(f)
                    self._ml_feature_names = meta['feature_names']
                    self._use_v2 = True
                    logger.info("ML matchup V2 model loaded (%d features, two-stage cascade)",
                                len(self._ml_feature_names))
                else:
                    # Fall back to V1 single-stage model
                    model_path = _first_existing('matchup_model_lgb.txt')
                    meta_path = _first_existing('matchup_model_meta.json')
                    if model_path.exists() and meta_path.exists():
                        self._ml_model = lgb.Booster(model_file=str(model_path))
                        with open(meta_path) as f:
                            meta = json.load(f)
                        self._ml_feature_names = meta['feature_names']
                        logger.info("ML matchup V1 model loaded (%d features)", len(self._ml_feature_names))
                    else:
                        logger.warning("ML model files not found — falling back to statistical model")
                        self._use_ml = False

        # ── Player embeddings ───────────────────────────────────────────
        self._emb_provider = EmbeddingProvider()
        if self._use_v2:
            if self._emb_provider.load():
                logger.info("Player embeddings loaded (+%d features)",
                            self._emb_provider.total_dim())
            else:
                logger.info("No player embeddings — running without")

        # ── Feature caches for ML model ─────────────────────────────────
        self._ml_batter_feat_cache: Dict[str, dict] = {}
        self._ml_pitcher_feat_cache: Dict[str, dict] = {}
        self._ml_arsenal_mx_cache: Dict[str, dict] = {}

    # ── Projection helpers (cached) ──────────────────────────────────────────
    def set_game_context(self, venue_team: str | None = None,
                         environment: dict | None = None):
        """Set the venue and environment for park/weather adjustments.
        Call before each game.
        """
        self._venue_team = venue_team
        self._environment = environment

    def set_pitcher_variance(self, pitcher_offsets: dict | None = None):
        """Set per-simulation pitcher ability offsets.

        Args:
            pitcher_offsets: {pitcher_id_str: float} where positive = better day,
                negative = worse day.  Applied as a multiplier shift to event rates.
                Call with None or {} to clear (default: no variance).
        """
        self._pitcher_offsets = pitcher_offsets or {}
        # NOTE: Do NOT clear matchup cache here.  Base matchup probs are
        # cached without variance; the offset is applied cheaply on the fly
        # in _get_matchup() so the cache stays valid across sims.

    @staticmethod
    def _apply_form_context(probs: dict, batter_profile: dict,
                            pitcher_profile: dict) -> dict:
        """Apply recent-form adjustments (L7 momentum) to ML-model output.

        The ML model already has L15/L30 momentum features in its training
        data, but LACKS L7 momentum.  This post-hoc shift captures the
        shortest-term signal: how the pitcher/batter have performed in the
        last 7 days relative to their season baseline.

        Weight is reduced (0.15) compared to the projection-path (0.30)
        because this supplements the ML model rather than replacing it.
        """
        ML_FORM_WEIGHT = 0.15
        ML_FORM_CAP = 0.08     # max ±8 % shift on ML output

        def _l7_ratio(profile: dict, stat: str) -> float:
            """Get L7/season ratio for a stat from recent_performance."""
            rp = profile.get('recent_performance', {})
            # Pitcher profiles have pre-computed momentum
            l7m = rp.get('L7_momentum', {})
            if l7m:
                return l7m.get(f'L7_momentum_{stat}_ratio', 1.0)
            # Batter profiles: compute from raw L7 vs season
            l7 = rp.get('L7', {})
            ss = profile.get('season_stats', {})
            l7_val = l7.get(stat)
            ss_val = ss.get(stat)
            if l7_val is not None and ss_val and ss_val > 0:
                return l7_val / ss_val
            return 1.0

        def _to_mult(ratio: float) -> float:
            shift = ML_FORM_WEIGHT * (ratio - 1.0)
            return 1.0 + max(-ML_FORM_CAP, min(ML_FORM_CAP, shift))

        # Pitcher form: recent K%, AVG-allowed, HR rate
        pit_k_mult   = _to_mult(_l7_ratio(pitcher_profile, 'K_pct'))
        pit_avg_mult = _to_mult(_l7_ratio(pitcher_profile, 'opp_AVG'))
        pit_hr_mult  = _to_mult(_l7_ratio(pitcher_profile, 'HR_per_9'))

        # Batter form: recent K%, AVG, ISO
        bat_k_mult   = _to_mult(_l7_ratio(batter_profile, 'K_pct'))
        bat_avg_mult = _to_mult(_l7_ratio(batter_profile, 'AVG'))
        bat_iso_mult = _to_mult(_l7_ratio(batter_profile, 'ISO'))

        # Combined multipliers (geometric mean of pitcher + batter signals)
        # Pitcher K up + Batter K up → more Ks
        k_mult  = (pit_k_mult * bat_k_mult) ** 0.5
        # Pitcher allowing more hits + Batter hitting better → more hits
        hit_mult = (pit_avg_mult * bat_avg_mult) ** 0.5
        # Power signal
        hr_mult = (pit_hr_mult * bat_iso_mult) ** 0.5

        # Apply to probs
        out = dict(probs)
        out['strikeout'] *= k_mult
        for hk in ('single', 'double', 'triple'):
            out[hk] *= hit_mult
        out['home_run'] *= hr_mult
        # Walks: inverse of K signal (more Ks → fewer walks, roughly)
        out['walk'] *= (1.0 / k_mult) ** 0.3

        # Re-normalise
        total = sum(out[k_] for k_ in out if k_ != 'field_out')
        out['field_out'] = max(1.0 - total, 0.01)
        return out

    def _apply_pitcher_variance(self, base_probs: dict, pid: str) -> dict:
        """Apply per-sim pitcher variance offset to cached base probs.

        This is a cheap O(1) operation that avoids invalidating the matchup
        cache every simulation.  Returns base_probs unchanged if no offset.
        """
        offset = self._pitcher_offsets.get(pid, 0.0)
        if offset == 0.0:
            return base_probs
        # Copy so we don't mutate the cached dict
        probs = dict(base_probs)
        # Positive offset = pitcher having a good day → fewer hits, more K
        # Negative offset = bad day → more hits, fewer K
        for k_hit in ('single', 'double', 'triple', 'home_run'):
            probs[k_hit] *= (1.0 - offset)
        probs['strikeout'] *= (1.0 + offset * 0.5)
        # Re-normalise
        non_fo = sum(probs[k_] for k_ in probs if k_ != 'field_out')
        probs['field_out'] = max(1.0 - non_fo, 0.01)
        return self._enforce_min_out_rate(probs)

    def set_half_inning(self, is_home_batting: bool):
        """Set whether the home team is currently batting (for HFA)."""
        self._is_home_team = is_home_batting

    def set_defense_context(self, fielding_lineup: list):
        """Compute and set team defense factor from the fielding lineup's OAA.

        Args:
            fielding_lineup: List of player IDs (int or str) for the team
                currently in the field.

        A team's aggregate OAA is converted to a field_out multiplier:
          +20 OAA  → ~1.025 (2.5% more outs on BIP)
          -20 OAA  → ~0.975 (2.5% fewer outs on BIP)
        Scale: ~0.00125 per OAA unit — calibrated so the best/worst teams
        create ±3-4% swings, matching real BABIP spreads.
        """
        if not self._fielder_profiles:
            self._defense_factor = 1.0
            return

        OAA_SCALE = 0.00125  # per OAA unit
        total_oaa = 0.0
        for pid in fielding_lineup:
            fp = self._fielder_profiles.get(str(pid))
            if fp:
                total_oaa += fp.get('oaa', 0.0)

        self._defense_factor = 1.0 + total_oaa * OAA_SCALE

    def _get_batter_proj(self, batter_id: int, profiles: dict,
                         pitcher_throws: str = 'R') -> PlayerProjection:
        key = f'{batter_id}_{pitcher_throws}'
        if key in self._batter_proj_cache:
            return self._batter_proj_cache[key]

        bid = str(batter_id)
        profile = profiles.get('batters', {}).get(bid, {})
        proj = _project_batter(profile, pitcher_throws)
        self._batter_proj_cache[key] = proj
        return proj

    def _get_pitcher_proj(self, pitcher_id: int, profiles: dict,
                          batter_bats: str = 'R') -> PlayerProjection:
        key = f'{pitcher_id}_{batter_bats}'
        if key in self._pitcher_proj_cache:
            return self._pitcher_proj_cache[key]

        pid = str(pitcher_id)
        profile = profiles.get('pitchers', {}).get(pid, {})
        proj = _project_pitcher(profile, batter_bats)
        self._pitcher_proj_cache[key] = proj
        return proj

    @staticmethod
    def _enforce_min_out_rate(probs: dict) -> dict:
        """Ensure total out rate (K + field_out) meets MIN_OUT_RATE.

        If the combined out rate is too low, we scale up field_out and
        scale down on-base outcomes proportionally.  This catches any
        remaining extremes after model clamps, form adjustments, and
        park factors have been applied.
        """
        out_rate = probs.get('strikeout', 0) + probs.get('field_out', 0)
        if out_rate >= MIN_OUT_RATE:
            return probs

        # Need to redistribute probability from on-base to field_out
        deficit = MIN_OUT_RATE - out_rate
        probs = dict(probs)  # don't mutate cached dict
        # Scale down all on-base outcomes proportionally
        ob_keys = ['walk', 'hbp', 'single', 'double', 'triple', 'home_run']
        ob_total = sum(probs.get(k, 0) for k in ob_keys)
        if ob_total > 0:
            scale = (ob_total - deficit) / ob_total
            for k in ob_keys:
                probs[k] *= scale
        probs['field_out'] += deficit
        return probs

    def _get_matchup(self, batter_id: int, pitcher_id: int,
                     profiles: dict) -> Dict[str, float]:
        venue = self._venue_team or ''
        is_home = self._is_home_team
        # Include defense_factor in cache key (varies per half-inning)
        def_f = round(self._defense_factor, 4)
        key = (str(batter_id), str(pitcher_id), venue, is_home, def_f)
        if key in self._matchup_cache:
            # Cache stores base probs; apply per-sim variance on the fly
            return self._apply_pitcher_variance(
                self._matchup_cache[key], str(pitcher_id))

        # Determine handedness
        bid, pid = str(batter_id), str(pitcher_id)
        batter_profile = profiles.get('batters', {}).get(bid, {})
        pitcher_profile = profiles.get('pitchers', {}).get(pid, {})
        pitcher_throws = pitcher_profile.get('throws', 'R')
        batter_bats = batter_profile.get('bats', 'R')
        if batter_bats == 'S':
            batter_bats = 'L' if pitcher_throws == 'R' else 'R'

        # Cold-start fallback: if either profile is empty (no season_stats),
        # V3: substitute a synthetic league-average profile so the ML model
        # still differentiates based on the KNOWN player's actual features.
        # V1/V2: use fixed LEAGUE_AVG_PROBS (extractors less robust).
        batter_empty = not batter_profile.get('season_stats')
        pitcher_empty = not pitcher_profile.get('season_stats')

        if (batter_empty or pitcher_empty) and self._use_ml and self._use_v3:
            # V3 cold-start: fill missing side with league-avg profile
            if batter_empty:
                batter_profile = dict(_COLD_START_BATTER_PROFILE)
                batter_bats = batter_profile['bats']
                logger.debug(f"Cold-start V3: batter {bid} -> synthetic league-avg profile")
            if pitcher_empty:
                pitcher_profile = dict(_COLD_START_PITCHER_PROFILE)
                pitcher_throws = pitcher_profile['throws']
                logger.debug(f"Cold-start V3: pitcher {pid} -> synthetic league-avg profile")
            if batter_bats == 'S':
                batter_bats = 'L' if pitcher_throws == 'R' else 'R'
            probs = self._ml_matchup_v3(batter_profile, pitcher_profile,
                                        batter_bats, pitcher_throws, bid, pid)
            probs = self._enforce_min_out_rate(probs)
            self._matchup_cache[key] = probs
            return probs
        elif batter_empty or pitcher_empty:
            probs = dict(LEAGUE_AVG_PROBS)
            if batter_empty:
                logger.debug(f"Cold-start: batter {bid} has no profile, using league avg")
            if pitcher_empty:
                logger.debug(f"Cold-start: pitcher {pid} has no profile, using league avg")
        elif self._use_ml and self._use_v3:
            # V3: lean features with park/HFA baked in — NO post-hoc adjustments
            probs = self._ml_matchup_v3(batter_profile, pitcher_profile,
                                        batter_bats, pitcher_throws, bid, pid)
            probs = self._enforce_min_out_rate(probs)
            self._matchup_cache[key] = probs
            return probs  # V3: no pitcher variance — reduces noise
        elif self._use_ml and self._use_v2:
            probs = self._ml_matchup_v2(batter_profile, pitcher_profile,
                                        batter_bats, pitcher_throws, bid, pid)
            # V2 model already has L15/L30 momentum features — skipping
            # L7 form post-hoc to avoid double-counting signal
        elif self._use_ml and self._ml_model is not None:
            probs = self._ml_matchup(batter_profile, pitcher_profile,
                                     batter_bats, pitcher_throws, bid, pid)
            probs = self._apply_form_context(probs, batter_profile,
                                             pitcher_profile)
        else:
            b_proj = self._get_batter_proj(batter_id, profiles, pitcher_throws)
            p_proj = self._get_pitcher_proj(pitcher_id, profiles, batter_bats)
            probs = compute_matchup_probs(b_proj, p_proj)

        # Apply park factors, HR calibration, home-field advantage, defense,
        # weather, umpire, and travel adjustments.
        # V2 model has isotonic calibration — skip the HR calibration hack
        hr_mult = 1.0 if self._use_v2 else HR_CALIBRATION_MULT
        probs = apply_park_and_context(probs, self._venue_team, is_home,
                                       hr_calibration_mult=hr_mult,
                                       defense_factor=self._defense_factor,
                                       environment=self._environment)

        # ── Final safety net: enforce minimum out rate ────────────
        # After all adjustments (form, park, defense, weather), ensure the
        # total out rate stays plausible.  Without this, stacking multiple
        # small boosts can push OBP past realistic limits.
        probs = self._enforce_min_out_rate(probs)

        # Cache the BASE probs (before per-sim variance).  Variance is
        # applied cheaply below so the cache stays valid across all sims.
        self._matchup_cache[key] = probs

        # ── Per-sim pitcher ability variance (applied on the fly) ────
        return self._apply_pitcher_variance(probs, pid)

    def _ml_matchup(self, batter_profile: dict, pitcher_profile: dict,
                    batter_bats: str, pitcher_throws: str,
                    bid: str, pid: str) -> Dict[str, float]:
        """Get matchup probabilities from the trained LightGBM model."""
        # Cache batter features
        bkey = f"{bid}_{pitcher_throws}"
        if bkey not in self._ml_batter_feat_cache:
            self._ml_batter_feat_cache[bkey] = extract_batter_features(
                batter_profile, pitcher_throws)
        bat_feats = self._ml_batter_feat_cache[bkey]

        # Cache pitcher features
        pkey = f"{pid}_{batter_bats}"
        if pkey not in self._ml_pitcher_feat_cache:
            self._ml_pitcher_feat_cache[pkey] = extract_pitcher_features(
                pitcher_profile, batter_bats)
        pit_feats = self._ml_pitcher_feat_cache[pkey]

        # Interaction features
        int_feats = extract_interaction_features(bat_feats, pit_feats,
                                                 batter_bats, pitcher_throws)

        # Build feature vector in correct column order
        combined = {**bat_feats, **pit_feats, **int_feats}
        feature_vec = np.array([[combined.get(f, 0.0)
                                 for f in self._ml_feature_names]])

        # Predict probabilities
        raw_probs = self._ml_model.predict(feature_vec)[0]

        # Map to outcome names
        return {CLASS_NAMES[i]: float(raw_probs[i]) for i in range(len(CLASS_NAMES))}

    def _ml_matchup_v2(self, batter_profile: dict, pitcher_profile: dict,
                       batter_bats: str, pitcher_throws: str,
                       bid: str, pid: str) -> Dict[str, float]:
        """Get matchup probabilities from V2 two-stage cascade model."""
        TRIPLE_XBH_RATIO = 0.06

        # Cache batter features (V2)
        bkey = f"{bid}_{pitcher_throws}"
        if bkey not in self._ml_batter_feat_cache:
            self._ml_batter_feat_cache[bkey] = extract_batter_features_v2(
                batter_profile, pitcher_throws)
        bat_feats = self._ml_batter_feat_cache[bkey]

        # Cache pitcher features (V2)
        pkey = f"{pid}_{batter_bats}"
        if pkey not in self._ml_pitcher_feat_cache:
            self._ml_pitcher_feat_cache[pkey] = extract_pitcher_features_v2(
                pitcher_profile, batter_bats)
        pit_feats = self._ml_pitcher_feat_cache[pkey]

        # Cache arsenal matchup features
        mkey = f"{bid}_{pid}_{pitcher_throws}"
        if mkey not in self._ml_arsenal_mx_cache:
            self._ml_arsenal_mx_cache[mkey] = extract_arsenal_matchup_features(
                batter_profile, pitcher_profile, pitcher_throws)
        mx_feats = self._ml_arsenal_mx_cache[mkey]

        # Interaction features (V2)
        int_feats = extract_interaction_features_v2(bat_feats, pit_feats,
                                                    batter_bats, pitcher_throws)

        # Build feature vector
        combined = {**bat_feats, **pit_feats, **mx_feats, **int_feats}

        # Embedding features (if available)
        if self._emb_provider.is_loaded:
            combined.update(self._emb_provider.get_batter_features(bid))
            combined.update(self._emb_provider.get_pitcher_features(pid))

        feature_vec = np.array([[combined.get(f, 0.0)
                                 for f in self._ml_feature_names]])

        # Stage A: K / BB / HBP / BIP
        probs_a = self._ml_model_a.predict(feature_vec)[0]
        # Apply isotonic calibration
        cal_a = np.array([self._ml_cal_a[i].predict([probs_a[i]])[0]
                          for i in range(len(probs_a))])
        cal_a = np.maximum(cal_a, 1e-8)
        cal_a /= cal_a.sum()

        # Guardrail: clamp Stage A to realistic ranges
        cal_a[0] = max(cal_a[0], MIN_K_RATE)     # K floor
        cal_a[1] = min(cal_a[1], MAX_BB_RATE)     # BB ceiling
        cal_a[2] = min(cal_a[2], MAX_HBP_RATE)    # HBP ceiling
        cal_a[3] = 1.0 - cal_a[0] - cal_a[1] - cal_a[2]  # BIP = residual

        # Stage B: HR / XBH / 1B / Out (conditional on BIP)
        probs_b = self._ml_model_b.predict(feature_vec)[0]
        cal_b = np.array([self._ml_cal_b[i].predict([probs_b[i]])[0]
                          for i in range(len(probs_b))])
        cal_b = np.maximum(cal_b, 1e-8)
        cal_b /= cal_b.sum()

        # Guardrail: clamp Stage B to realistic ranges
        cal_b[0] = min(cal_b[0], MAX_BIP_HR)     # HR ceiling on BIP
        cal_b[2] = min(cal_b[2], MAX_BIP_1B)     # 1B ceiling on BIP
        cal_b[3] = max(cal_b[3], MIN_BIP_OUT)    # Out floor on BIP
        # Re-normalise Stage B
        cal_b /= cal_b.sum()

        # Combine: 8-class probabilities
        bip_prob = cal_a[3]
        return {
            'strikeout':  float(cal_a[0]),
            'walk':       float(cal_a[1]),
            'hbp':        float(cal_a[2]),
            'home_run':   float(bip_prob * cal_b[0]),
            'triple':     float(bip_prob * cal_b[1] * TRIPLE_XBH_RATIO),
            'double':     float(bip_prob * cal_b[1] * (1 - TRIPLE_XBH_RATIO)),
            'single':     float(bip_prob * cal_b[2]),
            'field_out':  float(bip_prob * cal_b[3]),
        }

    def _ml_matchup_v3(self, batter_profile: dict, pitcher_profile: dict,
                       batter_bats: str, pitcher_throws: str,
                       bid: str, pid: str) -> Dict[str, float]:
        """V3 single 7-class multinomial — no cascade, no post-hoc."""
        TRIPLE_XBH_RATIO = 0.06

        # Cache batter features (V3)
        bkey = f"{bid}_{pitcher_throws}"
        if bkey not in self._ml_batter_feat_cache:
            self._ml_batter_feat_cache[bkey] = extract_batter_features_v3(
                batter_profile, pitcher_throws)
        bat_feats = self._ml_batter_feat_cache[bkey]

        # Cache pitcher features (V3)
        pkey = f"{pid}_{batter_bats}"
        if pkey not in self._ml_pitcher_feat_cache:
            self._ml_pitcher_feat_cache[pkey] = extract_pitcher_features_v3(
                pitcher_profile, batter_bats)
        pit_feats = self._ml_pitcher_feat_cache[pkey]

        # Arsenal matchup (V3 — top 3 only)
        mkey = f"{bid}_{pid}_{pitcher_throws}"
        if mkey not in self._ml_arsenal_mx_cache:
            self._ml_arsenal_mx_cache[mkey] = extract_arsenal_matchup_features_v3(
                batter_profile, pitcher_profile, pitcher_throws)
        mx_feats = self._ml_arsenal_mx_cache[mkey]

        # Interaction features (V3 — 10 only)
        int_feats = extract_interaction_features_v3(bat_feats, pit_feats,
                                                    batter_bats, pitcher_throws)

        # Context features (park + home/away — replaces post-hoc adjustments)
        ctx_feats = extract_context_features_v3(
            self._venue_team or '', self._is_home_team)

        combined = {**bat_feats, **pit_feats, **mx_feats, **int_feats, **ctx_feats}
        feature_vec = np.array([[combined.get(f, 0.0)
                                 for f in self._ml_feature_names]])

        # Single 7-class prediction: K, BB, HBP, HR, XBH, 1B, field_out
        raw_probs = self._ml_model.predict(feature_vec)[0]

        # Apply isotonic calibrators + re-normalize
        cal = np.array([self._ml_calibrators[i].predict([raw_probs[i]])[0]
                        for i in range(7)])
        cal = np.maximum(cal, 1e-8)
        cal /= cal.sum()

        # Split XBH (class 4) into triple/double
        xbh_prob = cal[4]
        return {
            'strikeout':  float(cal[0]),
            'walk':       float(cal[1]),
            'hbp':        float(cal[2]),
            'home_run':   float(cal[3]),
            'triple':     float(xbh_prob * TRIPLE_XBH_RATIO),
            'double':     float(xbh_prob * (1 - TRIPLE_XBH_RATIO)),
            'single':     float(cal[5]),
            'field_out':  float(cal[6]),
        }

    # ── Script generation ────────────────────────────────────────────────────
    def _build_pa_script(self, outcome: str, context: GameContext) -> list:
        """
        Generate a list of pitch descriptions that lead to the given outcome
        in a realistic number of pitches.

        CRITICAL: Tracks balls/strikes during generation to guarantee the
        game simulator reaches the INTENDED outcome — never accidentally
        hitting 3 strikes (for non-K outcomes) or 4 balls (for non-BB).

        Returns list of str: 'ball', 'called_strike', 'swinging_strike',
         'foul', 'foul_tip', 'hit_by_pitch', 'hit_into_play'
        """
        # Draw pitch count from realistic distribution
        mean_pitches = AVG_PITCHES.get(outcome, 3.5)
        n = max(1, int(np.random.normal(mean_pitches, 1.0) + 0.5))
        n = np.clip(n, 1, 15)

        script = []
        balls = 0
        strikes = 0

        if outcome == 'strikeout':
            # Need to reach exactly 3 strikes on the last pitch.
            for i in range(n):
                if i == n - 1:
                    # Final pitch: must be a strike that makes strikes == 3
                    script.append(np.random.choice(['swinging_strike', 'called_strike'],
                                                    p=[0.6, 0.4]))
                elif strikes == 2:
                    # At 2 strikes: only fouls (don't advance) or balls to extend
                    if balls < 3:
                        script.append(np.random.choice(['foul', 'ball'], p=[0.55, 0.45]))
                        if script[-1] == 'ball':
                            balls += 1
                    else:
                        script.append('foul')  # can't throw more balls (would walk)
                elif strikes < 2 and np.random.random() < 0.5:
                    script.append(np.random.choice(['called_strike', 'swinging_strike'],
                                                    p=[0.5, 0.5]))
                    strikes += 1
                else:
                    if balls < 3:
                        script.append('ball')
                        balls += 1
                    else:
                        script.append('foul')  # can't walk, throw a foul

        elif outcome == 'walk':
            # Need to reach exactly 4 balls on the last pitch.
            for i in range(n):
                if i == n - 1:
                    script.append('ball')
                elif balls == 3:
                    # At 3 balls: only strikes/fouls to extend
                    if strikes < 2:
                        script.append(np.random.choice(['called_strike', 'foul'], p=[0.5, 0.5]))
                        if script[-1] == 'called_strike':
                            strikes += 1
                        else:
                            strikes += 1  # foul at < 2 strikes
                    else:
                        # strikes == 2, can't throw called_strike (would risk K if 3)
                        script.append('foul')  # foul at 2 strikes doesn't advance
                elif balls < 3 and np.random.random() < 0.55:
                    script.append('ball')
                    balls += 1
                else:
                    if strikes < 2:
                        script.append(np.random.choice(['called_strike', 'foul'], p=[0.6, 0.4]))
                        strikes += 1  # both advance at < 2 strikes
                    else:
                        script.append('foul')  # safe at 2 strikes

        elif outcome == 'hbp':
            script = ['hit_by_pitch']

        else:
            # BIP outcomes (single, double, triple, home_run, field_out)
            # Build a count then end with hit_into_play.
            # CRITICAL: never reach 3 strikes or 4 balls before the final pitch.
            for i in range(n):
                if i == n - 1:
                    script.append('hit_into_play')
                else:
                    # Choose a pitch that keeps the count safe
                    can_strike = (strikes < 2)   # max 2 strikes before the BIP
                    can_ball   = (balls < 3)     # max 3 balls before the BIP

                    if can_strike and can_ball:
                        r = np.random.random()
                        if r < 0.35:
                            script.append('ball')
                            balls += 1
                        elif r < 0.55:
                            script.append('called_strike')
                            strikes += 1
                        elif r < 0.80:
                            script.append('foul')
                            strikes += 1  # foul at < 2 strikes advances
                        else:
                            script.append('swinging_strike')
                            strikes += 1
                    elif can_ball and not can_strike:
                        # At 2 strikes: balls or fouls (fouls don't advance at 2)
                        if np.random.random() < 0.45:
                            script.append('ball')
                            balls += 1
                        else:
                            script.append('foul')  # stays at 2 strikes
                    elif can_strike and not can_ball:
                        # At 3 balls: strikes or fouls only
                        r = np.random.random()
                        if r < 0.40:
                            script.append('called_strike')
                            strikes += 1
                        elif r < 0.70:
                            script.append('foul')
                            strikes += 1  # safe since strikes < 2
                        else:
                            script.append('swinging_strike')
                            strikes += 1
                    else:
                        # At 2 strikes AND 3 balls: only fouls are safe
                        script.append('foul')

        return script

    # ── 4-method pipeline interface ──────────────────────────────────────────
    def predict_pitch_characteristics(self, context: GameContext,
                                      profiles: dict) -> ComprehensivePitchPrediction:
        """Stage 1a: Generate pitch characteristics.

        On the first pitch of a PA, we pre-determine the full PA outcome and
        build a script.  The pitch prediction itself is a lightweight stub
        (the game sim only reads plate_x/plate_z for zone display).
        """
        batter_id = context.batter_id
        pitcher_id = context.pitcher_id
        pa_key = (batter_id, pitcher_id)

        if context.pitch_count_in_at_bat == 0:
            # ── New PA: determine outcome ────────────────────────────────
            probs = self._get_matchup(batter_id, pitcher_id, profiles)
            tto = int(getattr(context, 'times_through_order', 1) or 1)
            probs = apply_tto_adjustment(probs, tto)
            outcomes = list(probs.keys())
            weights = np.array([probs[o] for o in outcomes])
            weights /= weights.sum()  # safety normalise
            chosen = np.random.choice(outcomes, p=weights)

            script = self._build_pa_script(chosen, context)
            self._pa_script[pa_key] = {
                'outcome': chosen,
                'script': script,
                'pitch_idx': 0,
            }

        # Return a minimal pitch prediction
        pid = str(pitcher_id)
        pitcher_profile = profiles.get('pitchers', {}).get(pid, {})
        arsenal = pitcher_profile.get('pitch_arsenal', {})
        pitch_type = 'FF'
        speed = 93.0
        if arsenal:
            # Pick a random pitch type weighted by usage
            types = list(arsenal.keys())
            usages = [arsenal[t].get('usage', 1) for t in types]
            total_u = sum(usages)
            if total_u > 0:
                pitch_type = np.random.choice(types, p=[u/total_u for u in usages])
                speed = arsenal[pitch_type].get('avg_release_speed', 93.0)

        return ComprehensivePitchPrediction(
            pitch_type=pitch_type,
            release_speed=speed,
            release_spin_rate=2200.0,
            spin_axis=200.0,
            pfx_x=0.0, pfx_z=0.0,
            release_pos_x=0.0, release_pos_y=55.0, release_pos_z=6.0,
            release_extension=6.0,
            vx0=0.0, vy0=-130.0, vz0=0.0,
            ax=0.0, ay=25.0, az=-15.0,
            plate_x=np.random.normal(0, 0.5),
            plate_z=np.random.normal(2.5, 0.5),
        )

    def predict_plate_discipline(self, context: GameContext, profiles: dict,
                                  pitch_pred: ComprehensivePitchPrediction
                                  ) -> PlateDisciplinePrediction:
        """Stage 1b: Return the next scripted pitch outcome."""
        pa_key = (context.batter_id, context.pitcher_id)
        state = self._pa_script.get(pa_key)

        if state is None:
            # Shouldn't happen, but safety fallback
            return PlateDisciplinePrediction(
                description='ball', outcome_type='ball',
                outcome_probabilities={'ball': 1.0})

        idx = state['pitch_idx']
        script = state['script']

        if idx < len(script):
            desc = script[idx]
            state['pitch_idx'] = idx + 1
        else:
            # Script exhausted — force the outcome
            outcome = state['outcome']
            if outcome == 'strikeout':
                desc = 'swinging_strike'
            elif outcome == 'walk':
                desc = 'ball'
            elif outcome == 'hbp':
                desc = 'hit_by_pitch'
            else:
                desc = 'hit_into_play'

        return PlateDisciplinePrediction(
            description=desc,
            outcome_type=desc,
            outcome_probabilities={desc: 1.0},
        )

    def predict_batted_ball_physics(self, context: GameContext, profiles: dict,
                                     pitch_pred: ComprehensivePitchPrediction
                                     ) -> Optional[ComprehensivePhysicsPrediction]:
        """Stage 2: Generate batted ball physics for BIP outcomes."""
        pa_key = (context.batter_id, context.pitcher_id)
        state = self._pa_script.get(pa_key)
        if state is None:
            return None

        outcome = state['outcome']

        # Generate EV/LA based on outcome type
        # These are calibrated to produce the correct distributions
        if outcome == 'home_run':
            ev = np.random.normal(104.0, 3.5)
            la = np.random.normal(28.0, 5.0)
            dist = max(350, ev * 4.2 - la * 0.3 + np.random.normal(0, 15))
        elif outcome == 'triple':
            ev = np.random.normal(98.0, 4.0)
            la = np.random.normal(15.0, 8.0)
            dist = np.random.normal(310, 30)
        elif outcome == 'double':
            ev = np.random.normal(97.0, 5.0)
            la = np.random.normal(18.0, 10.0)
            dist = np.random.normal(280, 35)
        elif outcome == 'single':
            ev = np.random.normal(90.0, 8.0)
            la = np.random.normal(8.0, 15.0)
            dist = np.random.normal(200, 50)
        else:  # field_out
            ev = np.random.normal(85.0, 10.0)
            la = np.random.normal(20.0, 20.0)
            dist = np.random.normal(220, 60)

        spray = np.random.normal(0, 15)
        # Convert spray angle + distance to hit coordinates
        spray_rad = math.radians(spray)
        hc_x = 125.0 + dist * 0.4 * math.sin(spray_rad)
        hc_y = 200.0 - dist * 0.4 * math.cos(spray_rad)

        return ComprehensivePhysicsPrediction(
            launch_speed=ev,
            launch_angle=la,
            launch_speed_angle=6.0,
            spray_angle=spray,
            hit_distance_sc=dist,
            hc_x=hc_x,
            hc_y=hc_y,
        )

    def predict_final_outcome(self, context: GameContext,
                               physics: ComprehensivePhysicsPrediction,
                               profiles: dict) -> Optional[ComprehensiveFinalOutcome]:
        """Stage 3: Return the pre-determined outcome."""
        pa_key = (context.batter_id, context.pitcher_id)
        state = self._pa_script.get(pa_key)
        if state is None:
            return ComprehensiveFinalOutcome(
                events='field_out', effective_speed=90.0,
                estimated_ba_using_speedangle=0.0,
                estimated_slg_using_speedangle=0.0,
                estimated_woba_using_speedangle=0.0,
                outcome_probabilities={'field_out': 1.0})

        outcome = state['outcome']

        # Map outcome to xBA/xSLG estimates
        ba_map = {'home_run': 1.0, 'triple': 1.0, 'double': 1.0,
                  'single': 1.0, 'field_out': 0.0}
        slg_map = {'home_run': 4.0, 'triple': 3.0, 'double': 2.0,
                   'single': 1.0, 'field_out': 0.0}

        return ComprehensiveFinalOutcome(
            events=outcome,
            effective_speed=physics.launch_speed if physics else 90.0,
            estimated_ba_using_speedangle=ba_map.get(outcome, 0.0),
            estimated_slg_using_speedangle=slg_map.get(outcome, 0.0),
            estimated_woba_using_speedangle=0.3,
            outcome_probabilities={outcome: 1.0},
        )
