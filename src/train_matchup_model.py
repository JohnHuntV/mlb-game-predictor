"""
Train an ML Matchup Model for PA Outcome Prediction
=====================================================
Trains a LightGBM multiclass classifier that predicts PA outcome probabilities
from batter + pitcher profile feature vectors.

Target classes: strikeout, walk, hbp, home_run, triple, double, single, field_out

Features are extracted from the enriched player profiles (season_stats, splits,
swing_metrics, vs_pitch_type, count_bin_performance for batters; season_stats,
vs_handedness, pitch_arsenal aggregates for pitchers).

The model learns matchup interaction effects that hand-tuned formulas miss:
e.g., a high-spin fastball pitcher vs a batter who struggles with high fastballs.
"""

import json
import logging
import pickle
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, classification_report

logging.basicConfig(level=logging.INFO, format='%(message)s')
log = logging.getLogger(__name__)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Constants
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTCOME_MAP = {
    'strikeout': 0, 'strikeout_double_play': 0,
    'walk': 1, 'intent_walk': 1,
    'hit_by_pitch': 2,
    'home_run': 3,
    'triple': 4,
    'double': 5,
    'single': 6,
    # Everything else is a field_out
    'field_out': 7, 'force_out': 7, 'grounded_into_double_play': 7,
    'sac_fly': 7, 'sac_bunt': 7, 'fielders_choice': 7,
    'fielders_choice_out': 7, 'double_play': 7,
    'field_error': 7, 'sac_fly_double_play': 7, 'triple_play': 7,
}
CLASS_NAMES = ['strikeout', 'walk', 'hbp', 'home_run', 'triple', 'double', 'single', 'field_out']
N_CLASSES = len(CLASS_NAMES)

# Primary pitch types to extract arsenal features for
PRIMARY_PITCHES = ['FF', 'SI', 'SL', 'CH', 'CU', 'FC', 'ST', 'KC', 'FS', 'SV']

DATA_DIR = Path(__file__).parent
PROFILES_DIR = DATA_DIR / 'updated_player_profiles'
CHECKPOINT_DIR = DATA_DIR / 'profile_checkpoints'


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Feature extraction from profiles
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def extract_batter_features(profile: dict, pitcher_throws: str) -> dict:
    """Extract ~75 features from a batter profile."""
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
    fc = cbp.get('full_count', {})

    # Platoon-adjusted rates (prefer splits, fall back to season)
    k_pct = sp.get('K_pct', ss.get('K_pct', 0.224))
    bb_pct = sp.get('BB_pct', ss.get('BB_pct', 0.083))
    avg = sp.get('AVG', ss.get('AVG', 0.243))
    slg = sp.get('SLG', ss.get('SLG', 0.400))
    iso = sp.get('ISO', ss.get('ISO', 0.157))
    woba = sp.get('wOBA', ss.get('wOBA', 0.310))

    # Vs pitch type data (all pitch types the batter has faced)
    vpt = profile.get('vs_pitch_type', {})
    ff = vpt.get('FF', {})
    ff_hand = ff.get(f'vs_{pitcher_throws}HP', ff)
    sl = vpt.get('SL', {})
    sl_hand = sl.get(f'vs_{pitcher_throws}HP', sl)
    ch = vpt.get('CH', {})
    ch_hand = ch.get(f'vs_{pitcher_throws}HP', ch)
    cu = vpt.get('CU', {})
    cu_hand = cu.get(f'vs_{pitcher_throws}HP', cu)
    si = vpt.get('SI', {})
    si_hand = si.get(f'vs_{pitcher_throws}HP', si)
    fc = vpt.get('FC', {})
    fc_hand = fc.get(f'vs_{pitcher_throws}HP', fc)
    st = vpt.get('ST', {})
    st_hand = st.get(f'vs_{pitcher_throws}HP', st)

    # Recent performance
    rp = profile.get('recent_performance', {})
    l30 = rp.get('L30', {})
    l30_vs = rp.get(f'L30_vs_{pitcher_throws}HP', {})
    l30_mom = rp.get('L30_momentum', {})

    feats = {
        # ── Season stats (regress anchor) ──
        'bat_pa': pa,
        'bat_k_pct': k_pct,
        'bat_bb_pct': bb_pct,
        'bat_avg': avg,
        'bat_slg': slg,
        'bat_iso': iso,
        'bat_woba': woba,
        'bat_obp': sp.get('OBP', ss.get('OBP', 0.316)),
        'bat_babip': trad.get('BABIP', ss.get('BABIP', 0.296)),
        'bat_power_factor': trad.get('power_factor', 1.0),

        # ── Swing mechanics ──
        'bat_avg_ev': sw.get('avg_exit_velocity', 87.0),
        'bat_avg_la': sw.get('avg_launch_angle', 12.0),
        'bat_max_ev': sw.get('max_exit_velocity', 95.0),
        'bat_ev_90th': sw.get('ev_90th_percentile', None) or (sw.get('max_exit_velocity', 95.0) * 0.95),
        'bat_bat_speed': sw.get('avg_bat_speed', None) or 70.0,
        'bat_swing_tilt': sw.get('avg_swing_path_tilt', None) or 30.0,
        'bat_attack_angle': sw.get('avg_attack_angle', None) or 10.0,
        'bat_std_ev': sw.get('std_exit_velocity', None) or 12.0,
        'bat_std_la': sw.get('std_launch_angle', None) or 18.0,
        'bat_std_bat_speed': sw.get('std_bat_speed', None) or 5.0,
        'bat_spray_var': sw.get('spray_variance', None) or 40.0,
        'bat_la_90th': sw.get('la_90th_percentile', None) or 30.0,
        'bat_la_10th': sw.get('la_10th_percentile', None) or -10.0,

        # ── Plate discipline ──
        'bat_zone_swing': sz.get('zone_swing_rate', 0.70),
        'bat_chase_rate': sz.get('chase_rate', 0.28),
        'bat_zone_contact': sz.get('zone_contact_rate', 0.82),

        # ── Count leverage ──
        'bat_hc_avg': hc.get('AVG', 0.300),
        'bat_hc_slg': hc.get('SLG', 0.500),
        'bat_hc_k_pct': hc.get('K_pct', 0.15),
        'bat_pc_avg': pc.get('AVG', 0.180),
        'bat_pc_k_pct': pc.get('K_pct', 0.35),
        'bat_nc_ev': nc.get('avg_exit_velocity', sw.get('avg_exit_velocity', 87.0)),
        'bat_nc_hard_hit': nc.get('hard_hit_rate', None) or 0.35,
        'bat_nc_whiff': nc.get('whiff_rate', None) or 0.22,
        'bat_fc_avg': cbp.get('full_count', {}).get('AVG', 0.230),
        'bat_fc_k_pct': cbp.get('full_count', {}).get('K_pct', 0.30),

        # ── Vs fastball (FF) ──
        'bat_vs_ff_avg': ff_hand.get('AVG', 0.250),
        'bat_vs_ff_whiff': ff_hand.get('whiff_rate', ff.get('whiff_rate', 0.20)),
        'bat_vs_ff_ev': ff_hand.get('avg_exit_velocity', ff.get('avg_exit_velocity', None) or 88.0),
        'bat_vs_ff_iso': ff_hand.get('ISO', ff.get('ISO', iso)),
        'bat_vs_ff_slg': ff_hand.get('SLG', ff.get('SLG', slg)),

        # ── Vs slider (SL) ──
        'bat_vs_sl_avg': sl_hand.get('AVG', 0.220),
        'bat_vs_sl_whiff': sl_hand.get('whiff_rate', sl.get('whiff_rate', 0.30)),
        'bat_vs_sl_iso': sl_hand.get('ISO', sl.get('ISO', iso * 0.8)),

        # ── Vs changeup (CH) ──
        'bat_vs_ch_avg': ch_hand.get('AVG', 0.230),
        'bat_vs_ch_whiff': ch_hand.get('whiff_rate', ch.get('whiff_rate', 0.28)),
        'bat_vs_ch_iso': ch_hand.get('ISO', ch.get('ISO', iso * 0.8)),

        # ── Vs curveball (CU) ──
        'bat_vs_cu_avg': cu_hand.get('AVG', cu.get('AVG', 0.220)),
        'bat_vs_cu_whiff': cu_hand.get('whiff_rate', cu.get('whiff_rate', 0.32)),

        # ── Vs sinker (SI) ──
        'bat_vs_si_avg': si_hand.get('AVG', si.get('AVG', 0.260)),
        'bat_vs_si_iso': si_hand.get('ISO', si.get('ISO', iso * 0.9)),

        # ── Vs cutter (FC) ──
        'bat_vs_fc_avg': fc_hand.get('AVG', fc.get('AVG', 0.240)),
        'bat_vs_fc_whiff': fc_hand.get('whiff_rate', fc.get('whiff_rate', 0.25)),

        # ── Vs sweeper (ST) ──
        'bat_vs_st_avg': st_hand.get('AVG', st.get('AVG', 0.210)),
        'bat_vs_st_whiff': st_hand.get('whiff_rate', st.get('whiff_rate', 0.33)),

        # ── Hit type rates ──
        'bat_hr_rate': ss.get('HR', 0) / pa if pa > 30 else 0.031,
        'bat_2b_rate': ss.get('2B', 0) / pa if pa > 30 else 0.044,
        'bat_3b_rate': ss.get('3B', 0) / pa if pa > 30 else 0.004,
        'bat_1b_rate': ss.get('1B', 0) / pa if pa > 30 else 0.147,

        # ── Recent form (L30) ──
        'bat_l30_avg': l30.get('AVG', avg),
        'bat_l30_iso': l30.get('ISO', iso),
        'bat_l30_k_pct': l30.get('K_pct', k_pct),
        'bat_l30_bb_pct': l30.get('BB_pct', bb_pct),
        'bat_l30_woba': l30.get('wOBA', woba),
        'bat_l30_vs_hand_avg': l30_vs.get('AVG', l30.get('AVG', avg)),
        'bat_l30_vs_hand_iso': l30_vs.get('ISO', l30.get('ISO', iso)),

        # ── Momentum (L30 vs season ratio) ──
        'bat_mom_avg': l30_mom.get('AVG_Recent_vs_Season_Ratio', 1.0),
        'bat_mom_slg': l30_mom.get('SLG_Recent_vs_Season_Ratio', 1.0),
        'bat_mom_k': l30_mom.get('K_pct_Recent_vs_Season_Ratio', 1.0),
        'bat_mom_iso': l30_mom.get('ISO_Recent_vs_Season_Ratio', 1.0),
    }
    return feats


def extract_pitcher_features(profile: dict, batter_bats: str) -> dict:
    """Extract ~75 features from a pitcher profile."""
    ss = profile.get('season_stats', {})
    pa = ss.get('PA', 0)

    # Vs handedness split
    hand_key = 'vs_LHB' if batter_bats == 'L' else 'vs_RHB'
    vh = profile.get('splits', {}).get(hand_key,
         profile.get('vs_handedness', {}).get(hand_key, {}))

    # Pitch arsenal
    arsenal = profile.get('pitch_arsenal', {})

    # Find primary fastball (FF, SI, FC)
    fb_types = ['FF', 'SI', 'FC']
    primary_fb = {}
    primary_fb_type = 'FF'
    for ft in fb_types:
        if ft in arsenal:
            u = arsenal[ft].get('usage_rate', arsenal[ft].get('usage_pct', 0))
            if not primary_fb or u > primary_fb.get('usage_rate', primary_fb.get('usage_pct', 0)):
                primary_fb = arsenal[ft]
                primary_fb_type = ft

    # Find primary breaking ball (SL, CU, ST, KC, SV)
    brk_types = ['SL', 'CU', 'ST', 'KC', 'SV']
    primary_brk = {}
    for ft in brk_types:
        if ft in arsenal:
            u = arsenal[ft].get('usage_rate', arsenal[ft].get('usage_pct', 0))
            if not primary_brk or u > primary_brk.get('usage_rate', primary_brk.get('usage_pct', 0)):
                primary_brk = arsenal[ft]

    # Find primary offspeed (CH, FS)
    off_types = ['CH', 'FS']
    primary_off = {}
    for ft in off_types:
        if ft in arsenal:
            u = arsenal[ft].get('usage_rate', arsenal[ft].get('usage_pct', 0))
            if not primary_off or u > primary_off.get('usage_rate', primary_off.get('usage_pct', 0)):
                primary_off = arsenal[ft]

    # Fatigue (TTO)
    fat = profile.get('fatigue_patterns', {})
    tto1 = fat.get('times_through_first_time', {})
    tto2 = fat.get('times_through_second_time', {})
    tto3 = fat.get('times_through_third_time_plus', {})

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
    l30 = rp.get('L30', {})
    l30_vs = rp.get(f'L30_{hand_key}', {})
    l30_mom = rp.get('L30_momentum', {})

    # Per-pitch vs hand
    fb_vs = primary_fb.get(hand_key, primary_fb) if primary_fb else {}
    brk_vs = primary_brk.get(hand_key, primary_brk) if primary_brk else {}
    off_vs = primary_off.get(hand_key, primary_off) if primary_off else {}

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

        # ── Vs handedness (6 features) ──
        'pit_vs_hand_k_pct': vh.get('K_pct', ss.get('K_pct', 0.224)),
        'pit_vs_hand_bb_pct': vh.get('BB_pct', ss.get('BB_pct', 0.083)),
        'pit_vs_hand_opp_avg': vh.get('opp_AVG', ss.get('opp_AVG', 0.243)),
        'pit_vs_hand_opp_slg': vh.get('opp_SLG', ss.get('opp_SLG', 0.400)),
        'pit_vs_hand_hr_per_9': vh.get('HR_per_9', ss.get('HR_per_9', 1.2)),
        'pit_vs_hand_iso': vh.get('ISO', max(vh.get('opp_SLG', ss.get('opp_SLG', 0.400)) - vh.get('opp_AVG', ss.get('opp_AVG', 0.243)), 0.0)),
        'pit_vs_hand_woba': vh.get('wOBA', vh.get('opp_wOBA', ss.get('opp_wOBA', 0.310))),
        'pit_vs_hand_fip': vh.get('FIP', ss.get('FIP', 4.00)),

        # ── Primary fastball ──
        'pit_fb_velo': primary_fb.get('avg_velocity', primary_fb.get('avg_release_speed', 93.0)),
        'pit_fb_spin': primary_fb.get('spin_rate', primary_fb.get('avg_release_spin_rate', 2200)),
        'pit_fb_ivb': primary_fb.get('induced_vertical_break',
                       primary_fb.get('location_induced_vertical_break',
                       primary_fb.get('avg_pfx_z', 15.0))),
        'pit_fb_hmov': primary_fb.get('horizontal_break',
                       primary_fb.get('location_horizontal_break',
                       abs(primary_fb.get('avg_pfx_x', 8.0)))),
        'pit_fb_usage': primary_fb.get('usage_rate', primary_fb.get('usage_pct', 0.50)),
        'pit_fb_whiff': primary_fb.get('whiff_rate', primary_fb.get('metrics_whiff_rate', 0.20)),
        'pit_fb_whiff_vs_hand': fb_vs.get('whiff_rate', fb_vs.get('metrics_whiff_rate', 0.20)),
        'pit_fb_zone_rate': primary_fb.get('zone_rate', primary_fb.get('metrics_zone_rate',
                            primary_fb.get('location_zone_rate', 0.48))),
        'pit_fb_chase_rate': primary_fb.get('chase_rate', primary_fb.get('metrics_chase_rate',
                             primary_fb.get('location_chase_rate', 0.24))),
        'pit_fb_stuff': primary_fb.get('movement_stuff_score', 0.0),
        'pit_fb_cmd': primary_fb.get('movement_command_score', 0.0),

        # ── Primary breaking ball ──
        'pit_brk_velo': primary_brk.get('avg_velocity', primary_brk.get('avg_release_speed', 83.0)),
        'pit_brk_hmov': primary_brk.get('horizontal_break',
                        primary_brk.get('location_horizontal_break',
                        abs(primary_brk.get('avg_pfx_x', 5.0)))),
        'pit_brk_ivb': primary_brk.get('induced_vertical_break',
                       primary_brk.get('location_induced_vertical_break',
                       primary_brk.get('avg_pfx_z', -2.0))),
        'pit_brk_usage': primary_brk.get('usage_rate', primary_brk.get('usage_pct', 0.25)),
        'pit_brk_whiff': primary_brk.get('whiff_rate', primary_brk.get('metrics_whiff_rate', 0.30)),
        'pit_brk_whiff_vs_hand': brk_vs.get('whiff_rate', brk_vs.get('metrics_whiff_rate', 0.30)),
        'pit_brk_stuff': primary_brk.get('movement_stuff_score', 0.0),

        # ── Primary offspeed ──
        'pit_off_usage': primary_off.get('usage_rate', primary_off.get('usage_pct', 0.10)),
        'pit_off_velo_diff': (primary_fb.get('avg_velocity', primary_fb.get('avg_release_speed', 93.0))
                              - primary_off.get('avg_velocity', primary_off.get('avg_release_speed', 85.0))),
        'pit_off_whiff': primary_off.get('whiff_rate', primary_off.get('metrics_whiff_rate', 0.28)),
        'pit_off_whiff_vs_hand': off_vs.get('whiff_rate', off_vs.get('metrics_whiff_rate', 0.28)),

        # ── Arsenal breadth ──
        'pit_n_pitches': sum(1 for p in arsenal.values()
                            if isinstance(p, dict) and
                            (p.get('usage_rate', 0) > 0.05 or p.get('usage_pct', 0) > 0.05)),

        # ── Strike zone command ──
        'pit_zone_pct': szp.get('zone_pct', 0.45),
        'pit_f_strike_pct': szp.get('first_pitch_strike_pct', 0.60),
        'pit_edge_pct': szp.get('edge_pct', 0.30),

        # ── Traditional stats ──
        'pit_gb_fb_ratio': trad.get('GB_FB_ratio', 1.0),
        'pit_k_bb_ratio': trad.get('K_BB_ratio', ss.get('K_pct', 0.224) / max(ss.get('BB_pct', 0.083), 0.01)),

        # ── TTO degradation ──
        'pit_tto1_k_pct': tto1.get('K_pct', ss.get('K_pct', 0.224)),
        'pit_tto1_opp_slg': tto1.get('opp_SLG', ss.get('opp_SLG', 0.380)),
        'pit_tto2_k_pct': tto2.get('K_pct', ss.get('K_pct', 0.210)),
        'pit_tto3_k_pct': tto3.get('K_pct', ss.get('K_pct', 0.200)),
        'pit_tto3_hr_per_9': tto3.get('HR_per_9', ss.get('HR_per_9', 1.4)),
        'pit_tto3_opp_slg': tto3.get('opp_SLG', ss.get('opp_SLG', 0.430)),
        'pit_tto3_opp_avg': tto3.get('opp_AVG', ss.get('opp_AVG', 0.260)),

        # ── Count leverage ──
        'pit_ahead_k_pct': p_ahead.get('K_pct', 0.35),
        'pit_ahead_opp_avg': p_ahead.get('opp_AVG', 0.200),
        'pit_behind_opp_avg': h_ahead.get('opp_AVG', 0.280),
        'pit_behind_bb_pct': h_ahead.get('BB_pct', 0.15),
        'pit_fc_k_pct': f_count.get('K_pct', 0.28),
        'pit_fc_bb_pct': f_count.get('BB_pct', 0.12),

        # ── Hard contact allowed ──
        'pit_hard_hit_rate': p_ahead.get('hard_hit_rate', n_count.get('hard_hit_rate', 0.35)),

        # ── Hit type rates allowed ──
        'pit_hr_rate': ss.get('HR', 0) / pa if pa > 30 else 0.031,

        # ── Recent form (L30) ──
        'pit_l30_k_pct': l30.get('K_pct', ss.get('K_pct', 0.224)),
        'pit_l30_opp_avg': l30.get('opp_AVG', ss.get('opp_AVG', 0.243)),
        'pit_l30_hr_per_9': l30.get('HR_per_9', ss.get('HR_per_9', 1.2)),
        'pit_l30_fip': l30.get('FIP', ss.get('FIP', 4.00)),
        'pit_l30_vs_hand_avg': l30_vs.get('opp_AVG', l30.get('opp_AVG', ss.get('opp_AVG', 0.243))),
        'pit_l30_vs_hand_k_pct': l30_vs.get('K_pct', l30.get('K_pct', ss.get('K_pct', 0.224))),

        # ── Momentum ──
        'pit_mom_k': l30_mom.get('K_pct_Recent_vs_Season_Ratio', 1.0),
        'pit_mom_whip': l30_mom.get('WHIP_Recent_vs_Season_Ratio', 1.0),
        'pit_mom_opp_slg': l30_mom.get('opp_SLG_Recent_vs_Season_Ratio',
                           l30_mom.get('SLG_Recent_vs_Season_Ratio', 1.0)),
    }
    return feats


def extract_interaction_features(bat_feats: dict, pit_feats: dict,
                                  batter_bats: str, pitcher_throws: str) -> dict:
    """Compute ~20 explicit interaction features the model might struggle to learn."""
    return {
        # Platoon advantage: 1 = batter has platoon advantage (L vs R or R vs L)
        'platoon_adv': 1.0 if batter_bats != pitcher_throws else 0.0,

        # K mismatch: positive = pitcher K-dominant matchup
        'k_mismatch': pit_feats['pit_k_pct'] - bat_feats['bat_k_pct'],

        # Power vs stuff: batter ISO × pitcher HR_per_9
        'power_stuff': bat_feats['bat_iso'] * pit_feats['pit_hr_per_9'],

        # Power matchup: top-end EV vs pitcher HR vulnerability
        'ev90_x_hr_rate': bat_feats['bat_ev_90th'] * pit_feats['pit_hr_rate'],

        # Bat speed vs pitcher stuff quality
        'bat_speed_x_velo': bat_feats['bat_bat_speed'] * pit_feats['pit_fb_velo'] / 10000.0,

        # Discipline vs command: chase rate gap
        'discipline_gap': bat_feats['bat_chase_rate'] - (1.0 - pit_feats.get('pit_vs_hand_bb_pct', 0.08)),

        # Velo impact: batter EV vs pitcher fastball velo
        'ev_velo_ratio': bat_feats['bat_avg_ev'] / max(pit_feats['pit_fb_velo'], 80.0),

        # Contact skill vs whiff ability
        'contact_whiff': bat_feats['bat_zone_contact'] - pit_feats['pit_fb_whiff_vs_hand'],

        # ISO matchup: batter ISO vs pitcher ISO-allowed
        'iso_matchup': bat_feats['bat_iso'] + pit_feats['pit_opp_iso'],

        # ── NEW: Stuff-quality interactions ──
        # Batter whiff tendency vs pitcher stuff score
        'whiff_vs_stuff': bat_feats['bat_nc_whiff'] * pit_feats['pit_fb_stuff'],

        # Breaking ball matchup: batter whiff vs breaking stuff
        'bat_whiff_x_brk_stuff': bat_feats['bat_nc_whiff'] * pit_feats['pit_brk_stuff'],

        # Zone command vs plate discipline: pitcher zone pct vs batter chase
        'zone_cmd_vs_discipline': pit_feats['pit_zone_pct'] - bat_feats['bat_chase_rate'],

        # First-pitch strike pressure: pitcher f-strike pct vs batter aggression
        'fstrike_vs_swing': pit_feats['pit_f_strike_pct'] * bat_feats['bat_zone_swing'],

        # Ground ball tendency matchup
        'gb_fb_vs_la': pit_feats['pit_gb_fb_ratio'] * bat_feats.get('bat_la_10th', 0.0),

        # Recent form interaction: both players' momentum
        'form_momentum': bat_feats.get('bat_mom_avg', 1.0) * pit_feats.get('pit_mom_k', 1.0),

        # Pitch mix vs bat weakness: velo diff impact on batter EV
        'velo_diff_impact': pit_feats['pit_off_velo_diff'] * (1.0 - bat_feats['bat_zone_contact']),

        # Hard-hit matchup: batter hard-hit rate vs pitcher hard-hit-allowed
        'hard_hit_matchup': bat_feats['bat_nc_hard_hit'] - pit_feats['pit_hard_hit_rate'],

        # Walk tendency matchup: batter BB% × pitcher BB%
        'walk_matchup': bat_feats['bat_bb_pct'] * pit_feats['pit_bb_pct'],

        # wOBA gap: batter wOBA vs pitcher wOBA-allowed
        'woba_gap': bat_feats['bat_woba'] - pit_feats['pit_opp_woba'],

        # vs-hand specificity: batter vs-hand ISO × pitcher vs-hand ISO-allowed
        'vs_hand_iso_matchup': bat_feats.get('bat_vs_hand_iso', bat_feats['bat_iso']) * pit_feats['pit_vs_hand_iso'],
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Build training dataset
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def load_profiles():
    """Load batter and pitcher profiles."""
    with open(PROFILES_DIR / 'final_batter_profiles.json') as f:
        bd = json.load(f)
        bd = bd.get('batter_profiles', bd)

    with open(PROFILES_DIR / 'final_pitcher_profiles.json') as f:
        pd_data = json.load(f)
        pd_data = pd_data.get('pitcher_profiles', pd_data)

    log.info(f"Loaded {len(bd)} batter profiles, {len(pd_data)} pitcher profiles")
    return bd, pd_data


def build_training_data(bd: dict, pd_data: dict,
                        date_start: str = None, date_end: str = None) -> tuple:
    """
    Build feature matrix and label vector from Statcast PAs.

    For each PA-ending event in the CSV:
      1. Look up batter and pitcher profiles
      2. Extract feature vectors
      3. Map the event to one of 8 outcome classes

    Args:
        date_start: Optional YYYY-MM-DD lower bound on game_date (inclusive)
        date_end:   Optional YYYY-MM-DD upper bound on game_date (inclusive)
    """
    usecols = ['batter', 'pitcher', 'events', 'stand', 'p_throws']
    if date_start or date_end:
        usecols.append('game_date')

    log.info("Loading Statcast data...")
    df = pd.read_csv(
        DATA_DIR / 'combined_statcast_2024_2025.csv',
        usecols=usecols,
        low_memory=False,
    )

    if date_start or date_end:
        before = len(df)
        if date_start:
            df = df[df['game_date'] >= date_start]
        if date_end:
            df = df[df['game_date'] <= date_end]
        log.info(f"Training date filter [{date_start or '...'} — {date_end or '...'}]: "
                 f"{before:,} → {len(df):,} rows")

    # Filter to PA-ending events with known outcome mapping
    pa_df = df[df['events'].isin(OUTCOME_MAP.keys())].copy()
    pa_df['label'] = pa_df['events'].map(OUTCOME_MAP)
    log.info(f"PA events with valid mapping: {len(pa_df):,}")

    # Pre-cache feature vectors (keyed by player_id × hand)
    batter_feat_cache = {}
    pitcher_feat_cache = {}

    rows = []
    labels = []
    skipped = 0

    for _, row in pa_df.iterrows():
        bid = str(int(row['batter']))
        pid = str(int(row['pitcher']))

        if bid not in bd or pid not in pd_data:
            skipped += 1
            continue

        stand = row.get('stand', 'R')
        p_throws = row.get('p_throws', 'R')
        if stand == 'S':
            stand = 'L' if p_throws == 'R' else 'R'

        # Cache batter features
        bkey = f"{bid}_{p_throws}"
        if bkey not in batter_feat_cache:
            batter_feat_cache[bkey] = extract_batter_features(bd[bid], p_throws)
        bat_feats = batter_feat_cache[bkey]

        # Cache pitcher features
        pkey = f"{pid}_{stand}"
        if pkey not in pitcher_feat_cache:
            pitcher_feat_cache[pkey] = extract_pitcher_features(pd_data[pid], stand)
        pit_feats = pitcher_feat_cache[pkey]

        # Interaction features
        int_feats = extract_interaction_features(bat_feats, pit_feats, stand, p_throws)

        # Combine
        combined = {**bat_feats, **pit_feats, **int_feats}
        rows.append(combined)
        labels.append(row['label'])

    log.info(f"Built {len(rows):,} training samples ({skipped:,} skipped — missing profiles)")

    X = pd.DataFrame(rows)
    y = np.array(labels, dtype=np.int32)

    # Fill NaN with 0 (missing profile fields)
    X = X.fillna(0.0)

    return X, y


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Train model
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def train_model(X: pd.DataFrame, y: np.ndarray):
    """Train LightGBM multiclass model with early stopping."""

    class_counts = np.bincount(y, minlength=N_CLASSES)
    log.info(f"Class distribution: {dict(zip(CLASS_NAMES, class_counts))}")
    log.info(f"Class rates: {dict(zip(CLASS_NAMES, class_counts / len(y)))}")

    # NO class weights — we want the model to learn the natural distribution
    # so that predicted probabilities are well-calibrated to actual rates.

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y,
    )

    log.info(f"Train: {len(X_train):,}  Val: {len(X_val):,}")
    log.info(f"Features: {X_train.shape[1]}")

    dtrain = lgb.Dataset(X_train, label=y_train)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

    params = {
        'objective': 'multiclass',
        'num_class': N_CLASSES,
        'metric': 'multi_logloss',
        'learning_rate': 0.05,
        'num_leaves': 127,
        'max_depth': 8,
        'min_child_samples': 100,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'lambda_l1': 0.05,
        'lambda_l2': 0.5,
        'verbose': -1,
        'seed': 42,
    }

    callbacks = [
        lgb.early_stopping(100),
        lgb.log_evaluation(100),
    ]

    model = lgb.train(
        params, dtrain,
        num_boost_round=2000,
        valid_sets=[dval],
        valid_names=['val'],
        callbacks=callbacks,
    )

    # Evaluate
    val_probs = model.predict(X_val)
    val_pred = val_probs.argmax(axis=1)
    ll = log_loss(y_val, val_probs, labels=list(range(N_CLASSES)))

    log.info(f"\nValidation log-loss: {ll:.4f}")
    log.info(f"\nClassification report:")
    log.info(classification_report(y_val, val_pred, target_names=CLASS_NAMES, digits=3))

    # Feature importance
    imp = model.feature_importance(importance_type='gain')
    feat_names = X_train.columns
    top_feats = sorted(zip(feat_names, imp), key=lambda x: -x[1])[:20]
    log.info("\nTop 20 features by gain:")
    for name, gain in top_feats:
        log.info(f"  {name:<30s} {gain:>10.1f}")

    # Check aggregate predictions match league rates
    log.info("\n=== Aggregate calibration ===")
    all_probs = model.predict(X)
    mean_probs = all_probs.mean(axis=0)
    actual_rates = np.bincount(y, minlength=N_CLASSES) / len(y)
    log.info(f"{'Class':<12s} {'Predicted':>10s} {'Actual':>10s} {'Ratio':>8s}")
    for i, name in enumerate(CLASS_NAMES):
        ratio = mean_probs[i] / actual_rates[i] if actual_rates[i] > 0 else 0
        log.info(f"  {name:<12s} {mean_probs[i]:10.4f} {actual_rates[i]:10.4f} {ratio:8.3f}")

    # Show spread of predictions — does the model differentiate players?
    log.info("\n=== Prediction spread (percentiles) ===")
    log.info(f"{'Class':<12s} {'p5':>8s} {'p25':>8s} {'p50':>8s} {'p75':>8s} {'p95':>8s}")
    for i, name in enumerate(CLASS_NAMES):
        p5, p25, p50, p75, p95 = np.percentile(all_probs[:, i], [5, 25, 50, 75, 95])
        log.info(f"  {name:<12s} {p5:8.4f} {p25:8.4f} {p50:8.4f} {p75:8.4f} {p95:8.4f}")

    return model, feat_names.tolist()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Main
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == '__main__':
    t0 = time.time()

    bd, pd_data = load_profiles()
    X, y = build_training_data(bd, pd_data)

    log.info(f"\nDataset built in {time.time() - t0:.1f}s")
    log.info(f"Shape: {X.shape}")

    t1 = time.time()
    model, feature_names = train_model(X, y)
    log.info(f"\nTraining completed in {time.time() - t1:.1f}s")

    # Save model and metadata
    out_path = DATA_DIR / 'matchup_model_lgb.txt'
    model.save_model(str(out_path))
    log.info(f"Model saved to {out_path}")

    meta = {
        'feature_names': feature_names,
        'class_names': CLASS_NAMES,
        'n_classes': N_CLASSES,
        'n_samples': len(y),
        'n_features': len(feature_names),
    }
    meta_path = DATA_DIR / 'matchup_model_meta.json'
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    log.info(f"Metadata saved to {meta_path}")

    log.info(f"\nTotal time: {time.time() - t0:.1f}s")
