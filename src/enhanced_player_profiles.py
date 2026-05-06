#!/usr/bin/env python3

import logging
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
import json

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent))

# Enhanced logging configuration
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('enhanced_player_profiles.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Import sprint speed integrator for downloading fresh speed data
try:
    from integrate_sprint_speed import SprintSpeedIntegrator
    SPEED_INTEGRATION_AVAILABLE = True
except ImportError:
    SPEED_INTEGRATION_AVAILABLE = False
    logger.warning("Sprint speed integration not available - speed data will be skipped")

# Import batted ball data downloader for spray patterns
try:
    from download_verified_batted_ball import download_verified_batted_ball_data
    from spray_analysis_from_csv import SprayAnalysisFromCSV
    BATTED_BALL_INTEGRATION_AVAILABLE = True
except ImportError:
    BATTED_BALL_INTEGRATION_AVAILABLE = False
    logger.warning("Batted ball integration not available - spray data will be skipped")

# Add tracking for None values
NONE_VALUE_TRACKER = set()

def safe_float(value, default=0.0):
    """Safely convert value to float, handling None and other edge cases"""
    if value is None or pd.isna(value):
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default

def round_to_thousands(value):
    """Round values to 3 decimal places (thousands place) as requested"""
    if value is None or pd.isna(value):
        return None
    return round(float(value), 3)

def safe_mean(series):
    """Calculate mean, handling NaN values and missing data"""
    if series.empty or series.isna().all():
        return None
    return round_to_thousands(series.mean())

def safe_std(series):
    """Calculate std dev, handling NaN values and missing data"""
    if series.empty or series.isna().all() or len(series) < 2:
        return None
    return round_to_thousands(series.std())

def safe_percentile(series, percentile):
    """Calculate percentile, handling missing data"""
    if series.empty or series.isna().all():
        return None
    return round_to_thousands(series.quantile(percentile / 100.0))

def safe_divide(numerator, denominator, default=0.0):
    """Safe division with rounding"""
    if denominator == 0 or pd.isna(denominator) or pd.isna(numerator):
        return round_to_thousands(default)
    return round_to_thousands(numerator / denominator)

def calculate_exit_velocity_bounds(player_data):
    """
    Calculate realistic min/max exit velocity bounds for a player based on their actual performance
    """
    try:
        # Get exit velocity data from Statcast
        ev_data = player_data['launch_speed'].dropna()
        
        if len(ev_data) == 0:
            # No EV data - use position-based defaults
            return {
                'min_exit_velocity': 55.0,
                'max_exit_velocity': 105.0,
                'avg_exit_velocity': 87.0,
                'ev_range': 50.0,
                'ev_90th_percentile': 95.0,
                'ev_10th_percentile': 75.0
            }
        
        min_ev = safe_float(ev_data.min())
        max_ev = safe_float(ev_data.max())
        avg_ev = safe_float(ev_data.mean())
        ev_range = max_ev - min_ev
        
        # Calculate percentiles for realistic bounds
        ev_90th = safe_float(ev_data.quantile(0.90))
        ev_10th = safe_float(ev_data.quantile(0.10))
        
        # Ensure realistic bounds (EV can't be below 45 mph or above 125 mph in reality)
        min_ev = max(min_ev, 45.0)
        max_ev = min(max_ev, 125.0)
        
        return {
            'min_exit_velocity': round_to_thousands(min_ev),
            'max_exit_velocity': round_to_thousands(max_ev),
            'avg_exit_velocity': round_to_thousands(avg_ev),
            'ev_range': round_to_thousands(ev_range),
            'ev_90th_percentile': round_to_thousands(ev_90th),
            'ev_10th_percentile': round_to_thousands(ev_10th)
        }
        
    except Exception as e:
        logger.warning(f"Error calculating EV bounds: {e}")
        # Return conservative defaults
        return {
            'min_exit_velocity': 55.0,
            'max_exit_velocity': 105.0,
            'avg_exit_velocity': 87.0,
            'ev_range': 50.0,
            'ev_90th_percentile': 95.0,
            'ev_10th_percentile': 75.0
        }

def calculate_launch_angle_bounds(player_data):
    """
    Calculate realistic min/max launch angle bounds for a player based on their actual performance
    """
    try:
        # Get launch angle data from Statcast
        la_data = player_data['launch_angle'].dropna()
        
        if len(la_data) == 0:
            # No LA data - use typical hitter defaults
            return {
                'min_launch_angle': -25.0,
                'max_launch_angle': 45.0,
                'avg_launch_angle': 10.0,
                'std_launch_angle': 12.0,
                'la_90th_percentile': 25.0,
                'la_10th_percentile': -5.0
            }
        
        min_la = safe_float(la_data.min())
        max_la = safe_float(la_data.max())
        avg_la = safe_float(la_data.mean())
        std_la = safe_float(la_data.std()) if len(la_data) > 1 else 12.0

        # Calculate percentiles
        la_90th = safe_float(la_data.quantile(0.90))
        la_10th = safe_float(la_data.quantile(0.10))

        # Ensure realistic bounds (LA typically ranges from -50° to +80° in extreme cases)
        min_la = max(min_la, -50.0)
        max_la = min(max_la, 80.0)
        
        return {
            'min_launch_angle': round_to_thousands(min_la),
            'max_launch_angle': round_to_thousands(max_la),
            'avg_launch_angle': round_to_thousands(avg_la),
            'std_launch_angle': round_to_thousands(std_la),
            'la_90th_percentile': round_to_thousands(la_90th),
            'la_10th_percentile': round_to_thousands(la_10th)
        }
        
    except Exception as e:
        logger.warning(f"Error calculating LA bounds: {e}")
        # Return typical hitter defaults
        return {
            'min_launch_angle': -25.0,
            'max_launch_angle': 45.0,
            'avg_launch_angle': 10.0,
            'std_launch_angle': 12.0,
            'la_90th_percentile': 25.0,
            'la_10th_percentile': -5.0
        }

def integrate_speed_data(batter_profiles):
    """
    Download fresh speed data and integrate it into batter profiles
    """
    if not SPEED_INTEGRATION_AVAILABLE:
        logger.warning("Speed integration not available - skipping speed data")
        return batter_profiles
    
    try:
        logger.info("Downloading and integrating fresh sprint speed data...")
        
        # Initialize sprint speed integrator
        speed_integrator = SprintSpeedIntegrator()
        
        # Download fresh data
        if speed_integrator.download_sprint_speed_data():
            logger.info("Successfully downloaded fresh sprint speed data")
        else:
            logger.warning("Failed to download fresh speed data - will try to use existing data")
        
        # Load speed data
        if speed_integrator.load_sprint_speed_data():
            logger.info(f"Loaded sprint speed data for {len(speed_integrator.sprint_speed_data)} players")
            
            # Integrate speed data into batter profiles
            speed_matches = 0
            for batter_id, profile in batter_profiles.items():
                # Convert batter_id to string to match speed data format
                speed_data = speed_integrator.get_speed_rating(str(batter_id))
                
                if speed_data and speed_data.get('sprint_speed'):
                    # Add speed stats to the profile
                    profile['speed_stats'] = {
                        'sprint_speed': speed_data.get('sprint_speed'),
                        'hp_to_1b': speed_data.get('hp_to_1b'),
                        'competitive_runs': speed_data.get('competitive_runs', 0),
                        'bolts': speed_data.get('bolts', 0),
                        'speed_percentile': speed_data.get('speed_percentile'),
                        'baserunning_ability': speed_data.get('baserunning_ability', 'Average')
                    }
                    
                    # Add baserunning context to swing_metrics
                    if 'swing_metrics' not in profile:
                        profile['swing_metrics'] = {}
                    
                    profile['swing_metrics'].update({
                        'baserunning_speed': speed_data.get('sprint_speed'),
                        'speed_score': speed_data.get('speed_score', 5.0),  # 1-10 scale
                        'steal_threat': speed_data.get('steal_threat', False)
                    })
                    
                    speed_matches += 1
            
            logger.info(f"Integrated speed data for {speed_matches}/{len(batter_profiles)} batters")
            
            # Add metadata about speed integration
            return {
                'batter_profiles': batter_profiles,
                'metadata': {
                    'speed_baserunning_integrated': True,
                    'speed_data_players': speed_matches,
                    'integration_date': datetime.now().isoformat(),
                    'speed_data_source': 'Baseball Savant'
                }
            }
        else:
            logger.warning("Failed to load speed data")
            return batter_profiles
            
    except Exception as e:
        logger.error(f"Error integrating speed data: {e}")
        return batter_profiles

def integrate_batted_ball_spray_data(batter_profiles):
    """
    Download fresh batted ball spray data and integrate it into batter profiles
    """
    if not BATTED_BALL_INTEGRATION_AVAILABLE:
        logger.warning("Batted ball integration not available - skipping spray data")
        return batter_profiles
    
    try:
        logger.info("Downloading and integrating fresh batted ball spray data...")
        
        # Download fresh batted ball data
        if download_verified_batted_ball_data():
            logger.info("Successfully downloaded fresh batted ball data")
        else:
            logger.warning("Failed to download fresh batted ball data - will try to use existing data")
        
        # Initialize spray analyzer with CSV paths
        batted_ball_csv = "batted_ball_data/batted-ball-2024-2025.csv"
        bat_tracking_csv = "batted_ball_data/bat-tracking-swing-path.csv"
        
        try:
            spray_analyzer = SprayAnalysisFromCSV(batted_ball_csv, bat_tracking_csv)
            logger.info("Successfully loaded spray analysis data")
            
            # Integrate spray data into batter profiles
            spray_matches = 0
            for batter_id, profile in batter_profiles.items():
                # Match by MLB ID directly instead of player name
                try:
                    # Try to get spray features by player ID first, then fallback to name
                    spray_features = spray_analyzer.create_spray_features_for_training(str(batter_id))
                    
                    if spray_features and spray_features.get('spray_data_confidence', 0) > 0.1:
                        # Add spray stats to the profile
                        profile['spray_stats'] = {
                            'pull_pct': spray_features.get('batter_pull_pct'),
                            'cent_pct': spray_features.get('batter_cent_pct'),
                            'oppo_pct': spray_features.get('batter_oppo_pct'),
                            'spray_bias': spray_features.get('batter_spray_bias'),
                            'spray_balance': spray_features.get('batter_spray_balance'),
                            'pull_gb_rate': spray_features.get('batter_pull_gb_rate'),
                            'pull_air_rate': spray_features.get('batter_pull_air_rate'),
                            'spray_gb_air_diff': spray_features.get('batter_spray_gb_air_diff'),
                            'attack_direction': spray_features.get('batter_attack_direction'),
                            'data_confidence': spray_features.get('spray_data_confidence')
                        }
                        
                        # Add spray context to swing_metrics
                        if 'swing_metrics' not in profile:
                            profile['swing_metrics'] = {}
                        
                        profile['swing_metrics'].update({
                            'spray_tendency': 'pull' if spray_features.get('batter_spray_bias', 0) > 0.1 
                                           else 'opposite' if spray_features.get('batter_spray_bias', 0) < -0.1 
                                           else 'balanced',
                            'pull_rate': spray_features.get('batter_pull_pct'),
                            'opposite_rate': spray_features.get('batter_oppo_pct'),
                            'spray_consistency': 1.0 - spray_features.get('batter_spray_balance', 0)
                        })
                        
                        spray_matches += 1
                except Exception as e:
                    # Skip if spray features not available for this player
                    continue
            
            logger.info(f"Integrated spray data for {spray_matches}/{len(batter_profiles)} batters")
            
            # Add metadata about spray integration
            return {
                'batter_profiles': batter_profiles,
                'metadata': {
                    'spray_data_integrated': True,
                    'spray_data_players': spray_matches,
                    'integration_date': datetime.now().isoformat(),
                    'spray_data_source': 'Baseball Savant Batted Ball Leaderboard'
                }
            }
            
        except Exception as e:
            logger.error(f"Error loading spray analysis data: {e}")
            return batter_profiles
            
    except Exception as e:
        logger.error(f"Error integrating batted ball spray data: {e}")
        return batter_profiles

def calculate_momentum_features(recent_stats, season_stats, period_name='L30'):
    """
    Calculate momentum/ratio and difference features comparing recent performance to season baseline.
    Returns dict with ratio and difference features for key performance metrics.
    """
    momentum_features = {}
    
    if not recent_stats or not season_stats:
        return momentum_features
    
    # Key performance metrics to compare
    key_metrics = [
        'AVG', 'OBP', 'SLG', 'OPS', 'ISO', 'wOBA', 
        'K_pct', 'BB_pct', 'HR_pct', 'SB_pct'
    ]
    
    # Pitcher-specific metrics
    pitcher_metrics = [
        'ERA', 'WHIP', 'K_per_9', 'BB_per_9', 'HR_per_9', 'FIP',
        'opp_AVG', 'opp_OBP', 'opp_SLG', 'opp_OPS', 'opp_wOBA'
    ]
    
    # Combine all metrics to check
    all_metrics = key_metrics + pitcher_metrics
    
    for metric in all_metrics:
        recent_val = recent_stats.get(metric)
        season_val = season_stats.get(metric)
        
        if recent_val is not None and season_val is not None:
            # Ratio feature (recent / season)
            if season_val != 0:
                ratio = round_to_thousands(recent_val / season_val)
                momentum_features[f'{period_name}_momentum_{metric}_ratio'] = ratio
            
            # Difference feature (recent - season)
            diff = round_to_thousands(recent_val - season_val)
            momentum_features[f'{period_name}_momentum_{metric}_diff'] = diff
    
    return momentum_features

def calculate_splits_momentum_features(recent_splits, season_splits):
    """
    Calculate momentum features for splits data (vs LHP/RHP, etc.)
    """
    momentum_features = {}
    
    if not recent_splits or not season_splits:
        return momentum_features
    
    # Process each split category
    for split_key in recent_splits.keys():
        if split_key in season_splits:
            recent_split_stats = recent_splits[split_key]
            season_split_stats = season_splits[split_key]
            
            # Calculate momentum features for this split
            split_momentum = calculate_momentum_features(recent_split_stats, season_split_stats)
            
            # Add split prefix to feature names
            for feature_name, value in split_momentum.items():
                momentum_features[f'{split_key}_{feature_name}'] = value
    
    return momentum_features

def calculate_woba_constants():
    """Calculate wOBA constants (simplified - in practice these would be season-specific)"""
    return {
        'wBB': 0.690,      # unintentional walk
        'wHBP': 0.720,     # hit by pitch  
        'w1B': 0.888,      # single
        'w2B': 1.271,      # double
        'w3B': 1.616,      # triple
        'wHR': 2.101,      # home run
        'wOBA_scale': 1.157,
        'wOBA_fip': 0.320,
        'lg_wOBA': 0.320   # league average wOBA
    }

def calculate_basic_stats(events_df):
    """Calculate traditional baseball statistics from event data - handles both full data and outcomes-only data"""
    if events_df.empty:
        return {}
    
    # IMPORTANT: Only count rows with actual outcomes as plate appearances
    # This allows the function to work correctly whether passed full pitch data or just outcomes
    outcome_events = events_df[events_df['events'].notna()]
    
    if outcome_events.empty:
        return {
            'AVG': 0.0, 'OBP': 0.0, 'SLG': 0.0, 'OPS': 0.0, 
            'ISO': 0.0, 'wOBA': 0.0, 'K_pct': 0.0, 'BB_pct': 0.0
        }
    
    # Count basic events (now all from outcome_events)
    pa = len(outcome_events)
    ab = len(outcome_events[~outcome_events['events'].isin(['walk', 'hit_by_pitch', 'catcher_interf', 'sac_bunt', 'sac_fly'])])
    
    hits = len(outcome_events[outcome_events['events'].isin(['single', 'double', 'triple', 'home_run'])])
    singles = len(outcome_events[outcome_events['events'] == 'single'])
    doubles = len(outcome_events[outcome_events['events'] == 'double']) 
    triples = len(outcome_events[outcome_events['events'] == 'triple'])
    hrs = len(outcome_events[outcome_events['events'] == 'home_run'])
    
    walks = len(outcome_events[outcome_events['events'] == 'walk'])
    hbp = len(outcome_events[outcome_events['events'] == 'hit_by_pitch'])
    strikeouts = len(outcome_events[outcome_events['events'].isin(['strikeout', 'strikeout_double_play'])])
    
    # Calculate rate stats
    avg = safe_divide(hits, ab)
    obp = safe_divide(hits + walks + hbp, pa)
    slg = safe_divide(singles + (2 * doubles) + (3 * triples) + (4 * hrs), ab)
    ops = round_to_thousands((obp or 0) + (slg or 0))
    
    # ISO (Isolated Power)
    iso = safe_divide(doubles + (2 * triples) + (3 * hrs), ab)
    
    # Calculate wOBA
    woba_constants = calculate_woba_constants()
    woba_numerator = (woba_constants['wBB'] * walks + 
                     woba_constants['wHBP'] * hbp +
                     woba_constants['w1B'] * singles +
                     woba_constants['w2B'] * doubles +
                     woba_constants['w3B'] * triples +
                     woba_constants['wHR'] * hrs)
    woba = safe_divide(woba_numerator, pa)
      # Calculate percentages
    k_pct = safe_divide(strikeouts, pa)
    bb_pct = safe_divide(walks, pa)
    
    return {
        'AVG': avg,
        'OBP': obp,
        'SLG': slg,
        'OPS': ops,
        'ISO': iso,
        'wOBA': woba,
        'K_pct': k_pct,
        'BB_pct': bb_pct
    }

def calculate_pitcher_stats(events_df):
    """Calculate pitcher-specific statistics - handles both full data and outcomes-only data"""
    if events_df.empty:
        return {}
    
    # IMPORTANT: Only count rows with actual outcomes as plate appearances
    # This allows the function to work correctly whether passed full pitch data or just outcomes
    outcome_events = events_df[events_df['events'].notna()]
    
    if outcome_events.empty:
        return {
            'AVG': 0.0, 'OBP': 0.0, 'SLG': 0.0, 'OPS': 0.0, 
            'ISO': 0.0, 'wOBA': 0.0, 'K_pct': 0.0, 'BB_pct': 0.0,
            'IP': 0.0, 'WHIP': 0.0, 'K_per_9': 0.0, 'BB_per_9': 0.0, 
            'HR_per_9': 0.0, 'FIP': 0.0, 'opp_AVG': 0.0, 'opp_OBP': 0.0, 
            'opp_SLG': 0.0, 'opp_OPS': 0.0, 'opp_wOBA': 0.0
        }
    
    # Get rate stats from basic_stats (now correctly calculated from outcomes)
    basic_stats = calculate_basic_stats(outcome_events)
    
    # Calculate counting stats from outcomes
    pa = len(outcome_events)
    hits = len(outcome_events[outcome_events['events'].isin(['single', 'double', 'triple', 'home_run'])])
    walks = len(outcome_events[outcome_events['events'] == 'walk'])
    hbp = len(outcome_events[outcome_events['events'] == 'hit_by_pitch'])
    strikeouts = len(outcome_events[outcome_events['events'].isin(['strikeout', 'strikeout_double_play'])])
    hrs = len(outcome_events[outcome_events['events'] == 'home_run'])
    
    # Pitcher-specific calculations
    innings_pitched = safe_divide(pa, 3)  # Rough approximation: 3 PA per inning
    
    # Advanced pitcher stats
    whip = safe_divide(hits + walks, innings_pitched) if innings_pitched else None
    k_per_9 = safe_divide(strikeouts * 9, innings_pitched) if innings_pitched else None
    bb_per_9 = safe_divide(walks * 9, innings_pitched) if innings_pitched else None
    hr_per_9 = safe_divide(hrs * 9, innings_pitched) if innings_pitched else None
    
    # FIP calculation (simplified)
    if innings_pitched:
        fip_constant = 3.10  # Simplified constant
        fip = safe_divide((13 * hrs + 3 * (walks + hbp) - 2 * strikeouts), innings_pitched) + fip_constant
    else:
        fip = None
    
    # Return only rate stats
    pitcher_stats = basic_stats.copy()
    pitcher_stats.update({
        'IP': innings_pitched,
        'WHIP': whip,
        'K_per_9': k_per_9,
        'BB_per_9': bb_per_9,
        'HR_per_9': hr_per_9,
        'FIP': fip,
        'opp_AVG': basic_stats['AVG'],
        'opp_OBP': basic_stats['OBP'],
        'opp_SLG': basic_stats['SLG'],
        'opp_OPS': basic_stats['OPS'],
        'opp_wOBA': basic_stats['wOBA']
    })
    
    return pitcher_stats

def get_recent_games_mask(df, n_games):
    """Get mask for last N games for a player"""
    if 'game_date' not in df.columns or df.empty:
        return pd.Series([False] * len(df), index=df.index)
    
    # Get unique game dates and take the last N
    unique_dates = sorted(df['game_date'].unique())
    if len(unique_dates) < n_games:
        return pd.Series([True] * len(df), index=df.index)
    
    recent_dates = unique_dates[-n_games:]
    return df['game_date'].isin(recent_dates)

def load_statcast_data():
    """Load real Statcast pitch-by-pitch data"""
    logger.info("Loading enhanced Statcast data for comprehensive player profiling...")
    
    try:
        import pybaseball as pb
        # Get more data for better profiles - 30 days
        end_date = datetime.now() - timedelta(days=1)
        start_date = end_date - timedelta(days=2)
        
        logger.info(f"Fetching Statcast data from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        
        # Load Statcast data
        data = pb.statcast(start_dt=start_date.strftime('%Y-%m-%d'), 
                          end_dt=end_date.strftime('%Y-%m-%d'))
        
        if data.empty:
            raise ValueError("No Statcast data available")
            
        logger.info(f"Loaded {len(data)} pitch events")
        
        # Only require essential fields
        essential_cols = ['pitcher', 'batter']
        available_essential = [col for col in essential_cols if col in data.columns]
        
        if len(available_essential) < 2:
            logger.error("Missing essential columns (pitcher, batter)")
            return None
            
        # Keep all data, just drop rows missing pitcher or batter
        data = data.dropna(subset=available_essential)
        
        logger.info(f"Using {len(data)} events with complete pitcher/batter info")
        return data
        
    except Exception as e:
        logger.error(f"Failed to load Statcast data: {e}")
        return None

def extract_enhanced_pitch_stats(pitch_data, pitch_type, total_pitches, all_player_data=None):
    """
    Extract comprehensive stats for a specific pitch type with correct outcome-based calculations
    
    Args:
        pitch_data: All pitches of this type (for biomechanical averages)
        pitch_type: The specific pitch type being analyzed
        total_pitches: Total pitches thrown by this pitcher
        all_player_data: Full dataset for this pitcher (to get outcome-based stats)
    """
    if pitch_data.empty:
        return {}
    
    stats = {
        'usage': len(pitch_data)
    }
    
    # Biomechanical features (correctly calculated from all pitches of this type)
    biomech_features = [
    'release_speed', 'release_spin_rate', 'arm_angle', 'release_extension',
    'pfx_x', 'pfx_z', 'vx0', 'vy0', 'vz0', 'ax', 'ay', 'az',
    'release_pos_x', 'release_pos_z', 'release_pos_y',  # Add release_pos_y
    'effective_speed', 'spin_axis', 'break_y'  # Add spin_axis and break_y if available
    ]
    
    for feature in biomech_features:
        if feature in pitch_data.columns:
            stats[f'avg_{feature}'] = safe_mean(pitch_data[feature])
            stats[f'std_{feature}'] = safe_std(pitch_data[feature])
    
    # Zone and location stats (correctly calculated from all pitches of this type)
    if 'zone' in pitch_data.columns:
        stats['zone_rate'] = round_to_thousands((pitch_data['zone'] <= 9).mean())
        stats['chase_rate'] = round_to_thousands((pitch_data['zone'] > 9).mean())
    
    # CORRECTED: Traditional baseball outcomes for PAs that ended with this pitch type
    if all_player_data is not None:
        # Get PAs that ended with this pitch type (final pitch has outcome + this pitch type)
        outcome_pitches = all_player_data[
            (all_player_data['events'].notna()) & 
            (all_player_data['pitch_type'] == pitch_type)
        ]
        
        if not outcome_pitches.empty:
            # Calculate outcome-based stats for this pitch type
            pitch_outcome_stats = calculate_pitcher_stats(outcome_pitches)
            
            # Add prefix to distinguish from overall stats
            for stat_name, stat_value in pitch_outcome_stats.items():
                stats[f'outcome_{stat_name}'] = stat_value
    
    # Add training pipeline expected features with proper naming
    # Map profile keys to training expected names
    if 'avg_release_speed' in stats:
        stats['avg_velocity'] = stats['avg_release_speed']
        stats['max_velocity'] = pitch_data['release_speed'].max() if 'release_speed' in pitch_data.columns else 0.0
        stats['min_velocity'] = pitch_data['release_speed'].min() if 'release_speed' in pitch_data.columns else 0.0
        stats['velocity_std'] = stats.get('std_release_speed', 0.0)
        
    # Additional training features
    stats['release_pos_x'] = stats.get('avg_release_pos_x', 0.0)
    stats['release_pos_z'] = stats.get('avg_release_pos_z', 0.0)
    stats['release_extension'] = stats.get('avg_release_extension', 0.0)
    stats['spin_rate'] = stats.get('avg_release_spin_rate', 0.0)
    stats['pfx_x'] = stats.get('avg_pfx_x', 0.0)
    stats['pfx_z'] = stats.get('avg_pfx_z', 0.0)
    # Add plate location features (CRITICAL for location prediction)
    if 'plate_x' in pitch_data.columns:
        stats['plate_x'] = safe_mean(pitch_data['plate_x'])
        stats['plate_x_std'] = safe_std(pitch_data['plate_x'])
    else:
        stats['plate_x'] = 0.0
        stats['plate_x_std'] = 0.5

    if 'plate_z' in pitch_data.columns:
        stats['plate_z'] = safe_mean(pitch_data['plate_z'])
        stats['plate_z_std'] = safe_std(pitch_data['plate_z'])
    else:
        stats['plate_z'] = 2.5
        stats['plate_z_std'] = 0.5
    
    # --- Location grid features: 13-cell zone grid + edge_rate + count zone shifts ---
    # Grid: 3x3 inside zone + 4 outside regions
    # Zone boundaries: |plate_x| <= 0.833, 1.5 <= plate_z <= 3.5
    ZONE_X = 0.833
    ZONE_Z_BOT = 1.5
    ZONE_Z_TOP = 3.5
    ZONE_X_THIRD = ZONE_X / 3.0     # ~0.278
    ZONE_Z_THIRD = (ZONE_Z_TOP - ZONE_Z_BOT) / 3.0  # ~0.667

    if 'plate_x' in pitch_data.columns and 'plate_z' in pitch_data.columns:
        px = pitch_data['plate_x'].dropna()
        pz = pitch_data['plate_z'].dropna()
        # Need both non-NaN for each pitch
        valid = pitch_data[['plate_x', 'plate_z']].dropna()
        n_valid = len(valid)

        if n_valid >= 5:
            vpx = valid['plate_x'].values
            vpz = valid['plate_z'].values
            in_zone = (np.abs(vpx) <= ZONE_X) & (vpz >= ZONE_Z_BOT) & (vpz <= ZONE_Z_TOP)

            # 3x3 in-zone grid (away = negative x for RHB view; stored as raw x thirds)
            # Columns: left (-x), mid, right (+x);  Rows: up, mid, low
            x_bin = np.digitize(vpx, bins=[-ZONE_X, -ZONE_X_THIRD, ZONE_X_THIRD, ZONE_X])  # 0..4
            z_bin = np.digitize(vpz, bins=[ZONE_Z_BOT, ZONE_Z_BOT + ZONE_Z_THIRD,
                                           ZONE_Z_BOT + 2 * ZONE_Z_THIRD, ZONE_Z_TOP])  # 0..4

            grid_names_z = ['low', 'mid', 'up']   # z_bin 1=low, 2=mid, 3=up
            grid_names_x = ['left', 'mid', 'right']  # x_bin 1=left(-x), 2=mid, 3=right(+x)

            for zi, zn in enumerate(grid_names_z, 1):
                for xi, xn in enumerate(grid_names_x, 1):
                    cell_mask = in_zone & (x_bin == xi) & (z_bin == zi)
                    stats[f'grid_in_{zn}_{xn}'] = round_to_thousands(cell_mask.sum() / n_valid)

            # 4 outside regions
            out_above = (~in_zone) & (vpz > ZONE_Z_TOP)
            out_below = (~in_zone) & (vpz < ZONE_Z_BOT)
            out_left = (~in_zone) & (vpx < -ZONE_X) & (vpz >= ZONE_Z_BOT) & (vpz <= ZONE_Z_TOP)
            out_right = (~in_zone) & (vpx > ZONE_X) & (vpz >= ZONE_Z_BOT) & (vpz <= ZONE_Z_TOP)
            # Corner overflow goes to nearest outside region (above/below take priority)
            out_other = (~in_zone) & ~out_above & ~out_below & ~out_left & ~out_right
            # Distribute corners: assign by dominant axis
            for i in np.where(out_other)[0]:
                dz_above = vpz[i] - ZONE_Z_TOP
                dz_below = ZONE_Z_BOT - vpz[i]
                dx_left = -ZONE_X - vpx[i]
                dx_right = vpx[i] - ZONE_X
                max_d = max(dz_above, dz_below, dx_left, dx_right)
                if max_d == dz_above: out_above[i] = True
                elif max_d == dz_below: out_below[i] = True
                elif max_d == dx_left: out_left[i] = True
                else: out_right[i] = True

            stats['grid_out_above'] = round_to_thousands(out_above.sum() / n_valid)
            stats['grid_out_below'] = round_to_thousands(out_below.sum() / n_valid)
            stats['grid_out_left'] = round_to_thousands(out_left.sum() / n_valid)
            stats['grid_out_right'] = round_to_thousands(out_right.sum() / n_valid)

            # Edge rate: % of pitches within 0.15 feet of zone boundary
            EDGE_DIST = 0.15
            if_in_edge = in_zone & (
                (np.abs(vpx) > ZONE_X - EDGE_DIST) |
                (vpz < ZONE_Z_BOT + EDGE_DIST) |
                (vpz > ZONE_Z_TOP - EDGE_DIST)
            )
            dist_x = np.maximum(0.0, np.abs(vpx) - ZONE_X)
            dist_z = np.maximum(np.maximum(0.0, ZONE_Z_BOT - vpz), np.maximum(0.0, vpz - ZONE_Z_TOP))
            zone_distance = np.sqrt(dist_x**2 + dist_z**2)
            if_out_edge = (~in_zone) & (zone_distance <= EDGE_DIST)
            stats['edge_rate'] = round_to_thousands((if_in_edge.sum() + if_out_edge.sum()) / n_valid)

            # Count-specific zone rate shifts
            if 'balls' in pitch_data.columns and 'strikes' in pitch_data.columns:
                ahead_mask = ((pitch_data['balls'] < pitch_data['strikes']) &
                              pitch_data['plate_x'].notna() & pitch_data['plate_z'].notna())
                behind_mask = ((pitch_data['balls'] > pitch_data['strikes']) &
                               pitch_data['plate_x'].notna() & pitch_data['plate_z'].notna())

                for mask, label in [(ahead_mask, 'ahead'), (behind_mask, 'behind')]:
                    sub = pitch_data[mask]
                    if len(sub) >= 10 and 'zone' in sub.columns:
                        stats[f'zone_rate_{label}'] = round_to_thousands((sub['zone'] <= 9).mean())
                    else:
                        stats[f'zone_rate_{label}'] = stats.get('zone_rate', 0.45)
            else:
                stats['zone_rate_ahead'] = stats.get('zone_rate', 0.45)
                stats['zone_rate_behind'] = stats.get('zone_rate', 0.45)
        else:
            # Too few pitches for stable grid — use uniform defaults
            for zn in ['low', 'mid', 'up']:
                for xn in ['left', 'mid', 'right']:
                    stats[f'grid_in_{zn}_{xn}'] = round_to_thousands(1.0 / 13.0)
            for region in ['above', 'below', 'left', 'right']:
                stats[f'grid_out_{region}'] = round_to_thousands(1.0 / 13.0)
            stats['edge_rate'] = 0.25
            stats['zone_rate_ahead'] = stats.get('zone_rate', 0.45)
            stats['zone_rate_behind'] = stats.get('zone_rate', 0.45)
    else:
        # No plate location columns — uniform defaults
        for zn in ['low', 'mid', 'up']:
            for xn in ['left', 'mid', 'right']:
                stats[f'grid_in_{zn}_{xn}'] = round_to_thousands(1.0 / 13.0)
        for region in ['above', 'below', 'left', 'right']:
            stats[f'grid_out_{region}'] = round_to_thousands(1.0 / 13.0)
        stats['edge_rate'] = 0.25
        stats['zone_rate_ahead'] = stats.get('zone_rate', 0.45)
        stats['zone_rate_behind'] = stats.get('zone_rate', 0.45)
    
    # Map usage_pct to usage_rate for training compatibility
    stats['usage_rate'] = round_to_thousands(len(pitch_data) / total_pitches)
    
    # Add swing/contact/whiff rates that training expects
    # Calculate from pitch-level data if available
    if not pitch_data.empty:
        # Calculate swing rate (swings / total pitches)
        swing_descriptions = ['hit_into_play', 'swinging_strike', 'foul', 'foul_tip', 'swinging_strike_blocked']
        if 'description' in pitch_data.columns:
            total_pitch_count = len(pitch_data)
            swing_count = len(pitch_data[pitch_data['description'].isin(swing_descriptions)])
            contact_swing_count = len(pitch_data[pitch_data['description'].isin(['hit_into_play', 'foul', 'foul_tip'])])
            whiff_count = len(pitch_data[pitch_data['description'].isin(['swinging_strike', 'swinging_strike_blocked'])])
            
            stats['swing_rate'] = round_to_thousands(swing_count / total_pitch_count) if total_pitch_count > 0 else 0.0
            stats['contact_rate'] = round_to_thousands(contact_swing_count / swing_count) if swing_count > 0 else 0.0
            stats['whiff_rate'] = round_to_thousands(whiff_count / swing_count) if swing_count > 0 else 0.0
            
            # Zone-specific rates
            zone_pitches = pitch_data[pitch_data['zone'] <= 9] if 'zone' in pitch_data.columns else pitch_data[:0]
            out_zone_pitches = pitch_data[pitch_data['zone'] > 9] if 'zone' in pitch_data.columns else pitch_data[:0]
            
            if len(zone_pitches) > 0:
                zone_swings = len(zone_pitches[zone_pitches['description'].isin(swing_descriptions)])
                zone_contacts = len(zone_pitches[zone_pitches['description'].isin(['hit_into_play', 'foul', 'foul_tip'])])
                stats['zone_swing_rate'] = round_to_thousands(zone_swings / len(zone_pitches))
                stats['zone_contact_rate'] = round_to_thousands(zone_contacts / zone_swings) if zone_swings > 0 else 0.0
            else:
                stats['zone_swing_rate'] = 0.0
                stats['zone_contact_rate'] = 0.0
            
            if len(out_zone_pitches) > 0:
                out_swings = len(out_zone_pitches[out_zone_pitches['description'].isin(swing_descriptions)])
                out_contacts = len(out_zone_pitches[out_zone_pitches['description'].isin(['hit_into_play', 'foul', 'foul_tip'])])
                stats['o_swing_rate'] = round_to_thousands(out_swings / len(out_zone_pitches))
                stats['o_contact_rate'] = round_to_thousands(out_contacts / out_swings) if out_swings > 0 else 0.0
            else:
                stats['o_swing_rate'] = 0.0
                stats['o_contact_rate'] = 0.0
            
            # First strike rate
            if 'balls' in pitch_data.columns and 'strikes' in pitch_data.columns:
                first_pitch_situations = pitch_data[(pitch_data['balls'] == 0) & (pitch_data['strikes'] == 0)]
                if len(first_pitch_situations) > 0:
                    first_strikes = len(first_pitch_situations[
                        first_pitch_situations['description'].isin(['called_strike', 'swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip', 'hit_into_play'])
                    ])
                    stats['f_strike_rate'] = round_to_thousands(first_strikes / len(first_pitch_situations))
                else:
                    stats['f_strike_rate'] = 0.0
            else:
                stats['f_strike_rate'] = 0.0
            
            # Swinging strike rate (swinging strikes / total pitches)
            stats['swstr_rate'] = round_to_thousands(whiff_count / total_pitch_count) if total_pitch_count > 0 else 0.0
            
            # Called strike rate
            called_strikes = len(pitch_data[pitch_data['description'] == 'called_strike'])
            stats['called_strike_rate'] = round_to_thousands(called_strikes / total_pitch_count) if total_pitch_count > 0 else 0.0
        else:
            # Default values if description column not available
            stats.update({
                'swing_rate': 0.5, 'contact_rate': 0.7, 'whiff_rate': 0.3,
                'zone_swing_rate': 0.6, 'zone_contact_rate': 0.8,
                'o_swing_rate': 0.3, 'o_contact_rate': 0.5,
                'f_strike_rate': 0.6, 'swstr_rate': 0.1, 'called_strike_rate': 0.2
            })
    
    # Add comprehensive metrics categories for training compatibility
    import math
    
    # Metrics category - velocity and spin metrics
    avg_velocity = safe_float(stats.get('avg_release_speed', 0))
    std_velocity = safe_float(stats.get('std_release_speed', 0))
    stats.update({
        'metrics_avg_velocity': avg_velocity,
        'metrics_max_velocity': avg_velocity + std_velocity if avg_velocity > 0 else 0.0,
        'metrics_min_velocity': max(0, avg_velocity - std_velocity) if avg_velocity > 0 else 0.0,
        'metrics_velocity_std': std_velocity,
        'metrics_spin_rate': safe_float(stats.get('avg_release_spin_rate', 0)),
        'metrics_spin_rate_std': safe_float(stats.get('std_release_spin_rate', 0)),
        'metrics_effective_speed': safe_float(stats.get('avg_effective_speed', avg_velocity)),
        'metrics_release_speed': avg_velocity,
        'metrics_release_pos_x': safe_float(stats.get('avg_release_pos_x', 0)),
        'metrics_release_pos_z': safe_float(stats.get('avg_release_pos_z', 0)),
        'metrics_release_extension': safe_float(stats.get('avg_release_extension', 0)),
        'metrics_pfx_x': safe_float(stats.get('avg_pfx_x', 0)),
        'metrics_pfx_z': safe_float(stats.get('avg_pfx_z', 0)),
        'metrics_plate_x': safe_float(stats.get('plate_x'), 0.0),
        'metrics_plate_z': safe_float(stats.get('plate_z'), 2.5),
        'metrics_zone_rate': safe_float(stats.get('zone_rate', 0)),
        'metrics_swing_rate': safe_float(stats.get('swing_rate', 0.0)),
        'metrics_contact_rate': safe_float(stats.get('contact_rate', 0.0)),
        'metrics_whiff_rate': safe_float(stats.get('whiff_rate', 0.0)),
        'metrics_chase_rate': safe_float(stats.get('chase_rate', 0)),
        'metrics_zone_swing_rate': safe_float(stats.get('zone_swing_rate', 0.0)),
        'metrics_zone_contact_rate': safe_float(stats.get('zone_contact_rate', 0.0)),
        'metrics_o_swing_rate': safe_float(stats.get('o_swing_rate', 0.0)),
        'metrics_o_contact_rate': safe_float(stats.get('o_contact_rate', 0.0)),
        'metrics_f_strike_rate': safe_float(stats.get('f_strike_rate', 0.0)),
        'metrics_swstr_rate': safe_float(stats.get('swstr_rate', 0.0)),
        'metrics_called_strike_rate': safe_float(stats.get('called_strike_rate', 0.0)),
    })
    
    # Location category - zone and plate metrics
    stats.update({
        'location_zone_rate': safe_float(stats.get('zone_rate', 0)),
        'location_chase_rate': safe_float(stats.get('chase_rate', 0)),
        'location_plate_x': safe_float(stats.get('avg_plate_x', 0)) if 'avg_plate_x' in stats else 0.0,
        'location_plate_z': safe_float(stats.get('avg_plate_z', 0)) if 'avg_plate_z' in stats else 0.0,
        'location_plate_x_std': safe_float(stats.get('std_plate_x', 0)) if 'std_plate_x' in stats else 0.0,
        'location_plate_z_std': safe_float(stats.get('std_plate_z', 0)) if 'std_plate_z' in stats else 0.0,
        'location_release_pos_x': safe_float(stats.get('avg_release_pos_x', 0)),
        'location_release_pos_y': safe_float(stats.get('avg_release_pos_y', 54.0)),
        'location_release_pos_z': safe_float(stats.get('avg_release_pos_z', 0)),
        'location_pfx_x': safe_float(stats.get('avg_pfx_x', 0)),
        'location_pfx_z': safe_float(stats.get('avg_pfx_z', 0)),
        'location_spin_rate': safe_float(stats.get('avg_release_spin_rate', 0)),
        'location_spin_axis': safe_float(stats.get('avg_spin_axis'), 180.0) if 'avg_spin_axis' in stats else 180.0,
        'location_extension': safe_float(stats.get('avg_release_extension', 0)),
        'location_induced_vertical_break': safe_float(stats.get('avg_pfx_z', 0)),
        'location_horizontal_break': safe_float(stats.get('avg_pfx_x', 0)),
    })
    
    # Movement category - break and movement metrics
    pfx_x = safe_float(stats.get('avg_pfx_x', 0))
    pfx_z = safe_float(stats.get('avg_pfx_z', 0))
    total_break = (pfx_x**2 + pfx_z**2)**0.5 if pfx_x != 0 or pfx_z != 0 else 0.0
    break_angle = math.atan2(pfx_z, pfx_x) * 180 / math.pi if pfx_x != 0 or pfx_z != 0 else 0.0
    
    stats.update({
        'movement_pfx_x': pfx_x,
        'movement_pfx_z': pfx_z,
        'movement_total_break': total_break,
        'movement_break_angle': break_angle,
        'movement_arm_angle': safe_float(stats.get('avg_arm_angle', 0)),
        'movement_vx0': safe_float(stats.get('avg_vx0', 0)),
        'movement_vy0': safe_float(stats.get('avg_vy0', 0)),
        'movement_vz0': safe_float(stats.get('avg_vz0', 0)),
        'movement_ax': safe_float(stats.get('avg_ax', 0)),
        'movement_ay': safe_float(stats.get('avg_ay', 0)),
        'movement_az': safe_float(stats.get('avg_az', 0)),
        'movement_movement_magnitude': total_break,
        'movement_break_length': total_break,
        'movement_break_y': safe_float(stats.get('avg_break_y'), 24.0),
        'movement_spin_rate_change': safe_float(stats.get('std_release_spin_rate'), 100.0),
        'movement_velocity_change': safe_float(stats.get('std_release_speed'), 2.0),
        'movement_location_consistency': 1.0 - (safe_float(stats.get('std_release_pos_x', 0)) / 10.0),  # Consistency score
        'movement_movement_consistency': 1.0 - (safe_float(stats.get('std_pfx_x', 0)) / 5.0),  # Movement consistency
        'movement_command_score': safe_float(stats.get('zone_rate', 0)),  # Command proxy
        'movement_stuff_score': min(1.0, total_break / 5.0),  # Stuff proxy based on break
    })
    
    # Count category - comprehensive situational performance metrics
    # Calculate count-specific rates if data is available
    if not pitch_data.empty and 'balls' in pitch_data.columns and 'strikes' in pitch_data.columns:
        total_pitches_count = len(pitch_data)
        
        # Define count situations
        ahead_counts = pitch_data[(pitch_data['balls'] < pitch_data['strikes']) | 
                                ((pitch_data['balls'] == 0) & (pitch_data['strikes'] == 2))]
        behind_counts = pitch_data[(pitch_data['balls'] > pitch_data['strikes']) | 
                                 ((pitch_data['balls'] == 3) & (pitch_data['strikes'] < 2))]
        even_counts = pitch_data[pitch_data['balls'] == pitch_data['strikes']]
        two_strike_counts = pitch_data[pitch_data['strikes'] == 2]
        three_ball_counts = pitch_data[pitch_data['balls'] == 3]
        
        # Calculate rates for each count situation
        count_situations = {
            'ahead': ahead_counts,
            'behind': behind_counts, 
            'even': even_counts,
            'two_strike': two_strike_counts,
            'three_ball': three_ball_counts,
            'overall': pitch_data
        }
        
        swing_descriptions = ['hit_into_play', 'swinging_strike', 'foul', 'foul_tip', 'swinging_strike_blocked']
        contact_descriptions = ['hit_into_play', 'foul', 'foul_tip']
        whiff_descriptions = ['swinging_strike', 'swinging_strike_blocked']
        
        for situation_name, situation_data in count_situations.items():
            if len(situation_data) > 0:
                usage_rate = len(situation_data) / total_pitches_count if total_pitches_count > 0 else 0.0
                
                if 'description' in situation_data.columns:
                    swings = len(situation_data[situation_data['description'].isin(swing_descriptions)])
                    contacts = len(situation_data[situation_data['description'].isin(contact_descriptions)])
                    whiffs = len(situation_data[situation_data['description'].isin(whiff_descriptions)])
                    
                    swing_rate = swings / len(situation_data) if len(situation_data) > 0 else 0.0
                    contact_rate = contacts / swings if swings > 0 else 0.0
                    whiff_rate = whiffs / swings if swings > 0 else 0.0
                else:
                    swing_rate = 0.5
                    contact_rate = 0.7
                    whiff_rate = 0.3
                
                stats.update({
                    f'count_{situation_name}_usage_rate': round_to_thousands(usage_rate),
                    f'count_{situation_name}_swing_rate': round_to_thousands(swing_rate),
                    f'count_{situation_name}_contact_rate': round_to_thousands(contact_rate),
                    f'count_{situation_name}_whiff_rate': round_to_thousands(whiff_rate),
                })
            else:
                # Default values for empty situations
                stats.update({
                    f'count_{situation_name}_usage_rate': 0.0,
                    f'count_{situation_name}_swing_rate': 0.0,
                    f'count_{situation_name}_contact_rate': 0.0,
                    f'count_{situation_name}_whiff_rate': 0.0,
                })
    else:
        # Default count situation rates if count data not available
        for situation in ['ahead', 'behind', 'even', 'two_strike', 'three_ball', 'overall']:
            stats.update({
                f'count_{situation}_usage_rate': 0.2,
                f'count_{situation}_swing_rate': 0.5,
                f'count_{situation}_contact_rate': 0.7,
                f'count_{situation}_whiff_rate': 0.3,
            })
    
    # Add specific pitch type metrics if outcome data exists
    if all_player_data is not None:
        outcome_pitches = all_player_data[
            (all_player_data['events'].notna()) & 
            (all_player_data['pitch_type'] == pitch_type)
        ]
        if not outcome_pitches.empty:
            stats['total_outcome_appearances'] = len(outcome_pitches)
            stats['outcome_frequency'] = round_to_thousands(len(outcome_pitches) / len(all_player_data[all_player_data['events'].notna()]))
    
    return stats

def build_enhanced_pitcher_profiles(data, checkpoint_interval=100):
    """Build comprehensive pitcher profiles with traditional baseball statistics"""
    logger.info("Building enhanced pitcher profiles with traditional statistics...")
    
    pitcher_profiles = {}
    pitcher_groups = list(data.groupby('pitcher'))
    total_pitchers = len(pitcher_groups)
    
    logger.info(f"Processing {total_pitchers} unique pitchers...")
    
    # Create checkpoint directory
    checkpoint_dir = Path(__file__).parent / "profile_checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    
    for i, (pitcher_id, pitcher_data) in enumerate(pitcher_groups):
        if i % 50 == 0:  # Log every 50 pitchers
            logger.info(f"Processing pitcher {i+1}/{total_pitchers} ({(i+1)/total_pitchers*100:.1f}%)")
        
        # Save checkpoint every N pitchers
        if i > 0 and i % checkpoint_interval == 0:
            checkpoint_file = checkpoint_dir / f"pitcher_profiles_checkpoint_{i}.json"
            with open(checkpoint_file, 'w') as f:
                json.dump(pitcher_profiles, f, indent=2, cls=NumpyEncoder)
            logger.info(f"Saved pitcher checkpoint at {i} profiles to {checkpoint_file}")
            
            # Also save a sample for inspection
            if pitcher_profiles:
                sample_id = list(pitcher_profiles.keys())[0]
                sample_profile = pitcher_profiles[sample_id]
                logger.info(f"Sample pitcher profile structure: {list(sample_profile.keys())}")
                logger.info(f"Sample season stats: {sample_profile.get('season_stats', {}).keys()}")
        
        try:
            pitcher_id = int(pitcher_id)
            
            # Basic pitcher info
            pitcher_info = {
                'name': f'Pitcher_{pitcher_id}',
                'throws': pitcher_data['p_throws'].iloc[0] if 'p_throws' in pitcher_data.columns else 'R',
                'total_pitches': len(pitcher_data),
                'games_appeared': pitcher_data['game_date'].nunique() if 'game_date' in pitcher_data.columns else 1,
                'pitch_arsenal': {},
                'fatigue_patterns': {},
                'season_stats': {},
                'splits': {},
                'recent_performance': {}
            }              # Season-level traditional stats (with counting stats for main profile) - CORRECTED: outcome-based
            pa_data = pitcher_data[pitcher_data['events'].notna()]
            season_stats = calculate_pitcher_stats(pa_data)
            
            # Add counting stats to main season profile only - from outcomes
            pa = len(pa_data)
            hits = len(pa_data[pa_data['events'].isin(['single', 'double', 'triple', 'home_run'])])
            singles = len(pa_data[pa_data['events'] == 'single'])
            doubles = len(pa_data[pa_data['events'] == 'double']) 
            triples = len(pa_data[pa_data['events'] == 'triple'])
            hrs = len(pa_data[pa_data['events'] == 'home_run'])
            walks = len(pa_data[pa_data['events'] == 'walk'])
            hbp = len(pa_data[pa_data['events'] == 'hit_by_pitch'])
            strikeouts = len(pa_data[pa_data['events'].isin(['strikeout', 'strikeout_double_play'])])
            
            season_stats.update({
                'PA': pa,
                'H': hits,
                '1B': singles,
                '2B': doubles,
                '3B': triples,
                'HR': hrs,
                'BB': walks,
                'K': strikeouts,
                'HBP': hbp
            })
            
            pitcher_info['season_stats'] = season_stats

            # Enhanced recent performance (L7, L15, L30 games) with handedness splits and momentum features
            if 'game_date' in pitcher_data.columns:
                recent_performance = {}
                
                # Get only plate appearances (outcomes) for pitcher
                pa_data = pitcher_data[pitcher_data['events'].notna()]
                
                # Last 7 games
                l7_mask = get_recent_games_mask(pa_data, 7)
                if l7_mask.sum() > 0:
                    l7_data = pa_data[l7_mask]
                    recent_performance['L7'] = calculate_pitcher_stats(l7_data)

                    # Calculate L7 momentum
                    if recent_performance['L7'] and season_stats:
                        l7_momentum = calculate_momentum_features(recent_performance['L7'], season_stats, 'L7')
                        recent_performance['L7_momentum'] = l7_momentum
                    
                    # L7 handedness splits - outcome-based
                    if 'stand' in l7_data.columns:
                        recent_performance['L7_vs_LHB'] = calculate_pitcher_stats(l7_data[l7_data['stand'] == 'L'])
                        recent_performance['L7_vs_RHB'] = calculate_pitcher_stats(l7_data[l7_data['stand'] == 'R'])
                
                # Last 15 games  
                l15_mask = get_recent_games_mask(pa_data, 15)
                if l15_mask.sum() > 0:
                    l15_data = pa_data[l15_mask]
                    recent_performance['L15'] = calculate_pitcher_stats(l15_data)

                    # Calculate L15 momentum
                    if recent_performance['L15'] and season_stats:
                        l15_momentum = calculate_momentum_features(recent_performance['L15'], season_stats, 'L15')
                        recent_performance['L15_momentum'] = l15_momentum
                    
                    # L15 handedness splits - outcome-based
                    if 'stand' in l15_data.columns:
                        recent_performance['L15_vs_LHB'] = calculate_pitcher_stats(l15_data[l15_data['stand'] == 'L'])
                        recent_performance['L15_vs_RHB'] = calculate_pitcher_stats(l15_data[l15_data['stand'] == 'R'])
                
                # Last 30 games
                l30_mask = get_recent_games_mask(pa_data, 30)
                if l30_mask.sum() > 0:
                    l30_data = pa_data[l30_mask]
                    recent_performance['L30'] = calculate_pitcher_stats(l30_data)
                    
                    # L30 handedness splits - outcome-based
                    if 'stand' in l30_data.columns:
                        recent_performance['L30_vs_LHB'] = calculate_pitcher_stats(l30_data[l30_data['stand'] == 'L'])
                        recent_performance['L30_vs_RHB'] = calculate_pitcher_stats(l30_data[l30_data['stand'] == 'R'])
                    
                    # Calculate momentum features comparing L30 to season
                    if recent_performance['L30'] and season_stats:
                        l30_momentum = calculate_momentum_features(recent_performance['L30'], season_stats, 'L30')
                        recent_performance['L30_momentum'] = l30_momentum
                
                pitcher_info['recent_performance'] = recent_performance
              # Splits by batter handedness - CORRECTED: outcome-based
            if 'stand' in pitcher_data.columns:
                splits = {}
                # Get only plate appearances (outcomes) for splits
                pa_data = pitcher_data[pitcher_data['events'].notna()]
                
                for hand in ['L', 'R']:
                    hand_data = pa_data[pa_data['stand'] == hand]
                    # Calculate stats for each handedness - outcome-based
                    hand_stats = calculate_pitcher_stats(hand_data)
                    splits[f'vs_{hand}HB'] = hand_stats  # Use vs_LHB and vs_RHB for consistency
                pitcher_info['splits'] = splits
                
                # Calculate L30 splits momentum features now that splits are available
                recent_performance = pitcher_info.get('recent_performance', {})
                if recent_performance.get('L30_vs_LHB') and recent_performance.get('L30_vs_RHB'):
                    l30_splits = {
                        'vs_LH': recent_performance.get('L30_vs_LHB', {}),
                        'vs_RH': recent_performance.get('L30_vs_RHB', {})
                    }
                    splits_momentum = calculate_splits_momentum_features(l30_splits, splits)
                    pitcher_info['recent_performance']['L30_splits_momentum'] = splits_momentum
              # Enhanced pitch arsenal with traditional stats and handedness splits
            if 'pitch_type' in pitcher_data.columns:
                total_pitches = len(pitcher_data)
                
                for pitch_type, pitch_type_data in pitcher_data.groupby('pitch_type'):
                    if pd.isna(pitch_type) or pitch_type == '':
                        continue                    # Overall pitch stats (corrected to use outcome-based calculations)
                    pitch_stats = extract_enhanced_pitch_stats(pitch_type_data, pitch_type, total_pitches, pitcher_data)
                    
                    # Add handedness splits for this pitch type
                    if 'stand' in pitch_type_data.columns:
                        # vs LHB (Left-handed batters) - CORRECTED: outcome-based
                        lhb_data = pitch_type_data[pitch_type_data['stand'] == 'L']
                        if len(lhb_data) > 0:
                            # Get outcomes vs LHB with this pitch type
                            lhb_outcomes = pitcher_data[
                                (pitcher_data['events'].notna()) & 
                                (pitcher_data['pitch_type'] == pitch_type) &
                                (pitcher_data['stand'] == 'L')
                            ]
                            
                            # Build comprehensive vs_LHB stats using enhanced extraction
                            lhb_enhanced_stats = extract_enhanced_pitch_stats(lhb_data, pitch_type, len(lhb_data), pitcher_data)
                            
                            if not lhb_outcomes.empty:
                                lhb_stats = calculate_pitcher_stats(lhb_outcomes)
                                lhb_stats['outcome_encounters'] = len(lhb_outcomes)
                                lhb_stats['total_pitches'] = len(lhb_data)
                                
                                # FIX: Calculate proper usage rates
                                # Get TOTAL pitches to LHB (all pitch types)
                                total_to_lhb = len(pitcher_data[pitcher_data['stand'] == 'L'])
                                
                                # Primary metric: What % of pitches TO LHB is this pitch type?
                                if total_to_lhb > 0:
                                    lhb_stats['usage_rate'] = round_to_thousands(len(lhb_data) / total_to_lhb)
                                else:
                                    lhb_stats['usage_rate'] = 0.0
                                
                                # Secondary metric: What % of THIS PITCH TYPE goes to LHB?
                                lhb_stats['handedness_distribution'] = round_to_thousands(len(lhb_data) / len(pitch_type_data))
                                
                                # Merge enhanced stats with outcome stats
                                lhb_enhanced_stats.update(lhb_stats)
                                pitch_stats['vs_LHB'] = lhb_enhanced_stats
                            else:
                                # Even without outcomes, include enhanced biomechanical data
                                lhb_enhanced_stats['outcome_encounters'] = 0
                                lhb_enhanced_stats['total_pitches'] = len(lhb_data)
                                
                                # FIX: Calculate proper usage rates even without outcomes
                                total_to_lhb = len(pitcher_data[pitcher_data['stand'] == 'L'])
                                if total_to_lhb > 0:
                                    lhb_enhanced_stats['usage_rate'] = round_to_thousands(len(lhb_data) / total_to_lhb)
                                else:
                                    lhb_enhanced_stats['usage_rate'] = 0.0
                                
                                lhb_enhanced_stats['handedness_distribution'] = round_to_thousands(len(lhb_data) / len(pitch_type_data))
                                
                                pitch_stats['vs_LHB'] = lhb_enhanced_stats

                        # vs RHB (Right-handed batters) - CORRECTED: outcome-based
                        rhb_data = pitch_type_data[pitch_type_data['stand'] == 'R']
                        if len(rhb_data) > 0:
                            # Get outcomes vs RHB with this pitch type
                            rhb_outcomes = pitcher_data[
                                (pitcher_data['events'].notna()) & 
                                (pitcher_data['pitch_type'] == pitch_type) &
                                (pitcher_data['stand'] == 'R')
                            ]
                            
                            # Build comprehensive vs_RHB stats using enhanced extraction
                            rhb_enhanced_stats = extract_enhanced_pitch_stats(rhb_data, pitch_type, len(rhb_data), pitcher_data)
                            
                            if not rhb_outcomes.empty:
                                rhb_stats = calculate_pitcher_stats(rhb_outcomes)
                                rhb_stats['outcome_encounters'] = len(rhb_outcomes)
                                rhb_stats['total_pitches'] = len(rhb_data)
                                
                                # FIX: Calculate proper usage rates
                                # Get TOTAL pitches to RHB (all pitch types)
                                total_to_rhb = len(pitcher_data[pitcher_data['stand'] == 'R'])
                                
                                # Primary metric: What % of pitches TO RHB is this pitch type?
                                if total_to_rhb > 0:
                                    rhb_stats['usage_rate'] = round_to_thousands(len(rhb_data) / total_to_rhb)
                                else:
                                    rhb_stats['usage_rate'] = 0.0
                                
                                # Secondary metric: What % of THIS PITCH TYPE goes to RHB?
                                rhb_stats['handedness_distribution'] = round_to_thousands(len(rhb_data) / len(pitch_type_data))
                                
                                # Merge enhanced stats with outcome stats
                                rhb_enhanced_stats.update(rhb_stats)
                                pitch_stats['vs_RHB'] = rhb_enhanced_stats
                            else:
                                # Even without outcomes, include enhanced biomechanical data
                                rhb_enhanced_stats['outcome_encounters'] = 0
                                rhb_enhanced_stats['total_pitches'] = len(rhb_data)
                                
                                # FIX: Calculate proper usage rates even without outcomes
                                total_to_rhb = len(pitcher_data[pitcher_data['stand'] == 'R'])
                                if total_to_rhb > 0:
                                    rhb_enhanced_stats['usage_rate'] = round_to_thousands(len(rhb_data) / total_to_rhb)
                                else:
                                    rhb_enhanced_stats['usage_rate'] = 0.0
                                
                                rhb_enhanced_stats['handedness_distribution'] = round_to_thousands(len(rhb_data) / len(pitch_type_data))
                                
                                pitch_stats['vs_RHB'] = rhb_enhanced_stats
                    
                    pitcher_info['pitch_arsenal'][pitch_type] = pitch_stats
              # Fatigue patterns - CORRECTED: outcome-based stats with biomechanical data from all pitches
            fatigue_patterns = {}
            
            # Pitch count fatigue analysis           
            if 'pitch_number' in pitcher_data.columns:
                pitch_buckets = {
                    'early': pitcher_data[pitcher_data['pitch_number'] <= 25],
                    'middle': pitcher_data[(pitcher_data['pitch_number'] > 25) & (pitcher_data['pitch_number'] <= 75)],
                    'late': pitcher_data[pitcher_data['pitch_number'] > 75]
                }
                
                for bucket_name, bucket_data in pitch_buckets.items():
                    # Calculate traditional stats only from outcomes in this pitch count bucket
                    bucket_outcomes = bucket_data[bucket_data['events'].notna()]
                    if not bucket_outcomes.empty:
                        bucket_stats = calculate_pitcher_stats(bucket_outcomes)
                        bucket_stats['outcome_count'] = len(bucket_outcomes)
                    else:
                        bucket_stats = {
                            'AVG': 0.0, 'OBP': 0.0, 'SLG': 0.0, 'OPS': 0.0, 
                            'ISO': 0.0, 'wOBA': 0.0, 'K_pct': 0.0, 'BB_pct': 0.0,
                            'outcome_count': 0
                        }
                    
                    # Add pitch count and frequency from all pitches
                    bucket_stats['pitch_count'] = len(bucket_data)
                    bucket_stats['frequency'] = round_to_thousands(len(bucket_data) / len(pitcher_data))
                    
                    # Add biomechanical fatigue indicators (correctly from all pitches in bucket)
                    if 'release_speed' in bucket_data.columns:
                        bucket_stats['avg_velocity'] = safe_mean(bucket_data['release_speed'])
                    
                    fatigue_patterns[f'pitch_count_{bucket_name}'] = bucket_stats
              # Times through order analysis - CORRECTED: outcome-based
            if 'n_thruorder_pitcher' in pitcher_data.columns:
                tto_buckets = {
                    'first_time': pitcher_data[pitcher_data['n_thruorder_pitcher'] == 1],
                    'second_time': pitcher_data[pitcher_data['n_thruorder_pitcher'] == 2],
                    'third_time_plus': pitcher_data[pitcher_data['n_thruorder_pitcher'] >= 3]
                }
                for bucket_name, bucket_data in tto_buckets.items():
                    # Calculate traditional stats only from outcomes in this TTO bucket
                    tto_outcomes = bucket_data[bucket_data['events'].notna()]
                    if not tto_outcomes.empty:
                        tto_stats = calculate_pitcher_stats(tto_outcomes)
                        tto_stats['outcome_encounters'] = len(tto_outcomes)
                    else:
                        tto_stats = {
                            'AVG': 0.0, 'OBP': 0.0, 'SLG': 0.0, 'OPS': 0.0, 
                            'ISO': 0.0, 'wOBA': 0.0, 'K_pct': 0.0, 'BB_pct': 0.0,
                            'outcome_encounters': 0
                        }
                    
                    # Add total encounters and frequency from all pitches
                    tto_stats['total_encounters'] = len(bucket_data)
                    tto_stats['frequency'] = round_to_thousands(len(bucket_data) / len(pitcher_data))
                    
                    fatigue_patterns[f'times_through_{bucket_name}'] = tto_stats
            
            pitcher_info['fatigue_patterns'] = fatigue_patterns
            
            # Add strategic count bin statistics for pitcher
            logger.debug(f"Calculating count bin stats for pitcher {pitcher_id}")
            count_bin_stats = calculate_enhanced_count_bin_stats(pitcher_data, is_pitcher=True)
            pitcher_info['count_bin_performance'] = count_bin_stats
            
            # Add comprehensive strike zone analysis for pitcher
            try:
                comprehensive_strike_zone = calculate_comprehensive_pitcher_strike_zone_features(pitcher_data)
                if comprehensive_strike_zone:
                    if 'strike_zone' not in pitcher_info:
                        pitcher_info['strike_zone'] = {}
                    pitcher_info['strike_zone'].update(comprehensive_strike_zone)
            except Exception as e:
                logger.debug(f"Could not calculate comprehensive strike zone for pitcher {pitcher_id}: {e}")
            
            # Add comprehensive traditional stats for pitcher
            try:
                traditional_stats = calculate_comprehensive_pitcher_traditional_stats(pitcher_data)
                if traditional_stats:
                    pitcher_info['traditional_stats'] = traditional_stats
            except Exception as e:
                logger.debug(f"Could not calculate traditional stats for pitcher {pitcher_id}: {e}")
            
            # Add comprehensive situational stats for pitcher
            try:
                situational_stats = calculate_comprehensive_pitcher_situational_stats(pitcher_data)
                if situational_stats:
                    pitcher_info['situational_stats'] = situational_stats
            except Exception as e:
                logger.debug(f"Could not calculate situational stats for pitcher {pitcher_id}: {e}")
            
            # Streak regression analysis (xStats-against, velo trends, regime change)
            try:
                from streak_regression_analyzer import build_pitcher_streak_features
                streak_feats = build_pitcher_streak_features(
                    pitcher_data=pitcher_data,
                    season_stats=pitcher_info.get('season_stats', {}),
                    recent_perf=pitcher_info.get('recent_performance', {}),
                )
                if streak_feats:
                    pitcher_info['streak_regression'] = streak_feats
            except Exception as e:
                logger.debug(f"Could not compute streak regression for pitcher {pitcher_id}: {e}")
            
            pitcher_profiles[str(pitcher_id)] = pitcher_info
            
        except Exception as e:
            logger.warning(f"Failed to process pitcher {pitcher_id}: {e}")
            continue
    
    logger.info(f"Built enhanced profiles for {len(pitcher_profiles)} pitchers")
    return pitcher_profiles

def build_enhanced_batter_profiles(data, checkpoint_interval=100):
    """Build comprehensive batter profiles with traditional baseball statistics"""
    logger.info("Building enhanced batter profiles with traditional statistics...")
    
    batter_profiles = {}
    batter_groups = list(data.groupby('batter'))
    total_batters = len(batter_groups)
    
    logger.info(f"Processing {total_batters} unique batters...")
    
    # Create checkpoint directory
    checkpoint_dir = Path(__file__).parent / "profile_checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    
    for i, (batter_id, batter_data) in enumerate(batter_groups):
        if i % 50 == 0:  # Log every 50 batters
            logger.info(f"Processing batter {i+1}/{total_batters} ({(i+1)/total_batters*100:.1f}%)")
        
        # Save checkpoint every N batters
        if i > 0 and i % checkpoint_interval == 0:
            checkpoint_file = checkpoint_dir / f"batter_profiles_checkpoint_{i}.json"
            with open(checkpoint_file, 'w') as f:
                json.dump(batter_profiles, f, indent=2, cls=NumpyEncoder)
            logger.info(f"Saved batter checkpoint at {i} profiles to {checkpoint_file}")
            
            # Also save a sample for inspection
            if batter_profiles:
                sample_id = list(batter_profiles.keys())[0]
                sample_profile = batter_profiles[sample_id]
                logger.info(f"Sample batter profile structure: {list(sample_profile.keys())}")
                logger.info(f"Sample swing metrics: {sample_profile.get('swing_metrics', {}).keys()}")
        
        try:
            batter_id = int(batter_id)
              # Basic batter info - CORRECTED: total_pas should be outcomes, not all pitches
            batter_info = {
                'name': f'Batter_{batter_id}',
                'bats': batter_data['stand'].iloc[0] if 'stand' in batter_data.columns else 'R',
                'total_pas': len(batter_data[batter_data['events'].notna()]),  # Count outcomes, not all pitches
                'total_pitches_seen': len(batter_data),  # Add this for biomechanical context
                'games_played': batter_data['game_date'].nunique() if 'game_date' in batter_data.columns else 1,
                'swing_metrics': {},
                'season_stats': {},
                'splits': {},
                'recent_performance': {},
                'vs_pitch_type': {}
            }# Season-level traditional stats (with counting stats for main profile) - CORRECTED: outcome-based
            pa_data = batter_data[batter_data['events'].notna()]
            season_stats = calculate_basic_stats(pa_data)
            
            # Add counting stats to main season profile only - from outcomes
            pa = len(pa_data)
            ab = len(pa_data[pa_data['events'].notna() & 
                          ~pa_data['events'].isin(['walk', 'hit_by_pitch', 'catcher_interf', 'sac_bunt', 'sac_fly'])])
            hits = len(pa_data[pa_data['events'].isin(['single', 'double', 'triple', 'home_run'])])
            singles = len(pa_data[pa_data['events'] == 'single'])
            doubles = len(pa_data[pa_data['events'] == 'double']) 
            triples = len(pa_data[pa_data['events'] == 'triple'])
            hrs = len(pa_data[pa_data['events'] == 'home_run'])
            walks = len(pa_data[pa_data['events'] == 'walk'])
            hbp = len(pa_data[pa_data['events'] == 'hit_by_pitch'])
            strikeouts = len(pa_data[pa_data['events'].isin(['strikeout', 'strikeout_double_play'])])
            
            season_stats.update({
                'PA': pa,
                'AB': ab,
                'H': hits,
                '1B': singles,
                '2B': doubles,
                '3B': triples,
                'HR': hrs,
                'BB': walks,
                'K': strikeouts,
                'HBP': hbp
            })
            
            batter_info['season_stats'] = season_stats

            # Enhanced recent performance (L7, L15, L30 games) with handedness splits and momentum features
            if 'game_date' in batter_data.columns:
                recent_performance = {}
                
                # Get only plate appearances (outcomes) for batter
                pa_data = batter_data[batter_data['events'].notna()]
                
                # Last 7 games - overall and by handedness
                l7_mask = get_recent_games_mask(pa_data, 7)
                if l7_mask.sum() > 0:
                    l7_data = pa_data[l7_mask]
                    recent_performance['L7'] = calculate_basic_stats(l7_data)
                    
                    # L7 vs handedness splits - outcome-based
                    if 'p_throws' in l7_data.columns:
                        recent_performance['L7_vs_RHP'] = calculate_basic_stats(l7_data[l7_data['p_throws'] == 'R'])
                        recent_performance['L7_vs_LHP'] = calculate_basic_stats(l7_data[l7_data['p_throws'] == 'L'])
                
                # Last 15 games - overall and by handedness
                l15_mask = get_recent_games_mask(pa_data, 15)
                if l15_mask.sum() > 0:
                    l15_data = pa_data[l15_mask]
                    recent_performance['L15'] = calculate_basic_stats(l15_data)
                    
                    # L15 vs handedness splits - outcome-based
                    if 'p_throws' in l15_data.columns:
                        recent_performance['L15_vs_RHP'] = calculate_basic_stats(l15_data[l15_data['p_throws'] == 'R'])
                        recent_performance['L15_vs_LHP'] = calculate_basic_stats(l15_data[l15_data['p_throws'] == 'L'])
                
                # Last 30 games - overall and by handedness
                l30_mask = get_recent_games_mask(pa_data, 30)
                if l30_mask.sum() > 0:
                    l30_data = pa_data[l30_mask]
                    recent_performance['L30'] = calculate_basic_stats(l30_data)
                    
                    # L30 vs handedness splits - outcome-based
                    if 'p_throws' in l30_data.columns:
                        recent_performance['L30_vs_RHP'] = calculate_basic_stats(l30_data[l30_data['p_throws'] == 'R'])
                        recent_performance['L30_vs_LHP'] = calculate_basic_stats(l30_data[l30_data['p_throws'] == 'L'])
                    
                    # Calculate momentum features comparing L30 to season
                    if recent_performance['L30'] and season_stats:
                        momentum_features = calculate_momentum_features(recent_performance['L30'], season_stats)
                        recent_performance['L30_momentum'] = momentum_features
                
                batter_info['recent_performance'] = recent_performance
              # Splits by pitcher handedness - CORRECTED: outcome-based
            if 'p_throws' in batter_data.columns:
                splits = {}
                # Get only plate appearances (outcomes) for splits
                pa_data = batter_data[batter_data['events'].notna()]
                
                for hand in ['L', 'R']:
                    hand_data = pa_data[pa_data['p_throws'] == hand]
                    # Calculate stats for each handedness - outcome-based
                    hand_stats = calculate_basic_stats(hand_data)
                    splits[f'vs_{hand}HP'] = hand_stats
                batter_info['splits'] = splits
                
                # Calculate L30 splits momentum features now that splits are available
                recent_performance = batter_info.get('recent_performance', {})
                if recent_performance.get('L30_vs_RHP') and recent_performance.get('L30_vs_LHP'):
                    l30_splits = {
                        'vs_RHP': recent_performance.get('L30_vs_RHP', {}),
                        'vs_LHP': recent_performance.get('L30_vs_LHP', {})
                    }
                    splits_momentum = calculate_splits_momentum_features(l30_splits, splits)
                    batter_info['recent_performance']['L30_splits_momentum'] = splits_momentum
              # Enhanced swing metrics - CORRECTED: only from contact/swing events
            swing_metrics = {}
            
            # Get swing events (contact and swinging strikes)
            swing_events = batter_data[batter_data['type'].isin(['X', 'S'])] if 'type' in batter_data.columns else batter_data
            
            # Swing mechanics (from all swing attempts)
            swing_features = ['bat_speed', 'attack_angle', 'attack_direction', 'swing_path_tilt', 'swing_length']
            for feature in swing_features:
                if feature in swing_events.columns:
                    swing_metrics[f'avg_{feature}'] = safe_mean(swing_events[feature])
                    swing_metrics[f'std_{feature}'] = safe_std(swing_events[feature])
            
            # Contact metrics - CORRECTED: only from batted balls (events with launch_speed)
            contact_data = batter_data[batter_data['launch_speed'].notna()] if 'launch_speed' in batter_data.columns else pd.DataFrame()
            
            if not contact_data.empty:
                swing_metrics['avg_exit_velocity'] = safe_mean(contact_data['launch_speed'])
                swing_metrics['std_exit_velocity'] = safe_std(contact_data['launch_speed'])
                swing_metrics['max_exit_velocity'] = safe_percentile(contact_data['launch_speed'], 95)
                swing_metrics['contact_rate'] = round_to_thousands(len(contact_data) / len(swing_events) if len(swing_events) > 0 else 0)
                
                # Add EV bounds for physics simulation
                ev_bounds = calculate_exit_velocity_bounds(contact_data)
                swing_metrics.update(ev_bounds)
            
            if 'launch_angle' in contact_data.columns and not contact_data.empty:
                swing_metrics['avg_launch_angle'] = safe_mean(contact_data['launch_angle'])
                swing_metrics['std_launch_angle'] = safe_std(contact_data['launch_angle'])
                
                # Add LA bounds for physics simulation
                la_bounds = calculate_launch_angle_bounds(contact_data)
                swing_metrics.update(la_bounds)
                
            # Add spray angle tendencies if available
            if 'hc_x' in contact_data.columns and not contact_data.empty:
                # Calculate spray tendency (negative = pull, positive = opposite field)
                spray_angles = []
                for _, row in contact_data.iterrows():
                    if pd.notna(row['hc_x']) and pd.notna(row['hc_y']):
                        # Simple spray angle calculation (more sophisticated could be added)
                        if row['hc_y'] > 0:  # Valid batted ball coordinate
                            spray_angle = np.arctan2(row['hc_x'] - 125.42, row['hc_y']) * 180 / np.pi
                            spray_angles.append(spray_angle)
                
                if spray_angles:
                    swing_metrics['spray_tendency'] = round_to_thousands(np.mean(spray_angles))
                    swing_metrics['spray_variance'] = round_to_thousands(np.std(spray_angles))
                else:
                    swing_metrics['spray_tendency'] = 0.0
                    swing_metrics['spray_variance'] = 15.0
            else:
                # Default spray characteristics
                swing_metrics['spray_tendency'] = 0.0
                swing_metrics['spray_variance'] = 15.0
                
            batter_info['swing_metrics'] = swing_metrics
              # Performance vs different pitch types with traditional stats - CORRECTED
            if 'pitch_type' in batter_data.columns:
                vs_pitch_type = {}
                total_pitches_faced = len(batter_data)
                unique_pitch_types = batter_data['pitch_type'].unique()
                
                # Get all plate appearances (outcomes) for this batter
                pa_outcomes = batter_data[batter_data['events'].notna()]
                
                for pitch_type in unique_pitch_types:
                    if pd.isna(pitch_type) or pitch_type == '':
                        continue
                    
                    pitch_type_data = batter_data[batter_data['pitch_type'] == pitch_type]
                    
                    # CORRECTED: Get outcomes that ended with this pitch type
                    pitch_type_outcomes = pa_outcomes[pa_outcomes['pitch_type'] == pitch_type]
                    
                    # Calculate stats based on outcomes, not all pitches
                    if not pitch_type_outcomes.empty:
                        pitch_type_stats = calculate_basic_stats(pitch_type_outcomes)
                        pitch_type_stats['outcome_encounters'] = len(pitch_type_outcomes)
                        
                        # Add comprehensive count stats that training pipeline expects
                        pa = len(pitch_type_outcomes)
                        ab = len(pitch_type_outcomes[~pitch_type_outcomes['events'].isin(['walk', 'hit_by_pitch', 'catcher_interf', 'sac_bunt', 'sac_fly'])])
                        hits = len(pitch_type_outcomes[pitch_type_outcomes['events'].isin(['single', 'double', 'triple', 'home_run'])])
                        singles = len(pitch_type_outcomes[pitch_type_outcomes['events'] == 'single'])
                        doubles = len(pitch_type_outcomes[pitch_type_outcomes['events'] == 'double'])
                        triples = len(pitch_type_outcomes[pitch_type_outcomes['events'] == 'triple'])
                        hrs = len(pitch_type_outcomes[pitch_type_outcomes['events'] == 'home_run'])
                        bbs = len(pitch_type_outcomes[pitch_type_outcomes['events'] == 'walk'])
                        ks = len(pitch_type_outcomes[pitch_type_outcomes['events'].isin(['strikeout', 'strikeout_double_play'])])
                        
                        # Add count stats
                        pitch_type_stats.update({
                            'PA': pa,
                            'H': hits,
                            'AB': ab,
                            'BB': bbs,
                            'K': ks,
                            'singles': singles,
                            'doubles': doubles,
                            'triples': triples,
                            'HR': hrs
                        })
                        
                        # Add derived rate stats
                        pitch_type_stats['BB_rate'] = safe_divide(bbs, pa)
                        pitch_type_stats['K_rate'] = safe_divide(ks, pa)  # Same as K_pct but different name
                        pitch_type_stats['XBH'] = doubles + triples + hrs
                        pitch_type_stats['TB'] = singles + (doubles * 2) + (triples * 3) + (hrs * 4)
                        
                    else:
                        # No outcomes with this pitch type (all were non-terminal pitches)
                        pitch_type_stats = {
                            'AVG': 0.0, 'OBP': 0.0, 'SLG': 0.0, 'OPS': 0.0, 
                            'ISO': 0.0, 'wOBA': 0.0, 'K_pct': 0.0, 'BB_pct': 0.0,
                            'outcome_encounters': 0,
                            'PA': 0, 'H': 0, 'AB': 0, 'BB': 0, 'K': 0,
                            'singles': 0, 'doubles': 0, 'triples': 0, 'HR': 0,
                            'BB_rate': 0.0, 'K_rate': 0.0, 'XBH': 0, 'TB': 0
                        }
                    
                    # Add pitch-level metrics (correctly from all pitches of this type)
                    pitch_type_stats['total_pitches'] = len(pitch_type_data)
                    pitch_type_stats['frequency'] = round_to_thousands(len(pitch_type_data) / total_pitches_faced)
                    
                    # Add advanced rate stats from pitch-level data
                    if len(pitch_type_data) > 0:
                        swings = len(pitch_type_data[pitch_type_data['description'].str.contains('swinging|foul|hit_into_play', na=False)])
                        total_pitches = len(pitch_type_data)
                        contacts = len(pitch_type_data[pitch_type_data['description'].str.contains('foul|hit_into_play', na=False)])
                        zone_pitches = len(pitch_type_data[pitch_type_data['zone'] <= 9]) if 'zone' in pitch_type_data.columns else 0
                        
                        # Calculate plate discipline metrics
                        pitch_type_stats['swing_rate'] = safe_divide(swings, total_pitches)
                        pitch_type_stats['contact_rate'] = safe_divide(contacts, swings) if swings > 0 else 0.0
                        pitch_type_stats['zone_rate'] = safe_divide(zone_pitches, total_pitches)
                        pitch_type_stats['whiff_rate'] = safe_divide(swings - contacts, swings) if swings > 0 else 0.0
                        
                        # Chase rate calculation (swings at pitches outside zone)
                        if 'zone' in pitch_type_data.columns:
                            out_zone_pitches = pitch_type_data[pitch_type_data['zone'] > 9]
                            out_zone_swings = len(out_zone_pitches[out_zone_pitches['description'].str.contains('swinging|foul|hit_into_play', na=False)])
                            pitch_type_stats['chase_rate'] = safe_divide(out_zone_swings, len(out_zone_pitches)) if len(out_zone_pitches) > 0 else 0.0
                        else:
                            pitch_type_stats['chase_rate'] = 0.0
                    else:
                        pitch_type_stats.update({
                            'swing_rate': 0.0, 'contact_rate': 0.0, 'zone_rate': 0.0,
                            'whiff_rate': 0.0, 'chase_rate': 0.0
                        })
                    
                    # Add swing metrics vs this pitch type
                    for feature in swing_features:
                        if feature in pitch_type_data.columns:
                            pitch_type_stats[f'avg_{feature}'] = safe_mean(pitch_type_data[feature])
                    
                    # Contact quality vs this pitch type
                    if 'launch_speed' in pitch_type_data.columns:
                        pitch_type_stats['avg_exit_velocity'] = safe_mean(pitch_type_data['launch_speed'])
                    if 'launch_angle' in pitch_type_data.columns:
                        pitch_type_stats['avg_launch_angle'] = safe_mean(pitch_type_data['launch_angle'])
                      # Add handedness splits for this pitch type - CORRECTED: outcome-based
                    if 'p_throws' in pitch_type_data.columns:
                        # vs RHP for this pitch type - outcome-based stats
                        vs_rhp_outcomes = pitch_type_outcomes[pitch_type_outcomes['p_throws'] == 'R'] if not pitch_type_outcomes.empty else pd.DataFrame()
                        vs_rhp_all_pitches = pitch_type_data[pitch_type_data['p_throws'] == 'R']
                        
                        if len(vs_rhp_all_pitches) > 0:
                            if not vs_rhp_outcomes.empty:
                                rhp_stats = calculate_basic_stats(vs_rhp_outcomes)
                                rhp_stats['outcome_encounters'] = len(vs_rhp_outcomes)
                                
                                # Add comprehensive count stats for vs RHP
                                pa = len(vs_rhp_outcomes)
                                ab = len(vs_rhp_outcomes[~vs_rhp_outcomes['events'].isin(['walk', 'hit_by_pitch', 'catcher_interf', 'sac_bunt', 'sac_fly'])])
                                hits = len(vs_rhp_outcomes[vs_rhp_outcomes['events'].isin(['single', 'double', 'triple', 'home_run'])])
                                singles = len(vs_rhp_outcomes[vs_rhp_outcomes['events'] == 'single'])
                                doubles = len(vs_rhp_outcomes[vs_rhp_outcomes['events'] == 'double'])
                                triples = len(vs_rhp_outcomes[vs_rhp_outcomes['events'] == 'triple'])
                                hrs = len(vs_rhp_outcomes[vs_rhp_outcomes['events'] == 'home_run'])
                                bbs = len(vs_rhp_outcomes[vs_rhp_outcomes['events'] == 'walk'])
                                ks = len(vs_rhp_outcomes[vs_rhp_outcomes['events'].isin(['strikeout', 'strikeout_double_play'])])
                                
                                rhp_stats.update({
                                    'PA': pa, 'H': hits, 'AB': ab, 'BB': bbs, 'K': ks,
                                    'singles': singles, 'doubles': doubles, 'triples': triples, 'HR': hrs,
                                    'BB_rate': safe_divide(bbs, pa), 'K_rate': safe_divide(ks, pa),
                                    'XBH': doubles + triples + hrs, 'TB': singles + (doubles * 2) + (triples * 3) + (hrs * 4)
                                })
                            else:
                                rhp_stats = {
                                    'AVG': 0.0, 'OBP': 0.0, 'SLG': 0.0, 'OPS': 0.0, 
                                    'ISO': 0.0, 'wOBA': 0.0, 'K_pct': 0.0, 'BB_pct': 0.0,
                                    'outcome_encounters': 0,
                                    'PA': 0, 'H': 0, 'AB': 0, 'BB': 0, 'K': 0,
                                    'singles': 0, 'doubles': 0, 'triples': 0, 'HR': 0,
                                    'BB_rate': 0.0, 'K_rate': 0.0, 'XBH': 0, 'TB': 0
                                }
                            
                            rhp_stats['total_pitches'] = len(vs_rhp_all_pitches)
                            rhp_stats['frequency'] = round_to_thousands(len(vs_rhp_all_pitches) / len(pitch_type_data))
                            
                            # Add advanced rate stats for vs RHP
                            swings = len(vs_rhp_all_pitches[vs_rhp_all_pitches['description'].str.contains('swinging|foul|hit_into_play', na=False)])
                            total_pitches = len(vs_rhp_all_pitches)
                            contacts = len(vs_rhp_all_pitches[vs_rhp_all_pitches['description'].str.contains('foul|hit_into_play', na=False)])
                            zone_pitches = len(vs_rhp_all_pitches[vs_rhp_all_pitches['zone'] <= 9]) if 'zone' in vs_rhp_all_pitches.columns else 0
                            
                            rhp_stats['swing_rate'] = safe_divide(swings, total_pitches)
                            rhp_stats['contact_rate'] = safe_divide(contacts, swings) if swings > 0 else 0.0
                            rhp_stats['zone_rate'] = safe_divide(zone_pitches, total_pitches)
                            rhp_stats['whiff_rate'] = safe_divide(swings - contacts, swings) if swings > 0 else 0.0
                            
                            if 'zone' in vs_rhp_all_pitches.columns:
                                out_zone_pitches = vs_rhp_all_pitches[vs_rhp_all_pitches['zone'] > 9]
                                out_zone_swings = len(out_zone_pitches[out_zone_pitches['description'].str.contains('swinging|foul|hit_into_play', na=False)])
                                rhp_stats['chase_rate'] = safe_divide(out_zone_swings, len(out_zone_pitches)) if len(out_zone_pitches) > 0 else 0.0
                            else:
                                rhp_stats['chase_rate'] = 0.0
                            
                            # Add swing metrics vs RHP for this pitch type (biomechanical - from all pitches)
                            for feature in swing_features:
                                if feature in vs_rhp_all_pitches.columns:
                                    rhp_stats[f'avg_{feature}'] = safe_mean(vs_rhp_all_pitches[feature])
                            
                            pitch_type_stats['vs_RHP'] = rhp_stats
                        
                        # vs LHP for this pitch type - outcome-based stats
                        vs_lhp_outcomes = pitch_type_outcomes[pitch_type_outcomes['p_throws'] == 'L'] if not pitch_type_outcomes.empty else pd.DataFrame()
                        vs_lhp_all_pitches = pitch_type_data[pitch_type_data['p_throws'] == 'L']
                        
                        if len(vs_lhp_all_pitches) > 0:
                            if not vs_lhp_outcomes.empty:
                                lhp_stats = calculate_basic_stats(vs_lhp_outcomes)
                                lhp_stats['outcome_encounters'] = len(vs_lhp_outcomes)
                                
                                # Add comprehensive count stats for vs LHP
                                pa = len(vs_lhp_outcomes)
                                ab = len(vs_lhp_outcomes[~vs_lhp_outcomes['events'].isin(['walk', 'hit_by_pitch', 'catcher_interf', 'sac_bunt', 'sac_fly'])])
                                hits = len(vs_lhp_outcomes[vs_lhp_outcomes['events'].isin(['single', 'double', 'triple', 'home_run'])])
                                singles = len(vs_lhp_outcomes[vs_lhp_outcomes['events'] == 'single'])
                                doubles = len(vs_lhp_outcomes[vs_lhp_outcomes['events'] == 'double'])
                                triples = len(vs_lhp_outcomes[vs_lhp_outcomes['events'] == 'triple'])
                                hrs = len(vs_lhp_outcomes[vs_lhp_outcomes['events'] == 'home_run'])
                                bbs = len(vs_lhp_outcomes[vs_lhp_outcomes['events'] == 'walk'])
                                ks = len(vs_lhp_outcomes[vs_lhp_outcomes['events'].isin(['strikeout', 'strikeout_double_play'])])
                                
                                lhp_stats.update({
                                    'PA': pa, 'H': hits, 'AB': ab, 'BB': bbs, 'K': ks,
                                    'singles': singles, 'doubles': doubles, 'triples': triples, 'HR': hrs,
                                    'BB_rate': safe_divide(bbs, pa), 'K_rate': safe_divide(ks, pa),
                                    'XBH': doubles + triples + hrs, 'TB': singles + (doubles * 2) + (triples * 3) + (hrs * 4)
                                })
                            else:
                                lhp_stats = {
                                    'AVG': 0.0, 'OBP': 0.0, 'SLG': 0.0, 'OPS': 0.0, 
                                    'ISO': 0.0, 'wOBA': 0.0, 'K_pct': 0.0, 'BB_pct': 0.0,
                                    'outcome_encounters': 0,
                                    'PA': 0, 'H': 0, 'AB': 0, 'BB': 0, 'K': 0,
                                    'singles': 0, 'doubles': 0, 'triples': 0, 'HR': 0,
                                    'BB_rate': 0.0, 'K_rate': 0.0, 'XBH': 0, 'TB': 0
                                }
                            
                            lhp_stats['total_pitches'] = len(vs_lhp_all_pitches)
                            lhp_stats['frequency'] = round_to_thousands(len(vs_lhp_all_pitches) / len(pitch_type_data))
                            
                            # Add advanced rate stats for vs LHP
                            swings = len(vs_lhp_all_pitches[vs_lhp_all_pitches['description'].str.contains('swinging|foul|hit_into_play', na=False)])
                            total_pitches = len(vs_lhp_all_pitches)
                            contacts = len(vs_lhp_all_pitches[vs_lhp_all_pitches['description'].str.contains('foul|hit_into_play', na=False)])
                            zone_pitches = len(vs_lhp_all_pitches[vs_lhp_all_pitches['zone'] <= 9]) if 'zone' in vs_lhp_all_pitches.columns else 0
                            
                            lhp_stats['swing_rate'] = safe_divide(swings, total_pitches)
                            lhp_stats['contact_rate'] = safe_divide(contacts, swings) if swings > 0 else 0.0
                            lhp_stats['zone_rate'] = safe_divide(zone_pitches, total_pitches)
                            lhp_stats['whiff_rate'] = safe_divide(swings - contacts, swings) if swings > 0 else 0.0
                            
                            if 'zone' in vs_lhp_all_pitches.columns:
                                out_zone_pitches = vs_lhp_all_pitches[vs_lhp_all_pitches['zone'] > 9]
                                out_zone_swings = len(out_zone_pitches[out_zone_pitches['description'].str.contains('swinging|foul|hit_into_play', na=False)])
                                lhp_stats['chase_rate'] = safe_divide(out_zone_swings, len(out_zone_pitches)) if len(out_zone_pitches) > 0 else 0.0
                            else:
                                lhp_stats['chase_rate'] = 0.0
                            
                            # Add swing metrics vs LHP for this pitch type (biomechanical - from all pitches)
                            for feature in swing_features:
                                if feature in vs_lhp_all_pitches.columns:
                                    lhp_stats[f'avg_{feature}'] = safe_mean(vs_lhp_all_pitches[feature])
                            
                            pitch_type_stats['vs_LHP'] = lhp_stats
                    
                    vs_pitch_type[pitch_type] = pitch_type_stats
                
                batter_info['vs_pitch_type'] = vs_pitch_type
            
            # Add strategic count bin statistics
            logger.debug(f"Calculating count bin stats for batter {batter_id}")
            count_bin_stats = calculate_enhanced_count_bin_stats(batter_data, is_pitcher=False)
            batter_info['count_bin_performance'] = count_bin_stats
            
            # Add strike zone boundaries (based on batter characteristics)
            strike_zone = calculate_strike_zone_boundaries(batter_id, batter_info['bats'])
            batter_info['strike_zone'] = strike_zone
            
            # Add comprehensive strike zone analysis
            try:
                comprehensive_strike_zone = calculate_comprehensive_strike_zone_features(batter_data)
                if comprehensive_strike_zone:
                    batter_info['strike_zone'].update(comprehensive_strike_zone)
            except Exception as e:
                logger.debug(f"Could not calculate comprehensive strike zone for batter {batter_id}: {e}")
            
            # Add comprehensive traditional stats
            try:
                traditional_stats = calculate_comprehensive_traditional_stats(batter_data)
                if traditional_stats:
                    batter_info['traditional_stats'] = traditional_stats
            except Exception as e:
                logger.debug(f"Could not calculate traditional stats for batter {batter_id}: {e}")
            
            # Add comprehensive situational stats  
            try:
                situational_stats = calculate_comprehensive_situational_stats(batter_data)
                if situational_stats:
                    batter_info['situational_stats'] = situational_stats
            except Exception as e:
                logger.debug(f"Could not calculate situational stats for batter {batter_id}: {e}")
            
            # Streak regression analysis (xStats, trend acceleration, regime change)
            try:
                from streak_regression_analyzer import build_batter_streak_features
                streak_feats = build_batter_streak_features(
                    batter_data=batter_data,
                    season_stats=batter_info.get('season_stats', {}),
                    recent_perf=batter_info.get('recent_performance', {}),
                    swing_metrics=batter_info.get('swing_metrics', {}),
                )
                if streak_feats:
                    batter_info['streak_regression'] = streak_feats
            except Exception as e:
                logger.debug(f"Could not compute streak regression for batter {batter_id}: {e}")
            
            batter_profiles[str(batter_id)] = batter_info
            
        except Exception as e:
            logger.warning(f"Failed to process batter {batter_id}: {e}")
            continue
    
    logger.info(f"Built enhanced profiles for {len(batter_profiles)} batters")
    return batter_profiles

def build_fielder_heatmaps(data):
    """Build fielder heatmaps from Statcast data showing defensive performance by zone"""
    logger.info("Building fielder heatmaps from Statcast data...")
    
    # Filter to only ball-in-play events with hit coordinates
    fielding_data = data[
        (data['events'].notna()) & 
        (data['hc_x'].notna()) & 
        (data['hc_y'].notna()) &
        (data['events'].isin(['single', 'double', 'triple', 'home_run', 'field_out', 'force_out', 
                             'double_play', 'triple_play', 'fielders_choice', 'sac_bunt', 'sac_fly']))
    ].copy()
    
    if fielding_data.empty:
        logger.warning("No fielding data available with hit coordinates")
        return {}
    
    logger.info(f"Processing {len(fielding_data)} fielding events")
    
    # Define grid for field zones
    grid_size = 50
    field_bounds = {
        'hc_x_min': 0,     # Minimum x coordinate
        'hc_x_max': 250,   # Maximum x coordinate  
        'hc_y_min': 0,     # Home plate
        'hc_y_max': 500    # Deep outfield
    }
    
    def coords_to_zone_id(hc_x, hc_y):
        """Convert hit coordinates to zone ID"""
        if pd.isna(hc_x) or pd.isna(hc_y):
            return None
            
        # Normalize coordinates to grid
        x_normalized = (hc_x - field_bounds['hc_x_min']) / (
            field_bounds['hc_x_max'] - field_bounds['hc_x_min']
        )
        y_normalized = (hc_y - field_bounds['hc_y_min']) / (
            field_bounds['hc_y_max'] - field_bounds['hc_y_min']
        )
        
        # Clamp to valid range
        x_normalized = max(0, min(1, x_normalized))
        y_normalized = max(0, min(1, y_normalized))
        
        # Convert to grid indices
        x_idx = int(x_normalized * (grid_size - 1))
        y_idx = int(y_normalized * (grid_size - 1))
        
        return f"{x_idx}_{y_idx}"
    
    # Add zone IDs to data
    fielding_data['zone_id'] = fielding_data.apply(
        lambda row: coords_to_zone_id(row['hc_x'], row['hc_y']), axis=1
    )
    
    # Remove events without valid zones
    fielding_data = fielding_data[fielding_data['zone_id'].notna()]
    
    if fielding_data.empty:
        logger.warning("No fielding events with valid zones")
        return {}
    
    # Define what constitutes a successful fielding play
    successful_outcomes = ['field_out', 'force_out', 'double_play', 'triple_play', 'sac_bunt', 'sac_fly']
    fielding_data['is_successful'] = fielding_data['events'].isin(successful_outcomes)
    
    # Calculate league average success rate by zone
    league_avg_rates = {}
    zone_stats = fielding_data.groupby('zone_id').agg({
        'is_successful': ['count', 'sum']
    }).round(3)
    
    for zone_id in zone_stats.index:
        total_plays = zone_stats.loc[zone_id, ('is_successful', 'count')]
        successful_plays = zone_stats.loc[zone_id, ('is_successful', 'sum')]
        league_avg_rates[zone_id] = successful_plays / total_plays if total_plays > 0 else 0.0
    
    # Build individual fielder heatmaps
    fielder_heatmaps = {}
    
    # Get all fielder columns and their positions
    fielder_columns = []
    position_map = {}
    
    for pos_num in range(2, 10):  # Positions 2-9 (C, 1B, 2B, 3B, SS, LF, CF, RF)
        col_name = f'fielder_{pos_num}'
        if col_name in fielding_data.columns:
            fielder_columns.append(col_name)
            position_names = {2: 'C', 3: '1B', 4: '2B', 5: '3B', 6: 'SS', 7: 'LF', 8: 'CF', 9: 'RF'}
            position_map[col_name] = position_names.get(pos_num, f'POS{pos_num}')
    
    logger.info(f"Found fielder columns: {fielder_columns}")
    
    # Process each fielder column
    for fielder_col in fielder_columns:
        position = position_map[fielder_col]
        fielders_in_position = fielding_data[fielding_data[fielder_col].notna()][fielder_col].unique()
        
        logger.info(f"Processing {len(fielders_in_position)} {position} fielders")
        
        for fielder_id in fielders_in_position:
            if pd.isna(fielder_id):
                continue
                
            fielder_id = str(int(fielder_id))  # Convert to string ID
            
            # Get all plays by this fielder
            fielder_plays = fielding_data[fielding_data[fielder_col] == int(fielder_id)]
            
            if len(fielder_plays) < 10:  # Minimum plays required
                continue
            
            # Calculate success rate by zone for this fielder
            fielder_zone_stats = fielder_plays.groupby('zone_id').agg({
                'is_successful': ['count', 'sum']
            })
            
            # Initialize fielder heatmap
            fielder_heatmap = {
                'success_rate_added': {},
                'total_plays': {},
                'position': position,
                'success_rate': {}
            }
            
            # Calculate success rate added (above/below league average) for each zone
            for zone_id in fielder_zone_stats.index:
                total_plays = fielder_zone_stats.loc[zone_id, ('is_successful', 'count')]
                successful_plays = fielder_zone_stats.loc[zone_id, ('is_successful', 'sum')]
                
                if total_plays >= 3:  # Minimum plays in zone
                    fielder_success_rate = successful_plays / total_plays
                    league_avg = league_avg_rates.get(zone_id, 0.25)  # Default league average
                    
                    success_rate_added = fielder_success_rate - league_avg
                    
                    fielder_heatmap['success_rate_added'][zone_id] = round_to_thousands(success_rate_added)
                    fielder_heatmap['success_rate'][zone_id] = round_to_thousands(fielder_success_rate)
                    fielder_heatmap['total_plays'][zone_id] = int(total_plays)
            
            if fielder_heatmap['success_rate_added']:  # Only add if has data
                fielder_heatmaps[fielder_id] = fielder_heatmap
    
    logger.info(f"Built heatmaps for {len(fielder_heatmaps)} fielders")
    
    # Return complete heatmap data
    return {
        'player_heatmaps': fielder_heatmaps,
        'league_avg_rates': league_avg_rates,
        'grid_size': grid_size,
        'field_bounds': field_bounds,
        'metadata': {
            'created': datetime.now().isoformat(),
            'total_players': len(fielder_heatmaps),
            'total_zones': len(league_avg_rates),
            'min_plays_per_player': 10,
            'min_plays_per_zone': 3
        }
    }

class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy data types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def save_enhanced_player_profiles(pitcher_profiles, batter_profiles, output_dir='enhanced_player_profiles'):
    """Save enhanced player profiles to JSON files"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save pitcher profiles
    pitcher_file = output_path / 'enhanced_pitcher_profiles.json'
    with open(pitcher_file, 'w') as f:
        json.dump(pitcher_profiles, f, indent=2, cls=NumpyEncoder)
    logger.info(f"Saved enhanced pitcher profiles to {pitcher_file}")
    
    # Save batter profiles
    batter_file = output_path / 'enhanced_batter_profiles.json'
    with open(batter_file, 'w') as f:
        json.dump(batter_profiles, f, indent=2, cls=NumpyEncoder)
    logger.info(f"Saved enhanced batter profiles to {batter_file}")
    
    return pitcher_file, batter_file

def analyze_enhanced_profile_quality(pitcher_profiles, batter_profiles):
    """Analyze the quality and completeness of enhanced player profiles"""
    logger.info("ANALYZING ENHANCED PLAYER PROFILE QUALITY")
    logger.info("=" * 70)
    
    # Pitcher analysis
    logger.info(f"Total pitchers profiled: {len(pitcher_profiles)}")
    
    pitchers_with_full_stats = 0
    pitchers_with_splits = 0
    pitchers_with_recent = 0
    pitchers_with_arsenal = 0
    
    # Sample some key stats to show
    sample_pitcher = None
    
    for pitcher_id, profile in pitcher_profiles.items():
        if not sample_pitcher:
            sample_pitcher = profile
            
        # Check for comprehensive stats
        season_stats = profile.get('season_stats', {})
        if season_stats.get('AVG') is not None and season_stats.get('wOBA') is not None:
            pitchers_with_full_stats += 1
            
        # Check for splits
        if profile.get('splits'):
            pitchers_with_splits += 1
            
        # Check for recent performance
        if profile.get('recent_performance'):
            pitchers_with_recent += 1
            
        # Check for pitch arsenal
        if profile.get('pitch_arsenal'):
            pitchers_with_arsenal += 1
    
    logger.info(f"Pitchers with full traditional stats: {pitchers_with_full_stats}")
    logger.info(f"Pitchers with handedness splits: {pitchers_with_splits}")
    logger.info(f"Pitchers with recent performance data: {pitchers_with_recent}")
    logger.info(f"Pitchers with pitch arsenal data: {pitchers_with_arsenal}")
    
    # Show sample pitcher stats
    if sample_pitcher:
        logger.info(f"\nSample Pitcher Traditional Stats:")
        season_stats = sample_pitcher.get('season_stats', {})
        logger.info(f"  opponent AVG: {season_stats.get('AVG', 'N/A')}")
        logger.info(f"  opponent wOBA: {season_stats.get('wOBA', 'N/A')}")
        logger.info(f"  WHIP: {season_stats.get('WHIP', 'N/A')}")
        logger.info(f"  K/9: {season_stats.get('K_per_9', 'N/A')}")
        logger.info(f"  FIP: {season_stats.get('FIP', 'N/A')}")
    
    # Batter analysis
    logger.info(f"\nTotal batters profiled: {len(batter_profiles)}")
    
    batters_with_full_stats = 0
    batters_with_splits = 0
    batters_with_recent = 0
    batters_with_pitch_splits = 0
    
    sample_batter = None
    
    for batter_id, profile in batter_profiles.items():
        if not sample_batter:
            sample_batter = profile
            
        # Check for comprehensive stats
        season_stats = profile.get('season_stats', {})
        if season_stats.get('AVG') is not None and season_stats.get('wOBA') is not None:
            batters_with_full_stats += 1
            
        # Check for splits
        if profile.get('splits'):
            batters_with_splits += 1
            
        # Check for recent performance
        if profile.get('recent_performance'):
            batters_with_recent += 1
            
        # Check for pitch type splits
        if profile.get('vs_pitch_type'):
            batters_with_pitch_splits += 1
    
    logger.info(f"Batters with full traditional stats: {batters_with_full_stats}")
    logger.info(f"Batters with handedness splits: {batters_with_splits}")
    logger.info(f"Batters with recent performance data: {batters_with_recent}")
    logger.info(f"Batters with pitch type splits: {batters_with_pitch_splits}")
    
    # Show sample batter stats
    if sample_batter:
        logger.info(f"\nSample Batter Traditional Stats:")
        season_stats = sample_batter.get('season_stats', {})
        logger.info(f"  AVG: {season_stats.get('AVG', 'N/A')}")
        logger.info(f"  wOBA: {season_stats.get('wOBA', 'N/A')}")
        logger.info(f"  ISO: {season_stats.get('ISO', 'N/A')}")
        logger.info(f"  K%: {season_stats.get('K_pct', 'N/A')}")
        logger.info(f"  BB%: {season_stats.get('BB_pct', 'N/A')}")

def calculate_strike_zone_boundaries(batter_id, batter_stand='R'):
    """
    Calculate strike zone boundaries for a batter based on typical MLB dimensions
    
    Args:
        batter_id: The batter's unique identifier
        batter_stand: 'L' or 'R' for left/right handed batter
        
    Returns:
        dict: Contains sz_top and sz_bot values
        
    Note: In a real implementation, these would be based on actual player height data.
    For simulation purposes, we use reasonable MLB averages with some variation.
    """
    # Set random seed based on batter_id for consistent results
    np.random.seed(batter_id % 10000)
    
    # MLB strike zone averages (in feet above home plate)
    # These are approximate values based on typical MLB strike zones
    avg_sz_top = 3.4    # ~40.8 inches
    avg_sz_bot = 1.6    # ~19.2 inches
    
    # Add some realistic variation based on batter (simulating height differences)
    height_variation = np.random.normal(0, 0.15)  # ~2 inch std dev in strike zone
    
    sz_top = round_to_thousands(avg_sz_top + height_variation)
    sz_bot = round_to_thousands(avg_sz_bot + (height_variation * 0.3))  # Bottom moves less than top
    
    # Ensure reasonable bounds
    sz_top = max(3.0, min(4.0, sz_top))  # Between 36-48 inches
    sz_bot = max(1.3, min(2.0, sz_bot))  # Between 15.6-24 inches
    
    return {
        'sz_top': sz_top,
        'sz_bot': sz_bot
    }

def map_count_to_bin(balls, strikes):
    """
    Map a ball-strike count to strategic count bins
    
    Args:
        balls: Number of balls (0-3)
        strikes: Number of strikes (0-2)
    
    Returns:
        str: One of 'pitchers_count', 'hitters_count', 'neutral_count', 'full_count'
    """
    # Handle invalid counts
    if balls > 3 or strikes > 2 or balls < 0 or strikes < 0:
        return 'neutral_count'
    
    # Full count is special
    if balls == 3 and strikes == 2:
        return 'full_count'
    
    # Pitcher's counts - pitcher is ahead, can be aggressive with breaking balls
    if (balls == 0 and strikes == 2) or (balls == 1 and strikes == 2) or (balls == 2 and strikes == 2):
        return 'pitchers_count'
    
    # Hitter's counts - batter is ahead, pitcher under pressure to throw strikes
    if (balls == 2 and strikes == 0) or (balls == 3 and strikes == 0) or (balls == 3 and strikes == 1):
        return 'hitters_count'
    
    # Neutral counts - balanced strategy
    # (0-0, 1-1, 0-1, 1-0, 2-1)
    return 'neutral_count'

def add_count_bins_to_data(data):
    """
    Add count_bin column to the dataframe
    
    Args:
        data: DataFrame with 'balls' and 'strikes' columns
        
    Returns:
        DataFrame with new 'count_bin' column
    """
    if 'balls' not in data.columns or 'strikes' not in data.columns:
        logger.warning("Missing 'balls' or 'strikes' columns for count binning")
        data['count_bin'] = 'neutral_count'  # Default fallback
        return data
    
    data['count_bin'] = data.apply(lambda row: map_count_to_bin(row['balls'], row['strikes']), axis=1)
    return data

def calculate_count_bin_stats(player_data):
    """
    Calculate performance statistics for each strategic count bin based on plate appearance outcomes
    
    This function properly calculates stats by looking at:
    1. Which counts a player experienced during plate appearances
    2. The final outcome of those plate appearances
    
    Args:
        player_data: DataFrame with player's pitch-by-pitch data
        
    Returns:
        dict: Stats for each count bin based on PA outcomes
    """
    if player_data.empty:
        return {}
    
    # Ensure count bins are available
    if 'count_bin' not in player_data.columns:
        player_data = add_count_bins_to_data(player_data)
    
    count_bin_stats = {}
    
    # Define the four strategic count bins
    count_bins = ['pitchers_count', 'hitters_count', 'neutral_count', 'full_count']
    
    # Get plate appearances (rows with final outcomes)
    pa_data = player_data[player_data['events'].notna()].copy()
    
    if pa_data.empty:
        return {bin_name: {'plate_appearances': 0, 'frequency': 0.000} for bin_name in count_bins}
    
    # For each plate appearance, determine which count bins were experienced
    if 'at_bat_number' in pa_data.columns:
        pa_groups = pa_data.groupby(['batter', 'at_bat_number'])
    else:
        # Fallback: assume each row is a separate PA
        pa_groups = [(i, row.to_frame().T) for i, row in pa_data.iterrows()]
    
    # Track which count bins were experienced in each PA
    pa_count_exposures = []
    
    for group_key, group_data in pa_groups:
        if isinstance(group_data, pd.DataFrame):
            pa_outcome = group_data.iloc[-1]  # Last row has the final outcome
            
            # Get all pitches in this PA from the full dataset
            if 'at_bat_number' in player_data.columns and len(group_key) == 2:
                batter_id, ab_num = group_key
                ab_pitches = player_data[
                    (player_data['batter'] == batter_id) & 
                    (player_data['at_bat_number'] == ab_num)
                ]
            else:
                # Fallback: just use the final pitch
                ab_pitches = group_data
            
            # Find which count bins were experienced
            experienced_bins = set(ab_pitches['count_bin'].dropna().unique())
            
            # Record the outcome for each experienced count bin
            for bin_name in experienced_bins:
                pa_count_exposures.append({
                    'count_bin': bin_name,
                    'events': pa_outcome['events'],
                    'outcome_data': pa_outcome
                })
    
    # Now calculate stats for each count bin based on outcomes
    for bin_name in count_bins:
        bin_outcomes = [exp for exp in pa_count_exposures if exp['count_bin'] == bin_name]
        
        if not bin_outcomes:
            count_bin_stats[bin_name] = {
                'plate_appearances': 0,
                'frequency': 0.000
            }
            continue
        
        # Create a DataFrame of outcomes for this count bin
        outcome_events = [exp['events'] for exp in bin_outcomes]
        bin_outcome_df = pd.DataFrame({'events': outcome_events})
        
        # Calculate proper stats based on PA outcomes
        bin_stats = calculate_basic_stats(bin_outcome_df)
          # Add count-specific metrics
        total_pas = len(pa_data)
        bin_stats['plate_appearances'] = len(bin_outcomes)
        bin_stats['frequency'] = round_to_thousands(len(bin_outcomes) / total_pas if total_pas > 0 else 0)
        
        count_bin_stats[bin_name] = bin_stats
    
    return count_bin_stats

def calculate_enhanced_count_bin_stats(player_data, is_pitcher=False):
    """
    Calculate comprehensive performance statistics for each strategic count bin
    
    This includes both basic and advanced metrics that are strategically relevant
    for each count situation.
    
    Args:
        player_data: DataFrame with player's pitch-by-pitch data
        is_pitcher: Boolean indicating if this is for a pitcher (vs batter)
        
    Returns:
        dict: Comprehensive stats for each count bin
    """
    if player_data.empty:
        return {}
    
    # Ensure count bins are available
    if 'count_bin' not in player_data.columns:
        player_data = add_count_bins_to_data(player_data)
    
    count_bin_stats = {}
    
    # Define the four strategic count bins
    count_bins = ['pitchers_count', 'hitters_count', 'neutral_count', 'full_count']
    
    # Get plate appearances (rows with final outcomes)
    pa_data = player_data[player_data['events'].notna()].copy()
    
    if pa_data.empty:
        return {bin_name: {'plate_appearances': 0, 'frequency': 0.000} for bin_name in count_bins}
    
    # For each plate appearance, determine which count bins were experienced
    if 'at_bat_number' in pa_data.columns:
        pa_groups = pa_data.groupby(['batter' if not is_pitcher else 'pitcher', 'at_bat_number'])
    else:
        # Fallback: assume each row is a separate PA
        pa_groups = [(i, row.to_frame().T) for i, row in pa_data.iterrows()]
    
    # Track which count bins were experienced in each PA
    pa_count_exposures = []
    
    for group_key, group_data in pa_groups:
        if isinstance(group_data, pd.DataFrame):
            pa_outcome = group_data.iloc[-1]  # Last row has the final outcome
            
            # Get all pitches in this PA from the full dataset
            if 'at_bat_number' in player_data.columns and len(group_key) == 2:
                player_id, ab_num = group_key
                if is_pitcher:
                    ab_pitches = player_data[
                        (player_data['pitcher'] == player_id) & 
                        (player_data['at_bat_number'] == ab_num)
                    ]
                else:
                    ab_pitches = player_data[
                        (player_data['batter'] == player_id) & 
                        (player_data['at_bat_number'] == ab_num)
                    ]
            else:
                # Fallback: just use the final pitch
                ab_pitches = group_data
            
            # Find which count bins were experienced
            experienced_bins = set(ab_pitches['count_bin'].dropna().unique())
            
            # Record the outcome for each experienced count bin
            for bin_name in experienced_bins:
                pa_count_exposures.append({
                    'count_bin': bin_name,
                    'events': pa_outcome['events'],
                    'outcome_data': pa_outcome
                })
    
    # Now calculate comprehensive stats for each count bin
    for bin_name in count_bins:
        bin_outcomes = [exp for exp in pa_count_exposures if exp['count_bin'] == bin_name]
        
        if not bin_outcomes:
            count_bin_stats[bin_name] = {
                'plate_appearances': 0,
                'frequency': 0.000
            }
            continue
        
        # Create a DataFrame of outcomes for this count bin
        outcome_events = [exp['events'] for exp in bin_outcomes]
        outcome_data = [exp['outcome_data'] for exp in bin_outcomes]
        bin_outcome_df = pd.DataFrame({'events': outcome_events})
        
        # Add other relevant columns if available
        for col in ['launch_speed', 'launch_angle', 'barrel', 'hit_distance_sc', 'pitch_type']:
            if all(col in data for data in outcome_data):
                bin_outcome_df[col] = [data[col] for data in outcome_data]
        
        # Calculate basic stats
        if is_pitcher:
            bin_stats = calculate_pitcher_stats(bin_outcome_df)
        else:
            bin_stats = calculate_basic_stats(bin_outcome_df)
        
        # Add count-specific frequency metrics
        total_pas = len(pa_data)
        bin_stats['plate_appearances'] = len(bin_outcomes)
        bin_stats['frequency'] = round_to_thousands(len(bin_outcomes) / total_pas if total_pas > 0 else 0)
        
        # Add batted ball metrics if available
        contact_outcomes = [exp for exp in bin_outcomes if exp['events'] in 
                          ['single', 'double', 'triple', 'home_run', 'field_out', 'force_out']]
        
        if contact_outcomes:
            contact_events = [exp['events'] for exp in contact_outcomes]
            contact_data = [exp['outcome_data'] for exp in contact_outcomes]
            
            # Contact rate in this count bin
            bin_stats['contact_rate'] = round_to_thousands(len(contact_outcomes) / len(bin_outcomes))
            
            # Average exit velocity if available
            if 'launch_speed' in bin_outcome_df.columns:
                exit_velos = bin_outcome_df['launch_speed'].dropna()
                if not exit_velos.empty:
                    bin_stats['avg_exit_velocity'] = safe_mean(exit_velos)
                    bin_stats['max_exit_velocity'] = round_to_thousands(exit_velos.max())
            
            # Launch angle metrics if available
            if 'launch_angle' in bin_outcome_df.columns:
                launch_angles = bin_outcome_df['launch_angle'].dropna()
                if not launch_angles.empty:
                    bin_stats['avg_launch_angle'] = safe_mean(launch_angles)
            
            # Barrel rate if available
            if 'barrel' in bin_outcome_df.columns:
                barrels = bin_outcome_df['barrel'].dropna()
                if not barrels.empty:
                    bin_stats['barrel_rate'] = safe_divide(barrels.sum(), len(barrels))
            
            # Hard hit rate (exit velocity >= 95 mph)
            if 'launch_speed' in bin_outcome_df.columns:
                hard_hits = bin_outcome_df[bin_outcome_df['launch_speed'] >= 95]
                bin_stats['hard_hit_rate'] = safe_divide(len(hard_hits), len(contact_outcomes))
          # Add swing/whiff metrics for specific count situations
        pitch_level_metrics = calculate_pitch_level_count_metrics(player_data, is_pitcher)
        count_specific_metrics = pitch_level_metrics.get(bin_name, {})
        bin_stats.update(count_specific_metrics)
        
        count_bin_stats[bin_name] = bin_stats
    
    return count_bin_stats

def calculate_pitch_level_count_metrics(player_data, is_pitcher=False):
    """
    Calculate pitch-level metrics for count bins (swing rates, whiff rates, etc.)
    
    Args:
        player_data: DataFrame with pitch-by-pitch data
        is_pitcher: Boolean indicating if this is for a pitcher
        
    Returns:
        dict: Pitch-level metrics by count bin
    """
    if player_data.empty:
        return {}
    
    # Ensure count bins are available
    if 'count_bin' not in player_data.columns:
        player_data = add_count_bins_to_data(player_data)
    
    count_bins = ['pitchers_count', 'hitters_count', 'neutral_count', 'full_count']
    pitch_metrics = {}
    
    for bin_name in count_bins:
        bin_pitches = player_data[player_data['count_bin'] == bin_name]
        
        if bin_pitches.empty:
            pitch_metrics[bin_name] = {}
            continue
        
        metrics = {}
        
        # Swing metrics (if description available)
        if 'description' in bin_pitches.columns:
            total_pitches = len(bin_pitches)
            
            # Swing rate
            swings = bin_pitches[bin_pitches['description'].isin(['hit_into_play', 'swinging_strike', 'foul', 'foul_tip'])]
            metrics['swing_rate'] = safe_divide(len(swings), total_pitches)
            
            # Whiff rate (swinging strikes / swings)
            whiffs = bin_pitches[bin_pitches['description'] == 'swinging_strike']
            metrics['whiff_rate'] = safe_divide(len(whiffs), len(swings)) if len(swings) > 0 else 0
            
            # Contact rate (contact / swings)
            contact = bin_pitches[bin_pitches['description'].isin(['hit_into_play', 'foul', 'foul_tip'])]
            metrics['contact_rate_pitches'] = safe_divide(len(contact), len(swings)) if len(swings) > 0 else 0
            
            # Strike rate
            strikes = bin_pitches[bin_pitches['type'] == 'S'] if 'type' in bin_pitches.columns else pd.DataFrame()
            metrics['strike_rate'] = safe_divide(len(strikes), total_pitches)
            
            # Called strike rate
            called_strikes = bin_pitches[bin_pitches['description'] == 'called_strike']
            metrics['called_strike_rate'] = safe_divide(len(called_strikes), total_pitches)
        
        # Pitch type usage in this count
        if 'pitch_type' in bin_pitches.columns:
            pitch_counts = bin_pitches['pitch_type'].value_counts()
            if not pitch_counts.empty:
                total_pitches = len(bin_pitches)
                for pitch_type, count in pitch_counts.head(3).items():  # Top 3 pitch types
                    metrics[f'{pitch_type}_usage_pct'] = round_to_thousands(count / total_pitches)
                
                # Most common pitch type
                metrics['primary_pitch_type'] = pitch_counts.index[0]
                metrics['primary_pitch_pct'] = round_to_thousands(pitch_counts.iloc[0] / total_pitches)
        
        # Velocity metrics in this count
        if 'release_speed' in bin_pitches.columns:
            velocities = bin_pitches['release_speed'].dropna()
            if not velocities.empty:
                metrics['avg_velocity'] = safe_mean(velocities)
                metrics['max_velocity'] = round_to_thousands(velocities.max())
        
        # Zone metrics
        if 'zone' in bin_pitches.columns:
            # Strike zone rate (zones 1-9 are typically in the strike zone)
            in_zone = bin_pitches[bin_pitches['zone'].between(1, 9)]
            metrics['zone_rate'] = safe_divide(len(in_zone), len(bin_pitches))
            
            # Edge/borderline rate (zones 11, 12, 13, 14 are borderline)
            edge_zones = bin_pitches[bin_pitches['zone'].isin([11, 12, 13, 14])]
            metrics['edge_rate'] = safe_divide(len(edge_zones), len(bin_pitches))
        
        pitch_metrics[bin_name] = metrics
    
    return pitch_metrics

def main():
    """Main function to build enhanced player profiles"""
    from datetime import datetime
    import json
    from pathlib import Path
    
    start_time = datetime.now()
    logger.info("BUILDING ENHANCED COMPREHENSIVE PLAYER PROFILES")
    logger.info("=" * 80)
    logger.info(f"Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Load Statcast data
        logger.info("Step 1: Loading Statcast data...")
        data = load_statcast_data()
        if data is None:
            return False
        
        # Build pitcher profiles with checkpoints
        logger.info("Step 2: Building pitcher profiles...")
        pitcher_profiles = build_enhanced_pitcher_profiles(data, checkpoint_interval=100)
        
        # Build batter profiles with checkpoints
        logger.info("Step 3: Building batter profiles...")
        batter_profiles = build_enhanced_batter_profiles(data, checkpoint_interval=100)
        
        # Integrate speed data into batter profiles
        logger.info("Step 4: Integrating sprint speed data...")
        enhanced_batter_data = integrate_speed_data(batter_profiles)
        
        # Check if speed integration returned enhanced format
        if isinstance(enhanced_batter_data, dict) and 'batter_profiles' in enhanced_batter_data:
            batter_profiles = enhanced_batter_data['batter_profiles']
            speed_metadata = enhanced_batter_data['metadata']
            logger.info(f"Speed integration successful: {speed_metadata.get('speed_data_players', 0)} players enhanced")
        else:
            batter_profiles = enhanced_batter_data
            speed_metadata = {'speed_baserunning_integrated': False}
            logger.warning("Speed integration returned basic format")
        
        # Integrate batted ball spray data into batter profiles
        logger.info("Step 5: Integrating batted ball spray data...")
        enhanced_spray_data = integrate_batted_ball_spray_data(batter_profiles)
        
        # Check if spray integration returned enhanced format
        if isinstance(enhanced_spray_data, dict) and 'batter_profiles' in enhanced_spray_data:
            batter_profiles = enhanced_spray_data['batter_profiles']
            spray_metadata = enhanced_spray_data['metadata']
            logger.info(f"Spray integration successful: {spray_metadata.get('spray_data_players', 0)} players enhanced")
        else:
            batter_profiles = enhanced_spray_data
            spray_metadata = {'spray_data_integrated': False}
            logger.warning("Spray integration returned basic format")
        
        # Build fielder heatmaps
        logger.info("Step 6: Building fielder heatmaps...")
        fielder_heatmaps = build_fielder_heatmaps(data)
        
        # Save profiles to JSON files
        logger.info("Step 7: Saving enhanced profiles...")
        profiles_dir = Path(__file__).parent / "enhanced_player_profiles"
        profiles_dir.mkdir(exist_ok=True)
          # Save pitcher profiles
        pitcher_file = profiles_dir / "enhanced_pitcher_profiles.json"
        with open(pitcher_file, 'w') as f:
            json.dump(pitcher_profiles, f, indent=2, cls=NumpyEncoder)
        logger.info(f"Saved {len(pitcher_profiles)} pitcher profiles to {pitcher_file}")
        
        # Save enhanced batter profiles with metadata
        batter_file = profiles_dir / "enhanced_batter_profiles.json"
        batter_output = {
            'batter_profiles': batter_profiles,
            'metadata': {
                'created_at': datetime.now().isoformat(),
                'total_batters': len(batter_profiles),
                'ev_la_bounds_added': True,
                'spray_tendencies_added': True,
                **speed_metadata  # Include speed integration metadata
            }
        }
        with open(batter_file, 'w') as f:
            json.dump(batter_output, f, indent=2, cls=NumpyEncoder)
        logger.info(f"Saved {len(batter_profiles)} enhanced batter profiles to {batter_file}")
        
        # Save fielder heatmaps
        if fielder_heatmaps:
            fielder_file = profiles_dir / "fielder_heatmaps.json"
            with open(fielder_file, 'w') as f:
                json.dump(fielder_heatmaps, f, indent=2, cls=NumpyEncoder)
            logger.info(f"Saved fielder heatmaps for {len(fielder_heatmaps.get('player_heatmaps', {}))} players to {fielder_file}")
        else:
            logger.warning("No fielder heatmaps generated - insufficient data")
        
        # Analyze quality
        logger.info("Step 7: Analyzing enhanced profile quality...")
        analyze_enhanced_profile_quality(pitcher_profiles, batter_profiles)
        
        total_time = datetime.now() - start_time
        logger.info(f"\nSUCCESS: ENHANCED PLAYER PROFILING COMPLETE! (Total time: {total_time.total_seconds():.1f} seconds)")
        logger.info("These enhanced profiles now include:")
        logger.info("• Traditional baseball stats (AVG, wOBA, ISO, K%, BB%, FIP, WHIP, K/9)")
        logger.info("• Splits vs L/R handedness")
        logger.info("• Recent performance (L7, L15 games)")
        logger.info("• Count bin performance statistics")
        logger.info("• Strike zone boundaries (sz_top, sz_bot)")
        logger.info("• EXIT VELOCITY BOUNDS (min/max/avg for realistic physics simulation)")
        logger.info("• LAUNCH ANGLE BOUNDS (min/max/std for swing characteristics)")
        logger.info("• SPRAY TENDENCIES (pull/opposite field preferences)")
        logger.info("• SPRINT SPEED DATA (baserunning ability and steal threat assessment)")
        logger.info("• Fielder heatmaps showing defensive skill by field zone")
        logger.info("• All values rounded to thousands place (3 decimal places)")
        logger.info("• Ready for realistic physics-based simulation with player-specific variance")
        
        # Show speed integration summary
        if speed_metadata.get('speed_baserunning_integrated'):
            logger.info(f"• Speed data integrated for {speed_metadata.get('speed_data_players', 0)} players")
        else:
            logger.info(f"• Speed data integration not available")
        
        # Show spray integration summary
        if spray_metadata.get('spray_data_integrated'):
            logger.info(f"• Spray data integrated for {spray_metadata.get('spray_data_players', 0)} players")
        else:
            logger.info(f"• Spray data integration not available")
        
        return True
        
    except Exception as e:
        total_time = datetime.now() - start_time
        logger.error(f"ERROR: Profile building failed after {total_time.total_seconds():.1f} seconds: {e}")
        logger.error("Full error details:", exc_info=True)
        return False

def calculate_comprehensive_strike_zone_features(batter_data: pd.DataFrame) -> dict:
    """Calculate comprehensive strike zone performance features"""
    
    if batter_data.empty:
        return {}
    
    features = {}
    
    # Filter to valid pitch location data
    pitch_data = batter_data[
        (batter_data['plate_x'].notna()) & 
        (batter_data['plate_z'].notna()) &
        (batter_data['sz_top'].notna()) & 
        (batter_data['sz_bot'].notna())
    ].copy()
    
    if pitch_data.empty:
        return {}
    
    # Define strike zone for each pitch (using batter's strike zone)
    pitch_data['in_zone'] = (
        (pitch_data['plate_x'] >= -17/24) & 
        (pitch_data['plate_x'] <= 17/24) &
        (pitch_data['plate_z'] >= pitch_data['sz_bot']) & 
        (pitch_data['plate_z'] <= pitch_data['sz_top'])
    )
    
    # Zone swing rate: How often they swing at pitches in the zone vs out of zone
    zone_pitches = pitch_data[pitch_data['in_zone'] == True]
    out_zone_pitches = pitch_data[pitch_data['in_zone'] == False]
    
    if len(zone_pitches) > 0:
        zone_swings = zone_pitches[zone_pitches['description'].isin(['swinging_strike', 'foul', 'hit_into_play'])]
        features['zone_swing_rate'] = round_to_thousands(len(zone_swings) / len(zone_pitches))
        
        # Zone contact rate: Contact percentage on in-zone pitches
        zone_contact = zone_pitches[zone_pitches['description'].isin(['foul', 'hit_into_play'])]
        if len(zone_swings) > 0:
            features['zone_contact_rate'] = round_to_thousands(len(zone_contact) / len(zone_swings))
        else:
            features['zone_contact_rate'] = 0.0
    else:
        features['zone_swing_rate'] = 0.0
        features['zone_contact_rate'] = 0.0
    
    # Chase rate: How often they swing at pitches outside the strike zone
    if len(out_zone_pitches) > 0:
        chase_swings = out_zone_pitches[out_zone_pitches['description'].isin(['swinging_strike', 'foul', 'hit_into_play'])]
        features['chase_rate'] = round_to_thousands(len(chase_swings) / len(out_zone_pitches))
    else:
        features['chase_rate'] = 0.0
    
    # Zone rate: Percentage of pitches they see in the strike zone
    features['zone_rate'] = round_to_thousands(len(zone_pitches) / len(pitch_data))
    
    # Additional useful metrics
    all_swings = pitch_data[pitch_data['description'].isin(['swinging_strike', 'foul', 'hit_into_play'])]
    if len(all_swings) > 0:
        # Out of zone swing percentage (of all swings)
        out_zone_swings = out_zone_pitches[out_zone_pitches['description'].isin(['swinging_strike', 'foul', 'hit_into_play'])]
        features['out_zone_swing_pct'] = round_to_thousands(len(out_zone_swings) / len(all_swings))
    else:
        features['out_zone_swing_pct'] = 0.0
    
    return {k: v for k, v in features.items() if pd.notna(v)}

def calculate_comprehensive_traditional_stats(batter_data: pd.DataFrame) -> dict:
    """Calculate traditional derived baseball metrics"""
    
    if batter_data.empty:
        return {}
    
    # Get basic counting stats from events
    events_data = batter_data[batter_data['events'].notna()]
    if events_data.empty:
        return {}
    
    hits = len(events_data[events_data['events'].isin(['single', 'double', 'triple', 'home_run'])])
    singles = len(events_data[events_data['events'] == 'single'])
    doubles = len(events_data[events_data['events'] == 'double'])
    triples = len(events_data[events_data['events'] == 'triple'])
    hrs = len(events_data[events_data['events'] == 'home_run'])
    walks = len(events_data[events_data['events'].isin(['walk', 'hit_by_pitch'])])
    strikeouts = len(events_data[events_data['events'] == 'strikeout'])
    
    # At-bats (exclude walks, HBP, sac flies)
    at_bats = len(events_data[~events_data['events'].isin(['walk', 'hit_by_pitch', 'sac_fly'])])
    
    # Sacrifice flies
    sac_flies = len(events_data[events_data['events'] == 'sac_fly'])
    
    features = {}
    
    # BABIP: Batting Average on Balls In Play = (H - HR) / (AB - K - HR + SF)
    babip_denominator = at_bats - strikeouts - hrs + sac_flies
    if babip_denominator > 0:
        features['BABIP'] = round_to_thousands((hits - hrs) / babip_denominator)
    else:
        features['BABIP'] = 0.0
    
    # Calculate basic rates for other metrics
    if at_bats > 0:
        avg = hits / at_bats
        total_bases = singles + (2 * doubles) + (3 * triples) + (4 * hrs)
        slg = total_bases / at_bats
        
        # Power factor: SLG / AVG (measures power)
        if avg > 0:
            features['power_factor'] = round_to_thousands(slg / avg)
        else:
            features['power_factor'] = 0.0
        
        # XBH rate: Extra Base Hit rate = (2B + 3B + HR) / AB
        xbh = doubles + triples + hrs
        features['XBH_rate'] = round_to_thousands(xbh / at_bats)
    else:
        features['power_factor'] = 0.0
        features['XBH_rate'] = 0.0
    
    # Runs Created: RC = ((H + BB) × TB) / (AB + BB)
    total_bases = singles + (2 * doubles) + (3 * triples) + (4 * hrs)
    rc_denominator = at_bats + walks
    if rc_denominator > 0:
        features['RC'] = round_to_thousands(((hits + walks) * total_bases) / rc_denominator)
    else:
        features['RC'] = 0.0
    
    # Plate discipline: BB% - K% (measures patience vs strikeouts)
    total_pa = len(events_data)
    if total_pa > 0:
        bb_rate = walks / total_pa
        k_rate = strikeouts / total_pa
        features['plate_discipline'] = round_to_thousands(bb_rate - k_rate)
    else:
        features['plate_discipline'] = 0.0
    
    return {k: v for k, v in features.items() if pd.notna(v)}

def calculate_comprehensive_situational_stats(batter_data: pd.DataFrame) -> dict:
    """Calculate situational performance metrics"""
    
    if batter_data.empty:
        return {}
    
    features = {}
    
    # Filter to events with runners on base information
    events_data = batter_data[batter_data['events'].notna()]
    if events_data.empty:
        return {}
    
    # RISP Performance (Runners In Scoring Position)
    if 'on_2b' in events_data.columns and 'on_3b' in events_data.columns:
        risp_situations = events_data[
            (events_data['on_2b'].notna()) | (events_data['on_3b'].notna())
        ]
        
        if len(risp_situations) > 0:
            risp_hits = len(risp_situations[risp_situations['events'].isin(['single', 'double', 'triple', 'home_run'])])
            risp_abs = len(risp_situations[~risp_situations['events'].isin(['walk', 'hit_by_pitch', 'sac_fly'])])
            
            if risp_abs > 0:
                features['RISP_AVG'] = round_to_thousands(risp_hits / risp_abs)
            
            features['RISP_opportunities'] = len(risp_situations)
    
    # Two-out performance
    if 'outs_when_up' in events_data.columns:
        two_out_situations = events_data[events_data['outs_when_up'] == 2]
        
        if len(two_out_situations) > 0:
            two_out_hits = len(two_out_situations[two_out_situations['events'].isin(['single', 'double', 'triple', 'home_run'])])
            two_out_abs = len(two_out_situations[~two_out_situations['events'].isin(['walk', 'hit_by_pitch', 'sac_fly'])])
            
            if two_out_abs > 0:
                features['two_out_AVG'] = round_to_thousands(two_out_hits / two_out_abs)
            
            features['two_out_opportunities'] = len(two_out_situations)
    
    # High leverage situations (using inning and score)
    if 'inning' in events_data.columns:
        late_inning_situations = events_data[events_data['inning'] >= 7]
        
        if len(late_inning_situations) > 0:
            late_hits = len(late_inning_situations[late_inning_situations['events'].isin(['single', 'double', 'triple', 'home_run'])])
            late_abs = len(late_inning_situations[~late_inning_situations['events'].isin(['walk', 'hit_by_pitch', 'sac_fly'])])
            
            if late_abs > 0:
                features['late_inning_AVG'] = round_to_thousands(late_hits / late_abs)
            
            features['late_inning_opportunities'] = len(late_inning_situations)
    
    # Bases loaded performance
    if all(col in events_data.columns for col in ['on_1b', 'on_2b', 'on_3b']):
        bases_loaded = events_data[
            (events_data['on_1b'].notna()) & 
            (events_data['on_2b'].notna()) & 
            (events_data['on_3b'].notna())
        ]
        
        if len(bases_loaded) > 0:
            loaded_hits = len(bases_loaded[bases_loaded['events'].isin(['single', 'double', 'triple', 'home_run'])])
            loaded_abs = len(bases_loaded[~bases_loaded['events'].isin(['walk', 'hit_by_pitch', 'sac_fly'])])
            
            if loaded_abs > 0:
                features['bases_loaded_AVG'] = round_to_thousands(loaded_hits / loaded_abs)
            
            features['bases_loaded_opportunities'] = len(bases_loaded)
    
    return {k: v for k, v in features.items() if pd.notna(v)}

def calculate_comprehensive_pitcher_strike_zone_features(pitcher_data: pd.DataFrame) -> dict:
    """Calculate comprehensive strike zone performance features for pitchers"""
    
    if pitcher_data.empty:
        return {}
    
    features = {}
    
    # Filter to valid pitch location data
    pitch_data = pitcher_data[
        (pitcher_data['plate_x'].notna()) & 
        (pitcher_data['plate_z'].notna()) &
        (pitcher_data['sz_top'].notna()) & 
        (pitcher_data['sz_bot'].notna())
    ].copy()
    
    if pitch_data.empty:
        return {}
    
    # Define strike zone for each pitch (using batter's strike zone)
    pitch_data['in_zone'] = (
        (pitch_data['plate_x'] >= -17/24) & 
        (pitch_data['plate_x'] <= 17/24) &
        (pitch_data['plate_z'] >= pitch_data['sz_bot']) & 
        (pitch_data['plate_z'] <= pitch_data['sz_top'])
    )
    
    # Zone percentage: How often pitcher throws strikes
    zone_pitches = pitch_data[pitch_data['in_zone'] == True]
    features['zone_pct'] = round_to_thousands(len(zone_pitches) / len(pitch_data))
    
    # Strike rate overall
    if 'type' in pitch_data.columns:
        strikes = pitch_data[pitch_data['type'] == 'S']
        features['strike_pct'] = round_to_thousands(len(strikes) / len(pitch_data))
    
    # First pitch strike percentage
    if 'balls' in pitch_data.columns and 'strikes' in pitch_data.columns:
        first_pitches = pitch_data[(pitch_data['balls'] == 0) & (pitch_data['strikes'] == 0)]
        if len(first_pitches) > 0:
            first_strikes = first_pitches[first_pitches['in_zone'] == True]
            features['first_pitch_strike_pct'] = round_to_thousands(len(first_strikes) / len(first_pitches))
    
    # Edge of zone pitching (borderline strikes)
    edge_zone_pitches = pitch_data[
        (abs(pitch_data['plate_x']) >= 14/24) & (abs(pitch_data['plate_x']) <= 20/24) |
        (
            ((pitch_data['plate_z'] >= pitch_data['sz_bot'] - 0.2) & (pitch_data['plate_z'] <= pitch_data['sz_bot'] + 0.2)) |
            ((pitch_data['plate_z'] >= pitch_data['sz_top'] - 0.2) & (pitch_data['plate_z'] <= pitch_data['sz_top'] + 0.2))
        )
    ]
    
    if len(pitch_data) > 0:
        features['edge_pct'] = round_to_thousands(len(edge_zone_pitches) / len(pitch_data))
    
    return {k: v for k, v in features.items() if pd.notna(v)}

def calculate_comprehensive_pitcher_traditional_stats(pitcher_data: pd.DataFrame) -> dict:
    """Calculate traditional derived pitching metrics"""
    
    if pitcher_data.empty:
        return {}
    
    # Get basic counting stats from events
    events_data = pitcher_data[pitcher_data['events'].notna()]
    if events_data.empty:
        return {}
    
    hits = len(events_data[events_data['events'].isin(['single', 'double', 'triple', 'home_run'])])
    hrs = len(events_data[events_data['events'] == 'home_run'])
    walks = len(events_data[events_data['events'].isin(['walk', 'hit_by_pitch'])])
    strikeouts = len(events_data[events_data['events'] == 'strikeout'])
    
    # Batters faced (all events)
    bf = len(events_data)
    
    # Innings pitched approximation (outs / 3)
    outs = len(events_data[~events_data['events'].isin(['walk', 'hit_by_pitch'])])
    ip = outs / 3.0
    
    features = {}
    
    # WHIP: Walks + Hits per Inning Pitched
    if ip > 0:
        features['WHIP'] = round_to_thousands((walks + hits) / ip)
        
        # H/9: Hits per 9 innings
        features['H_per_9'] = round_to_thousands((hits * 9) / ip)
        
        # BB/9: Walks per 9 innings
        features['BB_per_9'] = round_to_thousands((walks * 9) / ip)
        
        # K/9: Strikeouts per 9 innings
        features['K_per_9'] = round_to_thousands((strikeouts * 9) / ip)
        
        # HR/9: Home runs per 9 innings
        features['HR_per_9'] = round_to_thousands((hrs * 9) / ip)
    
    # K/BB ratio
    if walks > 0:
        features['K_BB_ratio'] = round_to_thousands(strikeouts / walks)
    else:
        features['K_BB_ratio'] = strikeouts  # If no walks, use strikeout total
    
    # Contact rate against
    if bf > 0:
        features['K_pct_against'] = round_to_thousands(strikeouts / bf)
        features['BB_pct_against'] = round_to_thousands(walks / bf)
    
    # Ground ball to fly ball ratio (if available)
    if 'bb_type' in events_data.columns:
        ground_balls = len(events_data[events_data['bb_type'] == 'ground_ball'])
        fly_balls = len(events_data[events_data['bb_type'].isin(['fly_ball', 'popup'])])
        
        if fly_balls > 0:
            features['GB_FB_ratio'] = round_to_thousands(ground_balls / fly_balls)
    
    return {k: v for k, v in features.items() if pd.notna(v)}

def calculate_comprehensive_pitcher_situational_stats(pitcher_data: pd.DataFrame) -> dict:
    """Calculate situational performance metrics for pitchers"""
    
    if pitcher_data.empty:
        return {}
    
    features = {}
    
    # Filter to events
    events_data = pitcher_data[pitcher_data['events'].notna()]
    if events_data.empty:
        return {}
    
    # Performance with RISP (Runners In Scoring Position)
    if 'on_2b' in events_data.columns and 'on_3b' in events_data.columns:
        risp_situations = events_data[
            (events_data['on_2b'].notna()) | (events_data['on_3b'].notna())
        ]
        
        if len(risp_situations) > 0:
            risp_hits = len(risp_situations[risp_situations['events'].isin(['single', 'double', 'triple', 'home_run'])])
            risp_bf = len(risp_situations)
            
            features['RISP_hits_allowed'] = risp_hits
            features['RISP_hit_rate_against'] = round_to_thousands(risp_hits / risp_bf)
            features['RISP_batters_faced'] = risp_bf
    
    # Performance with two outs
    if 'outs_when_up' in events_data.columns:
        two_out_situations = events_data[events_data['outs_when_up'] == 2]
        
        if len(two_out_situations) > 0:
            two_out_hits = len(two_out_situations[two_out_situations['events'].isin(['single', 'double', 'triple', 'home_run'])])
            two_out_bf = len(two_out_situations)
            
            features['two_out_hit_rate_against'] = round_to_thousands(two_out_hits / two_out_bf)
            features['two_out_batters_faced'] = two_out_bf
    
    # Performance in high leverage (late innings)
    if 'inning' in events_data.columns:
        late_inning_situations = events_data[events_data['inning'] >= 7]
        
        if len(late_inning_situations) > 0:
            late_hits = len(late_inning_situations[late_inning_situations['events'].isin(['single', 'double', 'triple', 'home_run'])])
            late_bf = len(late_inning_situations)
            
            features['late_inning_hit_rate_against'] = round_to_thousands(late_hits / late_bf)
            features['late_inning_batters_faced'] = late_bf
    
    # Performance with bases loaded
    if all(col in events_data.columns for col in ['on_1b', 'on_2b', 'on_3b']):
        bases_loaded = events_data[
            (events_data['on_1b'].notna()) & 
            (events_data['on_2b'].notna()) & 
            (events_data['on_3b'].notna())
        ]
        
        if len(bases_loaded) > 0:
            loaded_hits = len(bases_loaded[bases_loaded['events'].isin(['single', 'double', 'triple', 'home_run'])])
            loaded_bf = len(bases_loaded)
            
            features['bases_loaded_hit_rate_against'] = round_to_thousands(loaded_hits / loaded_bf)
            features['bases_loaded_batters_faced'] = loaded_bf
    
    return {k: v for k, v in features.items() if pd.notna(v)}

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)