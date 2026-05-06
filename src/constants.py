"""
Constants for Three-Stage At-Bat Simulation System

Author: Baseball Predictor System
Date: June 2025
"""

import os
import json
import time
import hashlib
import logging
import requests
from pathlib import Path
from datetime import datetime, timedelta, date

logger = logging.getLogger(__name__)

# API and data loading constants
API_DELAY_SECONDS = 0.1
PYBASEBALL_DELAY_SECONDS = 0.1
PLAYER_STATS_YEAR = 2024

# Cache settings
CACHE_DIR = Path('./sim_cache_lgbm_adv')
API_CACHE_DIR = CACHE_DIR / 'api_responses'
API_CACHE_DURATION_SECONDS = 24 * 60 * 60  # 1 day for API cache

# Default date ranges for training
TRAIN_START_DATE = (date.today() - timedelta(days=4)).strftime('%Y-%m-%d')
TRAIN_END_DATE = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')

def fetch_api_data(url, params=None, timeout=15):
    """
    Fetch data from API with caching support.
    
    Args:
        url (str): API endpoint URL
        params (dict, optional): Request parameters
        timeout (int): Request timeout in seconds
        
    Returns:
        dict or None: API response data or None if request fails
    """
    # Ensure cache directory exists
    API_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    # Generate a cache key based on URL and params
    cache_key_str = url + \
        "&".join(sorted([f"{k}={v}" for k, v in (params or {}).items()]))
    cache_filename = hashlib.md5(cache_key_str.encode()).hexdigest() + ".json"
    cache_filepath = API_CACHE_DIR / cache_filename

    # Check cache first
    if cache_filepath.exists():
        try:
            file_mod_time = os.path.getmtime(cache_filepath)
            if (time.time() - file_mod_time) < API_CACHE_DURATION_SECONDS:
                with open(cache_filepath, 'r') as f:
                    logger.debug(f"Cache HIT for {url} with params {params}")
                    return json.load(f)
            else:
                logger.debug(f"Cache STALE for {url} with params {params}")
        except Exception as e:
            logger.warning(
                f"Error reading from cache file {cache_filepath}: {e}. Fetching live.")

    logger.debug(f"Cache MISS for {url} with params {params}. Fetching live.")    
    try:
        response = requests.get(url, params=params, timeout=timeout)
        
        # For 400 Bad Request errors, log at debug level instead of error
        # These are often just unsupported parameter combinations rather than actual errors
        if response.status_code == 400:
            logger.debug(f"API returned 400 Bad Request for {url} with params {params}")
            return None
            
        # For 404 Not Found errors, log at debug level for invalid player IDs
        # These are expected when using placeholder pitcher IDs (-1, -2)
        if response.status_code == 404:
            logger.debug(f"API returned 404 Not Found for {url} with params {params}")
            return None
            
        response.raise_for_status()
        data_to_cache = response.json() if response.content else None

        # Save to cache
        if data_to_cache is not None:
            try:
                with open(cache_filepath, 'w') as f:
                    json.dump(data_to_cache, f)
            except Exception as e:
                logger.warning(f"Error writing to cache file {cache_filepath}: {e}")
        return data_to_cache
    except requests.exceptions.RequestException as e:
        # Only log as error for non-400/404 errors
        if hasattr(e, 'response') and e.response is not None:
            if e.response.status_code in [400, 404]:
                logger.debug(f"API returned {e.response.status_code} for {url} with params {params}")
            else:
                logger.error(f"API request failed for {url}. Error: {e}")
        else:
            logger.error(f"API request failed for {url}. Error: {e}")
        return None
    except requests.exceptions.JSONDecodeError as e:
        logger.error(f"API JSON decode failed for {url}. Error: {e}. Response text: {response.text[:200]}")
        return None

# Model file paths
THREE_STAGE_MODEL_DIR = Path(__file__).parent
# Use newly trained models from trained_models directory
TRAINED_MODELS_DIR = THREE_STAGE_MODEL_DIR / 'trained_models'
TRAINED_MODELS_DIR.mkdir(exist_ok=True)

PLATE_DISCIPLINE_MODEL_PATH = TRAINED_MODELS_DIR / 'plate_discipline_model.joblib'
BATTED_BALL_PHYSICS_MODEL_PATH = TRAINED_MODELS_DIR / 'batted_ball_physics_model.joblib'
EXPECTED_OUTCOME_MODEL_PATH = TRAINED_MODELS_DIR / 'expected_outcome_model.joblib'

# Data validation constants
MIN_PITCHES_PER_GAME = 50
MIN_EXIT_VELOCITY = 20
MAX_EXIT_VELOCITY = 130
MIN_LAUNCH_ANGLE = -50
MAX_LAUNCH_ANGLE = 80

# League averages for fallback values
LEAGUE_AVG_EXIT_VELOCITY = 87.5
LEAGUE_AVG_LAUNCH_ANGLE = 12.0
LEAGUE_AVG_BATTER_SPEED = 50.0

# Pitch outcome encoding for Plate Discipline Model
PITCH_OUTCOMES = {
    'BALL': 0,
    'CALLED_STRIKE': 1,
    'SWINGING_STRIKE': 2,
    'FOUL': 3,
    'BALL_IN_PLAY': 4
}

# Final outcome encoding for Expected Outcome Model
FINAL_OUTCOMES = {
    'OUT': 0,
    'SINGLE': 1,
    'DOUBLE': 2,
    'TRIPLE': 3,
    'HOME_RUN': 4
}

# Park factors for home runs
PARK_HR_FACTORS = {
    'ARI': 1.05, 'ATL': 1.08, 'BAL': 1.12, 'BOS': 0.95, 'CHC': 0.90,
    'CWS': 1.02, 'CIN': 1.08, 'CLE': 0.98, 'COL': 1.35, 'DET': 0.95,
    'HOU': 1.00, 'KC': 1.02, 'LAA': 0.95, 'LAD': 0.92, 'MIA': 0.88,
    'MIL': 1.02, 'MIN': 1.05, 'NYM': 0.95, 'NYY': 1.18, 'OAK': 0.85,
    'PHI': 1.08, 'PIT': 0.88, 'SD': 0.82, 'SEA': 0.92, 'SF': 0.85,
    'STL': 1.00, 'TB': 0.95, 'TEX': 1.15, 'TOR': 1.02, 'WSN': 0.95,
    'MLB': 1.00  # Default
}

# Contact quality thresholds
HARD_HIT_THRESHOLD = 95.0  # mph
BARREL_MIN_EXIT_VELOCITY = 98.0  # mph
BARREL_MIN_LAUNCH_ANGLE = 8.0  # degrees
BARREL_MAX_LAUNCH_ANGLE = 50.0  # degrees

# Speed score thresholds
FAST_RUNNER_THRESHOLD = 70  # percentile
VERY_FAST_RUNNER_THRESHOLD = 85  # percentile

# Launch angle categories
GROUND_BALL_MAX_ANGLE = 10.0  # degrees
LINE_DRIVE_MIN_ANGLE = 10.0   # degrees
LINE_DRIVE_MAX_ANGLE = 25.0   # degrees
FLY_BALL_MIN_ANGLE = 25.0     # degrees

# Home run probability zones
HR_OPTIMAL_MIN_ANGLE = 20.0   # degrees
HR_OPTIMAL_MAX_ANGLE = 35.0   # degrees
HR_MIN_EXIT_VELOCITY = 100.0  # mph

# Model training parameters
DEFAULT_MODEL_PARAMS = {
    'plate_discipline': {
        'n_estimators': 200,
        'max_depth': 15,
        'min_samples_split': 50,
        'min_samples_leaf': 20,
        'random_state': 42,
        'n_jobs': -1
    },
    'batted_ball_physics': {
        'n_estimators': 200,
        'max_depth': 12,
        'min_samples_split': 30,
        'min_samples_leaf': 15,
        'random_state': 42,
        'n_jobs': -1
    },
    'expected_outcome': {
        'n_estimators': 200,
        'max_depth': 12,
        'min_samples_split': 20,
        'min_samples_leaf': 10,
        'random_state': 42,
        'n_jobs': -1,
        'class_weight': 'balanced'
    }
}

# Data quality filters
MIN_TRAINING_EXAMPLES = 1000
MIN_OUTCOME_EXAMPLES_PER_CLASS = 50

# Simulation parameters
DEFAULT_PITCHER_FATIGUE = 0.0
MAX_PITCHER_FATIGUE = 1.0
DEFAULT_BATTER_SPEED_SCORE = 50.0

# Feature importance thresholds
MIN_FEATURE_IMPORTANCE = 0.01

# Logging configuration
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# Model configuration settings
MODEL_CONFIG = {
    # Basic model settings
    'USE_ENSEMBLE': False,
    'SINGLE_MODEL_TYPE': 'lightgbm',
    'USE_THREE_STAGE': True,  # Enable the new three-stage simulation system
    
    # Simulation settings
    'ENABLE_FATIGUE_TRACKING': True,
    'ENABLE_INTELLIGENT_MANAGER': True,
    'ENABLE_ADVANCED_BASERUNNING': True,
    
    # Feature engineering settings
    'USE_BETA_FEATURES': True,
    'FEATURE_SELECTION_THRESHOLD': 0.01
}
