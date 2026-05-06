"""
Game environment data: weather, umpires, travel, and scheduling context.

Fetches contextual data that affects game outcomes beyond player talent:
  - Weather: Open-Meteo API (free, no key required)
  - Umpire: MLB Stats API (hp umpire K%/BB% zone factors)
  - Travel/rest: schedule-based fatigue indicators
  - Day/night, series position

All fetchers are fault-tolerant — they return neutral defaults on failure
so the simulation can always proceed.
"""

import json
import logging
import math
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple

import requests

log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
#  Stadium coordinates & dome status
# ──────────────────────────────────────────────────────────────────────────────
# (lat, lon, is_dome_or_retractable)
STADIUM_INFO: Dict[str, Tuple[float, float, bool]] = {
    'ARI': (33.4455, -112.0667, True),   # Chase Field — retractable
    'ATL': (33.8907, -84.4678, False),
    'BAL': (39.2839, -76.6217, False),
    'BOS': (42.3467, -71.0972, False),
    'CHC': (41.9484, -87.6553, False),
    'CWS': (41.8299, -87.6338, False),
    'CIN': (39.0975, -84.5069, False),
    'CLE': (41.4962, -81.6852, False),
    'COL': (39.7559, -104.9942, False),
    'DET': (42.3390, -83.0485, False),
    'HOU': (29.7573, -95.3555, True),    # Minute Maid — retractable
    'KC':  (39.0517, -94.4803, False),
    'LAA': (33.8003, -117.8827, False),
    'LAD': (34.0739, -118.2400, False),
    'MIA': (25.7781, -80.2197, True),    # loanDepot Park — retractable
    'MIL': (43.0280, -87.9712, True),    # American Family Field — retractable
    'MIN': (44.9817, -93.2776, False),
    'NYM': (40.7571, -73.8458, False),
    'NYY': (40.8296, -73.9262, False),
    'OAK': (37.7516, -122.2005, False),
    'PHI': (39.9061, -75.1665, False),
    'PIT': (40.4469, -80.0057, False),
    'SD':  (32.7076, -117.1570, False),
    'SEA': (47.5914, -122.3325, True),   # T-Mobile Park — retractable
    'SF':  (37.7786, -122.3893, False),
    'STL': (38.6226, -90.1928, False),
    'TB':  (27.7682, -82.6534, True),    # Tropicana Field — fixed dome
    'TEX': (32.7512, -97.0832, True),    # Globe Life Field — retractable
    'TOR': (43.6414, -79.3894, True),    # Rogers Centre — retractable
    'WSN': (38.8730, -77.0075, False),
}

# Wind directions favorable for HR (out to center/corners)
# Based on typical stadium orientation (most face NE-ish)
_FAVORABLE_WIND_DEG = (180, 360)  # wind blowing "out" generally 180-360

# Neutral defaults returned on any fetch failure
NEUTRAL_WEATHER = {
    'temp_f': 72.0,
    'wind_mph': 5.0,
    'wind_dir_deg': 0,
    'humidity_pct': 50,
    'precip_prob': 0,
    'is_dome': False,
    'weather_source': 'default',
}

NEUTRAL_UMPIRE = {
    'umpire_name': 'Unknown',
    'umpire_id': 0,
    'k_zone_factor': 1.0,    # 1.0 = league average
    'bb_zone_factor': 1.0,
    'umpire_source': 'default',
}

NEUTRAL_CONTEXT = {
    'day_night': 'night',
    'series_game_num': 1,
    'away_games_last_7': 6,
    'home_games_last_7': 6,
    'away_travel_miles': 0,
    'rest_advantage': 0.0,    # positive = home advantage
}


# ──────────────────────────────────────────────────────────────────────────────
#  Weather: Open-Meteo (free, no API key)
# ──────────────────────────────────────────────────────────────────────────────

def fetch_weather(team_abbr: str, game_datetime: Optional[datetime] = None,
                  ) -> dict:
    """Fetch weather forecast for a stadium from Open-Meteo.

    Returns dict with temp_f, wind_mph, wind_dir_deg, humidity_pct,
    precip_prob, is_dome, weather_source.
    """
    info = STADIUM_INFO.get(team_abbr)
    if not info:
        log.warning(f"No stadium info for {team_abbr}")
        return dict(NEUTRAL_WEATHER)

    lat, lon, is_dome = info

    # Dome stadiums: weather doesn't matter
    if is_dome:
        w = dict(NEUTRAL_WEATHER)
        w['is_dome'] = True
        w['temp_f'] = 72.0
        w['wind_mph'] = 0.0
        w['weather_source'] = 'dome'
        return w

    # Determine target hour
    if game_datetime is None:
        game_datetime = datetime.now().replace(hour=19, minute=10)

    date_str = game_datetime.strftime('%Y-%m-%d')

    try:
        resp = requests.get(
            'https://api.open-meteo.com/v1/forecast',
            params={
                'latitude': lat,
                'longitude': lon,
                'hourly': 'temperature_2m,relative_humidity_2m,'
                          'precipitation_probability,wind_speed_10m,'
                          'wind_direction_10m',
                'start_date': date_str,
                'end_date': date_str,
                'temperature_unit': 'fahrenheit',
                'wind_speed_unit': 'mph',
                'timezone': 'America/New_York',
            },
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        log.warning(f"Weather fetch failed for {team_abbr}: {e}")
        return dict(NEUTRAL_WEATHER)

    hourly = data.get('hourly', {})
    times = hourly.get('time', [])
    # Find closest hour to game time
    target_hour = game_datetime.hour
    idx = min(target_hour, len(times) - 1) if times else 0

    def _safe(key, fallback, idx=idx):
        vals = hourly.get(key, [])
        return vals[idx] if idx < len(vals) and vals[idx] is not None else fallback

    return {
        'temp_f': _safe('temperature_2m', 72.0),
        'wind_mph': _safe('wind_speed_10m', 5.0),
        'wind_dir_deg': _safe('wind_direction_10m', 0),
        'humidity_pct': _safe('relative_humidity_2m', 50),
        'precip_prob': _safe('precipitation_probability', 0),
        'is_dome': False,
        'weather_source': 'open-meteo',
    }


def compute_weather_factors(weather: dict) -> dict:
    """Convert raw weather into simulation adjustment factors.

    Returns dict with:
      - hr_factor: multiplier for HR probability (>1 = more HR)
      - hit_factor: multiplier for overall hit probability
      - variance_boost: additional game variance from extreme conditions
    """
    if weather.get('is_dome'):
        return {'hr_factor': 1.0, 'hit_factor': 1.0, 'variance_boost': 0.0}

    temp = weather.get('temp_f', 72)
    wind = weather.get('wind_mph', 5)
    wind_dir = weather.get('wind_dir_deg', 0)
    humidity = weather.get('humidity_pct', 50)

    # Temperature: ~2% more HR per 10°F above 72°F (research-backed)
    temp_hr_adj = 1.0 + (temp - 72) * 0.002
    temp_hr_adj = max(0.90, min(1.12, temp_hr_adj))

    # Wind: up to ±8% HR for strong winds (>15 mph)
    # "Out" = 180-360 degrees (roughly), "In" = 0-180
    wind_out = 1.0
    if wind > 8:
        wind_strength = min((wind - 8) / 12, 1.0)  # caps at 20 mph
        if 160 <= wind_dir <= 360 or wind_dir < 20:
            wind_out = 1.0 + 0.08 * wind_strength     # blowing out
        elif 60 <= wind_dir <= 160:
            wind_out = 1.0 - 0.06 * wind_strength     # blowing in

    # Humidity: minor effect (~1% more HR in high humidity — ball carries more)
    humid_adj = 1.0 + (humidity - 50) * 0.0002
    humid_adj = max(0.99, min(1.01, humid_adj))

    hr_factor = temp_hr_adj * wind_out * humid_adj
    hr_factor = max(0.85, min(1.20, hr_factor))

    # Overall hit factor (temperature + wind direction for XBH)
    # Wind blowing in suppresses doubles/triples off the wall;
    # wind blowing out helps them carry.
    hit_factor = 1.0 + (temp - 72) * 0.0005
    if wind > 8:
        wind_strength = min((wind - 8) / 12, 1.0)
        if 160 <= wind_dir <= 360 or wind_dir < 20:
            hit_factor += 0.015 * wind_strength   # blowing out helps XBH
        elif 60 <= wind_dir <= 160:
            hit_factor -= 0.012 * wind_strength   # blowing in suppresses XBH
    hit_factor = max(0.97, min(1.03, hit_factor))

    # High variance conditions: extreme cold, high wind, altitude already in park factors
    variance_boost = 0.0
    if wind > 15:
        variance_boost += 0.02
    if temp < 50 or temp > 95:
        variance_boost += 0.01

    return {
        'hr_factor': round(hr_factor, 4),
        'hit_factor': round(hit_factor, 4),
        'variance_boost': round(variance_boost, 4),
    }


# ──────────────────────────────────────────────────────────────────────────────
#  Umpire: MLB Stats API (free)
# ──────────────────────────────────────────────────────────────────────────────

# Historical HP umpire tendencies — K% and BB% relative to league average.
# Source: aggregated from Umpire Scorecards / Savant data.
# factor > 1.0 = umpire calls MORE of that event than average.
# Updated with well-known umpires; defaults to 1.0 for unknowns.
UMPIRE_TENDENCIES: Dict[str, Dict[str, float]] = {
    'Angel Hernandez':      {'k_factor': 0.93, 'bb_factor': 1.10},
    'CB Bucknor':           {'k_factor': 0.95, 'bb_factor': 1.08},
    'Joe West':             {'k_factor': 1.04, 'bb_factor': 0.95},
    'Laz Diaz':             {'k_factor': 0.94, 'bb_factor': 1.07},
    'Doug Eddings':         {'k_factor': 0.96, 'bb_factor': 1.05},
    'Marvin Hudson':        {'k_factor': 0.97, 'bb_factor': 1.04},
    'Hunter Wendelstedt':   {'k_factor': 1.03, 'bb_factor': 0.97},
    'Dan Iassogna':         {'k_factor': 1.02, 'bb_factor': 0.98},
    'Mark Carlson':         {'k_factor': 1.01, 'bb_factor': 0.99},
    'Pat Hoberg':           {'k_factor': 1.05, 'bb_factor': 0.94},
    'John Tumpane':         {'k_factor': 1.02, 'bb_factor': 0.98},
    'Alan Porter':          {'k_factor': 1.03, 'bb_factor': 0.97},
    'Nic Lentz':            {'k_factor': 1.04, 'bb_factor': 0.96},
    'Lance Barksdale':      {'k_factor': 0.97, 'bb_factor': 1.03},
    'Todd Tichenor':        {'k_factor': 0.98, 'bb_factor': 1.02},
    'Tripp Gibson':         {'k_factor': 1.03, 'bb_factor': 0.97},
    'Quinn Wolcott':        {'k_factor': 1.01, 'bb_factor': 0.99},
    'Adrian Johnson':       {'k_factor': 1.00, 'bb_factor': 1.01},
    'Ed Hickox':            {'k_factor': 0.98, 'bb_factor': 1.02},
    'Brennan Miller':       {'k_factor': 1.01, 'bb_factor': 0.99},
}


# Load empirical umpire database (built by build_umpire_db.py) if available.
# Overrides the hand-coded fallbacks above with research-derived numbers
# covering all active HP umpires.
# Looks in data/reference/ at the repo root (sibling of src/), then falls
# back to a sibling data/ dir for legacy in-tree layouts.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_UMP_DB_CANDIDATES = [
    _REPO_ROOT / 'data' / 'reference' / 'umpire_database.json',
    Path(__file__).parent / 'data' / 'umpire_database.json',
]
_UMP_DB_PATH = next((p for p in _UMP_DB_CANDIDATES if p.exists()),
                    _UMP_DB_CANDIDATES[0])
UMPIRE_DB_META: Dict[str, float] = {}
try:
    if _UMP_DB_PATH.exists():
        with open(_UMP_DB_PATH, 'r') as _f:
            _ump_db = json.load(_f)
        _ump_table = _ump_db.get('umpires', {})
        # Merge: empirical numbers win over hand-coded ones.
        for _name, _vals in _ump_table.items():
            UMPIRE_TENDENCIES[_name] = {
                'k_factor': float(_vals.get('k_factor', 1.0)),
                'bb_factor': float(_vals.get('bb_factor', 1.0)),
            }
        UMPIRE_DB_META = {
            'league_csr': _ump_db.get('league_csr'),
            'n_umpires': _ump_db.get('n_umpires'),
        }
        log.info(f"Loaded empirical umpire DB: {len(_ump_table)} umpires "
                 f"(league_csr={UMPIRE_DB_META.get('league_csr')})")
except Exception as _e:
    log.warning(f"Failed to load umpire DB: {_e}")


def _ump_payload(name: str, uid: int, source: str) -> dict:
    """Build a uniform umpire dict with k/bb factors looked up from the DB."""
    tendency = UMPIRE_TENDENCIES.get(name, {})
    return {
        'umpire_name': name,
        'umpire_id': uid,
        'k_zone_factor': tendency.get('k_factor', 1.0),
        'bb_zone_factor': tendency.get('bb_factor', 1.0),
        'umpire_source': source,
    }


def _fetch_hp_from_boxscore(game_pk: int, timeout: int = 10) -> Optional[Tuple[str, int]]:
    """Pull HP umpire (name, id) from the boxscore endpoint, which (unlike
    feed/live) reliably contains officials."""
    if not game_pk:
        return None
    try:
        r = requests.get(
            f'https://statsapi.mlb.com/api/v1/game/{game_pk}/boxscore',
            timeout=timeout,
        )
        r.raise_for_status()
        for off in r.json().get('officials', []):
            if off.get('officialType') == 'Home Plate':
                o = off.get('official', {})
                name = o.get('fullName')
                if name:
                    return name, int(o.get('id', 0))
    except Exception as e:
        log.debug(f"Boxscore umpire fetch failed for {game_pk}: {e}")
    return None


def fetch_umpire(game_pk: int) -> dict:
    """Fetch the home plate umpire for a game from the MLB Stats API.

    Uses the boxscore endpoint, which reliably contains an `officials` array.
    The previously-used `feed/live` endpoint returns an empty officials list
    for almost every game.
    """
    if not game_pk:
        return dict(NEUTRAL_UMPIRE)

    hp = _fetch_hp_from_boxscore(game_pk)
    if hp is None:
        log.warning(f"No HP umpire returned for game {game_pk}")
        return dict(NEUTRAL_UMPIRE)
    name, uid = hp
    return _ump_payload(name, uid, 'mlb_api')


def fetch_umpire_from_feed(feed: dict, game_pk: Optional[int] = None) -> dict:
    """Extract HP umpire from an already-fetched game feed (backtest mode).

    Falls back to a boxscore lookup when the feed lacks officials, which is
    the common case for the v1.1 feed/live endpoint.
    """
    if feed:
        for off in feed.get('gameData', {}).get('officials', []):
            if off.get('officialType') == 'Home Plate':
                o = off.get('official', {})
                name = o.get('fullName', 'Unknown')
                uid = int(o.get('id', 0))
                return _ump_payload(name, uid, 'game_feed')

    # Fallback: feed didn't include officials → hit boxscore.
    pk = game_pk or (feed or {}).get('gamePk') or \
        (feed or {}).get('gameData', {}).get('game', {}).get('pk')
    if pk:
        hp = _fetch_hp_from_boxscore(int(pk))
        if hp is not None:
            name, uid = hp
            return _ump_payload(name, uid, 'boxscore_fallback')
    return dict(NEUTRAL_UMPIRE)


def fetch_weather_from_feed(feed: dict, team_abbr: str) -> dict:
    """Extract weather from an already-fetched game feed (backtest mode)."""
    if not feed:
        return dict(NEUTRAL_WEATHER)

    info = STADIUM_INFO.get(team_abbr)
    is_dome = info[2] if info else False

    if is_dome:
        w = dict(NEUTRAL_WEATHER)
        w['is_dome'] = True
        w['temp_f'] = 72.0
        w['wind_mph'] = 0.0
        w['weather_source'] = 'dome'
        return w

    gw = feed.get('gameData', {}).get('weather', {})
    if not gw:
        return dict(NEUTRAL_WEATHER)

    # Parse MLB API weather format
    temp_str = gw.get('temp', '72')
    wind_str = gw.get('wind', '5 mph, None')

    try:
        temp_f = float(temp_str)
    except (ValueError, TypeError):
        temp_f = 72.0

    # Parse wind: "8 mph, Out To CF" or "12 mph, In From LF"
    wind_mph = 5.0
    wind_dir_deg = 0
    if wind_str:
        parts = wind_str.split(',')
        try:
            wind_mph = float(parts[0].replace('mph', '').strip())
        except (ValueError, IndexError):
            pass
        if len(parts) > 1:
            direction = parts[1].strip().lower()
            if 'out' in direction:
                wind_dir_deg = 270  # blowing out
            elif 'in' in direction:
                wind_dir_deg = 90   # blowing in
            elif 'left to right' in direction or 'l to r' in direction:
                wind_dir_deg = 180
            elif 'right to left' in direction or 'r to l' in direction:
                wind_dir_deg = 0

    return {
        'temp_f': temp_f,
        'wind_mph': wind_mph,
        'wind_dir_deg': wind_dir_deg,
        'humidity_pct': 50,  # not in MLB API
        'precip_prob': 0,
        'is_dome': False,
        'weather_source': 'game_feed',
    }


# ──────────────────────────────────────────────────────────────────────────────
#  Scheduling context: day/night, series position, travel
# ──────────────────────────────────────────────────────────────────────────────

def fetch_schedule_context(game_pk: int, away_abbr: str, home_abbr: str,
                           date_str: str) -> dict:
    """Derive scheduling context: day/night, travel, series game number.

    Uses the MLB schedule API to check recent games for both teams.
    """
    ctx = dict(NEUTRAL_CONTEXT)

    try:
        # Get schedule for this date to determine day/night and series info
        resp = requests.get(
            f'https://statsapi.mlb.com/api/v1/schedule',
            params={
                'sportId': 1,
                'date': date_str,
                'hydrate': 'team,seriesStatus',
                'gamePk': game_pk,
            },
            timeout=8,
        )
        resp.raise_for_status()
        sched = resp.json()
    except Exception as e:
        log.warning(f"Schedule context fetch failed: {e}")
        return ctx

    # Find this game
    for date_entry in sched.get('dates', []):
        for g in date_entry.get('games', []):
            if g.get('gamePk') == game_pk:
                # Day/night
                ctx['day_night'] = g.get('dayNight', 'night').lower()

                # Series info
                series_status = g.get('seriesStatus', {})
                ctx['series_game_num'] = series_status.get(
                    'gameNumber', g.get('seriesGameNumber', 1))

                break

    # Check travel: look at yesterday's schedule for both teams
    try:
        yesterday = (datetime.strptime(date_str, '%Y-%m-%d') - timedelta(days=1)).strftime('%Y-%m-%d')
        resp2 = requests.get(
            f'https://statsapi.mlb.com/api/v1/schedule',
            params={'sportId': 1, 'date': yesterday, 'hydrate': 'team'},
            timeout=8,
        )
        resp2.raise_for_status()
        yesterday_sched = resp2.json()
    except Exception:
        return ctx

    # Check if teams played yesterday and where
    for date_entry in yesterday_sched.get('dates', []):
        for g in date_entry.get('games', []):
            away_t = g.get('teams', {}).get('away', {}).get('team', {}).get('abbreviation', '')
            home_t = g.get('teams', {}).get('home', {}).get('team', {}).get('abbreviation', '')

            if away_abbr in (away_t, home_t):
                # Away team played yesterday
                yesterday_venue = home_t
                info_y = STADIUM_INFO.get(yesterday_venue)
                info_t = STADIUM_INFO.get(home_abbr)
                if info_y and info_t:
                    dist = _haversine(info_y[0], info_y[1], info_t[0], info_t[1])
                    ctx['away_travel_miles'] = round(dist)

            if home_abbr in (away_t, home_t):
                # Home team played yesterday — already at home, no travel
                pass

    return ctx


def compute_schedule_factors(context: dict) -> dict:
    """Convert schedule context into simulation adjustment factors.

    Returns:
      - rest_factor: multiplier applied to team's overall performance
                     (slightly penalizes road travel, day games after night)
      - travel_penalty: specific penalty for long travel between games
    """
    travel_miles = context.get('away_travel_miles', 0)
    series_num = context.get('series_game_num', 1)

    # Travel penalty: long flights hurt (>1000 mi = cross-country)
    travel_penalty = 0.0
    if travel_miles > 1500:
        travel_penalty = 0.015   # ~1.5% overall performance loss
    elif travel_miles > 800:
        travel_penalty = 0.008   # ~0.8% loss

    # Series game 1 = less familiarity with opposing pitcher
    # Series game 3+ = better familiarity (slight edge for hitters)
    familiarity_adj = 0.0
    if series_num >= 3:
        familiarity_adj = 0.005  # hitters slightly better game 3+

    return {
        'away_travel_penalty': travel_penalty,
        'familiarity_adj': familiarity_adj,
    }


def _haversine(lat1, lon1, lat2, lon2):
    """Distance in miles between two lat/lon points."""
    R = 3959  # Earth radius in miles
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    return R * 2 * math.asin(math.sqrt(a))


# ──────────────────────────────────────────────────────────────────────────────
#  Unified environment fetcher
# ──────────────────────────────────────────────────────────────────────────────

def fetch_game_environment(game_pk: int, home_abbr: str, away_abbr: str,
                           date_str: str,
                           game_datetime: Optional[datetime] = None,
                           game_feed: Optional[dict] = None) -> dict:
    """Fetch all environmental data for a game.

    In backtest mode, pass `game_feed` to extract weather/umpire from the
    already-fetched feed without extra API calls.

    Returns a combined dict with weather, umpire, and schedule context,
    plus pre-computed adjustment factors.
    """
    # Weather
    if game_feed:
        weather = fetch_weather_from_feed(game_feed, home_abbr)
    else:
        weather = fetch_weather(home_abbr, game_datetime)

    # Umpire
    if game_feed:
        umpire = fetch_umpire_from_feed(game_feed, game_pk=game_pk)
    else:
        umpire = fetch_umpire(game_pk)

    # Schedule context
    schedule = fetch_schedule_context(game_pk, away_abbr, home_abbr, date_str)

    # Compute adjustment factors
    weather_factors = compute_weather_factors(weather)
    schedule_factors = compute_schedule_factors(schedule)

    return {
        'weather': weather,
        'umpire': umpire,
        'schedule': schedule,
        'factors': {
            **weather_factors,
            **schedule_factors,
        },
    }


# ──────────────────────────────────────────────────────────────────────────────
#  Reliever usage / workload tracking
# ──────────────────────────────────────────────────────────────────────────────

def fetch_reliever_usage(bullpen_ids: list, team_abbr: str,
                         game_date: str) -> Dict[int, dict]:
    """Fetch recent workload for each bullpen arm from the MLB Stats API.

    For every pitcher in *bullpen_ids*, queries their game log for the last
    7 days and computes:
      - days_rest: days since last appearance (capped at 7)
      - recent_pitches_3d: total pitches thrown in the last 3 calendar days
      - consecutive_days: streak of back-to-back appearance days ending
        yesterday (0 if didn't pitch yesterday)

    Returns ``{pitcher_id: {days_rest, recent_pitches_3d, consecutive_days}}``.
    Falls back gracefully to empty dicts on any failure so the sim always runs.
    """
    if not bullpen_ids:
        return {}

    try:
        target = datetime.strptime(game_date, '%Y-%m-%d')
    except (ValueError, TypeError):
        target = datetime.now()

    usage: Dict[int, dict] = {}

    for pid in bullpen_ids:
        try:
            usage[pid] = _fetch_single_reliever_usage(pid, target)
        except Exception as exc:
            log.debug(f"Reliever usage fetch failed for {pid}: {exc}")
            usage[pid] = {'days_rest': 3, 'recent_pitches_3d': 0,
                          'consecutive_days': 0}

    return usage


def _fetch_single_reliever_usage(pid: int, target_date: datetime) -> dict:
    """Fetch one reliever's recent appearances from the MLB API game log.

    Uses ``/api/v1/people/{id}/stats?stats=gameLog&group=pitching&season=YYYY``
    which returns every appearance this season with date + pitches thrown.
    """
    season = target_date.year
    resp = requests.get(
        f'https://statsapi.mlb.com/api/v1/people/{pid}/stats',
        params={
            'stats': 'gameLog',
            'group': 'pitching',
            'season': season,
        },
        timeout=8,
    )
    resp.raise_for_status()
    data = resp.json()

    # Parse game log into (date, pitches) tuples sorted recent-first
    appearances = []
    for split_group in data.get('stats', []):
        for split in split_group.get('splits', []):
            date_str = split.get('date', '')
            if not date_str:
                continue
            try:
                app_date = datetime.strptime(date_str, '%Y-%m-%d')
            except ValueError:
                continue
            # Only look at last 7 days before the target game
            delta = (target_date - app_date).days
            if 0 < delta <= 7:
                pitches = int(split.get('stat', {}).get('numberOfPitches',
                              split.get('stat', {}).get('pitchesThrown', 0)))
                appearances.append((delta, pitches))  # delta=1 → yesterday

    if not appearances:
        return {'days_rest': 7, 'recent_pitches_3d': 0, 'consecutive_days': 0}

    appearances.sort(key=lambda x: x[0])  # nearest first

    days_rest = appearances[0][0]  # days since most recent outing

    # Pitches in last 3 calendar days
    recent_pitches_3d = sum(p for d, p in appearances if d <= 3)

    # Consecutive days streak ending yesterday
    consecutive_days = 0
    expected = 1  # start checking from yesterday (delta=1)
    for delta, _ in appearances:
        if delta == expected:
            consecutive_days += 1
            expected += 1
        elif delta > expected:
            break  # gap found

    return {
        'days_rest': days_rest,
        'recent_pitches_3d': recent_pitches_3d,
        'consecutive_days': consecutive_days,
    }


def fetch_reliever_usage_from_feed(feed: dict, bullpen_ids: list,
                                   game_date: str) -> Dict[int, dict]:
    """Backtest mode: fetch reliever usage the same way as production.

    In backtest mode we still need the MLB API game log — the game feed
    itself doesn't contain workload history.  This is just a convenience
    wrapper that delegates to the standard fetcher.
    """
    return fetch_reliever_usage(bullpen_ids, '', game_date)
