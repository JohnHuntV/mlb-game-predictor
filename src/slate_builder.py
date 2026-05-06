"""
Slate builder: constructs a simulation-ready slate JSON from a date.

Backtest mode  (past date)  — pulls actual lineups/starters/bullpen from MLB game feed.
Production mode (future date) — pulls projected lineups from RotoWire + probable pitchers
                                from MLB API, bullpen from active roster.

Usage (standalone):
    python slate_builder.py 2025-09-20 --mode backtest
    python slate_builder.py 2026-04-06 --mode production
    python slate_builder.py 2026-04-06                    # auto-detects mode from date
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import re
import requests

try:
    from game_environment import (
        fetch_game_environment, fetch_umpire_from_feed,
        fetch_weather_from_feed, fetch_reliever_usage,
        NEUTRAL_WEATHER, NEUTRAL_UMPIRE, NEUTRAL_CONTEXT,
    )
    _HAS_GAME_ENV = True
except ImportError:
    _HAS_GAME_ENV = False

log = logging.getLogger('slate_builder')

MLB_API = "https://statsapi.mlb.com/api/v1"


def _normalize(name: str) -> str:
    """Normalize a name: strip accents, lowercase, remove suffixes."""
    import unicodedata
    # Strip accents: é→e, ñ→n, etc.
    nfkd = unicodedata.normalize('NFKD', name)
    ascii_name = ''.join(c for c in nfkd if not unicodedata.combining(c))
    # Remove common suffixes
    for suffix in (' Jr.', ' Jr', ' Sr.', ' Sr', ' III', ' II', ' IV'):
        ascii_name = ascii_name.replace(suffix, '')
    return ascii_name.strip().lower()

# Team-ID lookup shared with external_lineup_sources.py
TEAM_IDS = {
    'ARI': 109, 'ATL': 144, 'BAL': 110, 'BOS': 111, 'CHC': 112, 'CWS': 145,
    'CIN': 113, 'CLE': 114, 'COL': 115, 'DET': 116, 'HOU': 117, 'KC': 118,
    'LAA': 108, 'LAD': 119, 'MIA': 146, 'MIL': 158, 'MIN': 142, 'NYM': 121,
    'NYY': 147, 'OAK': 133, 'ATH': 133, 'PHI': 143, 'PIT': 134, 'SD': 135, 'SEA': 136,
    'SF': 137, 'STL': 138, 'TB': 139, 'TEX': 140, 'TOR': 141, 'WSH': 120,
}
ID_TO_TEAM = {v: k for k, v in TEAM_IDS.items()}


# ── helpers ───────────────────────────────────────────────────────────────────

def _api(url, params=None, timeout=15):
    """GET from MLB API with basic retry."""
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            log.warning(f"  HTTP {r.status_code} from {url} (attempt {attempt+1})")
        except Exception as e:
            log.warning(f"  {e} (attempt {attempt+1})")
        time.sleep(1)
    return None


def _get_schedule(date_str: str, include_lineups: bool = False) -> list[dict]:
    """Return list of raw game dicts from MLB schedule for a date."""
    hydrate = "team,linescore,probablePitcher"
    if include_lineups:
        hydrate += ",lineups"
    data = _api(f"{MLB_API}/schedule", params={
        "sportId": 1,
        "date": date_str,
        "hydrate": hydrate,
    })
    if not data:
        return []
    games = []
    for d in data.get("dates", []):
        games.extend(d.get("games", []))
    return games


def _get_game_feed(game_pk: int) -> dict | None:
    return _api(f"https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live")


def _get_active_roster(team_id: int) -> dict | None:
    return _api(f"{MLB_API}/teams/{team_id}/roster", params={"rosterType": "active"})


def _bullpen_from_roster(team_id: int, sp_id: int) -> list[int]:
    """Build bullpen list from active roster: all pitchers except starter."""
    data = _get_active_roster(team_id)
    if not data:
        return []
    pitchers = []
    for entry in data.get("roster", []):
        pos = entry.get("position", {}).get("abbreviation", "")
        pid = entry.get("person", {}).get("id")
        if pos == "P" and pid and pid != sp_id:
            pitchers.append(pid)
    return pitchers


def _build_roster_lookup(team_id: int) -> dict:
    """Build {name_variant_lower: player_id} from team's active roster.

    Indexes each player by:
      - full name ("michael busch")
      - abbreviated ("m. busch")
      - last name ("busch") — only if unique on roster
    """
    data = _get_active_roster(team_id)
    if not data:
        return {}

    lookup = {}
    last_name_counts = {}  # count how many players share a last name

    roster_entries = []
    for entry in data.get("roster", []):
        person = entry.get("person", {})
        pid = person.get("id")
        full = person.get("fullName", "")
        if not pid or not full:
            continue
        roster_entries.append((pid, full))
        last = full.split()[-1].lower() if full.split() else ""
        last_name_counts[last] = last_name_counts.get(last, 0) + 1

    for pid, full in roster_entries:
        parts = full.split()
        low = full.lower()
        norm = _normalize(full)
        lookup[low] = pid
        lookup[norm] = pid

        if len(parts) >= 2:
            # "F. Last"
            abbrev = f"{parts[0][0]}. {' '.join(parts[1:])}".lower()
            lookup[abbrev] = pid
            # Normalized abbreviated (strips accents + suffixes)
            norm_abbrev = _normalize(f"{parts[0][0]}. {' '.join(parts[1:])}")
            lookup[norm_abbrev] = pid

            # Last name only if unique on this roster
            last = parts[-1].lower()
            if last_name_counts.get(last, 0) == 1:
                lookup[last] = pid

    return lookup


# ── backtest: past date ─ pull actual data from game feed ─────────────────────

def _build_backtest_slate(date_str: str) -> list[dict]:
    """Build slate from a completed date using MLB game feed (actual lineups)."""
    schedule = _get_schedule(date_str)
    if not schedule:
        log.error(f"No games found for {date_str}")
        return []

    log.info(f"  Found {len(schedule)} games on {date_str}")
    slate = []

    for g in schedule:
        away_team = g["teams"]["away"]["team"]
        home_team = g["teams"]["home"]["team"]
        ls = g.get("linescore", {})
        away_sp = g["teams"]["away"].get("probablePitcher", {})
        home_sp = g["teams"]["home"].get("probablePitcher", {})

        entry = {
            "game_pk": g["gamePk"],
            "away_abbr": away_team.get("abbreviation", "???"),
            "home_abbr": home_team.get("abbreviation", "???"),
            "away_id": away_team["id"],
            "home_id": home_team["id"],
            "actual_away_runs": int(ls.get("teams", {}).get("away", {}).get("runs", 0) or 0),
            "actual_home_runs": int(ls.get("teams", {}).get("home", {}).get("runs", 0) or 0),
            "away_lineup": [],
            "home_lineup": [],
            "away_sp_id": away_sp.get("id", 0),
            "home_sp_id": home_sp.get("id", 0),
            "away_sp_name": away_sp.get("fullName", "?"),
            "home_sp_name": home_sp.get("fullName", "?"),
            "away_bullpen": [],
            "home_bullpen": [],
        }

        # Pull actual lineups + bullpen from game feed
        feed = _get_game_feed(g["gamePk"])
        if feed:
            boxscore = feed.get("liveData", {}).get("boxscore", {})
            for side in ("away", "home"):
                team_data = boxscore.get("teams", {}).get(side, {})
                batting_order = team_data.get("battingOrder", [])
                pitchers_used = team_data.get("pitchers", [])
                sp_id = entry[f"{side}_sp_id"]

                entry[f"{side}_lineup"] = [int(p) for p in batting_order]
                entry[f"{side}_bullpen"] = [int(p) for p in pitchers_used if int(p) != sp_id]

            # Extract actual box score stats
            try:
                entry["actual_stats"] = _extract_actual_stats(feed)
            except Exception:
                pass

            # ── Extract environment from already-fetched game feed ────
            if _HAS_GAME_ENV:
                try:
                    umpire = fetch_umpire_from_feed(
                        feed, game_pk=int(entry.get("game_pk")) if entry.get("game_pk") else None
                    )
                    weather = fetch_weather_from_feed(feed, entry["home_abbr"])
                    entry["environment"] = {
                        "weather": weather,
                        "umpire": umpire,
                        "schedule": NEUTRAL_CONTEXT,
                    }
                except Exception:
                    entry["environment"] = None

            # ── Fetch reliever workload (same API as production) ──────
            if _HAS_GAME_ENV:
                try:
                    all_bp = (entry.get("away_bullpen", []) +
                              entry.get("home_bullpen", []))
                    if all_bp:
                        entry["reliever_usage"] = fetch_reliever_usage(
                            all_bp, entry["home_abbr"], date_str)
                    else:
                        entry["reliever_usage"] = {}
                except Exception:
                    entry["reliever_usage"] = {}

        log.info(f"    {entry['away_abbr']:>4s} @ {entry['home_abbr']:<4s}  "
                 f"Score: {entry['actual_away_runs']}-{entry['actual_home_runs']}  "
                 f"Lineups: {len(entry['away_lineup'])}v{len(entry['home_lineup'])}")

        slate.append(entry)
        time.sleep(0.3)

    return slate


def _extract_actual_stats(feed: dict) -> dict:
    """Pull actual team batting/pitching stats from game feed."""
    boxscore = feed.get("liveData", {}).get("boxscore", {})
    stats = {}
    for side in ("away", "home"):
        team_data = boxscore.get("teams", {}).get(side, {})
        ts = team_data.get("teamStats", {})
        batting = ts.get("batting", {})
        pitching = ts.get("pitching", {})
        stats[side] = {
            "runs": batting.get("runs", 0),
            "hits": batting.get("hits", 0),
            "doubles": batting.get("doubles", 0),
            "triples": batting.get("triples", 0),
            "homeRuns": batting.get("homeRuns", 0),
            "rbi": batting.get("rbi", 0),
            "walks": batting.get("baseOnBalls", 0),
            "strikeouts": batting.get("strikeOuts", 0),
            "atBats": batting.get("atBats", 0),
            "plateAppearances": batting.get("plateAppearances", 0),
            "avg": batting.get("avg", ".000"),
            "obp": batting.get("obp", ".000"),
            "slg": batting.get("slg", ".000"),
            "ops": batting.get("ops", ".000"),
            "pitching_strikeouts": pitching.get("strikeOuts", 0),
            "pitching_walks": pitching.get("baseOnBalls", 0),
            "pitching_hits": pitching.get("hits", 0),
            "pitching_runs": pitching.get("runs", 0),
            "pitching_hr": pitching.get("homeRuns", 0),
            "era": pitching.get("era", "0.00"),
        }
    return stats


# ── production: future/today ─ projected lineups ──────────────────────────────


def _extract_mlb_confirmed_lineups(schedule_games: list[dict]) -> dict:
    """Extract confirmed lineups from MLB schedule data hydrated with lineups.

    The MLB API ``hydrate=lineups`` adds batting-order data to the schedule
    response once a team has officially posted its lineup (usually 1-3 hours
    before first pitch).  This returns player IDs directly — no name
    resolution needed.

    Returns:
        {team_id: [player_id, ...]}  only for teams whose lineups are posted.
    """
    confirmed = {}
    for g in schedule_games:
        for side in ("away", "home"):
            team = g["teams"][side]
            team_id = team.get("team", {}).get("id")
            if not team_id:
                continue

            # hydrate=lineups populates several possible paths — check them
            lineup_ids = []
            lineup_node = team.get("lineups", {})

            # Path A: lineups.battingOrder (list of person dicts or ints)
            batting_order = lineup_node.get("battingOrder", [])
            for entry in batting_order:
                if isinstance(entry, dict):
                    pid = entry.get("id") or entry.get("person", {}).get("id")
                elif isinstance(entry, (int, str)):
                    pid = int(entry)
                else:
                    pid = None
                if pid:
                    lineup_ids.append(int(pid))

            if lineup_ids and len(lineup_ids) >= 7:
                confirmed[team_id] = lineup_ids
                continue

            # Path B: team-level battingOrder (sometimes present directly)
            alt_order = team.get("battingOrder", [])
            if alt_order and not lineup_ids:
                for entry in alt_order:
                    pid = int(entry) if isinstance(entry, (int, str)) else None
                    if pid:
                        lineup_ids.append(pid)
                if len(lineup_ids) >= 7:
                    confirmed[team_id] = lineup_ids

    return confirmed


def _load_lineup_overrides() -> dict:
    """Load manual lineup overrides from ``data/lineup_overrides.json``.

    Expected format::

        {
          "NYY": [player_id_1, player_id_2, ..., player_id_9],
          "LAD": [player_id_1, ...]
        }

    Returns:
        {team_abbr: [player_id, ...]}  — only teams present in the file.
    """
    override_path = Path(__file__).parent / "data" / "lineup_overrides.json"
    if not override_path.exists():
        return {}
    try:
        data = json.load(open(override_path))
        result = {}
        for abbr, ids in data.items():
            if isinstance(ids, list) and len(ids) >= 7:
                result[abbr.upper()] = [int(i) for i in ids]
        if result:
            log.info(f"  Loaded manual lineup overrides for: {', '.join(result.keys())}")
        return result
    except Exception as e:
        log.warning(f"  Failed to load lineup_overrides.json: {e}")
        return {}


def _build_production_slate(date_str: str) -> list[dict]:
    """Build slate for a future/current date using projected lineups."""
    schedule = _get_schedule(date_str, include_lineups=True)
    if not schedule:
        log.error(f"No games found for {date_str}")
        return []

    log.info(f"  Found {len(schedule)} games on {date_str}")

    # ── Priority 0: manual overrides ──────────────────────────────────
    overrides = _load_lineup_overrides()

    # ── Priority 1: MLB API confirmed lineups (JSON, no scraping) ─────
    mlb_confirmed = _extract_mlb_confirmed_lineups(schedule)
    if mlb_confirmed:
        log.info(f"  MLB API confirmed lineups for {len(mlb_confirmed)} team(s)")

    # ── Priority 2: projected lineups from external sources ───────────
    roto_lineups = _fetch_rotowire_lineups()
    log.info(f"  RotoWire lineups available for {len(roto_lineups)} teams")

    # Build name→ID lookup from player_names.json (reverse map)
    names_path = Path(__file__).parent / "data" / "player_names.json"
    id_by_name = {}
    if names_path.exists():
        names = json.load(open(names_path))
        for pid, name in names.items():
            pid_int = int(pid)
            low = name.lower()
            norm = _normalize(name)
            id_by_name[low] = pid_int
            id_by_name[norm] = pid_int
            parts = name.split()
            if len(parts) >= 2:
                # "F. Last" abbreviated form
                abbrev = f"{parts[0][0]}. {' '.join(parts[1:])}".lower()
                if abbrev not in id_by_name:
                    id_by_name[abbrev] = pid_int
                # Normalized abbreviated
                norm_abbrev = _normalize(f"{parts[0][0]}. {' '.join(parts[1:])}")
                if norm_abbrev not in id_by_name:
                    id_by_name[norm_abbrev] = pid_int

    # Also pre-fetch rosters for all teams in today's games so we can
    # resolve abbreviated names within team context
    team_rosters = {}  # team_id → {abbrev_lower: player_id}

    # Track newly resolved player IDs for persistence to player_names.json
    newly_resolved = {}  # str(player_id) → name

    slate = []

    for g in schedule:
        away_team = g["teams"]["away"]["team"]
        home_team = g["teams"]["home"]["team"]
        away_sp = g["teams"]["away"].get("probablePitcher", {})
        home_sp = g["teams"]["home"].get("probablePitcher", {})

        away_abbr = away_team.get("abbreviation", "???")
        home_abbr = home_team.get("abbreviation", "???")

        entry = {
            "game_pk": g["gamePk"],
            "away_abbr": away_abbr,
            "home_abbr": home_abbr,
            "away_id": away_team["id"],
            "home_id": home_team["id"],
            "away_lineup": [],
            "home_lineup": [],
            "away_sp_id": away_sp.get("id", 0),
            "home_sp_id": home_sp.get("id", 0),
            "away_sp_name": away_sp.get("fullName", "?"),
            "home_sp_name": home_sp.get("fullName", "?"),
            "away_bullpen": [],
            "home_bullpen": [],
        }

        # ── Lineup resolution: 5-tier priority chain ─────────────────
        for side, abbr, team_id in [
            ("away", away_abbr, away_team["id"]),
            ("home", home_abbr, home_team["id"]),
        ]:
            sp_id = entry[f"{side}_sp_id"]
            lineup_ids = []
            source = "none"
            is_confirmed = False

            # Priority 0: manual override (user-supplied)
            _ABBR_ALIASES = {'ATH': 'OAK', 'OAK': 'ATH'}
            override = overrides.get(abbr) or overrides.get(_ABBR_ALIASES.get(abbr, ''))
            if override and len(override) >= 7:
                lineup_ids = override
                source = "manual override"
                is_confirmed = True

            # Priority 1: MLB API confirmed lineup (hydrate=lineups)
            if len(lineup_ids) < 7:
                mlb_lu = mlb_confirmed.get(team_id)
                if mlb_lu and len(mlb_lu) >= 7:
                    lineup_ids = mlb_lu
                    source = "mlb_api (confirmed)"
                    is_confirmed = True

            # Priority 2: External projected lineup (RotoWire etc.)
            if len(lineup_ids) < 7:
                roto = roto_lineups.get(abbr) or roto_lineups.get(_ABBR_ALIASES.get(abbr, ''))
                if roto and roto.get("players"):
                    lineup_ids = _resolve_rotowire_ids(roto["players"], id_by_name, team_id, team_rosters, newly_resolved)
                    if len(lineup_ids) >= 7:
                        confirmed = roto.get("confirmed", False)
                        source = f"rotowire ({'confirmed' if confirmed else 'projected'})"
                        is_confirmed = confirmed

            # Priority 3: MLB API — previous game's lineup
            if len(lineup_ids) < 7:
                lineup_ids = _get_last_game_lineup(team_id)
                if lineup_ids:
                    source = "mlb_api (last game)"
                    is_confirmed = False

            # Priority 4: Roster-based fallback (first 9 non-pitchers)
            if len(lineup_ids) < 7:
                lineup_ids = _lineup_from_roster(team_id)
                source = "roster fallback"
                is_confirmed = False

            entry[f"{side}_lineup"] = lineup_ids
            entry[f"{side}_lineup_source"] = source
            entry[f"{side}_lineup_confirmed"] = is_confirmed

            # Bullpen from roster
            entry[f"{side}_bullpen"] = _bullpen_from_roster(team_id, sp_id)

            tag = "✓" if is_confirmed else "?"
            log.info(f"    {abbr}: {len(lineup_ids)} batters [{tag}] ({source}), "
                     f"{len(entry[f'{side}_bullpen'])} bullpen, SP={entry[f'{side}_sp_name']}")

        # ── Fetch game environment (weather, umpire, schedule) ────────
        if _HAS_GAME_ENV:
            try:
                env = fetch_game_environment(
                    game_pk=entry["game_pk"],
                    home_abbr=entry["home_abbr"],
                    away_abbr=entry["away_abbr"],
                    game_datetime=None,   # auto-detect from schedule API
                    date_str=date_str,
                )
                entry["environment"] = env
                w = env.get("weather", {})
                u = env.get("umpire", {})
                log.info(f"    Env: {w.get('temp_f', '?')}°F, "
                         f"wind {w.get('wind_mph', '?')} mph, "
                         f"HP ump: {u.get('umpire_name', 'unknown')}")
            except Exception as exc:
                log.warning(f"    Environment fetch failed: {exc}")
                entry["environment"] = None

        # ── Fetch reliever workload / usage data ──────────────────────
        if _HAS_GAME_ENV:
            try:
                all_bp = (entry.get("away_bullpen", []) +
                          entry.get("home_bullpen", []))
                if all_bp:
                    usage = fetch_reliever_usage(all_bp, entry["home_abbr"],
                                                 date_str)
                    entry["reliever_usage"] = usage
                    tired = sum(1 for v in usage.values()
                                if v.get('consecutive_days', 0) >= 2)
                    if tired:
                        log.info(f"    Bullpen: {tired} reliever(s) on 2+ consecutive days")
                else:
                    entry["reliever_usage"] = {}
            except Exception as exc:
                log.warning(f"    Reliever usage fetch failed: {exc}")
                entry["reliever_usage"] = {}

        slate.append(entry)
        time.sleep(0.3)

    # Persist any newly discovered player names back to player_names.json
    if newly_resolved and names_path.exists():
        try:
            existing = json.load(open(names_path))
            added = 0
            for pid_str, roto_name in newly_resolved.items():
                if pid_str not in existing:
                    # Try to get the canonical full name from MLB API
                    full_name = _get_player_full_name(int(pid_str)) or roto_name
                    existing[pid_str] = full_name
                    added += 1
            if added:
                with open(names_path, 'w') as f:
                    json.dump(existing, f, indent=2)
                log.info(f"  Updated player_names.json: added {added} new player(s)")
        except Exception as e:
            log.warning(f"  Failed to update player_names.json: {e}")

    return slate


def _fetch_rotowire_lineups() -> dict:
    """Fetch today's projected lineups from RotoWire.

    Tries three strategies in order:
    1. Embedded JSON parsing (most stable — survives CSS redesigns)
    2. external_lineup_sources HTML scraper (existing BeautifulSoup parser)
    3. Direct HTML scrape with fallback parser

    Returns:
        {team_abbr: lineup_data}
    """
    # Strategy 1: JSON extraction (robust, no CSS dependency)
    lineups = _fetch_rotowire_json()
    if lineups:
        return lineups

    # Strategy 2: existing HTML scraper module
    try:
        from external_lineup_sources import fetch_external_lineups
        lineups = fetch_external_lineups()
        if lineups:
            return lineups
    except Exception as e:
        log.warning(f"  RotoWire HTML scraper failed: {e}")

    # Strategy 3: direct HTTP fallback
    return _fetch_rotowire_direct()


def _fetch_rotowire_json() -> dict:
    """Try to extract lineup data from RotoWire's embedded JSON/JavaScript.

    RotoWire often embeds lineup data as JSON inside ``<script>`` tags or
    ``data-`` attributes.  Parsing these is far more stable than relying on
    CSS selectors that change with every redesign.

    Returns:
        {team_abbr: lineup_data}  (same format as RotoWire HTML parser).
    """
    url = "https://www.rotowire.com/baseball/daily-lineups.php"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    try:
        resp = requests.get(url, headers=headers, timeout=20)
        if resp.status_code != 200:
            return {}
    except Exception:
        return {}

    lineups = {}
    # Strategy A: Look for embedded JSON in <script> tags
    json_pattern = re.compile(
        r'(?:lineups|games)\s*[:=]\s*(\[[\s\S]*?\]);', re.IGNORECASE
    )
    for match in json_pattern.finditer(resp.text):
        try:
            data = json.loads(match.group(1))
            if isinstance(data, list):
                for game in data:
                    for side_key in ('away', 'home', 'awayTeam', 'homeTeam'):
                        team_data = game.get(side_key, {})
                        if not isinstance(team_data, dict):
                            continue
                        abbr = (team_data.get('abbr') or team_data.get('abbreviation')
                                or team_data.get('teamAbbr', '')).upper()
                        if not abbr or len(abbr) > 4:
                            continue
                        players = team_data.get('lineup') or team_data.get('players', [])
                        if players and len(players) >= 7:
                            player_list = []
                            for p in players:
                                if isinstance(p, dict):
                                    player_list.append({
                                        "name": p.get("name", p.get("fullName", "")),
                                        "position": p.get("position", p.get("pos", "")),
                                        "batting_order": p.get("order", p.get("battingOrder", 0)),
                                    })
                            if len(player_list) >= 7:
                                lineups[abbr] = {
                                    "source": "RotoWire (JSON)",
                                    "weight": 0.95,
                                    "timestamp": time.time(),
                                    "confirmed": bool(team_data.get('confirmed')),
                                    "players": player_list,
                                }
        except (json.JSONDecodeError, TypeError):
            continue

    # Strategy B: data-lineups attributes on DOM elements
    data_attr_pattern = re.compile(r'data-lineups=[\'"](\[.*?\])[\'"]')
    for match in data_attr_pattern.finditer(resp.text):
        try:
            data = json.loads(match.group(1))
            # Same parsing as above
            if isinstance(data, list):
                for entry in data:
                    if isinstance(entry, dict):
                        abbr = (entry.get('abbr') or entry.get('team', '')).upper()
                        players = entry.get('lineup') or entry.get('players', [])
                        if abbr and len(abbr) <= 4 and players and len(players) >= 7:
                            player_list = []
                            for p in players:
                                if isinstance(p, dict):
                                    player_list.append({
                                        "name": p.get("name", ""),
                                        "position": p.get("position", ""),
                                    })
                            if len(player_list) >= 7 and abbr not in lineups:
                                lineups[abbr] = {
                                    "source": "RotoWire (data-attr)",
                                    "weight": 0.92,
                                    "timestamp": time.time(),
                                    "confirmed": False,
                                    "players": player_list,
                                }
        except (json.JSONDecodeError, TypeError):
            continue

    if lineups:
        log.info(f"  RotoWire JSON: extracted {len(lineups)} lineups from embedded data")

    return lineups


def _fetch_rotowire_direct() -> dict:
    """Direct RotoWire scrape as fallback if external_lineup_sources fails."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        log.warning("  beautifulsoup4 not installed — skipping RotoWire")
        return {}

    url = "https://www.rotowire.com/baseball/daily-lineups.php"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    try:
        resp = requests.get(url, headers=headers, timeout=20)
        if resp.status_code != 200:
            log.warning(f"  RotoWire HTTP {resp.status_code}")
            return {}
    except Exception as e:
        log.warning(f"  RotoWire request failed: {e}")
        return {}

    # Use existing parser from external_lineup_sources
    try:
        from external_lineup_sources import RotoWireSource
        src = RotoWireSource("RotoWire", url, weight=0.9)
        return src._parse_lineups(resp.text)
    except Exception as e:
        log.warning(f"  RotoWire parse failed: {e}")
        return {}


def _resolve_rotowire_ids(players: list[dict], id_by_name: dict,
                           team_id: int, team_rosters: dict,
                           newly_resolved: dict | None = None) -> list[int]:
    """Convert RotoWire player name dicts to MLB player IDs."""
    # Build/get team roster lookup: {abbrev_name_lower: player_id, full_name_lower: player_id}
    if team_id not in team_rosters:
        team_rosters[team_id] = _build_roster_lookup(team_id)
    roster = team_rosters[team_id]

    ids = []
    for p in players:
        name = p.get("name", "")
        pid = None
        low = name.lower()
        norm = _normalize(name)

        # Try full name match in global dict
        pid = id_by_name.get(low) or id_by_name.get(norm)

        # Try without Jr./Sr./III etc. (explicit strip)
        if not pid:
            clean = name.replace(" Jr.", "").replace(" Sr.", "").replace(" III", "").replace(" II", "").strip()
            pid = id_by_name.get(clean.lower())

        # Try team roster lookup (handles "M. Busch" → roster match within team)
        if not pid:
            pid = roster.get(low) or roster.get(norm)

        # Try roster with cleaned suffixes
        if not pid and clean:
            pid = roster.get(clean.lower()) or roster.get(_normalize(clean))

        # Try MLB API people search as last resort
        if not pid:
            pid = _search_player_mlb_api(name)
            if pid:
                # Cache for future lookups in memory
                id_by_name[name.lower()] = pid

        if pid:
            ids.append(pid)
            # Track newly resolved names for persistence
            if newly_resolved is not None and str(pid) not in newly_resolved:
                newly_resolved[str(pid)] = name
        else:
            log.warning(f"    Could not resolve: {name}")
    return ids


def _search_player_mlb_api(name: str) -> int | None:
    """Search MLB API for a player by name. Returns player ID or None."""
    data = _api(f"{MLB_API}/people/search", params={
        "names": name, "sportIds": 1, "active": "true", "limit": 5,
    })
    if not data:
        return None
    people = data.get("people", [])
    if people:
        return people[0].get("id")
    return None


def _get_player_full_name(player_id: int) -> str | None:
    """Get a player's canonical full name from MLB API."""
    data = _api(f"{MLB_API}/people/{player_id}")
    if not data:
        return None
    people = data.get("people", [])
    if people:
        return people[0].get("fullName")
    return None


def _get_last_game_lineup(team_id: int) -> list[int]:
    """Get lineup from team's most recent completed game."""
    data = _api(f"{MLB_API}/schedule", params={
        "sportId": 1, "teamId": team_id,
        "startDate": "2026-03-01", "endDate": datetime.now().strftime("%Y-%m-%d"),
        "gameType": "R", "hydrate": "team",
    })
    if not data:
        return []

    # Find the most recent completed game
    game_pk = None
    for d in reversed(data.get("dates", [])):
        for g in reversed(d.get("games", [])):
            status = g.get("status", {}).get("abstractGameState", "")
            if status == "Final":
                game_pk = g["gamePk"]
                break
        if game_pk:
            break

    if not game_pk:
        return []

    feed = _get_game_feed(game_pk)
    if not feed:
        return []

    boxscore = feed.get("liveData", {}).get("boxscore", {})
    for side in ("away", "home"):
        team_data = boxscore.get("teams", {}).get(side, {})
        if team_data.get("team", {}).get("id") == team_id:
            order = team_data.get("battingOrder", [])
            if order:
                return [int(p) for p in order]
    return []


def _lineup_from_roster(team_id: int) -> list[int]:
    """Last resort: pick first 9 non-pitcher position players from active roster."""
    data = _get_active_roster(team_id)
    if not data:
        return []
    batters = []
    for entry in data.get("roster", []):
        pos = entry.get("position", {}).get("abbreviation", "")
        pid = entry.get("person", {}).get("id")
        if pos != "P" and pid:
            batters.append(pid)
        if len(batters) >= 9:
            break
    return batters


# ── public API ────────────────────────────────────────────────────────────────


def refresh_lineups(slate: list[dict], date_str: str) -> int:
    """Re-poll MLB API for confirmed lineups and upgrade any projected entries.

    Call this closer to game time to swap projected lineups for official ones.

    Args:
        slate: Existing slate (will be mutated in-place).
        date_str: YYYY-MM-DD.

    Returns:
        Number of lineups upgraded from projected → confirmed.
    """
    schedule = _get_schedule(date_str, include_lineups=True)
    if not schedule:
        log.info("  refresh_lineups: no schedule data")
        return 0

    mlb_confirmed = _extract_mlb_confirmed_lineups(schedule)
    if not mlb_confirmed:
        log.info("  refresh_lineups: no confirmed lineups yet")
        return 0

    upgraded = 0
    for entry in slate:
        for side in ("away", "home"):
            # Skip entries already confirmed
            if entry.get(f"{side}_lineup_confirmed"):
                continue

            team_id = entry.get(f"{side}_id")
            mlb_lu = mlb_confirmed.get(team_id)
            if mlb_lu and len(mlb_lu) >= 7:
                old_source = entry.get(f"{side}_lineup_source", "?")
                entry[f"{side}_lineup"] = mlb_lu
                entry[f"{side}_lineup_source"] = "mlb_api (confirmed)"
                entry[f"{side}_lineup_confirmed"] = True
                abbr = entry.get(f"{side}_abbr", "???")
                log.info(f"    ↑ {abbr}: upgraded lineup "
                         f"{old_source} → mlb_api (confirmed)")
                upgraded += 1

    if upgraded:
        log.info(f"  refresh_lineups: upgraded {upgraded} lineup(s) to confirmed")
    return upgraded


def build_slate(date_str: str, mode: str | None = None) -> list[dict]:
    """
    Build a simulation slate for the given date.

    Args:
        date_str: YYYY-MM-DD format date
        mode: "backtest" or "production". If None, auto-detect from date.

    Returns:
        List of game dicts in test_slate.json format.
    """
    if mode is None:
        today = datetime.now().strftime("%Y-%m-%d")
        mode = "backtest" if date_str < today else "production"

    log.info(f"  Building slate for {date_str} (mode={mode})")

    if mode == "backtest":
        return _build_backtest_slate(date_str)
    else:
        return _build_production_slate(date_str)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    parser = argparse.ArgumentParser(description="Build a simulation slate from a date")
    parser.add_argument("date", help="Game date (YYYY-MM-DD)")
    parser.add_argument("--mode", choices=["backtest", "production"], default=None,
                        help="backtest = past (actual lineups), production = future (projected)")
    parser.add_argument("--output", "-o", default=None,
                        help="Output JSON path (default: slate_YYYY-MM-DD.json)")
    args = parser.parse_args()

    slate = build_slate(args.date, args.mode)

    if not slate:
        log.error("No games found — empty slate")
        sys.exit(1)

    out_path = args.output or f"slate_{args.date}.json"
    with open(out_path, "w") as f:
        json.dump(slate, f, indent=2)
    log.info(f"  Wrote {len(slate)} games to {out_path}")


if __name__ == "__main__":
    main()
