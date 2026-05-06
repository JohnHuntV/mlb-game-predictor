"""
Module for fetching projected lineups from reliable external sources.
"""

import logging
import requests
import json
import time
import re
from pathlib import Path
from bs4 import BeautifulSoup
import concurrent.futures

logger = logging.getLogger(__name__)

# Configuration
CACHE_DIR = Path(__file__).resolve().parent / "lineup_cache"
CACHE_TTL = 3 * 60 * 60  # 3 hours in seconds
MAX_ATTEMPTS = 3
RETRY_DELAY = 2  # seconds
TIMEOUT = 10  # seconds

# Headers to mimic browser requests
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36"
HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/json",
    "Accept-Language": "en-US,en;q=0.9",
}

# Team name mapping from abbreviation to MLB API team ID
TEAM_ABBR_TO_ID = {
    'ARI': 109, 'ATL': 144, 'BAL': 110, 'BOS': 111, 'CHC': 112,
    'CWS': 145, 'CIN': 113, 'CLE': 114, 'COL': 115, 'DET': 116,
    'HOU': 117, 'KC': 118, 'LAA': 108, 'LAD': 119, 'MIA': 146,
    'MIL': 158, 'MIN': 142, 'NYM': 121, 'NYY': 147, 'OAK': 133,
    'PHI': 143, 'PIT': 134, 'SD': 135, 'SEA': 136, 'SF': 137,
    'STL': 138, 'TB': 139, 'TEX': 140, 'TOR': 141, 'WSH': 120,
    # Alternative abbreviations
    'CHW': 145, 'KCR': 118, 'SDP': 135, 'SFG': 137, 'TBR': 139, 'WAS': 120
}

# Helper function for general API requests
def fetch_api_data_generic(url, params=None, timeout=10):
    """
    Generic function to fetch data from any API endpoint.
    
    Args:
        url: The API URL
        params: Optional query parameters
        timeout: Request timeout in seconds
        
    Returns:
        API response JSON or None if error
    """
    try:
        response = requests.get(url, params=params, timeout=timeout)
        
        if response.status_code == 200:
            return response.json()
        else:
            logger.warning(f"API request failed with status {response.status_code}: {url}")
            return None
    except Exception as e:
        logger.error(f"Error fetching API data from {url}: {e}")
        return None

# Import configuration values if available
try:
    from external_sources_config import SOURCE_URLS, SOURCE_WEIGHTS, ENABLED_SOURCES, CACHE_TTL as CONFIG_CACHE_TTL, FETCH_TIMEOUT as CONFIG_TIMEOUT
    # Source configurations from config file
    SOURCES = [
        {
            "name": "BaseballPress",
            "url": SOURCE_URLS.get("BaseballPress", "https://www.baseballpress.com/lineups"),
            "enabled": ENABLED_SOURCES.get("BaseballPress", True),
            "weight": SOURCE_WEIGHTS.get("BaseballPress", 1.0),
        },
        {
            "name": "RotoWire",
            "url": SOURCE_URLS.get("RotoWire", "https://www.rotowire.com/baseball/daily-lineups.php"),
            "enabled": ENABLED_SOURCES.get("RotoWire", True),
            "weight": SOURCE_WEIGHTS.get("RotoWire", 0.9),
        },
        {
            "name": "RotoBaller",
            "url": SOURCE_URLS.get("RotoBaller", "https://www.rotoballer.com/mlb-lineups"),
            "enabled": ENABLED_SOURCES.get("RotoBaller", True),
            "weight": SOURCE_WEIGHTS.get("RotoBaller", 0.8),
        }
    ]
    
    # Use config values if available
    if CONFIG_CACHE_TTL:
        CACHE_TTL = CONFIG_CACHE_TTL
    if CONFIG_TIMEOUT:
        TIMEOUT = CONFIG_TIMEOUT
        
except ImportError:
    # Default source configurations if config not available
    SOURCES = [
        {
            "name": "RotoWire",
            "url": "https://www.rotowire.com/baseball/daily-lineups.php",
            "enabled": True,
            "weight": 0.9,
        }
    ]

# Team name standardization mappings
TEAM_NAME_MAP = {
    # MLB API uses abbreviations, but external sources might use full names
    "Arizona Diamondbacks": "AZ",
    "Atlanta Braves": "ATL",
    "Baltimore Orioles": "BAL",
    "Boston Red Sox": "BOS",
    "Chicago Cubs": "CHC",
    "Chicago White Sox": "CWS",
    "Cincinnati Reds": "CIN",
    "Cleveland Guardians": "CLE",
    "Cleveland Indians": "CLE",  # For older references
    "Colorado Rockies": "COL",
    "Detroit Tigers": "DET",
    "Houston Astros": "HOU",
    "Kansas City Royals": "KC",
    "Los Angeles Angels": "LAA",
    "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA",
    "Milwaukee Brewers": "MIL",
    "Minnesota Twins": "MIN",
    "New York Mets": "NYM",
    "New York Yankees": "NYY",
    "Oakland Athletics": "OAK",
    "Sacramento Athletics": "ATH",
    "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates": "PIT",
    "San Diego Padres": "SD",
    "San Francisco Giants": "SF",
    "Seattle Mariners": "SEA",
    "St. Louis Cardinals": "STL",
    "Tampa Bay Rays": "TB",
    "Texas Rangers": "TEX",
    "Toronto Blue Jays": "TOR",
    "Washington Nationals": "WSH",
    
    # Alternative names/abbreviations that might be used
    "D-backs": "AZ",
    "Diamondbacks": "AZ",
    "Braves": "ATL",
    "Orioles": "BAL",
    "Red Sox": "BOS",
    "Cubs": "CHC",
    "White Sox": "CWS",
    "Reds": "CIN",
    "Guardians": "CLE",
    "Indians": "CLE",
    "Rockies": "COL",
    "Tigers": "DET",
    "Astros": "HOU",
    "Royals": "KC",
    "Angels": "LAA",
    "Dodgers": "LAD",
    "Marlins": "MIA",
    "Brewers": "MIL",
    "Twins": "MIN",
    "Mets": "NYM",
    "Yankees": "NYY",
    "Athletics": "ATH",
    "A's": "ATH",
    "Sacramento": "ATH",
    "Phillies": "PHI",
    "Pirates": "PIT",
    "Padres": "SD",
    "Giants": "SF",
    "Mariners": "SEA",
    "Cardinals": "STL",
    "Rays": "TB",
    "Rangers": "TEX",
    "Blue Jays": "TOR",
    "Nationals": "WSH",
    "Nats": "WSH",
}

class ExternalLineupSource:
    """Base class for external lineup sources."""
    
    def __init__(self, name, url, weight=1.0):
        """Initialize the lineup source."""
        self.name = name
        self.url = url
        self.weight = weight
    
    def fetch_lineups(self):
        """Fetch all available lineups."""
        lineups = {}
        
        for attempt in range(MAX_ATTEMPTS):
            try:
                logger.info(f"Fetching lineups from {self.name}")
                
                # Add more robust error handling
                session = requests.Session()
                session.headers.update(HEADERS)
                
                try:
                    response = session.get(
                        self.url, 
                        timeout=TIMEOUT,
                        allow_redirects=True
                    )
                    
                    # Check for connection issues
                    if response.status_code >= 400:
                        logger.warning(f"{self.name} returned status code {response.status_code}")
                        if attempt < MAX_ATTEMPTS - 1:
                            time.sleep(RETRY_DELAY * (attempt + 1))
                            continue
                        else:
                            return {}
                            
                    content = response.text
                    return self._parse_lineups(content)
                    
                except requests.ConnectionError as e:
                    logger.warning(f"Connection error for {self.name} (attempt {attempt+1}): {e}")
                except requests.Timeout as e:
                    logger.warning(f"Timeout error for {self.name} (attempt {attempt+1}): {e}")
                except requests.RequestException as e:
                    logger.warning(f"Request error for {self.name} (attempt {attempt+1}): {e}")
                    
                if attempt < MAX_ATTEMPTS - 1:
                    time.sleep(RETRY_DELAY * (attempt + 1))
                    
            except Exception as e:
                logger.warning(f"Error fetching lineups from {self.name} (attempt {attempt+1}): {e}")
                if attempt < MAX_ATTEMPTS - 1:
                    time.sleep(RETRY_DELAY * (attempt + 1))
        
        logger.error(f"Failed to fetch lineups from {self.name} after {MAX_ATTEMPTS} attempts")
        return {}
    
    def _parse_lineups(self, content):
        """Parse the content to extract lineups. Override in subclasses."""
        return {}

class BaseballPressSource(ExternalLineupSource):
    """Handle lineup fetching from BaseballPress."""
    
    def _parse_lineups(self, content):
        """Parse BaseballPress lineup page."""
        lineups = {}
        
        try:
            soup = BeautifulSoup(content, "html.parser")
            
            # Find all game containers
            game_containers = soup.select("div.game-card")
            
            for game in game_containers:
                away_team_element = game.select_one("div.team-away div.team-name")
                home_team_element = game.select_one("div.team-home div.team-name")
                
                if not away_team_element or not home_team_element:
                    continue
                
                away_team_name = away_team_element.text.strip()
                home_team_name = home_team_element.text.strip()
                
                away_team_abbr = self._standardize_team_name(away_team_name)
                home_team_abbr = self._standardize_team_name(home_team_name)
                
                if not away_team_abbr or not home_team_abbr:
                    continue
                
                # Extract away lineup
                away_lineup = self._extract_lineup(game, "away")
                if away_lineup and len(away_lineup) > 0:
                    lineup_data = {
                        "source": self.name,
                        "weight": self.weight,
                        "timestamp": time.time(),
                        "confirmed": self._check_if_confirmed(game, "away"),
                        "players": away_lineup
                    }
                    lineups[away_team_abbr] = lineup_data
                
                # Extract home lineup
                home_lineup = self._extract_lineup(game, "home")
                if home_lineup and len(home_lineup) > 0:
                    lineup_data = {
                        "source": self.name,
                        "weight": self.weight,
                        "timestamp": time.time(),
                        "confirmed": self._check_if_confirmed(game, "home"),
                        "players": home_lineup
                    }
                    lineups[home_team_abbr] = lineup_data
            
            return lineups
            
        except Exception as e:
            logger.error(f"Error parsing BaseballPress content: {e}")
            return {}
    
    def _extract_lineup(self, game, team_type):
        """Extract lineup players for a specific team."""
        try:
            lineup_container = game.select_one(f"div.team-{team_type} div.team-lineup")
            if not lineup_container:
                return []
            
            lineup = []
            player_elements = lineup_container.select("div.player")
            
            for player_element in player_elements:
                # Extract player name and position
                name_element = player_element.select_one("a")
                if not name_element:
                    continue
                
                player_name = name_element.text.strip()
                player_url = name_element["href"] if name_element.has_attr("href") else ""
                
                # Try to extract player ID from URL
                player_id = self._extract_player_id_from_url(player_url)
                
                position_element = player_element.select_one("div.player-pos")
                position = position_element.text.strip() if position_element else "UTIL"
                
                lineup.append({
                    "external_id": player_id,
                    "name": player_name,
                    "position": position
                })
            
            return lineup
            
        except Exception as e:
            logger.error(f"Error extracting lineup: {e}")
            return []
    
    def _extract_player_id_from_url(self, url):
        """Try to extract a player ID from a URL."""
        if not url:
            return None
        
        # Example pattern: /player/123456/player-name
        match = re.search(r"/player/(\d+)/", url)
        if match:
            return match.group(1)
        return None
    
    def _check_if_confirmed(self, game, team_type):
        """Check if lineup is confirmed or projected."""
        try:
            lineup_container = game.select_one(f"div.team-{team_type} div.team-lineup")
            if not lineup_container:
                return False
            
            # Look for indicators that the lineup is confirmed
            status_element = lineup_container.select_one("div.lineup-status")
            if status_element:
                status_text = status_element.text.lower()
                return "confirmed" in status_text or "official" in status_text
            
            return False
            
        except Exception:
            return False
    
    def _standardize_team_name(self, team_name):
        """Convert team name to standard abbreviation."""
        if not team_name:
            return None
        
        # Try direct lookup
        if team_name in TEAM_NAME_MAP:
            return TEAM_NAME_MAP[team_name]
        
        # Try to find partial matches
        for known_name, abbr in TEAM_NAME_MAP.items():
            if known_name.lower() in team_name.lower() or team_name.lower() in known_name.lower():
                return abbr
        
        logger.warning(f"Could not standardize team name: {team_name}")
        return None

class RotoWireSource(ExternalLineupSource):
    """Handle lineup fetching from RotoWire."""
    
    def _parse_lineups(self, content):
        """Parse RotoWire lineup page using more precise selectors."""
        lineups = {}
        
        try:
            soup = BeautifulSoup(content, "html.parser")
            team_lineups = {}
            team_confirmed = {}
            team_type = ''  # 'lineup__away' or 'lineup__home'
            
            # Process each player element
            for element in soup.select('.lineup__box ul li'):
                # Check if we're switching to a new team
                if team_type != element.parent.get('class')[-1]:
                    order_count = 1
                    team_type = element.parent.get('class')[-1]
                
                # Get team name
                team_element = element.find_previous('div', attrs={'class': team_type})
                if not team_element:
                    continue
                    
                team_name = team_element.next.strip()
                team_abbr = self._standardize_team_name(team_name)
                
                if not team_abbr:
                    continue
                
                # Initialize team data if not already done
                if team_abbr not in team_lineups:
                    team_lineups[team_abbr] = []
                    # Detect confirmed status from the team section text
                    section_text = team_element.get_text(separator=' ').lower()
                    team_confirmed[team_abbr] = 'confirmed' in section_text
                
                # Process player based on element class
                if element.get('class') and 'lineup__player' in element.get('class'):
                    # Skip pitchers, we only want batters
                    if 'lineup__player-highlight' in element.get('class'):
                        continue
                        
                    # Extract player name
                    name_element = element.select_one('a')
                    if not name_element:
                        continue
                    
                    player_name = name_element.get_text(strip=True)
                    
                    # Extract player position
                    position_element = element.select_one('div')
                    position = position_element.get_text(strip=True) if position_element else "UTIL"
                    
                    # Extract player batting hand
                    bats_element = element.select_one('span')
                    bats = bats_element.get_text(strip=True) if bats_element else ""
                    
                    # Extract player URL to get ID if possible
                    player_url = name_element["href"] if name_element.has_attr("href") else ""
                    player_id = self._extract_player_id_from_url(player_url)
                    
                    # Add player to lineup
                    team_lineups[team_abbr].append({
                        "external_id": player_id,
                        "name": player_name,
                        "position": position,
                        "bats": bats,
                        "batting_order": order_count
                    })
                    
                    order_count += 1
            
            # Create lineup data for each team
            for team_abbr, players in team_lineups.items():
                # Only include teams with at least 7 players (most of a lineup)
                if len(players) >= 7:
                    lineup_data = {
                        "source": self.name,
                        "weight": self.weight,
                        "timestamp": time.time(),
                        "confirmed": team_confirmed.get(team_abbr, False),
                        "players": players
                    }
                    lineups[team_abbr] = lineup_data
            
            return lineups
            
        except Exception as e:
            logger.error(f"Error parsing RotoWire content: {e}")
            return {}
    
    def _extract_player_id_from_url(self, url):
        """Try to extract a player ID from a URL."""
        if not url:
            return None
        
        # Example pattern: /players/12345/name
        match = re.search(r"/players/(\d+)/", url)
        if match:
            return match.group(1)
        return None
    
    def _check_if_game_confirmed(self, soup, team_abbr):
        """Check if lineup for a specific team is confirmed or projected."""
        try:
            # Find all game containers
            for game in soup.select("div.lineup"):
                # Check away team
                away_team_element = game.select_one("div.lineup__teams .lineup__away .lineup__team")
                if away_team_element and self._standardize_team_name(away_team_element.text.strip()) == team_abbr:
                    status_element = game.select_one("div.lineup__away .lineup__status")
                    if status_element:
                        status_text = status_element.text.lower()
                        return "confirmed" in status_text or "official" in status_text
                
                # Check home team
                home_team_element = game.select_one("div.lineup__teams .lineup__home .lineup__team")
                if home_team_element and self._standardize_team_name(home_team_element.text.strip()) == team_abbr:
                    status_element = game.select_one("div.lineup__home .lineup__status")
                    if status_element:
                        status_text = status_element.text.lower()
                        return "confirmed" in status_text or "official" in status_text
            
            return False
            
        except Exception:
            return False
    
    def _extract_player_id_from_url(self, url):
        """Try to extract a player ID from a URL."""
        if not url:
            return None
        
        # Example pattern: /players/12345/name
        match = re.search(r"/players/(\d+)/", url)
        if match:
            return match.group(1)
        return None
    
    def _check_if_confirmed(self, game, team_type):
        """Check if lineup is confirmed or projected."""
        try:
            status_element = game.select_one(f"div.lineup__{team_type} .lineup__status")
            if status_element:
                status_text = status_element.text.lower()
                return "confirmed" in status_text or "official" in status_text
            
            return False
            
        except Exception:
            return False
    
    def _standardize_team_name(self, team_name):
        """Convert team name to standard abbreviation."""
        return BaseballPressSource._standardize_team_name(self, team_name)

class DailyBaseballDataSource(ExternalLineupSource):
    """Handle lineup fetching from DailyBaseballData."""
    
    def _parse_lineups(self, content):
        """Parse DailyBaseballData lineup page."""
        lineups = {}
        
        try:
            soup = BeautifulSoup(content, "html.parser")
            
            # Find all game containers
            game_containers = soup.select("table.lineup")
            
            for game in game_containers:
                team_headers = game.select("th.teamheader")
                if len(team_headers) < 2:
                    continue
                
                away_team_name = team_headers[0].text.strip()
                home_team_name = team_headers[1].text.strip()
                
                away_team_abbr = self._standardize_team_name(away_team_name)
                home_team_abbr = self._standardize_team_name(home_team_name)
                
                if not away_team_abbr or not home_team_abbr:
                    continue
                
                # Extract lineups
                player_rows = game.select("tr.playerrow")
                away_lineup = []
                home_lineup = []
                
                for i, row in enumerate(player_rows):
                    cells = row.select("td")
                    if len(cells) < 4:  # Need at least away player, pos, home pos, home player
                        continue
                    
                    # Away player
                    away_player_name = cells[0].text.strip()
                    away_position = cells[1].text.strip()
                    if away_player_name:
                        away_lineup.append({
                            "external_id": None,  # This source may not have direct IDs
                            "name": away_player_name,
                            "position": away_position
                        })
                    
                    # Home player
                    home_player_name = cells[3].text.strip()
                    home_position = cells[2].text.strip()
                    if home_player_name:
                        home_lineup.append({
                            "external_id": None,  # This source may not have direct IDs
                            "name": home_player_name,
                            "position": home_position
                        })
                
                # Add lineups to result
                if away_lineup and len(away_lineup) > 0:
                    lineups[away_team_abbr] = {
                        "source": self.name,
                        "weight": self.weight,
                        "timestamp": time.time(),
                        "confirmed": False,  # This source typically doesn't specify
                        "players": away_lineup
                    }
                
                if home_lineup and len(home_lineup) > 0:
                    lineups[home_team_abbr] = {
                        "source": self.name,
                        "weight": self.weight,
                        "timestamp": time.time(),
                        "confirmed": False,  # This source typically doesn't specify
                        "players": home_lineup
                    }
            
            return lineups
            
        except Exception as e:
            logger.error(f"Error parsing DailyBaseballData content: {e}")
            return {}
    
    def _standardize_team_name(self, team_name):
        """Convert team name to standard abbreviation."""
        return BaseballPressSource._standardize_team_name(self, team_name)

def get_lineup_sources():
    """Create lineup sources based on configuration."""
    sources = []
      # Import RotoBallerSource if needed
    rotoballer_source_loaded = False
    try:
        from rotoballer_source import RotoBallerSource
        rotoballer_source_loaded = True
        logger.info("Successfully imported RotoBallerSource")
    except ImportError:
        logger.warning("RotoBallerSource module not found, will use default source")
    
    for source_config in SOURCES:
        if not source_config.get("enabled", True):
            continue
        
        name = source_config.get("name")
        url = source_config.get("url")
        weight = source_config.get("weight", 1.0)
        
        try:
            if name == "BaseballPress":
                sources.append(BaseballPressSource(name, url, weight))
            elif name == "RotoWire":
                sources.append(RotoWireSource(name, url, weight))
            elif name == "RotoBaller":
                # Use RotoBallerSource if we have it, otherwise fall back to BaseballPress parser
                if rotoballer_source_loaded:
                    sources.append(RotoBallerSource(name, url, weight))
                else:
                    logger.warning("Using BaseballPressSource for RotoBaller URL")
                    sources.append(BaseballPressSource(name, url, weight))
            elif name == "DailyBaseballData":
                sources.append(DailyBaseballDataSource(name, url, weight))
            else:
                logger.warning(f"Unknown source {name}, skipping")
        except Exception as e:
            logger.warning(f"Error creating source {name}: {e}")
    
    return sources

def fetch_external_lineups(parallel=True):
    """
    Fetch lineups from all configured external sources.
    
    Args:
        parallel: Whether to fetch from sources in parallel
        
    Returns:
        Dict mapping team abbreviations to their best available lineup
    """
    sources = get_lineup_sources()
    all_lineups = {}
    
    if parallel and len(sources) > 1:
        # Fetch in parallel to speed up the process
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(sources)) as executor:
            future_to_source = {executor.submit(source.fetch_lineups): source for source in sources}
            
            for future in concurrent.futures.as_completed(future_to_source):
                source = future_to_source[future]
                try:
                    source_lineups = future.result()
                    logger.info(f"Fetched {len(source_lineups)} lineups from {source.name}")
                    _merge_lineups(all_lineups, source_lineups)
                except Exception as e:
                    logger.error(f"Error fetching from {source.name}: {e}")
    else:
        # Fetch sequentially
        for source in sources:
            try:
                source_lineups = source.fetch_lineups()
                logger.info(f"Fetched {len(source_lineups)} lineups from {source.name}")
                _merge_lineups(all_lineups, source_lineups)
            except Exception as e:
                logger.error(f"Error fetching from {source.name}: {e}")
    
    return all_lineups

def _merge_lineups(all_lineups, new_lineups):
    """
    Merge newly fetched lineups into the consolidated collection.
    Priority order:
    1. Confirmed lineups (with source weight as tiebreaker)
    2. RotoWire projected lineups
    3. Other projected lineups (by source weight)
    """
    for team_abbr, lineup_data in new_lineups.items():
        # If we don't have this team yet, just add it
        if team_abbr not in all_lineups:
            all_lineups[team_abbr] = lineup_data
            continue
        
        existing = all_lineups[team_abbr]
        is_new_confirmed = lineup_data.get("confirmed", False)
        is_existing_confirmed = existing.get("confirmed", False)
        
        # Always prefer confirmed lineups over projected
        if is_new_confirmed and not is_existing_confirmed:
            all_lineups[team_abbr] = lineup_data
            continue
            
        # If both confirmed or both projected, check source priority
        if is_new_confirmed == is_existing_confirmed:
            new_source = lineup_data.get("source", "").lower()
            existing_source = existing.get("source", "").lower()
                  # Prioritize MLB API lineups, followed by RotoWire projections
            if new_source == "mlb":
                all_lineups[team_abbr] = lineup_data
                continue
            elif existing_source == "mlb":
                continue
                
            # For projected lineups, prefer RotoWire over other sources
            if not is_new_confirmed:
                if new_source == "rotowire" and existing_source != "rotowire":
                    all_lineups[team_abbr] = lineup_data
                    continue
                elif existing_source == "rotowire" and new_source != "rotowire":
                    continue
            
            # Otherwise go by weight and timestamp
            if (lineup_data.get("weight", 0) > existing.get("weight", 0) or
                lineup_data.get("timestamp", 0) > existing.get("timestamp", 0)):
                all_lineups[team_abbr] = lineup_data
                
def save_lineups_to_cache(lineups):
    """Save fetched lineups to cache."""
    if not CACHE_DIR.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        
    for team_abbr, lineup_data in lineups.items():
        try:
            cache_path = CACHE_DIR / f"{team_abbr.lower()}_external.json"
            with open(cache_path, 'w') as f:
                json.dump(lineup_data, f)
        except Exception as e:
            logger.warning(f"Error saving team {team_abbr} external lineup to cache: {e}")

def load_lineups_from_cache():
    """Load previously cached external lineups."""
    lineups = {}
    
    if not CACHE_DIR.exists():
        return lineups
        
    for file_path in CACHE_DIR.glob("*_external.json"):
        try:
            with open(file_path, 'r') as f:
                lineup_data = json.load(f)
                
            if lineup_data and isinstance(lineup_data, dict):
                team_abbr = file_path.stem.split('_')[0].upper()
                timestamp = lineup_data.get('timestamp', 0)
                
                # Skip expired cache entries
                if (time.time() - timestamp) > CACHE_TTL:
                    continue
                    
                lineups[team_abbr] = lineup_data
        except Exception as e:
            logger.warning(f"Error loading cached external lineup for {file_path}: {e}")
            
    return lineups

def get_external_lineup(team_abbr, use_cache=True, refresh_cache=False):
    """
    Get external lineup for a specific team.
    
    Args:
        team_abbr: The team abbreviation
        use_cache: Whether to use cached data if available
        refresh_cache: Whether to refresh the cache even if it's still valid
        
    Returns:
        Lineup data dict or None if not available
    """
    # Standardize team abbreviation
    team_abbr = team_abbr.upper()
    
    # Try to get from cache first if allowed
    if use_cache and not refresh_cache:
        cached_lineups = load_lineups_from_cache()
        if team_abbr in cached_lineups:
            logger.info(f"Using cached external lineup for {team_abbr}")
            return cached_lineups[team_abbr]
    
    # Fetch fresh lineups
    logger.info(f"Fetching fresh external lineup for {team_abbr}")
    all_lineups = fetch_external_lineups()
    
    # Save to cache for future use
    save_lineups_to_cache(all_lineups)
    
    # Return the requested team's lineup if available
    return all_lineups.get(team_abbr)

def convert_external_lineup_to_ids(external_lineup, mlb_api_client):
    """
    Convert external lineup with player names to MLB API player IDs.
    
    Args:
        external_lineup: The lineup data from external source
        mlb_api_client: The MLB API client to use for player lookups
        
    Returns:
        List of player IDs in batting order or empty list if not enough matches
    """
    if not external_lineup or not mlb_api_client:
        return []
    
    players = external_lineup.get("players", [])
    player_ids = []
    
    for player in players:
        player_name = player.get("name")
        
        if not player_name:
            continue
        
        # Try to find the player ID
        player_id = find_player_id_by_name(player_name, mlb_api_client)
        
        if player_id:
            player_ids.append(player_id)
    
    # If we have a complete lineup (or close enough), return it
    if len(player_ids) >= 7:  # Allow for partial lineups, but should have most of the order
        return player_ids
    
    return []

def find_player_id_by_name(player_name, mlb_api_client):
    """
    Find MLB player ID by name using multiple search strategies.
    
    Args:
        player_name: The player name to search for
        mlb_api_client: The MLB API client to use
        
    Returns:
        Player ID or None if not found
    """
    if not player_name or not mlb_api_client:
        return None
        
    # Helper function to fetch data from any API endpoint
    def fetch_api_data_generic(url, params=None, timeout=10):
        """Fetch data from any API endpoint."""
        try:
            response = requests.get(url, params=params, timeout=timeout)
            if response.status_code == 200:
                return response.json()
            else:
                logger.warning(f"API request failed with status {response.status_code}: {url}")
                return None
        except Exception as e:
            logger.error(f"Error fetching API data from {url}: {e}")
            return None
          # MLB team IDs lookup for fallback roster search
    TEAM_IDS = {
        'ARI': 109, 'ATL': 144, 'BAL': 110, 'BOS': 111, 'CHC': 112, 'CWS': 145, 
        'CIN': 113, 'CLE': 114, 'COL': 115, 'DET': 116, 'HOU': 117, 'KC': 118, 
        'LAA': 108, 'LAD': 119, 'MIA': 146, 'MIL': 158, 'MIN': 142, 'NYM': 121, 
        'NYY': 147, 'OAK': 133, 'PHI': 143, 'PIT': 134, 'SD': 135, 'SEA': 136, 
        'SF': 137, 'STL': 138, 'TB': 139, 'TEX': 140, 'TOR': 141, 'WSH': 120
    }
    
    # More human-friendly team name mappings for fallbacks
    TEAM_NAME_MAP = {
        'Angels': 'LAA', 'Diamondbacks': 'ARI', 'D-Backs': 'ARI', 'Arizona': 'ARI',
        'Braves': 'ATL', 'Atlanta': 'ATL', 'Orioles': 'BAL', 'Baltimore': 'BAL',
        'Red Sox': 'BOS', 'Boston': 'BOS', 'Cubs': 'CHC', 'Chicago Cubs': 'CHC',
        'White Sox': 'CWS', 'Chicago Sox': 'CWS', 'Chicago White Sox': 'CWS',
        'Reds': 'CIN', 'Cincinnati': 'CIN', 'Guardians': 'CLE', 'Cleveland': 'CLE',
        'Rockies': 'COL', 'Colorado': 'COL', 'Tigers': 'DET', 'Detroit': 'DET',
        'Astros': 'HOU', 'Houston': 'HOU', 'Royals': 'KC', 'Kansas City': 'KC',
        'Dodgers': 'LAD', 'Los Angeles': 'LAD', 'LA': 'LAD', 'Marlins': 'MIA',
        'Miami': 'MIA', 'Brewers': 'MIL', 'Milwaukee': 'MIL', 'Twins': 'MIN',
        'Minnesota': 'MIN', 'Mets': 'NYM', 'New York Mets': 'NYM', 'Yankees': 'NYY',
        'New York Yankees': 'NYY', 'Athletics': 'ATH', 'Oakland': 'OAK', 'Sacramento': 'ATH', 'A\'s': 'ATH',
        'Phillies': 'PHI', 'Philadelphia': 'PHI', 'Pirates': 'PIT', 'Pittsburgh': 'PIT',
        'Padres': 'SD', 'San Diego': 'SD', 'Mariners': 'SEA', 'Seattle': 'SEA',
        'Giants': 'SF', 'San Francisco': 'SF', 'Cardinals': 'STL', 'St. Louis': 'STL',
        'Rays': 'TB', 'Tampa Bay': 'TB', 'Rangers': 'TEX', 'Texas': 'TEX',
        'Blue Jays': 'TOR', 'Toronto': 'TOR', 'Nationals': 'WSH', 'Washington': 'WSH'
    }
    
    # List of major market teams to prioritize in searches
    MAJOR_MARKET_TEAMS = ['NYY', 'LAD', 'BOS', 'CHC', 'NYM', 'ATL', 'HOU', 'PHI', 'SF', 'STL']        
    try:
        # Clean up the name for searching
        clean_name = player_name.strip()
        original_name = clean_name  # Keep original for reference
        
        # Handle special cases like C. Bellinger -> Cody Bellinger
        if clean_name.startswith(tuple([f"{c}. " for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"])):
            # Try to use just the last name for better matches
            last_name = clean_name[3:] if len(clean_name) > 3 else clean_name
            logger.info(f"Converting '{clean_name}' to last name only: '{last_name}'")
            clean_name = last_name
        
        # Remove suffixes like "Jr.", "III", etc.
        clean_name = re.sub(r'\s+(?:Jr\.|Sr\.|I{1,3}|IV|V)\.?$', '', clean_name)
        
        logger.info(f"Searching for player: '{clean_name}'")
        
        # Extract team info from the name if it exists
        team_match = re.search(r'\(([A-Z]{2,3})\)', original_name)
        team_abbr = None
        name_without_team = original_name
        if team_match:
            team_abbr = team_match.group(1)
            name_without_team = re.sub(r'\s*\([A-Z]{2,3}\)', '', original_name).strip()
            clean_name_without_team = re.sub(r'\s*\([A-Z]{2,3}\)', '', clean_name).strip()
            # For team-specific searches, use the clean name without team notation
            if clean_name_without_team != clean_name:
                clean_name = clean_name_without_team
                logger.info(f"Extracted team {team_abbr}, searching for: '{clean_name}'")
        
        # SEARCH METHOD 1: Try using the MLB API search endpoint
        try:
            search_results = mlb_api_client.search_players(clean_name)
            
            if search_results and 'search_player_all' in search_results:
                players = search_results['search_player_all']['queryResults']
                
                if int(players.get('totalSize', 0)) > 0:
                    # If we have results, find the best match
                    if 'row' in players:
                        if isinstance(players['row'], list):
                            # Multiple matches, use the first active one
                            for player in players['row']:
                                if player.get('active_sw', 'N') == 'Y':
                                    logger.info(f"Found active player match: {player.get('name_display_first_last')} ({player.get('player_id')})")
                                    return player.get('player_id')
                            
                            # If no active players found, use the first one
                            logger.info(f"No active player found, using first result: {players['row'][0].get('name_display_first_last')} ({players['row'][0].get('player_id')})")
                            return players['row'][0].get('player_id')
                        else:
                            # Single match
                            logger.info(f"Single player match: {players['row'].get('name_display_first_last')} ({players['row'].get('player_id')})")
                            return players['row'].get('player_id')
            else:
                logger.debug(f"No direct API match for '{clean_name}'")
        except Exception as e:
            logger.warning(f"Error searching for player '{clean_name}' via API: {e}")
        
        # SEARCH METHOD 2: Check if team info is in the name and search team roster
        if team_abbr:
            logger.info(f"Trying roster lookup for '{name_without_team}' on team '{team_abbr}'")
            
            # Get the team ID from abbreviation using team map
            team_id = TEAM_ABBR_TO_ID.get(team_abbr.upper()) if 'TEAM_ABBR_TO_ID' in globals() else TEAM_IDS.get(team_abbr.upper())
            if team_id:
                # Try to get the team's roster
                roster_data = mlb_api_client.get_team_roster(team_id)
                
                if roster_data and 'roster' in roster_data:
                    last_name = name_without_team.split()[-1].lower()
                    for player in roster_data['roster']:
                        person = player.get('person', {})
                        full_name = person.get('fullName', '').lower()
                        
                        # Check if the last name is in the player's full name
                        if last_name in full_name:
                            player_id = person.get('id')
                            if player_id:
                                logger.info(f"Roster match found for {name_without_team}: {full_name} (ID: {player_id})")
                                return str(player_id)
          # SEARCH METHOD 3: Try to search team rosters if we can determine the team from context
        found_team_abbr = None
        
        # If we already found a team from the player name notation (e.g., "Judge (NYY)")
        if team_abbr:
            found_team_abbr = team_abbr
        else:
            # 1. Check for explicit team indicators in the player's position
            position_team_match = re.search(r'\(([A-Z]+)\)', player_name)
            if position_team_match:
                team_abbr = position_team_match.group(1)
                if team_abbr in TEAM_IDS:
                    found_team_abbr = team_abbr
            
            # 2. Try well-known team name mappings in the player name
            if not found_team_abbr:
                for team_name, abbr in TEAM_NAME_MAP.items():
                    if team_name in player_name:
                        found_team_abbr = abbr
                        logger.info(f"Found team context '{team_name}' in player name")
                        break
        
        if found_team_abbr and found_team_abbr in TEAM_IDS:
            logger.info(f"Attempting to find '{clean_name}' in {found_team_abbr} roster")
            try:
                team_id = TEAM_IDS.get(found_team_abbr)
                roster_data = mlb_api_client.get_team_roster(team_id)
                if roster_data and 'roster' in roster_data:
                    roster = roster_data['roster']
                    for player in roster:
                        player_info = player.get('person', {})
                        full_name = player_info.get('fullName', '')
                        
                        # Try multiple matching strategies
                        name_lower = clean_name.lower()
                        full_name_lower = full_name.lower()
                        last_name_lower = name_lower.split()[-1] if ' ' in name_lower else name_lower
                        roster_last_name = full_name_lower.split()[-1]
                        
                        # Match strategies in order of confidence
                        if (name_lower == full_name_lower or  # Exact full name match
                            (len(name_lower.split()) >= 2 and name_lower in full_name_lower) or  # Full name contained
                            last_name_lower == roster_last_name):  # Last name exact match
                            
                            player_id = player_info.get('id')
                            if player_id:
                                logger.info(f"Found roster match for '{clean_name}': {full_name} ({player_id}) on {found_team_abbr}")
                                return str(player_id)
            except Exception as e:
                logger.warning(f"Error searching roster for '{clean_name}': {e}")
        
        # SEARCH METHOD 4: Try major market teams for star players
        if len(clean_name.split()) >= 2:  # Only for full names to avoid false positives
            logger.info(f"Searching major market teams for star player: '{clean_name}'")
            # Only search a few teams for performance reasons
            for team_abbr in MAJOR_MARKET_TEAMS:
                try:
                    team_id = TEAM_IDS.get(team_abbr)
                    if not team_id:
                        continue
                        
                    roster_data = mlb_api_client.get_team_roster(team_id)
                    if roster_data and 'roster' in roster_data:
                        roster = roster_data['roster']
                        for player in roster:
                            player_info = player.get('person', {})
                            full_name = player_info.get('fullName', '')
                            
                            # For stars, prefer exact full name match
                            if clean_name.lower() == full_name.lower():
                                player_id = player_info.get('id')
                                if player_id:
                                    logger.info(f"Found star player match for '{clean_name}': {full_name} ({player_id}) on {team_abbr}")
                                    return str(player_id)
                except Exception:
                    continue  # Skip errors for this team and try the next
          # SEARCH METHOD 5: Try alternative MLB API endpoint as last resort
        try:
            # Try the alternative MLB lookup service
            url = "https://statsapi.mlb.com/api/v1/people/search"
            params = {"names": clean_name, "sportIds": 1, "active": "true"}
            result = fetch_api_data_generic(url, params)
            
            if result and 'people' in result and len(result['people']) > 0:
                player_id = result['people'][0].get('id')
                if player_id:
                    logger.info(f"Alternative API match found for {clean_name}: {result['people'][0].get('fullName')} (ID: {player_id})")
                    return str(player_id)
        except Exception as alt_err:
            logger.warning(f"Alternative API lookup failed for '{player_name}': {alt_err}")
        
        # SEARCH METHOD 6: Last desperate attempt - try with just the last name
        if ' ' in clean_name and not clean_name.startswith(tuple([f"{c}. " for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"])):
            last_name = clean_name.split()[-1]
            logger.info(f"Trying last resort search with only last name: '{last_name}'")
            
            try:
                # Try search endpoint with just the last name
                last_resort_results = mlb_api_client.search_players(last_name)
                if last_resort_results and 'search_player_all' in last_resort_results:
                    players = last_resort_results['search_player_all']['queryResults']
                    if int(players.get('totalSize', 0)) > 0 and 'row' in players:
                        if isinstance(players['row'], list) and len(players['row']) > 0:
                            # Try to find close matches first
                            for player in players['row']:
                                # Check if first letter of first name matches
                                api_name = player.get('name_display_first_last', '')
                                if (clean_name[0].lower() == api_name[0].lower() and 
                                    player.get('active_sw', 'N') == 'Y'):
                                    player_id = player.get('player_id')
                                    logger.info(f"Last resort match: {api_name} ({player_id})")
                                    return player_id
                            
                            # If no matches by first initial, use first active player
                            for player in players['row']:
                                if player.get('active_sw', 'N') == 'Y':
                                    player_id = player.get('player_id')
                                    logger.info(f"Last resort active match: {player.get('name_display_first_last')} ({player_id})")
                                    return player_id
                            
                            # If all else fails, return the first result
                            player_id = players['row'][0].get('player_id')
                            logger.info(f"Last resort fallback: {players['row'][0].get('name_display_first_last')} ({player_id})")
                            return player_id
                        
                        elif not isinstance(players['row'], list):
                            # Single result
                            player_id = players['row'].get('player_id')
                            logger.info(f"Last resort single match: {players['row'].get('name_display_first_last')} ({player_id})")
                            return player_id
            except Exception as e:
                logger.warning(f"Last resort search failed: {e}")
    
    except Exception as e:
        logger.warning(f"Error finding player ID for '{player_name}': {e}")
    
    logger.warning(f"Could not find player ID for '{player_name}' after trying all methods")
    return None
