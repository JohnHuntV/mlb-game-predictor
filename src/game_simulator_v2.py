"""
Game Simulator v2 — Clean 9-inning game simulation using the three-stage pipeline.

Enhanced with:
  - Intelligent baserunning (context-aware, speed/aggressiveness-adjusted)
  - Pitching management (fatigue-based substitution, bullpen strategy)

Uses the proven pitch-by-pitch pattern from test_at_bat_harness.py:
  Stage 1a → pitch characteristics
  Stage 1b → plate discipline (swing/take)
  Stage 2  → batted ball physics
  Stage 3  → final outcome via pure dynamic fielding
"""

import json
import math
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import logging

from comprehensive_generative_pipeline import (
    ComprehensiveGenerativeStatcastPipeline,
    GameContext,
)
from intelligent_baserunning import IntelligentBaseRunner, BaseRunningContext
from intelligent_manager import IntelligentManager, LeverageSituation, RelieverInfo

logger = logging.getLogger(__name__)

# ─── Event Code Mappings ────────────────────────────────────────────────────

# Outcome string → IntelligentBaseRunner event code
BASERUNNING_EVENT_MAP = {
    'single': 0, 'double': 1, 'triple': 2, 'home_run': 3,
    'walk': 4, 'hbp': 4, 'strikeout': 5, 'field_out': 6,
}

# Outcome string → MLB event code for IntelligentManager performance scoring
MANAGER_EVENT_MAP = {
    'home_run': 20, 'triple': 21, 'double': 22, 'single': 23,
    'walk': 14, 'hbp': 14, 'strikeout': 15, 'field_out': 6,
}


# ─── Data Classes ────────────────────────────────────────────────────────────

@dataclass
class Runner:
    player_id: int
    base: int  # 1, 2, or 3

@dataclass
class BaseState:
    """Tracks runners on base."""
    first: Optional[int] = None
    second: Optional[int] = None
    third: Optional[int] = None

    def as_list(self) -> List[Runner]:
        runners = []
        if self.first is not None:
            runners.append(Runner(self.first, 1))
        if self.second is not None:
            runners.append(Runner(self.second, 2))
        if self.third is not None:
            runners.append(Runner(self.third, 3))
        return runners

    def count(self) -> int:
        return sum(1 for b in [self.first, self.second, self.third] if b is not None)

    def clear(self):
        self.first = self.second = self.third = None

    def as_bool_list(self) -> List[bool]:
        """Return [R1_on, R2_on, R3_on] for IntelligentBaseRunner."""
        return [self.first is not None, self.second is not None, self.third is not None]

    def as_id_list(self) -> List[Optional[int]]:
        """Return [R1_id, R2_id, R3_id] for IntelligentBaseRunner."""
        return [self.first, self.second, self.third]

    def __repr__(self):
        parts = []
        if self.first is not None:
            parts.append("1B")
        if self.second is not None:
            parts.append("2B")
        if self.third is not None:
            parts.append("3B")
        return ",".join(parts) if parts else "empty"


@dataclass
class PitcherState:
    """Track a pitcher's workload within a game."""
    pitcher_id: int
    pitch_count: int = 0
    is_starter: bool = True
    batters_faced: int = 0
    recent_outcomes: List[Dict] = field(default_factory=list)
    # Game-level performance tracking for dominance detection
    hits_allowed: int = 0
    runs_allowed: int = 0
    walks_allowed: int = 0
    strikeouts: int = 0
    outs_recorded: int = 0

    def record_outcome(self, outcome: str, pitches: int, runs: int = 0):
        """Record a PA result for fatigue/performance tracking."""
        self.pitch_count += pitches
        self.batters_faced += 1
        event_code = MANAGER_EVENT_MAP.get(outcome, 6)
        self.recent_outcomes.append({'event_code': event_code, 'outcome': outcome})
        if len(self.recent_outcomes) > 8:
            self.recent_outcomes = self.recent_outcomes[-8:]
        # Accumulate game-level stats
        if outcome in ('single', 'double', 'triple', 'home_run'):
            self.hits_allowed += 1
        if outcome in ('walk', 'hbp'):
            self.walks_allowed += 1
        if outcome == 'strikeout':
            self.strikeouts += 1
            self.outs_recorded += 1
        elif outcome == 'field_out':
            self.outs_recorded += 1
        self.runs_allowed += runs

    def as_dict(self, tto: int = 1) -> Dict:
        """Format for IntelligentManager.should_substitute_pitcher()."""
        return {
            'current_pitch_count': self.pitch_count,
            'is_starter': self.is_starter,
            'batters_faced': self.batters_faced,
            'pitcher_id': self.pitcher_id,
            'tto': tto,
            'hits_allowed': self.hits_allowed,
            'runs_allowed': self.runs_allowed,
            'walks_allowed': self.walks_allowed,
            'strikeouts': self.strikeouts,
            'outs_recorded': self.outs_recorded,
        }


@dataclass
class TeamState:
    """Track a team's pitching and batting state across a game."""
    lineup: List[int] = field(default_factory=list)
    lineup_idx: int = 0
    active_pitcher: Optional[PitcherState] = None
    bullpen: List[int] = field(default_factory=list)
    bullpen_idx: int = 0
    pitchers_used: List[Tuple[int, int]] = field(default_factory=list)  # (id, pitches)
    reliever_roster: List[RelieverInfo] = field(default_factory=list)  # role-based roster

    @property
    def tto(self) -> int:
        """Times through the order."""
        return 1 + (self.lineup_idx // max(len(self.lineup), 1))

    def next_batter(self) -> int:
        batter = self.lineup[self.lineup_idx % len(self.lineup)]
        self.lineup_idx += 1
        return batter

    def switch_pitcher(self, new_id: int = None) -> Optional[int]:
        """Pull current pitcher, bring in specified or next reliever."""
        if self.active_pitcher:
            self.pitchers_used.append(
                (self.active_pitcher.pitcher_id, self.active_pitcher.pitch_count)
            )
        if new_id is not None:
            self.active_pitcher = PitcherState(pitcher_id=new_id, is_starter=False)
            return new_id
        # Fallback: FIFO from bullpen list
        if self.bullpen_idx < len(self.bullpen):
            new_id = self.bullpen[self.bullpen_idx]
            self.bullpen_idx += 1
            self.active_pitcher = PitcherState(pitcher_id=new_id, is_starter=False)
            return new_id
        return None  # bullpen exhausted

    @property
    def has_relievers(self) -> bool:
        """True if any reliever is still available."""
        if self.reliever_roster:
            return any(r.available for r in self.reliever_roster)
        return self.bullpen_idx < len(self.bullpen)

    def finalize(self):
        """Record the last active pitcher's stats at end of game."""
        if self.active_pitcher:
            self.pitchers_used.append(
                (self.active_pitcher.pitcher_id, self.active_pitcher.pitch_count)
            )


@dataclass
class BatterLine:
    """Individual batter stats for one game."""
    player_id: int = 0
    ab: int = 0
    r: int = 0
    h: int = 0
    doubles: int = 0
    triples: int = 0
    hr: int = 0
    rbi: int = 0
    bb: int = 0
    k: int = 0
    hbp: int = 0
    pa: int = 0

    @property
    def avg(self) -> str:
        return f"{self.h / self.ab:.3f}" if self.ab > 0 else ".---"

    @property
    def obp(self) -> str:
        denom = self.ab + self.bb + self.hbp
        return f"{(self.h + self.bb + self.hbp) / denom:.3f}" if denom > 0 else ".---"

    @property
    def slg(self) -> str:
        if self.ab == 0:
            return ".---"
        tb = (self.h - self.doubles - self.triples - self.hr) + 2 * self.doubles + 3 * self.triples + 4 * self.hr
        return f"{tb / self.ab:.3f}"


@dataclass
class PitcherGameLine:
    """Individual pitcher stats for one game."""
    player_id: int = 0
    is_starter: bool = True
    outs_recorded: int = 0
    hits: int = 0
    runs: int = 0
    bb: int = 0
    k: int = 0
    hr: int = 0
    pitches: int = 0
    batters_faced: int = 0

    @property
    def ip_str(self) -> str:
        full = self.outs_recorded // 3
        frac = self.outs_recorded % 3
        return f"{full}.{frac}"


@dataclass
class HalfInningResult:
    runs: int = 0
    hits: int = 0
    errors: int = 0
    left_on_base: int = 0
    at_bats: int = 0
    pitches: int = 0
    events: List[str] = field(default_factory=list)
    pitching_changes: List[Dict] = field(default_factory=list)


@dataclass
class GameResult:
    away_runs: List[int] = field(default_factory=list)  # runs per inning
    home_runs: List[int] = field(default_factory=list)
    away_total: int = 0
    home_total: int = 0
    away_hits: int = 0
    home_hits: int = 0
    total_pitches: int = 0
    total_at_bats: int = 0
    pa_outcomes: Dict[str, int] = field(default_factory=dict)
    bip_outcomes: Dict[str, int] = field(default_factory=dict)
    pitching_changes: List[Dict] = field(default_factory=list)
    away_pitchers: List[Tuple[int, int]] = field(default_factory=list)  # [(id, pitches), ...]
    home_pitchers: List[Tuple[int, int]] = field(default_factory=list)
    away_batting: Dict[int, BatterLine] = field(default_factory=dict)
    home_batting: Dict[int, BatterLine] = field(default_factory=dict)
    away_pitching: Dict[int, PitcherGameLine] = field(default_factory=dict)
    home_pitching: Dict[int, PitcherGameLine] = field(default_factory=dict)
    pitcher_offsets: Dict[str, float] = field(default_factory=dict)  # pid_str → sampled offset


# ─── Intelligent Runner Advancement ─────────────────────────────────────────

def advance_runners(
    bases: BaseState,
    batter_id: int,
    outcome: str,
    outs: int,
    inning: int,
    player_cache: Dict,
    baserunner: IntelligentBaseRunner,
    pitcher_id: int = 0,
) -> Tuple[int, int, List[int]]:
    """
    Context-aware runner advancement via IntelligentBaseRunner.

    Returns: (runs_scored, extra_outs, scored_ids)
        extra_outs > 0 signals a double play was turned.
        scored_ids: list of player IDs who crossed home plate.
    """
    event_code = BASERUNNING_EVENT_MAP.get(outcome, 6)

    # Check for GIDP on field outs: ~24.1% with runner on 1B and < 2 outs
    # (Statcast 2024-2025 verified rate)
    is_dp = False
    if outcome == 'field_out' and bases.first is not None and outs < 2:
        # Base rate 24.1%, adjusted by runner speed
        gidp_rate = 0.241
        # Slow runners get DP'd more, fast runners less
        r1_speed = _runner_speed(bases.first, player_cache)
        if r1_speed > 1.3:
            gidp_rate *= 0.75  # fast runner avoids some DPs
        elif r1_speed < 0.85:
            gidp_rate *= 1.15  # slow runner more likely DP'd
        if np.random.random() < gidp_rate:
            event_code = 7  # double play
            is_dp = True

    context = BaseRunningContext(
        outs=outs,
        inning=inning,
        bases=bases.as_bool_list(),
        batter_id=batter_id,
        pitcher_id=pitcher_id,
        event_code=event_code,
        game_state={'baserunners': bases.as_id_list()},
    )

    runner_dest, runs_scored = baserunner.get_intelligent_base_advancement(
        context, player_cache
    )

    # Engine counts only R1/R2/R3 scoring — add batter if they scored (HR)
    if runner_dest[0] == 4:
        runs_scored += 1

    # Map destinations back to BaseState
    old_first, old_second, old_third = bases.first, bases.second, bases.third
    bases.clear()

    all_placed = [(batter_id, runner_dest[0])]
    if old_first is not None:
        all_placed.append((old_first, runner_dest[1]))
    if old_second is not None:
        all_placed.append((old_second, runner_dest[2]))
    if old_third is not None:
        all_placed.append((old_third, runner_dest[3]))

    scored_ids = []
    for pid, dest in all_placed:
        if dest == 1:
            bases.first = pid
        elif dest == 2:
            bases.second = pid
        elif dest == 3:
            bases.third = pid
        elif dest == 4:
            scored_ids.append(pid)
        # dest == -1 → out

    extra_outs = 1 if is_dp else 0
    return runs_scored, extra_outs, scored_ids


# ─── PA Simulation ───────────────────────────────────────────────────────────

def simulate_pa(pipeline, batter_id: int, pitcher_id: int,
                profiles: dict, inning: int, inning_topbot: str,
                outs: int, game_pitch_count: int, tto: int,
                at_bat_in_inning: int) -> Tuple[str, int, Optional[float], Optional[float]]:
    """
    Simulate one plate appearance.

    Returns: (outcome, pitch_count, exit_velocity, launch_angle)
      outcome: 'strikeout', 'walk', 'hbp', 'single', 'double', 'triple',
               'home_run', 'field_out'
    """
    balls = 0
    strikes = 0

    for pitch_num in range(1, 21):  # safety limit
        ctx = GameContext(
            batter_id=batter_id,
            pitcher_id=pitcher_id,
            balls=balls,
            strikes=strikes,
            inning=inning,
            outs_when_up=outs,
            pitch_count_in_at_bat=pitch_num - 1,
            inning_topbot=inning_topbot,
        )
        ctx.game_pitch_count = game_pitch_count + pitch_num
        ctx.times_through_order = tto

        pp = pipeline.predict_pitch_characteristics(ctx, profiles)
        dp = pipeline.predict_plate_discipline(ctx, profiles, pp)
        desc = dp.description

        if desc == 'ball':
            balls += 1
            if balls >= 4:
                return 'walk', pitch_num, None, None

        elif desc == 'called_strike':
            strikes += 1
            if strikes >= 3:
                return 'strikeout', pitch_num, None, None

        elif desc in ('swinging_strike', 'swinging_strike_blocked'):
            strikes += 1
            if strikes >= 3:
                return 'strikeout', pitch_num, None, None

        elif desc == 'foul':
            if strikes < 2:
                strikes += 1

        elif desc == 'foul_tip':
            if strikes == 2:
                return 'strikeout', pitch_num, None, None
            strikes += 1

        elif desc == 'hit_by_pitch':
            return 'hbp', pitch_num, None, None

        elif desc == 'hit_into_play':
            ev = la = None
            outcome = 'field_out'  # fallback
            physics = pipeline.predict_batted_ball_physics(ctx, profiles, pp)
            if physics:
                ev = physics.launch_speed
                la = physics.launch_angle
                try:
                    final = pipeline.predict_final_outcome(ctx, physics, profiles)
                    if final and final.events:
                        outcome = final.events
                except Exception:
                    pass
            return outcome, pitch_num, ev, la

        else:
            # Unknown — treat as ball
            balls += 1
            if balls >= 4:
                return 'walk', pitch_num, None, None

    return 'field_out', 20, None, None  # safety


# ─── Pre-PA Events (SB, WP, IBB) ────────────────────────────────────────────

def _maybe_stolen_base(bases: BaseState, outs: int, inning: int,
                       score_diff: int, player_cache: Dict) -> int:
    """Attempt a stolen base before the PA. Returns runs scored (0 or 1).
    Returns -1 if caught stealing (extra out).
    MLB 2024: ~14% of runners on 1B attempt SB, ~79% success rate.
    """
    runs = 0
    if outs >= 2:
        return 0

    # Runner on 2nd, 3rd empty → steal 3rd (~4% attempt, 72% success)
    if bases.second is not None and bases.third is None:
        speed = _runner_speed(bases.second, player_cache)
        attempt_rate = 0.03 * speed  # fast runners ~5.4%, slow ~1.8%
        if np.random.random() < attempt_rate:
            if np.random.random() < 0.72:
                bases.third = bases.second
                bases.second = None
            else:
                bases.second = None  # caught stealing
                return -1  # signal: extra out

    # Runner on 1st, 2nd empty → steal 2nd (~14% attempt, 79% success)
    if bases.first is not None and bases.second is None:
        speed = _runner_speed(bases.first, player_cache)
        attempt_rate = 0.10 * speed  # fast ~18%, avg ~10%, slow ~6%
        if np.random.random() < attempt_rate:
            if np.random.random() < 0.79:
                bases.second = bases.first
                bases.first = None
            else:
                bases.first = None
                return -1  # caught stealing

    return runs


def _runner_speed(pid: int, player_cache: Dict) -> float:
    """Get speed multiplier for a runner: 0.6 (slow) to 1.8 (elite)."""
    prof = player_cache.get(pid, {})
    # Check sprint speed from swing_metrics or baserunning data
    sm = prof.get('swing_metrics', {})
    sprint = sm.get('sprint_speed', 0)
    if sprint > 0:
        return max(0.6, min(1.8, sprint / 27.0))  # 27 ft/s = 1.0
    # Fallback: check SB data in traditional_stats or season_stats
    ts = prof.get('traditional_stats', {})
    sb = ts.get('SB', ts.get('sb', 0))
    if sb > 15:
        return 1.5
    elif sb > 5:
        return 1.1
    return 0.8


def _maybe_wild_pitch(bases: BaseState, outs: int) -> int:
    """Wild pitch / passed ball: ~0.4% per PA when runners on base.
    (MLB 2024: ~4,000 WP+PB in ~185,000 PA w/ runners = 2.2% of PAs w/ runners,
     but only ~35% of PAs have runners, so per-PA-with-runners rate ~0.4%.)
    Returns runs scored."""
    if bases.count() == 0:
        return 0
    if np.random.random() > 0.004:
        return 0
    # Advance all runners one base
    runs = 0
    if bases.third is not None:
        runs += 1
        bases.third = None
    if bases.second is not None:
        bases.third = bases.second
        bases.second = None
    if bases.first is not None:
        bases.second = bases.first
        bases.first = None
    return runs


def _should_intentional_walk(batter_id: int, bases: BaseState, outs: int,
                              inning: int, score_diff: int,
                              batter_profiles: Dict,
                              on_deck_id: int = None) -> bool:
    """Decide whether to intentionally walk the batter.

    Conditions (all real-baseball logic):
    1. First base must be open (no runner on 1B)
    2. Strong batter (top ~15% by wOBA) in high-leverage spot
    3. Situation: runner on 2nd or 3rd with <2 outs, or late/close game
    4. On-deck hitter should be weaker — don't walk into a better matchup
    """
    if bases.first is not None:
        return False  # 1B occupied
    if outs >= 2:
        return False  # 2 outs, no point loading bases

    # Check batter quality
    prof = batter_profiles.get(str(batter_id), {})
    ss = prof.get('season_stats', {})
    woba = ss.get('wOBA', ss.get('woba', 0.320))
    if woba < 0.370:
        return False  # not an elite enough bat to warrant IBB

    # Check on-deck hitter — only walk if next batter is meaningfully worse
    if on_deck_id is not None:
        od_prof = batter_profiles.get(str(on_deck_id), {})
        od_ss = od_prof.get('season_stats', {})
        od_woba = od_ss.get('wOBA', od_ss.get('woba', 0.320))
        # Only walk if current batter is at least 30 points better than on-deck
        if od_woba >= woba - 0.030:
            return False  # on-deck is too good, don't put runner on for him

    # Scoring position + late game
    if (bases.second is not None or bases.third is not None) and inning >= 7:
        return np.random.random() < 0.25  # ~25% of the time
    # Runner on 3rd, <2 outs (set up double play / force at home)
    if bases.third is not None and bases.second is None:
        return np.random.random() < 0.15
    return False


# ─── Half-Inning Simulation ─────────────────────────────────────────────────

def simulate_half_inning(
    pipeline,
    batting_team: TeamState,
    pitching_team: TeamState,
    profiles: dict,
    player_cache: Dict,
    inning: int,
    inning_topbot: str,
    score_diff: int,
    manager: IntelligentManager,
    baserunner: IntelligentBaseRunner,
    ghost_runner_id: Optional[int] = None,
) -> HalfInningResult:
    """
    Simulate one half-inning with intelligent baserunning and pitcher management.

    Args:
        score_diff: From the pitching team's perspective (positive = leading).
    """
    result = HalfInningResult()
    bases = BaseState()
    outs = 0
    ab_in_inning = 0
    bat_stats: Dict[int, BatterLine] = {}
    pitch_stats: Dict[int, PitcherGameLine] = {}

    # Ghost runner (MLB extra innings rule since 2020)
    if ghost_runner_id is not None:
        bases.second = ghost_runner_id

    # Pitcher profile lookup helper
    pitcher_profiles = profiles.get('pitchers', {})
    batter_profiles = profiles.get('batters', {})

    while outs < 3:
        pitcher_state = pitching_team.active_pitcher

        # ── Pitcher substitution check ──
        if pitcher_state.batters_faced > 0:
            can_check = pitcher_state.is_starter or pitcher_state.batters_faced >= 3
            if can_check:
                should_sub, reason, _ = manager.should_substitute_pitcher(
                    pitcher_state.as_dict(tto=batting_team.tto),
                    pitcher_state.recent_outcomes,
                    inning, score_diff, outs, bases.count(),
                )
            else:
                should_sub = False
            if should_sub and pitching_team.has_relievers:
                old_id = pitcher_state.pitcher_id
                # Intelligent reliever selection: use platoon + leverage
                new_id = None
                next_batter_id = batting_team.lineup[batting_team.lineup_idx % len(batting_team.lineup)]
                batter_hand = batter_profiles.get(str(next_batter_id), {}).get('bats', 'R')
                leverage = manager.calculate_game_leverage(inning, score_diff, outs, bases.count())
                outs_remaining = (9 - inning) * 6 + (3 - outs)  # rough remaining
                if pitching_team.reliever_roster:
                    pick = manager.select_reliever(
                        pitching_team.reliever_roster, leverage,
                        batter_hand, inning, outs_remaining,
                    )
                    if pick:
                        manager.mark_used(pick)
                        new_id = pitching_team.switch_pitcher(pick.player_id)
                if new_id is None:
                    new_id = pitching_team.switch_pitcher()
                if new_id is not None:
                    result.pitching_changes.append({
                        'inning': inning, 'half': inning_topbot,
                        'old': old_id, 'new': new_id, 'reason': reason,
                    })

        pitcher_id = pitching_team.active_pitcher.pitcher_id
        batter_id = batting_team.next_batter()
        ab_in_inning += 1

        # ── Stolen base attempt (before PA) ──
        sb_runs = _maybe_stolen_base(bases, outs, inning, score_diff, player_cache)
        if sb_runs == -1:
            outs += 1  # caught stealing
            if outs >= 3:
                break
        elif sb_runs > 0:
            result.runs += sb_runs

        # ── Wild pitch / passed ball (per-PA chance) ──
        wp_runs = _maybe_wild_pitch(bases, outs)
        if wp_runs > 0:
            result.runs += wp_runs

        # ── Intentional walk check ──
        on_deck_id = batting_team.lineup[batting_team.lineup_idx % len(batting_team.lineup)]
        if _should_intentional_walk(batter_id, bases, outs, inning, score_diff,
                                     batter_profiles, on_deck_id=on_deck_id):
            outcome, n_pitches = 'walk', 4
            ev, la = None, None
        else:
            outcome, n_pitches, ev, la = simulate_pa(
                pipeline, batter_id, pitcher_id, profiles,
                inning=inning, inning_topbot=inning_topbot,
                outs=outs,
                game_pitch_count=pitching_team.active_pitcher.pitch_count,
                tto=batting_team.tto, at_bat_in_inning=ab_in_inning,
            )

        result.pitches += n_pitches
        result.at_bats += 1
        result.events.append(outcome)

        # ── Resolve outcome ──────────────────────────────────────────
        runs_scored = 0
        outs_before = outs
        if outcome == 'strikeout':
            outs += 1

        elif outcome in ('walk', 'hbp'):
            runs_scored, _, scored_ids = advance_runners(
                bases, batter_id, outcome, outs, inning,
                player_cache, baserunner, pitcher_id=pitcher_id,
            )
            result.runs += runs_scored
            for sid in scored_ids:
                if sid not in bat_stats:
                    bat_stats[sid] = BatterLine(player_id=sid)
                bat_stats[sid].r += 1

        elif outcome in ('single', 'double', 'triple', 'home_run'):
            result.hits += 1
            runs_scored, _, scored_ids = advance_runners(
                bases, batter_id, outcome, outs, inning,
                player_cache, baserunner, pitcher_id=pitcher_id,
            )
            result.runs += runs_scored
            for sid in scored_ids:
                if sid not in bat_stats:
                    bat_stats[sid] = BatterLine(player_id=sid)
                bat_stats[sid].r += 1

        elif outcome == 'field_out':
            # ~0.58% of field outs are actually reached on error
            if np.random.random() < 0.0058:
                # Error: batter reaches first, runners advance
                outcome = 'single'  # treat as single for advancement
                result.errors += 1
                result.hits -= 0  # errors are not hits
                runs_scored, _, scored_ids = advance_runners(
                    bases, batter_id, outcome, outs, inning,
                    player_cache, baserunner, pitcher_id=pitcher_id,
                )
                result.runs += runs_scored
                outcome = 'field_out'  # restore for stat recording
                for sid in scored_ids:
                    if sid not in bat_stats:
                        bat_stats[sid] = BatterLine(player_id=sid)
                    bat_stats[sid].r += 1
            else:
                runs_scored, extra_outs, scored_ids = advance_runners(
                    bases, batter_id, outcome, outs, inning,
                    player_cache, baserunner, pitcher_id=pitcher_id,
                )
                result.runs += runs_scored
                outs += 1 + extra_outs
                for sid in scored_ids:
                    if sid not in bat_stats:
                        bat_stats[sid] = BatterLine(player_id=sid)
                    bat_stats[sid].r += 1

        else:
            # Catch-all for unexpected outcomes
            outs += 1

        outs_delta = outs - outs_before

        # Track outcome on pitcher state (after runs resolved)
        pitching_team.active_pitcher.record_outcome(outcome, n_pitches, runs_scored)

        # ── Per-player stat recording ────────────────────────────────
        _record_batter_stats(bat_stats, batter_id, outcome, runs_scored)
        _record_pitcher_stats(pitch_stats, pitcher_id, outcome, runs_scored,
                              n_pitches, pitching_team.active_pitcher.is_starter,
                              outs_delta)

        if outs >= 3:
            break

        # Safety: prevent infinite half-innings
        if ab_in_inning > 20:
            logger.warning("Safety: capping half-inning at 20 ABs")
            break

    result.left_on_base = bases.count()
    result._bat_stats = bat_stats    # type: ignore[attr-defined]
    result._pitch_stats = pitch_stats  # type: ignore[attr-defined]
    return result


def _record_batter_stats(stats: Dict[int, BatterLine], batter_id: int,
                         outcome: str, runs_scored: int):
    """Accumulate per-batter stats."""
    if batter_id not in stats:
        stats[batter_id] = BatterLine(player_id=batter_id)
    bl = stats[batter_id]
    bl.pa += 1
    if outcome == 'strikeout':
        bl.ab += 1; bl.k += 1
    elif outcome == 'walk':
        bl.bb += 1; bl.rbi += runs_scored
    elif outcome == 'hbp':
        bl.hbp += 1; bl.rbi += runs_scored
    elif outcome == 'field_out':
        bl.ab += 1
    elif outcome == 'single':
        bl.ab += 1; bl.h += 1; bl.rbi += runs_scored
    elif outcome == 'double':
        bl.ab += 1; bl.h += 1; bl.doubles += 1; bl.rbi += runs_scored
    elif outcome == 'triple':
        bl.ab += 1; bl.h += 1; bl.triples += 1; bl.rbi += runs_scored
    elif outcome == 'home_run':
        bl.ab += 1; bl.h += 1; bl.hr += 1; bl.rbi += runs_scored
    else:
        bl.ab += 1


def _record_pitcher_stats(stats: Dict[int, PitcherGameLine], pitcher_id: int,
                          outcome: str, runs_scored: int, n_pitches: int,
                          is_starter: bool, outs_delta: int):
    """Accumulate per-pitcher stats."""
    if pitcher_id not in stats:
        stats[pitcher_id] = PitcherGameLine(player_id=pitcher_id, is_starter=is_starter)
    pl = stats[pitcher_id]
    pl.batters_faced += 1
    pl.pitches += n_pitches
    pl.runs += runs_scored
    pl.outs_recorded += outs_delta
    if outcome == 'strikeout':
        pl.k += 1
    elif outcome in ('walk', 'hbp'):
        pl.bb += 1
    elif outcome in ('single', 'double', 'triple'):
        pl.hits += 1
    elif outcome == 'home_run':
        pl.hits += 1; pl.hr += 1


def _merge_batter_stats(target: Dict[int, BatterLine], source: Dict[int, BatterLine]):
    """Merge per-batter stats from a half-inning into the game total."""
    for pid, line in source.items():
        if pid not in target:
            target[pid] = BatterLine(player_id=pid)
        tgt = target[pid]
        for attr in ('ab', 'r', 'h', 'doubles', 'triples', 'hr', 'rbi',
                     'bb', 'k', 'hbp', 'pa'):
            setattr(tgt, attr, getattr(tgt, attr) + getattr(line, attr, 0))


def _merge_pitcher_stats(target: Dict[int, PitcherGameLine],
                         source: Dict[int, PitcherGameLine]):
    """Merge per-pitcher stats from a half-inning into the game total."""
    for pid, line in source.items():
        if pid not in target:
            target[pid] = PitcherGameLine(player_id=pid, is_starter=line.is_starter)
        tgt = target[pid]
        for attr in ('outs_recorded', 'hits', 'runs', 'bb', 'k', 'hr',
                     'pitches', 'batters_faced'):
            setattr(tgt, attr, getattr(tgt, attr) + getattr(line, attr, 0))


# ─── Pitcher Variance Estimation ─────────────────────────────────────────────

def _estimate_pitcher_sigma(prof: dict) -> float:
    """Estimate per-game ability standard deviation for a pitcher.

    Returns a sigma value (0.01 – 0.04) that captures how volatile the
    pitcher's outings are.  Higher sigma → more day-to-day variance →
    more potential for upsets.

    Heuristics:
    - Fewer IP (small-sample starters / openers) → higher sigma
    - Large xERA-ERA gap → higher sigma (luck-inflated line)
    - High walk rate → higher sigma (command issues = wild swings)
    - Very low or very high BABIP → regression pending → higher sigma
    """
    base_sigma = 0.012  # reduced: V2 model PA probs already encode quality

    # Sample-size factor: fewer IP → less certainty → wider sigma
    ip = prof.get('ip', prof.get('innings_pitched', 50))
    if ip < 30:
        base_sigma += 0.006
    elif ip < 60:
        base_sigma += 0.003

    # Regression signal: luck gap between expected and actual
    xera = prof.get('xERA', prof.get('xera', 0))
    era = prof.get('ERA', prof.get('era', 0))
    if xera and era:
        gap = abs(float(xera) - float(era))
        base_sigma += min(gap * 0.003, 0.008)  # big gap → wider sigma

    # Command: high walk rate → less predictable
    bb_rate = prof.get('bb_pct', prof.get('bb_rate', 0))
    if bb_rate and float(bb_rate) > 0.10:
        base_sigma += 0.003

    # BABIP extremes
    babip = prof.get('babip', prof.get('BABIP', 0))
    if babip:
        babip = float(babip)
        if babip < 0.250 or babip > 0.330:
            base_sigma += 0.002

    return min(base_sigma, 0.025)


# ─── Full Game Simulation ────────────────────────────────────────────────────

def simulate_game(
    pipeline,
    profiles: dict,
    away_lineup: List[int],
    home_lineup: List[int],
    away_pitcher: int,
    home_pitcher: int,
    away_bullpen: List[int] = None,
    home_bullpen: List[int] = None,
    innings: int = 9,
    verbose: bool = True,
    venue_team: str = None,
    environment: dict = None,
    reliever_usage: dict = None,
    ability_sampling: bool = True,
) -> GameResult:
    """
    Simulate a complete baseball game with intelligent pitcher management
    and context-aware baserunning.

    Args:
        venue_team: Home-team abbreviation for park-factor adjustments.
        environment: Game environment dict (weather, umpire, schedule context).
        reliever_usage: Dict of {pitcher_id: {days_rest, recent_pitches_3d, ...}}.
        ability_sampling: If True, sample per-game pitcher ability offsets to
            model day-to-day variance (high-variance pitchers create more upsets).
    """
    game = GameResult()

    # Initialize engines
    manager = IntelligentManager(profiles=profiles, reliever_usage=reliever_usage)
    baserunner = IntelligentBaseRunner()

    # Set park + environment context on the pipeline (if it supports it)
    if hasattr(pipeline, 'set_game_context'):
        pipeline.set_game_context(venue_team=venue_team, environment=environment)

    # ── Per-sim pitcher ability sampling ─────────────────────────────
    # Each simulation samples a "daily form" offset for the starting pitchers.
    # This models the reality that even ace pitchers have bad days and vice
    # versa.  The offset is drawn from N(0, sigma) where sigma comes from
    # the pitcher's game-to-game variance.
    if ability_sampling and hasattr(pipeline, 'set_pitcher_variance'):
        pitcher_offsets = {}
        for pid in (away_pitcher, home_pitcher):
            prof = profiles.get('pitchers', {}).get(str(pid), {})
            # Derive sigma from profile indicators of volatility
            sigma = _estimate_pitcher_sigma(prof)
            offset = np.random.normal(0, sigma)
            offset = np.clip(offset, -0.08, 0.08)  # cap extreme days
            pitcher_offsets[str(pid)] = offset
        pipeline.set_pitcher_variance(pitcher_offsets)
        game.pitcher_offsets = dict(pitcher_offsets)
    elif hasattr(pipeline, 'set_pitcher_variance'):
        pipeline.set_pitcher_variance({})

    # Build player cache once (int_id → profile) for baserunning lookups
    player_cache = {int(k): v for k, v in profiles.get('batters', {}).items()}
    pitcher_profiles = profiles.get('pitchers', {})

    # Build reliever rosters with role/platoon info
    away_bp = away_bullpen or []
    home_bp = home_bullpen or []
    away_reliever_roster = manager.build_reliever_roster(away_bp, pitcher_profiles)
    home_reliever_roster = manager.build_reliever_roster(home_bp, pitcher_profiles)

    # Detect openers: if a "starter" has reliever-level IP/game, treat as opener
    def _is_opener(pid):
        prof = pitcher_profiles.get(str(pid), {})
        games = prof.get('games_appeared', 0)
        ip = prof.get('season_stats', {}).get('IP', 0)
        return games > 0 and (ip / games) < 3.0

    away_opener = _is_opener(away_pitcher)
    home_opener = _is_opener(home_pitcher)

    # Team states
    away_team = TeamState(
        lineup=away_lineup,
        active_pitcher=PitcherState(
            pitcher_id=away_pitcher,
            is_starter=not away_opener,  # openers get reliever limits
        ),
        bullpen=away_bp,
        reliever_roster=away_reliever_roster,
    )
    home_team = TeamState(
        lineup=home_lineup,
        active_pitcher=PitcherState(
            pitcher_id=home_pitcher,
            is_starter=not home_opener,  # openers get reliever limits
        ),
        bullpen=home_bp,
        reliever_roster=home_reliever_roster,
    )

    for inn in range(1, innings + 1):
        # ── Top of inning: away bats, home pitcher pitches ───────────
        if hasattr(pipeline, 'set_half_inning'):
            pipeline.set_half_inning(is_home_batting=False)
        if hasattr(pipeline, 'set_defense_context'):
            pipeline.set_defense_context(home_lineup)
        score_diff_home = game.home_total - game.away_total
        top = simulate_half_inning(
            pipeline, away_team, home_team, profiles, player_cache,
            inning=inn, inning_topbot='Top',
            score_diff=score_diff_home,
            manager=manager, baserunner=baserunner,
        )
        game.away_runs.append(top.runs)
        game.away_total += top.runs
        game.away_hits += top.hits
        game.total_pitches += top.pitches
        game.total_at_bats += top.at_bats
        for e in top.events:
            game.pa_outcomes[e] = game.pa_outcomes.get(e, 0) + 1
        game.pitching_changes.extend(top.pitching_changes)
        _merge_batter_stats(game.away_batting, top._bat_stats)
        _merge_pitcher_stats(game.home_pitching, top._pitch_stats)

        # ── Bottom of inning: home bats, away pitcher pitches ────────
        # Skip bottom of last inning if home already leads
        if inn == innings and game.home_total > game.away_total:
            game.home_runs.append(0)
            if verbose:
                _print_inning_line(inn, top.runs, None, game)
            continue

        if hasattr(pipeline, 'set_half_inning'):
            pipeline.set_half_inning(is_home_batting=True)
        if hasattr(pipeline, 'set_defense_context'):
            pipeline.set_defense_context(away_lineup)
        score_diff_away = game.away_total - game.home_total
        bot = simulate_half_inning(
            pipeline, home_team, away_team, profiles, player_cache,
            inning=inn, inning_topbot='Bot',
            score_diff=score_diff_away,
            manager=manager, baserunner=baserunner,
        )
        game.home_runs.append(bot.runs)
        game.home_total += bot.runs
        game.home_hits += bot.hits
        game.total_pitches += bot.pitches
        game.total_at_bats += bot.at_bats
        for e in bot.events:
            game.pa_outcomes[e] = game.pa_outcomes.get(e, 0) + 1
        game.pitching_changes.extend(bot.pitching_changes)
        _merge_batter_stats(game.home_batting, bot._bat_stats)
        _merge_pitcher_stats(game.away_pitching, bot._pitch_stats)

        if verbose:
            _print_inning_line(inn, top.runs, bot.runs, game)

        # Walk-off: home team takes lead in bottom of last+ inning
        if inn >= innings and game.home_total > game.away_total:
            break

    # Extra innings (up to 18) — ghost runner on 2B (MLB rule since 2020)
    extra = innings
    while game.away_total == game.home_total and extra < innings + 9:
        extra += 1

        # Ghost runner = last batter due in the lineup (previous lineup slot)
        away_ghost = away_team.lineup[(away_team.lineup_idx - 1) % len(away_team.lineup)]
        home_ghost = home_team.lineup[(home_team.lineup_idx - 1) % len(home_team.lineup)]

        if hasattr(pipeline, 'set_half_inning'):
            pipeline.set_half_inning(is_home_batting=False)
        if hasattr(pipeline, 'set_defense_context'):
            pipeline.set_defense_context(home_lineup)
        score_diff_home = game.home_total - game.away_total
        top = simulate_half_inning(
            pipeline, away_team, home_team, profiles, player_cache,
            inning=extra, inning_topbot='Top',
            score_diff=score_diff_home,
            manager=manager, baserunner=baserunner,
            ghost_runner_id=away_ghost,
        )
        game.away_runs.append(top.runs)
        game.away_total += top.runs
        game.away_hits += top.hits
        game.total_pitches += top.pitches
        game.total_at_bats += top.at_bats
        for e in top.events:
            game.pa_outcomes[e] = game.pa_outcomes.get(e, 0) + 1
        game.pitching_changes.extend(top.pitching_changes)
        _merge_batter_stats(game.away_batting, top._bat_stats)
        _merge_pitcher_stats(game.home_pitching, top._pitch_stats)

        if hasattr(pipeline, 'set_half_inning'):
            pipeline.set_half_inning(is_home_batting=True)
        if hasattr(pipeline, 'set_defense_context'):
            pipeline.set_defense_context(away_lineup)
        score_diff_away = game.away_total - game.home_total
        bot = simulate_half_inning(
            pipeline, home_team, away_team, profiles, player_cache,
            inning=extra, inning_topbot='Bot',
            score_diff=score_diff_away,
            manager=manager, baserunner=baserunner,
            ghost_runner_id=home_ghost,
        )
        game.home_runs.append(bot.runs)
        game.home_total += bot.runs
        game.home_hits += bot.hits
        game.total_pitches += bot.pitches
        game.total_at_bats += bot.at_bats
        for e in bot.events:
            game.pa_outcomes[e] = game.pa_outcomes.get(e, 0) + 1
        game.pitching_changes.extend(bot.pitching_changes)
        _merge_batter_stats(game.home_batting, bot._bat_stats)
        _merge_pitcher_stats(game.away_pitching, bot._pitch_stats)

        if verbose:
            _print_inning_line(extra, top.runs, bot.runs, game)

        if game.home_total > game.away_total:
            break

    # Finalize pitcher records
    away_team.finalize()
    home_team.finalize()
    game.away_pitchers = away_team.pitchers_used
    game.home_pitchers = home_team.pitchers_used

    # Tally BIP outcomes
    for event in ['single', 'double', 'triple', 'home_run', 'field_out']:
        game.bip_outcomes[event] = game.pa_outcomes.get(event, 0)

    return game


def _print_inning_line(inn: int, top_runs: int, bot_runs, game: GameResult):
    bot_str = str(bot_runs) if bot_runs is not None else "x"
    print(f"  Inning {inn:2d}:  Away {top_runs} | Home {bot_str}   "
          f"(cumulative: {game.away_total}-{game.home_total})")


# ─── Box Score Printer ───────────────────────────────────────────────────────

def print_box_score(game: GameResult, away_name: str = "AWAY", home_name: str = "HOME",
                    names: Optional[Dict[str, str]] = None):
    """Print a full box score with per-player batting and pitching lines."""
    def pname(pid: int) -> str:
        """Player display name (max 18 chars)."""
        if names and str(pid) in names:
            return names[str(pid)][:18]
        return f"P{pid}"

    n_inn = max(len(game.away_runs), len(game.home_runs))
    header = f"{'':6s}" + "".join(f"{i+1:>4d}" for i in range(n_inn)) + "  |   R   H"
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    away_line = f"{away_name:6s}" + "".join(f"{r:4d}" for r in game.away_runs)
    away_line += f"  | {game.away_total:3d} {game.away_hits:3d}"
    print(away_line)
    home_line = f"{home_name:6s}" + "".join(f"{r:4d}" for r in game.home_runs)
    home_line += f"  | {game.home_total:3d} {game.home_hits:3d}"
    print(home_line)
    print("=" * len(header))

    # ── Per-team batting lines ───────────────────────────────────────
    bat_hdr = f"  {'Batter':<20s} AB   R   H  2B  3B  HR RBI  BB   K   AVG   OBP   SLG"
    for team_name, batting in [(away_name, game.away_batting), (home_name, game.home_batting)]:
        if not batting:
            continue
        print(f"\n{team_name} Batting")
        print(bat_hdr)
        print("  " + "-" * (len(bat_hdr) - 2))
        t_ab = t_r = t_h = t_2b = t_3b = t_hr = t_rbi = t_bb = t_k = 0
        # Sort by PA descending (roughly batting order)
        for pid, bl in sorted(batting.items(), key=lambda x: -x[1].pa):
            nm = pname(pid)
            print(f"  {nm:<20s}{bl.ab:3d} {bl.r:3d} {bl.h:3d} {bl.doubles:3d}"
                  f" {bl.triples:3d} {bl.hr:3d} {bl.rbi:3d} {bl.bb:3d} {bl.k:3d}"
                  f"  {bl.avg:>5s} {bl.obp:>5s} {bl.slg:>5s}")
            t_ab += bl.ab; t_r += bl.r; t_h += bl.h
            t_2b += bl.doubles; t_3b += bl.triples; t_hr += bl.hr
            t_rbi += bl.rbi; t_bb += bl.bb; t_k += bl.k
        print("  " + "-" * (len(bat_hdr) - 2))
        t_avg = f"{t_h/t_ab:.3f}" if t_ab else ".---"
        t_obp_d = t_ab + t_bb
        t_obp_v = f"{(t_h+t_bb)/t_obp_d:.3f}" if t_obp_d else ".---"
        tb = (t_h - t_2b - t_3b - t_hr) + 2*t_2b + 3*t_3b + 4*t_hr
        t_slg = f"{tb/t_ab:.3f}" if t_ab else ".---"
        print(f"  {'TOTALS':<20s}{t_ab:3d} {t_r:3d} {t_h:3d} {t_2b:3d}"
              f" {t_3b:3d} {t_hr:3d} {t_rbi:3d} {t_bb:3d} {t_k:3d}"
              f"  {t_avg:>5s} {t_obp_v:>5s} {t_slg:>5s}")

    # ── Per-team pitching lines ──────────────────────────────────────
    pit_hdr = f"  {'Pitcher':<20s}  IP    H   R  BB   K  HR   P"
    for team_name, pitching in [(away_name, game.away_pitching), (home_name, game.home_pitching)]:
        if not pitching:
            continue
        print(f"\n{team_name} Pitching")
        print(pit_hdr)
        print("  " + "-" * (len(pit_hdr) - 2))
        # Sort: starter first, then by outs recorded descending
        for pid, pl in sorted(pitching.items(),
                              key=lambda x: (not x[1].is_starter, -x[1].outs_recorded)):
            nm = pname(pid)
            tag = "" if pl.is_starter else " *"
            print(f"  {nm + tag:<20s}{pl.ip_str:>4s} {pl.hits:4d} {pl.runs:3d}"
                  f" {pl.bb:3d} {pl.k:3d} {pl.hr:3d} {pl.pitches:3d}")
        print("  " + "-" * (len(pit_hdr) - 2))

    # PA outcome summary
    total_pa = sum(game.pa_outcomes.values())
    print(f"\nPA Outcomes (n={total_pa}):")
    for event in ['strikeout', 'walk', 'hbp', 'field_out', 'single', 'double', 'triple', 'home_run']:
        ct = game.pa_outcomes.get(event, 0)
        if ct > 0:
            print(f"  {event:15s} {ct:4d}  ({ct/total_pa*100:5.1f}%)")

    bip = sum(game.bip_outcomes.values())
    if bip > 0:
        hits = sum(game.bip_outcomes.get(e, 0) for e in ['single', 'double', 'triple', 'home_run'])
        babip = hits / max(1, bip - game.bip_outcomes.get('home_run', 0))
        print(f"\n  BIP: {bip}  BABIP: {babip:.3f}  HR/BIP: {game.bip_outcomes.get('home_run',0)/bip:.3f}")

    print(f"  Total pitches: {game.total_pitches}  "
          f"Pitches/PA: {game.total_pitches/max(1,total_pa):.1f}")

    if game.pitching_changes:
        print(f"\nPitching Changes ({len(game.pitching_changes)}):")
        for ch in game.pitching_changes:
            half = ch.get('half', '')
            inn = ch.get('inning', '?')
            reason = ch.get('reason', '')
            old_nm = pname(ch['old'])
            new_nm = pname(ch['new'])
            print(f"  Inn {inn} {half}: {old_nm} -> {new_nm} ({reason})")


# ─── Lineup Helpers ──────────────────────────────────────────────────────────

def build_lineups_from_profiles(
    profiles: dict, bullpen_size: int = 5,
) -> Tuple[List[int], List[int], int, int, List[int], List[int]]:
    """
    Pick 9-man lineups + starter + bullpen from available profiles.

    Returns: (away_lineup, home_lineup, away_pitcher, home_pitcher,
              away_bullpen, home_bullpen)
    """
    batters = profiles.get('batters', {})
    pitchers = profiles.get('pitchers', {})

    # Sort batters by PA count descending
    batter_list = sorted(
        batters.items(),
        key=lambda kv: kv[1].get('total_pas', 0),
        reverse=True,
    )
    batter_ids = [int(k) for k, _ in batter_list]

    if len(batter_ids) < 18:
        raise ValueError(f"Need 18+ batters, have {len(batter_ids)}")

    away_lineup = batter_ids[:9]
    home_lineup = batter_ids[9:18]

    # Sort pitchers by total pitches thrown
    pitcher_list = sorted(
        pitchers.items(),
        key=lambda kv: kv[1].get('total_pitches', 0),
        reverse=True,
    )
    pitcher_ids = [int(k) for k, _ in pitcher_list]

    min_pitchers = 2 + 2 * bullpen_size
    if len(pitcher_ids) < min_pitchers:
        raise ValueError(f"Need {min_pitchers}+ pitchers, have {len(pitcher_ids)}")

    away_pitcher = pitcher_ids[0]
    home_pitcher = pitcher_ids[1]

    # Bullpen: next N pitchers per team
    away_bullpen = pitcher_ids[2 : 2 + bullpen_size]
    home_bullpen = pitcher_ids[2 + bullpen_size : 2 + 2 * bullpen_size]

    return away_lineup, home_lineup, away_pitcher, home_pitcher, away_bullpen, home_bullpen


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Simulate a 9-inning baseball game")
    parser.add_argument('--innings', type=int, default=9)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--games', type=int, default=1, help="Number of games to simulate")
    parser.add_argument('--quiet', action='store_true', help="Suppress inning-by-inning output")
    args = parser.parse_args()

    np.random.seed(args.seed)

    # Load profiles
    profiles_dir = Path(__file__).parent / 'updated_player_profiles'
    with open(profiles_dir / 'final_batter_profiles.json') as f:
        bd = json.load(f)
        bd = bd.get('batter_profiles', bd)
    with open(profiles_dir / 'final_pitcher_profiles.json') as f:
        pd = json.load(f)
        pd = pd.get('pitcher_profiles', pd)
    profiles = {'batters': bd, 'pitchers': pd}

    # Load player names for box score display
    names_path = Path(__file__).parent / 'data' / 'player_names.json'
    player_names = {}
    if names_path.exists():
        with open(names_path) as f:
            player_names = json.load(f)

    # Load pipeline
    print("Loading pipeline...", flush=True)
    pipeline = ComprehensiveGenerativeStatcastPipeline()
    print("Pipeline ready.\n", flush=True)

    # Build lineups with bullpens
    (away_lineup, home_lineup, away_pitcher, home_pitcher,
     away_bullpen, home_bullpen) = build_lineups_from_profiles(profiles)

    print(f"Away lineup: {away_lineup}")
    print(f"Away SP: {away_pitcher}  Bullpen: {away_bullpen}")
    print(f"Home lineup: {home_lineup}")
    print(f"Home SP: {home_pitcher}  Bullpen: {home_bullpen}")
    print()

    # Simulate game(s)
    all_results = []
    for g in range(args.games):
        if args.games > 1:
            print(f"\n{'='*60}")
            print(f"GAME {g+1} of {args.games}")
            print(f"{'='*60}")

        t0 = time.time()
        result = simulate_game(
            pipeline, profiles,
            away_lineup, home_lineup,
            away_pitcher, home_pitcher,
            away_bullpen=away_bullpen,
            home_bullpen=home_bullpen,
            innings=args.innings,
            verbose=not args.quiet,
        )
        elapsed = time.time() - t0
        all_results.append(result)

        print()
        print_box_score(result, names=player_names)
        print(f"\nSimulated in {elapsed:.1f}s")

    # Multi-game summary
    if args.games > 1:
        print(f"\n{'='*60}")
        print(f"SUMMARY ({args.games} games)")
        print(f"{'='*60}")
        away_wins = sum(1 for r in all_results if r.away_total > r.home_total)
        home_wins = sum(1 for r in all_results if r.home_total > r.away_total)
        ties = args.games - away_wins - home_wins
        avg_away = np.mean([r.away_total for r in all_results])
        avg_home = np.mean([r.home_total for r in all_results])
        avg_pitches = np.mean([r.total_pitches for r in all_results])
        total_pa = sum(sum(r.pa_outcomes.values()) for r in all_results)
        total_k = sum(r.pa_outcomes.get('strikeout', 0) for r in all_results)
        total_bb = sum(r.pa_outcomes.get('walk', 0) for r in all_results)
        total_hits = sum(r.away_hits + r.home_hits for r in all_results)
        total_hr = sum(r.bip_outcomes.get('home_run', 0) for r in all_results)
        total_changes = sum(len(r.pitching_changes) for r in all_results)
        print(f"  Away wins: {away_wins}  Home wins: {home_wins}  Ties: {ties}")
        print(f"  Avg runs/game:  Away {avg_away:.1f}  Home {avg_home:.1f}")
        print(f"  Avg pitches/game: {avg_pitches:.0f}")
        print(f"  K%: {total_k/total_pa*100:.1f}%  BB%: {total_bb/total_pa*100:.1f}%")
        print(f"  Total hits: {total_hits}  Total HR: {total_hr}")
        print(f"  Total pitching changes: {total_changes}")


if __name__ == "__main__":
    main()
