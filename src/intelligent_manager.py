"""
Intelligent Manager Module for Baseball Simulation

Provides:
1. Non-linear fatigue curves for pitcher workload management
2. Multi-factor substitution decisions (fatigue, performance, leverage)
3. Role-based reliever selection with platoon awareness
4. Freshness tracking across games within a simulation set
"""

import math
import random
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)

class LeverageSituation(Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    CRITICAL = "critical"

class RelieverRole(Enum):
    CLOSER = "closer"
    SETUP = "setup"
    MIDDLE = "middle"
    LONG = "long"
    LEFTY_SPECIALIST = "lefty"
    RIGHTY_SPECIALIST = "righty"
    MOP_UP = "mop_up"


@dataclass
class RelieverInfo:
    """Reliever profile built from pitcher profile data."""
    player_id: int
    name: str
    throws: str           # 'L' or 'R'
    role: RelieverRole
    effectiveness: float  # 0-1 composite (higher = better)
    stamina: int          # Max pitches per outing
    max_batters: int = 6  # Typical max batters faced per outing
    pitches_today: int = 0
    available: bool = True
    # ── Availability / workload tracking ──
    days_rest: int = 3           # days since last appearance (3 = fully rested)
    recent_pitches_3d: int = 0   # total pitches thrown in last 3 days
    consecutive_days: int = 0    # consecutive days used (0 = fresh)
    freshness: float = 1.0       # 0-1 composite freshness score


class IntelligentManager:
    """
    Makes pitching decisions using fatigue curves, leverage, performance,
    and role-based reliever selection with platoon matchups.
    """

    def __init__(self, profiles: Dict = None, reliever_usage: Dict = None):
        # Fatigue curve parameters (used as fallbacks when profile data unavailable)
        self.FATIGUE_CURVE_START = 65
        self.FATIGUE_CURVE_INFLECTION = 85
        self.FATIGUE_CURVE_MAX = 110

        # Substitution decision weights
        self.FATIGUE_WEIGHT = 0.35
        self.PERFORMANCE_WEIGHT = 0.30
        self.LEVERAGE_WEIGHT = 0.15
        self.TTO_WEIGHT = 0.20          # times-through-order degradation

        self.PERFORMANCE_WINDOW = 5
        self.HIGH_LEVERAGE_SCORE_DIFF = 3
        self.CRITICAL_LEVERAGE_INNING = 7

        # Pitcher profiles reference (set once per game)
        self._profiles = profiles or {}
        self._pitcher_profiles = (profiles or {}).get('pitchers', {})

        # Recent reliever usage: {pitcher_id: {days_rest, recent_pitches_3d, consecutive_days}}
        # Built externally from schedule data; if None, all relievers are fully available.
        self._reliever_usage = reliever_usage or {}

    # ── Reliever Roster Building ─────────────────────────────────────────

    def build_reliever_roster(self, bullpen_ids: List[int],
                              pitcher_profiles: Dict) -> List[RelieverInfo]:
        """Build a roster of RelieverInfo objects from bullpen IDs + profiles.

        Incorporates recent usage data (if available) to set availability,
        stamina adjustments, and freshness scores.
        """
        roster = []
        for pid in bullpen_ids:
            prof = pitcher_profiles.get(str(pid), {})
            throws = prof.get('throws', 'R')
            name = prof.get('name', str(pid))
            eff = self._calc_effectiveness(prof)
            role = self._determine_role(eff, throws, prof)
            # Realistic stamina and batter limits by role
            if role == RelieverRole.LONG:
                stamina, max_bf = 55, 12  # ~3 innings
            elif role in (RelieverRole.CLOSER, RelieverRole.SETUP):
                stamina, max_bf = 25, 4   # ~1 inning (3-4 batters)
            elif role == RelieverRole.LEFTY_SPECIALIST:
                stamina, max_bf = 20, 3   # face 1-3 batters
            else:
                stamina, max_bf = 30, 5   # middle/mop_up ~1-1.5 innings

            # ── Apply recent usage if available ──
            usage = self._reliever_usage.get(pid, self._reliever_usage.get(str(pid), {}))
            days_rest = usage.get('days_rest', 3)
            recent_pitches_3d = usage.get('recent_pitches_3d', 0)
            consecutive_days = usage.get('consecutive_days', 0)

            # Availability rules:
            #  - 3+ consecutive days → unavailable
            #  - 2 consecutive days + 30+ pitches in last 3d → unavailable
            #  - 0 days rest + 25+ pitches yesterday → reduced stamina only
            avail = True
            if consecutive_days >= 3:
                avail = False
            elif consecutive_days >= 2 and recent_pitches_3d >= 30:
                avail = False

            # Stamina reduction for short rest
            if avail and days_rest == 0:
                stamina = int(stamina * 0.70)  # 30% stamina cut
                max_bf = max(2, int(max_bf * 0.70))
            elif avail and days_rest == 1 and recent_pitches_3d > 20:
                stamina = int(stamina * 0.85)
                max_bf = max(3, int(max_bf * 0.85))

            # Freshness score: 1.0 = fully rested, 0.0 = exhausted
            freshness = self._compute_freshness(days_rest, recent_pitches_3d, consecutive_days)

            roster.append(RelieverInfo(
                player_id=pid, name=name, throws=throws,
                role=role, effectiveness=eff, stamina=stamina,
                max_batters=max_bf, available=avail,
                days_rest=days_rest, recent_pitches_3d=recent_pitches_3d,
                consecutive_days=consecutive_days, freshness=freshness,
            ))
        return roster

    @staticmethod
    def _compute_freshness(days_rest: int, recent_pitches_3d: int,
                           consecutive_days: int) -> float:
        """Compute 0-1 freshness score from workload indicators."""
        # Start at 1.0, subtract penalties
        f = 1.0
        # Days rest penalty
        if days_rest == 0:
            f -= 0.25
        elif days_rest == 1:
            f -= 0.10
        # Recent pitch load penalty
        if recent_pitches_3d > 40:
            f -= 0.20
        elif recent_pitches_3d > 25:
            f -= 0.10
        elif recent_pitches_3d > 15:
            f -= 0.05
        # Consecutive days penalty
        if consecutive_days >= 2:
            f -= 0.15
        elif consecutive_days == 1:
            f -= 0.05
        return max(0.0, min(1.0, f))

    def _calc_effectiveness(self, prof: Dict) -> float:
        """Compute 0-1 effectiveness from pitcher profile stats."""
        ts = prof.get('traditional_stats', {})
        ss = prof.get('season_stats', {})
        fip = ss.get('FIP', ts.get('FIP', 4.50))
        k9 = ts.get('K_per_9', ss.get('K_per_9', 8.0))
        whip = ts.get('WHIP', ss.get('WHIP', 1.30))
        # Lower FIP/WHIP = better, higher K/9 = better
        score = (
            (5.0 - min(fip, 6.0)) / 5.0 * 0.40 +
            min(k9, 14.0) / 14.0          * 0.35 +
            (2.0 - min(whip, 2.0)) / 2.0  * 0.25
        )
        return max(0.0, min(1.0, score))

    def _determine_role(self, eff: float, throws: str, prof: Dict) -> RelieverRole:
        """Assign role based on effectiveness and handedness."""
        games = prof.get('games_appeared', 30)
        ip = prof.get('season_stats', {}).get('IP', 60)
        avg_ip = ip / max(games, 1)

        if eff >= 0.72:
            return RelieverRole.CLOSER
        elif eff >= 0.58:
            return RelieverRole.SETUP
        elif avg_ip >= 2.5:
            return RelieverRole.LONG
        elif eff >= 0.42:
            return RelieverRole.MIDDLE
        elif throws == 'L':
            return RelieverRole.LEFTY_SPECIALIST
        else:
            return RelieverRole.MOP_UP

    # ── Reliever Selection (replaces FIFO) ───────────────────────────────

    def select_reliever(self, roster: List[RelieverInfo],
                        leverage: LeverageSituation,
                        batter_hand: str,
                        inning: int,
                        outs_to_go: int = 3) -> Optional[RelieverInfo]:
        """
        Pick the best available reliever considering leverage, platoon, and role.

        Args:
            roster: list of RelieverInfo for available arms
            leverage: current game leverage
            batter_hand: 'L' or 'R' of upcoming batter
            inning: current inning
            outs_to_go: outs remaining in game (for long-relief detection)

        Returns:
            Best RelieverInfo, or None if nobody available.
        """
        available = [r for r in roster if r.available]
        if not available:
            return None

        # Role priority by leverage
        role_priority = {
            LeverageSituation.CRITICAL: [
                RelieverRole.CLOSER, RelieverRole.SETUP, RelieverRole.MIDDLE,
            ],
            LeverageSituation.HIGH: [
                RelieverRole.SETUP, RelieverRole.CLOSER, RelieverRole.MIDDLE,
            ],
            LeverageSituation.MEDIUM: [
                RelieverRole.MIDDLE, RelieverRole.SETUP, RelieverRole.LONG,
            ],
            LeverageSituation.LOW: [
                RelieverRole.LONG, RelieverRole.MOP_UP, RelieverRole.MIDDLE,
            ],
        }

        # Long relief needed: early blow-up or lots of outs remaining
        if inning <= 5 and outs_to_go > 9:
            desired_roles = [RelieverRole.LONG, RelieverRole.MOP_UP, RelieverRole.MIDDLE]
        else:
            desired_roles = role_priority.get(leverage, role_priority[LeverageSituation.MEDIUM])
            # Don't waste closer before 9th inning unless critical
            if inning < 9 and leverage != LeverageSituation.CRITICAL:
                desired_roles = [r for r in desired_roles if r != RelieverRole.CLOSER] or desired_roles

        # Determine if closer should be excluded entirely (non-save situations)
        exclude_closer = (
            leverage in (LeverageSituation.LOW, LeverageSituation.MEDIUM)
            or (inning < 9 and leverage != LeverageSituation.CRITICAL)
        )

        # Always include specialist roles as fallbacks
        desired_roles = list(desired_roles)
        for spec in [RelieverRole.LEFTY_SPECIALIST, RelieverRole.RIGHTY_SPECIALIST]:
            if spec not in desired_roles:
                desired_roles.append(spec)
        # Also add any missing roles at the end (but respect closer exclusion)
        for role in RelieverRole:
            if role not in desired_roles:
                if role == RelieverRole.CLOSER and exclude_closer:
                    continue  # don't add closer as fallback in non-save spots
                desired_roles.append(role)

        # Score each available reliever
        best = None
        best_score = -999.0
        for rel in available:
            score = rel.effectiveness

            # Freshness bonus/penalty: well-rested arms score higher
            score += (rel.freshness - 0.7) * 0.15  # +0.045 at 1.0, -0.045 at 0.4

            # Role bonus: earlier in priority list = bigger bonus
            if rel.role in desired_roles:
                idx = desired_roles.index(rel.role)
                score += max(0, 0.20 - idx * 0.03)

            # Platoon advantage: same-hand pitcher vs batter is the real advantage
            # (e.g., RHP vs RHB, LHP vs LHB)
            if batter_hand and rel.throws == batter_hand:
                score += 0.10  # same-hand advantage
            # Specialist bonus: matchup-specific specialist facing their target
            if rel.role == RelieverRole.LEFTY_SPECIALIST and batter_hand == 'L':
                score += 0.15  # L specialist vs L batter — ideal usage
            elif rel.role == RelieverRole.RIGHTY_SPECIALIST and batter_hand == 'R':
                score += 0.15  # R specialist vs R batter

            if score > best_score:
                best_score = score
                best = rel

        return best

    def mark_used(self, reliever: RelieverInfo):
        """Mark a reliever as no longer available this game."""
        reliever.available = False

    # ── Fatigue & Substitution ───────────────────────────────────────────

    def _get_pitcher_workload_limits(self, pitcher_id: int, is_starter: bool) -> dict:
        """Derive per-pitcher workload limits from profile data."""
        prof = self._pitcher_profiles.get(str(pitcher_id), {})
        games = prof.get('games_appeared', 0)
        ss = prof.get('season_stats', {})
        ip = ss.get('IP', 0)
        total_pitches = prof.get('total_pitches', 0)

        if games > 0 and total_pitches > 0:
            avg_pitches_per_game = total_pitches / games
            avg_ip_per_game = ip / games
        elif is_starter:
            avg_pitches_per_game = 90
            avg_ip_per_game = 5.5
        else:
            avg_pitches_per_game = 20
            avg_ip_per_game = 1.0

        # Hard pitch limit: avg + 15% buffer for starters, avg + 20% for relievers
        if is_starter:
            hard_limit = min(int(avg_pitches_per_game * 1.15), 120)
            # Fatigue onset at ~70% of typical outing
            fatigue_start = max(45, int(avg_pitches_per_game * 0.70))
            # Steep fatigue at ~90% of typical outing
            fatigue_inflection = max(65, int(avg_pitches_per_game * 0.90))
        else:
            hard_limit = min(int(avg_pitches_per_game * 1.20), 50)
            fatigue_start = max(12, int(avg_pitches_per_game * 0.65))
            fatigue_inflection = max(18, int(avg_pitches_per_game * 0.85))

        return {
            'hard_limit': hard_limit,
            'fatigue_start': fatigue_start,
            'fatigue_inflection': fatigue_inflection,
            'avg_pitches': avg_pitches_per_game,
            'avg_ip': avg_ip_per_game,
        }

    def _get_tto_degradation(self, pitcher_id: int, tto: int) -> float:
        """
        Measure how much a pitcher degrades in later TTO using profile data.
        Returns 0.0 (no degradation) to 1.0 (severe degradation).
        """
        prof = self._pitcher_profiles.get(str(pitcher_id), {})
        fp = prof.get('fatigue_patterns', {})

        first = fp.get('times_through_first_time', {})
        second = fp.get('times_through_second_time', {})
        third = fp.get('times_through_third_time_plus', {})

        # Use wOBA as the primary degradation metric
        woba_1 = first.get('wOBA', first.get('opp_wOBA', 0.310))
        woba_2 = second.get('wOBA', second.get('opp_wOBA', 0.320))
        woba_3 = third.get('wOBA', third.get('opp_wOBA', 0.340))

        if tto <= 1:
            return 0.0
        elif tto == 2:
            # How much worse is 2nd TTO vs 1st?
            delta = max(0, woba_2 - woba_1)
            # 30-point wOBA jump = 0.5 degradation signal
            return min(0.6, delta / 0.060)
        else:
            # 3rd+ TTO: compare to 1st
            delta = max(0, woba_3 - woba_1)
            # 40-point wOBA jump = 0.7 degradation signal
            return min(1.0, delta / 0.060)

    def _get_pitch_count_degradation(self, pitcher_id: int, pitch_count: int) -> float:
        """
        Measure late-pitch-count performance degradation from profile data.
        Returns 0.0 (no degradation) to 1.0 (severe degradation).
        """
        prof = self._pitcher_profiles.get(str(pitcher_id), {})
        fp = prof.get('fatigue_patterns', {})

        early = fp.get('pitch_count_early', {})
        late = fp.get('pitch_count_late', {})

        if not early or not late:
            return 0.0  # no data, use generic curve only

        # Compare early-game effectiveness to late-game
        woba_early = early.get('wOBA', early.get('opp_wOBA', 0.310))
        woba_late = late.get('wOBA', late.get('opp_wOBA', 0.340))
        fip_early = early.get('FIP', 4.0)
        fip_late = late.get('FIP', 4.5)

        # Only apply if pitcher is actually in the late range (76+ pitches)
        if pitch_count < 60:
            return 0.0

        # Scale degradation signal by how deep into the outing
        depth = min(1.0, (pitch_count - 60) / 40)  # 0 at 60p, 1.0 at 100p

        woba_delta = max(0, woba_late - woba_early)
        fip_delta = max(0, fip_late - fip_early)

        # Composite degradation: wOBA jump + FIP jump
        degrad = (min(0.5, woba_delta / 0.060) + min(0.5, fip_delta / 2.0)) * depth
        return min(1.0, degrad)

    def calculate_nonlinear_fatigue_probability(self, pitch_count: int,
                                                fatigue_start: int = None,
                                                fatigue_inflection: int = None) -> float:
        """Compute fatigue probability using per-pitcher thresholds."""
        start = fatigue_start or self.FATIGUE_CURVE_START
        inflection = fatigue_inflection or self.FATIGUE_CURVE_INFLECTION

        if pitch_count <= start:
            return 0.0
        if pitch_count <= inflection:
            progress = (pitch_count - start) / (inflection - start)
            return 0.15 * (progress ** 2)
        else:
            excess = pitch_count - inflection
            exponential_factor = 1 - math.exp(-excess / 10)
            return min(0.95, 0.15 + 0.8 * exponential_factor)

    def assess_recent_performance(self, recent_outcomes: List[Dict]) -> float:
        if not recent_outcomes:
            return 0.0
        performance_score = 0.0
        total_weight = 0.0
        for i, outcome in enumerate(recent_outcomes[-self.PERFORMANCE_WINDOW:]):
            weight = (i + 1) / len(recent_outcomes)
            total_weight += weight
            performance_score += self._score_pitching_event(outcome) * weight
        return performance_score / total_weight if total_weight > 0 else 0.0

    def _score_pitching_event(self, outcome: Dict) -> float:
        event_code = outcome.get('event_code', 6)
        scores = {
            20: 1.0, 21: 0.9, 22: 0.7, 23: 0.4,
            14: 0.8, 15: 0.2, 2: 0.1, 3: 0.1,
            6: 0.3, 5: 0.25,
        }
        return scores.get(event_code, 0.3)

    def calculate_game_leverage(self, inning: int, score_diff: int, outs: int,
                                runners_on_base: int) -> LeverageSituation:
        if (inning >= 9 and abs(score_diff) <= 1) or \
           (inning >= 8 and score_diff == 0 and runners_on_base >= 2):
            return LeverageSituation.CRITICAL
        if (inning >= self.CRITICAL_LEVERAGE_INNING and abs(score_diff) <= self.HIGH_LEVERAGE_SCORE_DIFF) or \
           (inning >= 6 and abs(score_diff) <= 1):
            return LeverageSituation.HIGH
        if (inning >= 5 and abs(score_diff) <= 5) or \
           (inning >= 3 and abs(score_diff) <= 2):
            return LeverageSituation.MEDIUM
        return LeverageSituation.LOW

    def _assess_dominance(self, pitcher_state: Dict) -> float:
        """
        Assess how dominant a starter has been this game.
        Returns 0.0 (normal/struggling) to 1.0 (historically dominant outing).

        A pitcher who is dealing gets a longer leash — managers don't pull
        a guy chasing a no-hitter or shutout just because of pitch count.
        """
        bf = pitcher_state.get('batters_faced', 0)
        if bf < 12:
            return 0.0  # too early in the game to assess dominance

        hits = pitcher_state.get('hits_allowed', 0)
        runs = pitcher_state.get('runs_allowed', 0)
        walks = pitcher_state.get('walks_allowed', 0)
        ks = pitcher_state.get('strikeouts', 0)
        outs = pitcher_state.get('outs_recorded', 0)
        ip = outs / 3

        # Component scores (each 0.0 to 1.0)
        # Hits suppression: 0 hits = 1.0, league avg ~9H/9IP scales down
        hits_per_9 = hits * 9 / ip if ip > 0 else 9
        hit_score = max(0, 1.0 - hits_per_9 / 9.0)

        # Run prevention: 0 runs = 1.0
        runs_per_9 = runs * 9 / ip if ip > 0 else 4.5
        run_score = max(0, 1.0 - runs_per_9 / 5.0)

        # Strikeout dominance: high K rate = dominant
        k_rate = ks / bf if bf > 0 else 0
        k_score = min(1.0, k_rate / 0.35)  # 35% K rate = max score

        # Walk control: few walks = in command
        bb_rate = walks / bf if bf > 0 else 0
        command_score = max(0, 1.0 - bb_rate / 0.12)  # 12% BB rate = 0

        # Weighted composite
        dominance = (
            hit_score * 0.35 +
            run_score * 0.30 +
            k_score * 0.20 +
            command_score * 0.15
        )

        # Special bonuses for historic-level performances
        if hits == 0 and ip >= 5:
            dominance = max(dominance, 0.95)  # no-hitter territory
        elif hits <= 1 and runs == 0 and ip >= 5:
            dominance = max(dominance, 0.85)  # one-hit shutout territory
        elif runs == 0 and ip >= 6:
            dominance = max(dominance, 0.75)  # deep shutout

        return min(1.0, dominance)

    def should_substitute_pitcher(self, pitcher_state: Dict, recent_performance: List[Dict],
                                  inning: int, score_diff: int, outs: int,
                                  runners_on_base: int) -> Tuple[bool, str, float]:
        pitch_count = pitcher_state.get('current_pitch_count', 0)
        is_starter = pitcher_state.get('is_starter', True)
        pitcher_id = pitcher_state.get('pitcher_id', 0)
        batters_faced = pitcher_state.get('batters_faced', 0)
        tto = pitcher_state.get('tto', 1)

        # ── Per-pitcher workload limits from profile ──
        limits = self._get_pitcher_workload_limits(pitcher_id, is_starter)
        hard_limit = limits['hard_limit']
        fatigue_start = limits['fatigue_start']
        fatigue_inflection = limits['fatigue_inflection']

        # ── Dominance / hot-hand assessment ──
        dominance = self._assess_dominance(pitcher_state) if is_starter else 0.0

        # Dominant pitchers get extended leash on pitch count
        if dominance >= 0.70:
            # Extend hard limit: up to +15 pitches for elite outings
            hard_limit = min(130, hard_limit + int(15 * dominance))
            # Shift fatigue curve later — pitcher is rolling, don't slow down
            fatigue_start = min(fatigue_start + int(10 * dominance), hard_limit - 10)
            fatigue_inflection = min(fatigue_inflection + int(8 * dominance), hard_limit - 5)

        # ── Multi-factor substitution signals ──
        fatigue_prob = self.calculate_nonlinear_fatigue_probability(
            pitch_count, fatigue_start, fatigue_inflection)
        performance_score = self.assess_recent_performance(recent_performance)
        leverage = self.calculate_game_leverage(inning, score_diff, outs, runners_on_base)

        # Profile-based degradation signals
        tto_degrad = self._get_tto_degradation(pitcher_id, tto) if is_starter else 0.0
        pc_degrad = self._get_pitch_count_degradation(pitcher_id, pitch_count) if is_starter else 0.0

        leverage_multipliers = {
            LeverageSituation.CRITICAL: 2.0,
            LeverageSituation.HIGH: 1.5,
            LeverageSituation.MEDIUM: 1.0,
            LeverageSituation.LOW: 0.5,
        }
        lm = leverage_multipliers[leverage]

        # Combined profile degradation (max of TTO and pitch-count signals)
        profile_degrad = max(tto_degrad, pc_degrad)

        # Dominance suppresses TTO/performance pull signals — but NOT fatigue.
        # A dealing pitcher gets a longer leash on giving up hits (TTO degrad),
        # but physical fatigue is real regardless of dominance.
        degrad_factor = max(0.2, 1.0 - dominance * 0.4)  # caps at 60% suppression
        adjusted_degrad = profile_degrad * degrad_factor

        # Fatigue is NOT suppressed by dominance — physical limits are real
        decision_score = (
            fatigue_prob * self.FATIGUE_WEIGHT +
            performance_score * self.PERFORMANCE_WEIGHT * lm +
            adjusted_degrad * self.TTO_WEIGHT +
            (0.1 if leverage == LeverageSituation.CRITICAL else 0) * self.LEVERAGE_WEIGHT
        )

        # Base thresholds
        if leverage == LeverageSituation.CRITICAL:
            threshold = 0.30
        elif leverage == LeverageSituation.HIGH:
            threshold = 0.35
        elif leverage == LeverageSituation.MEDIUM:
            threshold = 0.45
        else:
            threshold = 0.60

        # Dominant pitcher → raise threshold (harder to pull)
        if dominance >= 0.50:
            threshold += dominance * 0.20  # up to +0.20 added to threshold

        # Hard pitch limit (per-pitcher)
        if pitch_count >= hard_limit:
            return True, f"Pitch limit ({pitch_count}/{hard_limit}p)", 1.0

        # Reliever batter-count limit: most relievers face ~3-5 batters max
        if not is_starter and batters_faced >= 4 and pitch_count >= 15:
            pull_prob = min(0.85, 0.5 + (batters_faced - 4) * 0.15)
            if random.random() < pull_prob:
                return True, f"Reliever stint limit ({batters_faced} BF, {pitch_count}p)", pull_prob

        # 3rd TTO strong signal for starters when profile shows degradation
        # BUT dominant pitchers override this — don't pull a no-hit bid
        if is_starter and tto >= 3 and tto_degrad >= 0.5 and dominance < 0.60:
            tto_pull = min(0.90, tto_degrad * 0.8 + fatigue_prob * 0.2)
            if random.random() < tto_pull:
                return True, f"TTO degradation ({tto}x thru, degrad {tto_degrad:.2f})", tto_pull

        should_sub = decision_score >= threshold
        if should_sub:
            if fatigue_prob > 0.5:
                reason = f"Fatigue ({pitch_count}p, limit ~{int(limits['avg_pitches'])})"
            elif profile_degrad > 0.4:
                reason = f"Profile degrad (TTO {tto_degrad:.2f}, PC {pc_degrad:.2f}, {leverage.value})"
            elif performance_score > 0.6:
                reason = f"Struggles (perf {performance_score:.2f}, {leverage.value})"
            else:
                reason = f"Composite (fat {fatigue_prob:.2f}, degrad {profile_degrad:.2f}, perf {performance_score:.2f})"
        else:
            dom_str = f", dom {dominance:.2f}" if dominance >= 0.50 else ""
            reason = f"Staying (score {decision_score:.2f} < {threshold:.2f}{dom_str})"
        return should_sub, reason, decision_score
