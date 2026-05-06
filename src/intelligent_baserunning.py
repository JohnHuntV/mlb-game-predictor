"""
Intelligent Base-Running Module

This module implements context-aware, probabilistic base-running logic that considers:
- Number of outs
- Runner speed
- Batter power 
- Hit quality/type
- Game situation
- Real baseball base-running statistics

The goal is to replace the overly conservative static probabilities with dynamic,
intelligent decisions that reflect actual baseball base-running behavior.
"""

import numpy as np
import logging
from typing import Dict, Tuple, Optional, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class BaseRunningContext:
    """Context for base-running decisions"""
    outs: int
    inning: int
    bases: list  # [R1, R2, R3] as boolean
    batter_id: int
    pitcher_id: int
    event_code: int
    game_state: Dict[str, Any]
    
class IntelligentBaseRunner:
    """
    Intelligent base-running engine that makes contextual decisions based on:
    - Real MLB base advancement statistics 
    - Player speed ratings
    - Game situation factors
    - Hit type and quality
    """
    
    def __init__(self):
        """Initialize with realistic base-running probabilities"""
        # More realistic base-running probabilities based on MLB data
        self.base_running_probs = self._initialize_realistic_probabilities()
        self.speed_adjustments = self._initialize_speed_adjustments()
        self.outs_adjustments = self._initialize_outs_adjustments()
        self.inning_adjustments = self._initialize_inning_adjustments()
        
    def _initialize_realistic_probabilities(self) -> Dict[str, float]:
        """
        Initialize realistic base-running probabilities based on 2024-2025
        Statcast ground-truth analysis.
        """
        return {
            # Singles — verified against Statcast 2024-2025
            'R1_TO_3B_ON_SINGLE': 0.28,  # Real: ~28% of R1 advance to 3B on single
            'R2_SCORES_ON_SINGLE': 0.62,  # Real: 61.6% (Statcast verified)
            'R3_SCORES_ON_SINGLE': 0.99,  # Real: 99.3% (Statcast verified)

            # Doubles — verified against Statcast 2024-2025
            'R1_SCORES_ON_DOUBLE': 0.38,  # Real: 37.5% (Statcast verified)
            'R2_SCORES_ON_DOUBLE': 0.98,  # Real: 98.5% (Statcast verified)
            'R3_SCORES_ON_DOUBLE': 1.00,  # Real: 100% (Statcast verified)

            # Triples — virtually everyone scores
            'R1_SCORES_ON_TRIPLE': 0.98,
            'R2_SCORES_ON_TRIPLE': 0.99,
            'R3_SCORES_ON_TRIPLE': 1.00,

            # Outs — sac fly and productive outs
            'R1_ADVANCE_ON_OUT': 0.12,   # Productive outs: ~12%
            'R2_ADVANCE_ON_OUT': 0.22,   # Tag-up / advance: ~22%
            'R3_SCORES_ON_OUT': 0.62,    # Real: 62.3% sac fly rate <2 outs (Statcast)

            # Walks/HBP — force advancement only
            'R1_TO_2B_ON_WALK': 1.00,    # Forced
            'R2_TO_3B_ON_WALK_WITH_R1': 1.00,  # Forced with R1
            'R3_SCORES_ON_WALK_BASES_LOADED': 1.00,  # Forced

            # Errors — generous advancement on errors
            'R1_TO_3B_ON_ERROR': 0.55,
            'R2_SCORES_ON_ERROR': 0.80,
            'R3_SCORES_ON_ERROR': 0.95,
        }
    
    def _initialize_speed_adjustments(self) -> Dict[str, Dict[str, float]]:
        """
        Initialize speed-based adjustments to base-running probabilities.
        Real data shows meaningful speed differences in advancement rates.
        """
        return {
            'fast': {  # Speed > 75th percentile (sprint speed > 28 ft/s)
                'advancement_bonus': 0.12,
                'scoring_bonus': 0.10,
                'aggression_factor': 1.15,
            },
            'average': {  # Speed 25th-75th percentile
                'advancement_bonus': 0.0,
                'scoring_bonus': 0.0,
                'aggression_factor': 1.0,
            },
            'slow': {  # Speed < 25th percentile (sprint speed < 26 ft/s)
                'advancement_bonus': -0.10,
                'scoring_bonus': -0.08,
                'aggression_factor': 0.88,
            }
        }
    
    def _initialize_outs_adjustments(self) -> Dict[int, Dict[str, float]]:
        """
        Initialize outs-based adjustments. Moderate aggression with 2 outs.
        """
        return {
            0: {  # 0 outs - conservative
                'aggression_factor': 0.96,  # Slightly reduced from 0.95
                'scoring_bonus': -0.03,     # Reduced penalty from -0.05
            },
            1: {  # 1 out - normal
                'aggression_factor': 1.0,
                'scoring_bonus': 0.0,
            },
            2: {  # 2 outs - more aggressive but not excessive
                'aggression_factor': 1.12,  # Reduced from 1.20 to 1.12
                'scoring_bonus': 0.08,      # Reduced from 0.15 to 0.08
            }
        }
    
    def _initialize_inning_adjustments(self) -> Dict[str, Dict[str, float]]:
        """
        Initialize inning-based adjustments. Moderate aggression in late games.
        """
        return {
            'early': {  # Innings 1-6
                'aggression_factor': 1.0,
            },
            'late': {   # Innings 7-9
                'aggression_factor': 1.04,  # Reduced from 1.08 to 1.04
            },
            'extra': {  # Extra innings
                'aggression_factor': 1.08,  # Reduced from 1.15 to 1.08
            }
        }
    
    def get_runner_speed_category(self, player_id: int, player_cache: Dict) -> str:
        """
        Determine runner speed category from player stats.
        
        Args:
            player_id: ID of the runner
            player_cache: Player statistics cache
            
        Returns:
            'fast', 'average', or 'slow'
        """
        try:
            player_info = player_cache.get(player_id, {})
            
            # First check if we have integrated speed_stats data
            speed_stats = player_info.get('speed_stats', {})
            if speed_stats and speed_stats.get('has_speed_data'):
                # Use the new integrated speed data
                speed_category = speed_stats.get('speed_category', 'average')
                logger.debug(f"Player {player_id} speed category from integrated data: {speed_category}")
                return speed_category
            
            # Fallback to calculating from traditional stats
            stats = player_info.get('stats', {})
            adv_stats = player_info.get('stats_adv', {})
            
            # Calculate speed score from available stats
            speed_score = 50  # Default to average
            
            # Stolen base success rate and attempts (higher = faster)
            sb = stats.get('SB', 0)
            cs = stats.get('CS', 0) 
            if sb + cs > 0:
                sb_success_rate = sb / (sb + cs)
                speed_score += (sb_success_rate - 0.75) * 40  # Adjust based on success rate
                speed_score += min(sb * 2, 20)  # More attempts = faster (capped)
            
            # Triples rate (higher = faster)  
            triples = stats.get('3B', 0)
            games = stats.get('G', 1)
            if games > 0:
                triple_rate = triples / games
                speed_score += triple_rate * 200  # Triples strongly correlate with speed
                
            # Infield hit rate if available
            if 'IF_H' in adv_stats:
                infield_hits = adv_stats.get('IF_H', 0)
                hits = stats.get('H', 1)
                if hits > 0:
                    if_rate = infield_hits / hits
                    speed_score += if_rate * 30
            
            # Sprint speed if available (ft/sec) - legacy format
            if 'Sprint_Speed' in adv_stats:
                sprint_speed = adv_stats.get('Sprint_Speed', 27.0)  # Average is ~27 ft/sec
                speed_score = (sprint_speed - 27.0) * 10 + 50
            
            # Categorize based on speed score
            if speed_score >= 65:
                return 'fast'
            elif speed_score <= 35:
                return 'slow'
            else:
                return 'average'
                
        except Exception as e:
            logger.debug(f"Error determining speed for player {player_id}: {e}")
            return 'average'
    
    def get_batter_power_category(self, player_id: int, player_cache: Dict) -> str:
        """
        Determine batter power category - affects likelihood of extra bases on hits.
        
        Args:
            player_id: ID of the batter  
            player_cache: Player statistics cache
            
        Returns:
            'power', 'average', or 'contact'
        """
        try:
            player_info = player_cache.get(player_id, {})
            stats = player_info.get('stats', {})
            
            # Calculate power score
            power_score = 50  # Default to average
            
            # Home run rate
            hr = stats.get('HR', 0)
            ab = stats.get('AB', 1) 
            if ab > 0:
                hr_rate = hr / ab
                power_score += hr_rate * 500  # HR rate strongly indicates power
            
            # Slugging percentage
            slg = stats.get('SLG', 0.400)
            power_score += (slg - 0.400) * 100
            
            # ISO (Isolated Power)
            iso = stats.get('ISO_CALC', slg - stats.get('AVG', 0.250))
            power_score += (iso - 0.150) * 200
            
            # Categorize
            if power_score >= 65:
                return 'power'
            elif power_score <= 35:
                return 'contact'  
            else:
                return 'average'
                
        except Exception as e:
            logger.debug(f"Error determining power for batter {player_id}: {e}")
            return 'average'
    
    def get_runner_aggressiveness(self, player_id: int, player_cache: Dict) -> str:
        """
        Determine runner aggressiveness from integrated baserunning data.
        
        Args:
            player_id: ID of the runner
            player_cache: Player statistics cache
            
        Returns:
            'aggressive', 'average', or 'conservative'
        """
        try:
            player_info = player_cache.get(player_id, {})
            
            # Check if we have integrated speed_stats with baserunning data
            speed_stats = player_info.get('speed_stats', {})
            if speed_stats and speed_stats.get('has_baserunning_data'):
                aggressiveness = speed_stats.get('baserunning_aggressiveness', 'average')
                logger.debug(f"Player {player_id} aggressiveness from integrated data: {aggressiveness}")
                return aggressiveness
            
            # Fallback to calculating from traditional stats
            stats = player_info.get('stats', {})
            
            # Calculate aggressiveness score from available stats
            aggression_score = 50  # Default to average
            
            # Stolen base attempts (higher = more aggressive)
            sb = stats.get('SB', 0)
            cs = stats.get('CS', 0)
            total_attempts = sb + cs
            games = stats.get('G', 1)
            
            if games > 0:
                attempt_rate = total_attempts / games
                aggression_score += attempt_rate * 100  # More attempts = more aggressive
            
            # Being caught stealing (higher = more aggressive, willing to take risks)
            if total_attempts > 0:
                caught_rate = cs / total_attempts
                aggression_score += caught_rate * 20  # Some CS indicates willingness to take risks
            
            # Categorize based on aggression score
            if aggression_score >= 65:
                return 'aggressive'
            elif aggression_score <= 35:
                return 'conservative'
            else:
                return 'average'
                
        except Exception as e:
            logger.debug(f"Error determining aggressiveness for player {player_id}: {e}")
            return 'average'
    
    def get_speed_adjustment_factor(self, player_id: int, player_cache: Dict) -> float:
        """
        Get comprehensive speed adjustment factor from integrated data.
        
        Args:
            player_id: ID of the player
            player_cache: Player statistics cache
            
        Returns:
            Multiplier for base advancement probabilities (0.8-1.2 range)
        """
        try:
            player_info = player_cache.get(player_id, {})
            speed_stats = player_info.get('speed_stats', {})
            
            if speed_stats and speed_stats.get('has_speed_data'):
                # Use speed rating (0-100) to create adjustment factor
                speed_rating = speed_stats.get('speed_rating', 50)
                
                # Convert rating to adjustment factor (50 = 1.0, 100 = 1.25, 0 = 0.75)
                adjustment_factor = 0.75 + (speed_rating / 100) * 0.5
                
                # Additional boost for very fast players
                if speed_stats.get('is_fast'):
                    adjustment_factor *= 1.05
                elif speed_stats.get('is_slow'):
                    adjustment_factor *= 0.95
                
                logger.debug(f"Player {player_id} speed adjustment from integrated data: {adjustment_factor:.3f}")
                return max(0.75, min(1.25, adjustment_factor))  # Clamp to reasonable range
            
            # Fallback to speed category lookup
            speed_category = self.get_runner_speed_category(player_id, player_cache)
            speed_adj = self.speed_adjustments.get(speed_category, self.speed_adjustments['average'])
            return speed_adj.get('aggression_factor', 1.0)
            
        except Exception as e:
            logger.debug(f"Error getting speed adjustment for player {player_id}: {e}")
            return 1.0
    
    def calculate_context_adjustments(self, context: BaseRunningContext) -> Dict[str, float]:
        """
        Calculate all contextual adjustments to base-running probabilities.
        
        Args:
            context: Current game context
            
        Returns:
            Dictionary of adjustment factors
        """
        adjustments = {
            'aggression_factor': 1.0,
            'advancement_bonus': 0.0,
            'scoring_bonus': 0.0,
        }
        
        # Outs adjustment  
        outs_adj = self.outs_adjustments.get(context.outs, self.outs_adjustments[1])
        adjustments['aggression_factor'] *= outs_adj['aggression_factor']
        adjustments['scoring_bonus'] += outs_adj['scoring_bonus']
        
        # Inning adjustment
        if context.inning <= 6:
            inning_type = 'early'
        elif context.inning <= 9:
            inning_type = 'late'
        else:
            inning_type = 'extra'
            
        inning_adj = self.inning_adjustments[inning_type]
        adjustments['aggression_factor'] *= inning_adj['aggression_factor']
        
        return adjustments
        
    def get_intelligent_base_advancement(self, context: BaseRunningContext, 
                                       player_cache: Dict) -> Tuple[list, int]:
        """
        Calculate intelligent base advancement for all runners.
        
        Args:
            context: Game context for the play
            player_cache: Player statistics cache
            
        Returns:
            Tuple of (runner_destinations, runs_scored)
            runner_destinations: List of destinations for [batter, R1, R2, R3] 
                where -1 = out, 0 = not on base, 1-4 = base/home
            runs_scored: Number of runs scored on the play
        """
        try:
            # Initialize runner destinations: [batter, R1, R2, R3]
            runner_dest = [-1, -1, -1, -1]  
            r1_start, r2_start, r3_start = context.bases
            
            # Get contextual adjustments
            adjustments = self.calculate_context_adjustments(context)
            
            # Get batter power (affects hit "quality") - reduced impact
            batter_power = self.get_batter_power_category(context.batter_id, player_cache)
            power_bonus = 0.03 if batter_power == 'power' else 0.0 if batter_power == 'average' else -0.02
            
            # Handle different event types
            if context.event_code == 0:  # Single
                runner_dest = self._handle_single(context, player_cache, adjustments, power_bonus)
            elif context.event_code == 1:  # Double  
                runner_dest = self._handle_double(context, player_cache, adjustments, power_bonus)
            elif context.event_code == 2:  # Triple
                runner_dest = self._handle_triple(context, player_cache, adjustments)
            elif context.event_code == 3:  # Home Run
                runner_dest = self._handle_home_run(context)
            elif context.event_code == 4:  # Walk/HBP
                runner_dest = self._handle_walk(context)
            elif context.event_code == 5:  # Strikeout
                runner_dest = self._handle_strikeout(context)
            elif context.event_code == 6:  # Field Out
                runner_dest = self._handle_field_out(context, player_cache, adjustments)
            elif context.event_code == 7:  # Double Play
                runner_dest = self._handle_double_play(context, adjustments)
            elif context.event_code == 8:  # Error
                runner_dest = self._handle_error(context, player_cache, adjustments)
            else:
                # Default conservative behavior for unknown events
                runner_dest = self._handle_default(context)
            
            # Calculate runs scored
            runs_scored = sum(1 for dest in runner_dest[1:] if dest == 4)
            
            # Log enhanced speed data usage for debugging
            self._log_speed_data_usage(context, player_cache, runner_dest)
            
            logger.debug(f"Intelligent baserunning: Event {context.event_code}, "
                        f"Bases {context.bases} -> Dest {runner_dest}, Runs: {runs_scored}")
            
            return runner_dest, runs_scored
            
        except Exception as e:
            logger.error(f"Error in intelligent base advancement: {e}")
            # Fall back to conservative default
            return self._handle_default(context), 0
    
    def _handle_single(self, context: BaseRunningContext, player_cache: Dict,
                      adjustments: Dict, power_bonus: float) -> list:
        """Handle base advancement on singles with intelligent logic."""
        runner_dest = [-1, -1, -1, -1]
        r1_start, r2_start, r3_start = context.bases
        
        # Batter reaches first
        runner_dest[0] = 1
        
        # Runner on 3rd almost always scores on single
        if r3_start:
            prob = self.base_running_probs['R3_SCORES_ON_SINGLE']
            prob *= adjustments['aggression_factor']
            prob += adjustments['scoring_bonus']
            runner_dest[3] = 4 if np.random.rand() < min(prob, 0.99) else 3
        
        # Runner on 2nd - much more likely to score than current 65%
        if r2_start:
            # Get runner speed
            r2_player_id = context.game_state.get('baserunners', [None, None, None])[1]
            if r2_player_id:
                # Use new speed adjustment method for more accurate speed factors
                speed_factor = self.get_speed_adjustment_factor(r2_player_id, player_cache)
                aggressiveness = self.get_runner_aggressiveness(r2_player_id, player_cache)
                
                prob = self.base_running_probs['R2_SCORES_ON_SINGLE']
                prob *= speed_factor  # Direct speed multiplier
                prob += power_bonus  # Hit quality bonus
                prob *= adjustments['aggression_factor']
                prob += adjustments['scoring_bonus']
                
                # Aggressiveness bonus - reduced to be more realistic
                if aggressiveness == 'aggressive':
                    prob += 0.05  # Reduced from 0.08 to 0.05
                elif aggressiveness == 'conservative':
                    prob -= 0.03  # Reduced penalty from -0.05 to -0.03
                
                runner_dest[2] = 4 if np.random.rand() < min(prob, 0.95) else 3
            else:
                # No runner info, use base probability
                prob = self.base_running_probs['R2_SCORES_ON_SINGLE'] * adjustments['aggression_factor']
                runner_dest[2] = 4 if np.random.rand() < prob else 3
        
        # Runner on 1st - much more likely to reach 3rd than current 25%
        if r1_start:
            # Get runner speed
            r1_player_id = context.game_state.get('baserunners', [None, None, None])[0]
            if r1_player_id:
                # Use new speed adjustment method for more accurate speed factors
                speed_factor = self.get_speed_adjustment_factor(r1_player_id, player_cache)
                aggressiveness = self.get_runner_aggressiveness(r1_player_id, player_cache)
                
                prob = self.base_running_probs['R1_TO_3B_ON_SINGLE']
                prob *= speed_factor  # Direct speed multiplier
                prob += power_bonus  # Hit quality bonus
                prob *= adjustments['aggression_factor']
                
                # Aggressiveness bonus - reduced for first to third advancement
                if aggressiveness == 'aggressive':
                    prob += 0.06  # Reduced from 0.12 to 0.06
                elif aggressiveness == 'conservative':
                    prob -= 0.04  # Reduced from -0.08 to -0.04
                
                runner_dest[1] = 3 if np.random.rand() < min(prob, 0.85) else 2
            else:
                # No runner info, use base probability  
                prob = self.base_running_probs['R1_TO_3B_ON_SINGLE'] * adjustments['aggression_factor']
                runner_dest[1] = 3 if np.random.rand() < prob else 2
        
        return runner_dest
    
    def _handle_double(self, context: BaseRunningContext, player_cache: Dict,
                      adjustments: Dict, power_bonus: float) -> list:
        """Handle base advancement on doubles with intelligent logic."""
        runner_dest = [-1, -1, -1, -1]
        r1_start, r2_start, r3_start = context.bases
        
        # Batter reaches second
        runner_dest[0] = 2
        
        # Runner on 3rd almost always scores
        if r3_start:
            prob = self.base_running_probs['R3_SCORES_ON_DOUBLE']
            runner_dest[3] = 4 if np.random.rand() < prob else 3
        
        # Runner on 2nd almost always scores (currently too low at 90%)
        if r2_start:
            r2_player_id = context.game_state.get('baserunners', [None, None, None])[1]
            if r2_player_id:
                # Use new speed adjustment method
                speed_factor = self.get_speed_adjustment_factor(r2_player_id, player_cache)
                aggressiveness = self.get_runner_aggressiveness(r2_player_id, player_cache)
                
                prob = self.base_running_probs['R2_SCORES_ON_DOUBLE']
                prob *= speed_factor
                prob *= adjustments['aggression_factor']
                prob += adjustments['scoring_bonus']
                
                # Aggressiveness bonus - reduced for double scoring
                if aggressiveness == 'aggressive':
                    prob += 0.03  # Reduced from 0.05 to 0.03
                elif aggressiveness == 'conservative':
                    prob -= 0.02  # Reduced from -0.03 to -0.02
                
                runner_dest[2] = 4 if np.random.rand() < min(prob, 0.98) else 3
            else:
                prob = self.base_running_probs['R2_SCORES_ON_DOUBLE'] * adjustments['aggression_factor']
                runner_dest[2] = 4 if np.random.rand() < prob else 3
        
        # Runner on 1st should almost always score (currently WAY too low at 40%!)
        if r1_start:
            r1_player_id = context.game_state.get('baserunners', [None, None, None])[0]
            if r1_player_id:
                # Use new speed adjustment method
                speed_factor = self.get_speed_adjustment_factor(r1_player_id, player_cache)
                aggressiveness = self.get_runner_aggressiveness(r1_player_id, player_cache)
                
                prob = self.base_running_probs['R1_SCORES_ON_DOUBLE']
                prob *= speed_factor
                prob += power_bonus  # Doubles by power hitters often go further
                prob *= adjustments['aggression_factor']
                prob += adjustments['scoring_bonus']
                
                # Aggressiveness bonus - reduced for first scoring on double
                if aggressiveness == 'aggressive':
                    prob += 0.05  # Reduced from 0.10 to 0.05
                elif aggressiveness == 'conservative':
                    prob -= 0.04  # Reduced from -0.06 to -0.04
                
                runner_dest[1] = 4 if np.random.rand() < min(prob, 0.95) else 3
            else:
                prob = self.base_running_probs['R1_SCORES_ON_DOUBLE'] * adjustments['aggression_factor']
                runner_dest[1] = 4 if np.random.rand() < prob else 3
        
        return runner_dest
    
    def _handle_triple(self, context: BaseRunningContext, player_cache: Dict,
                      adjustments: Dict) -> list:
        """Handle base advancement on triples - almost everyone scores."""
        runner_dest = [-1, -1, -1, -1]
        r1_start, r2_start, r3_start = context.bases
        
        # Batter reaches third
        runner_dest[0] = 3
        
        # All runners score on triples (very high probability)
        if r3_start:
            runner_dest[3] = 4
        if r2_start:
            runner_dest[2] = 4
        if r1_start:
            runner_dest[1] = 4
            
        return runner_dest
    
    def _handle_home_run(self, context: BaseRunningContext) -> list:
        """Handle home runs - everyone scores."""
        runner_dest = [-1, -1, -1, -1]
        r1_start, r2_start, r3_start = context.bases
        
        # Everyone scores including batter
        runner_dest[0] = 4  # Batter
        if r1_start:
            runner_dest[1] = 4
        if r2_start:
            runner_dest[2] = 4
        if r3_start:
            runner_dest[3] = 4
            
        return runner_dest
    
    def _handle_walk(self, context: BaseRunningContext) -> list:
        """Handle walks/HBP with force advancement logic."""
        runner_dest = [-1, -1, -1, -1]
        r1_start, r2_start, r3_start = context.bases
        
        # Batter takes first
        runner_dest[0] = 1
        
        # Force advancement logic
        if r1_start:
            runner_dest[1] = 2  # R1 forced to 2nd
            if r2_start:
                runner_dest[2] = 3  # R2 forced to 3rd
                if r3_start:
                    runner_dest[3] = 4  # R3 forced home (bases loaded walk)
                else:
                    runner_dest[3] = -1  # No one on 3rd
            else:
                runner_dest[2] = -1  # No one on 2nd
                if r3_start:
                    runner_dest[3] = 3  # R3 stays
                else:
                    runner_dest[3] = -1
        else:
            runner_dest[1] = -1  # No one on 1st to force
            if r2_start:
                runner_dest[2] = 2  # R2 stays
            else:
                runner_dest[2] = -1
            if r3_start:
                runner_dest[3] = 3  # R3 stays  
            else:
                runner_dest[3] = -1
                
        return runner_dest
    
    def _handle_strikeout(self, context: BaseRunningContext) -> list:
        """Handle strikeouts - runners stay unless stealing."""
        runner_dest = [-1, -1, -1, -1]
        r1_start, r2_start, r3_start = context.bases
        
        # Batter is out
        runner_dest[0] = -1
        
        # Runners generally stay (simplified - no stealing logic here)
        if r1_start:
            runner_dest[1] = 1
        if r2_start:
            runner_dest[2] = 2
        if r3_start:
            runner_dest[3] = 3
            
        return runner_dest
    
    def _handle_field_out(self, context: BaseRunningContext, player_cache: Dict,
                         adjustments: Dict) -> list:
        """Handle field outs with more aggressive advancement."""
        runner_dest = [-1, -1, -1, -1]
        r1_start, r2_start, r3_start = context.bases
        
        # Batter is out
        runner_dest[0] = -1
        
        # More aggressive advancement on outs, especially with 2 outs
        if r3_start:
            prob = self.base_running_probs['R3_SCORES_ON_OUT']
            prob *= adjustments['aggression_factor']
            prob += adjustments['scoring_bonus']
            runner_dest[3] = 4 if np.random.rand() < min(prob, 0.95) else 3
        
        if r2_start:
            prob = self.base_running_probs['R2_ADVANCE_ON_OUT']  
            prob *= adjustments['aggression_factor']
            runner_dest[2] = 3 if np.random.rand() < prob else 2
        
        if r1_start:
            prob = self.base_running_probs['R1_ADVANCE_ON_OUT']
            prob *= adjustments['aggression_factor']
            runner_dest[1] = 2 if np.random.rand() < prob else 1
            
        return runner_dest
    
    def _handle_double_play(self, context: BaseRunningContext, adjustments: Dict) -> list:
        """Handle double plays."""
        runner_dest = [-1, -1, -1, -1]
        r1_start, r2_start, r3_start = context.bases
        
        # Batter out, runner on 1st out (typical 6-4-3 DP)
        runner_dest[0] = -1
        if r1_start:
            runner_dest[1] = -1
        
        # Other runners may advance
        if r2_start:
            runner_dest[2] = 3  # R2 advances to 3rd
        if r3_start:
            # R3 can score on DP if not a line drive DP
            prob = 0.75 * adjustments['aggression_factor']  
            runner_dest[3] = 4 if np.random.rand() < prob else 3
            
        return runner_dest
    
    def _handle_error(self, context: BaseRunningContext, player_cache: Dict,
                     adjustments: Dict) -> list:
        """Handle errors with aggressive advancement."""
        runner_dest = [-1, -1, -1, -1]
        r1_start, r2_start, r3_start = context.bases
        
        # Batter reaches first (or further) on error
        runner_dest[0] = 1  # Conservative default - could reach 2nd on some errors
        
        # Very aggressive advancement on errors
        if r3_start:
            prob = self.base_running_probs['R3_SCORES_ON_ERROR'] * adjustments['aggression_factor']
            runner_dest[3] = 4 if np.random.rand() < prob else 3
            
        if r2_start:
            prob = self.base_running_probs['R2_SCORES_ON_ERROR'] * adjustments['aggression_factor']
            runner_dest[2] = 4 if np.random.rand() < prob else 3
            
        if r1_start:
            prob = self.base_running_probs['R1_TO_3B_ON_ERROR'] * adjustments['aggression_factor']
            runner_dest[1] = 3 if np.random.rand() < prob else 2
            
        return runner_dest
    
    def _handle_default(self, context: BaseRunningContext) -> list:
        """Default conservative behavior for unknown events."""
        runner_dest = [-1, -1, -1, -1]
        r1_start, r2_start, r3_start = context.bases
        
        # Very conservative - runners stay
        runner_dest[0] = -1  # Batter out by default
        if r1_start:
            runner_dest[1] = 1
        if r2_start:
            runner_dest[2] = 2
        if r3_start:
            runner_dest[3] = 3
            
        return runner_dest
    
    def _log_speed_data_usage(self, context: BaseRunningContext, player_cache: Dict, runner_dest: list):
        """Log usage of enhanced speed data for debugging and verification."""
        try:
            baserunners = context.game_state.get('baserunners', [None, None, None])
            
            for i, player_id in enumerate(baserunners):
                if player_id and context.bases[i]:  # Runner on this base
                    player_info = player_cache.get(player_id, {})
                    speed_stats = player_info.get('speed_stats', {})
                    
                    if speed_stats:
                        base_name = ['1st', '2nd', '3rd'][i]
                        dest = runner_dest[i + 1]
                        action = 'scored' if dest == 4 else f'to {dest}B' if dest > 0 else 'out'
                        
                        speed_info = []
                        if speed_stats.get('has_speed_data'):
                            sprint_speed = speed_stats.get('sprint_speed')
                            speed_rating = speed_stats.get('speed_rating', 50)
                            speed_info.append(f"sprint: {sprint_speed:.1f}ft/s")
                            speed_info.append(f"rating: {speed_rating}")
                        
                        if speed_stats.get('has_baserunning_data'):
                            br_value = speed_stats.get('baserunning_value', 0)
                            aggressiveness = speed_stats.get('baserunning_aggressiveness', 'average')
                            speed_info.append(f"br_value: {br_value:.2f}")
                            speed_info.append(f"aggr: {aggressiveness}")
                        
                        if speed_info:
                            logger.info(f"Enhanced Speed Data - R{i+1} (ID:{player_id}) on {base_name} {action}: {', '.join(speed_info)}")
                        
        except Exception as e:
            logger.debug(f"Error logging speed data usage: {e}")

    def apply_intelligent_baserunning(self, event_code: int, current_state: Dict,
                                    batter_id: int, pitcher_id: int,
                                    player_cache: Dict, inning_num: int = 1) -> Dict:
        """
        Main interface for applying intelligent base-running to game state updates.
        
        Args:
            event_code: Type of event (0=single, 1=double, etc.)
            current_state: Current game state {'outs': int, 'bases': [bool, bool, bool], 'runs': int}
            batter_id: ID of current batter
            pitcher_id: ID of current pitcher
            player_cache: Player statistics cache
            inning_num: Current inning number
            
        Returns:
            Updated game state with intelligent base-running applied
        """
        try:
            # Create context
            context = BaseRunningContext(
                outs=current_state['outs'],
                inning=inning_num,
                bases=current_state['bases'].copy(),
                batter_id=batter_id,
                pitcher_id=pitcher_id,
                event_code=event_code,
                game_state={
                    'baserunners': current_state.get('baserunners', [None, None, None])
                }
            )
            
            # Get intelligent base advancement
            runner_destinations, runs_scored = self.get_intelligent_base_advancement(context, player_cache)
            
            # Apply results to new state
            new_state = {
                'outs': current_state['outs'],
                'bases': [0, 0, 0],
                'runs': current_state['runs'] + runs_scored
            }
            
            # Update base occupancy based on destinations
            # runner_destinations = [batter, R1, R2, R3]
            for i, dest in enumerate(runner_destinations):
                if dest in [1, 2, 3]:  # On base (not out or scored)
                    new_state['bases'][dest - 1] = 1
            
            logger.debug(f"Applied intelligent baserunning: {current_state} -> {new_state}")
            return new_state
            
        except Exception as e:
            logger.error(f"Error applying intelligent baserunning: {e}")
            # Fallback to original state with minimal change
            new_state = current_state.copy()
            new_state['bases'] = current_state['bases'].copy()
            return new_state


# Create global instance for easy import
intelligent_baserunner = IntelligentBaseRunner()
