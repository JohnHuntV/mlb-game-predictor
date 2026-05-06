"""Legacy v2 pipeline interface — dataclass shim.

Historical context
------------------
The original v2 simulator was a 3-stage generative pipeline operating
*per pitch*: Stage 1 generated pitch characteristics (velocity, spin,
location), Stage 2 generated batted-ball physics (exit velocity, launch
angle, spray angle), and Stage 3 produced the final outcome.

That architecture was replaced by the v3 ``PAOutcomePipeline``
(``pa_outcome_pipeline.py``) which models plate-appearance outcomes
*directly* from a 7-class LightGBM softmax — yielding ~equal accuracy
at roughly 1000× the throughput.

What remains here
-----------------
``PAOutcomePipeline`` re-implements the same call-site interface used
by ``game_simulator_v2.simulate_pa`` (e.g. ``predict_pitch_characteristics``,
``predict_plate_discipline``), so the simulator code did not need
to change. The only thing the simulator still imports from this module
is the original set of typed dataclasses used to pass intermediate
predictions between stages — preserved below verbatim so that v3
predictions remain backwards-compatible with anything that consumed
the v2 schema.

The full v2 pipeline implementation has been removed from this
showcase repo to keep the import graph clean. See git history of the
working repo for the original ~4000-line implementation.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class GameContext:
    """Game-state snapshot passed into each PA prediction call."""
    # Count state
    balls: int = 0
    strikes: int = 0
    outs_when_up: int = 0

    # Game situation
    inning: int = 1
    inning_topbot: str = "Top"

    # Players
    batter_id: Optional[int] = None
    pitcher_id: Optional[int] = None

    # Team context
    home_team: str = "UNK"

    # Defensive positioning
    if_fielding_alignment: str = "Standard"
    of_fielding_alignment: str = "Standard"

    # Sequence-aware context
    pitch_count_in_at_bat: int = 0
    consecutive_strikes: int = 0
    consecutive_balls: int = 0
    last_pitch_outcome: Optional[str] = None
    game_pitch_count: int = 0
    times_through_order: int = 1


@dataclass
class ComprehensivePitchPrediction:
    """Stage 1a: per-pitch physical characteristics (legacy v2 schema)."""
    pitch_type: str
    release_speed: float
    release_spin_rate: float
    spin_axis: float
    pfx_x: float
    pfx_z: float
    release_pos_x: float
    release_pos_y: float
    release_pos_z: float
    release_extension: float
    vx0: float
    vy0: float
    vz0: float
    ax: float
    ay: float
    az: float
    plate_x: float
    plate_z: float
    arm_angle: float = 0.0
    effective_speed: float = 0.0
    zone_rate: float = 0.0
    chase_rate: float = 0.0


@dataclass
class PlateDisciplinePrediction:
    """Stage 1b: batter response to a pitch."""
    description: str  # 'ball', 'called_strike', 'swinging_strike', 'foul', 'hit_into_play', ...
    outcome_type: str
    outcome_probabilities: Dict[str, float] = field(default_factory=dict)


@dataclass
class ComprehensivePhysicsPrediction:
    """Stage 2: batted-ball physics."""
    launch_speed: float
    launch_angle: float
    launch_speed_angle: float
    spray_angle: float
    hit_distance_sc: float
    hc_x: float
    hc_y: float


@dataclass
class ComprehensiveFinalOutcome:
    """Stage 3: expected outcome distribution."""
    events: str
    effective_speed: float
    estimated_ba_using_speedangle: float
    estimated_slg_using_speedangle: float
    estimated_woba_using_speedangle: float
    outcome_probabilities: Dict[str, float] = field(default_factory=dict)


# ── Stub kept for legacy import compatibility ────────────────────────
# Anything that tries to instantiate the v2 pipeline directly will get a
# clear error pointing them at the v3 replacement.
class ComprehensiveGenerativeStatcastPipeline:
    """Stub for the removed v2 pitch-by-pitch pipeline.

    Use :class:`pa_outcome_pipeline.PAOutcomePipeline` instead — it
    exposes the same interface (``predict_pitch_characteristics``,
    ``predict_plate_discipline``, ``set_game_context``, …) but operates
    at the plate-appearance level for ~1000× throughput.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "ComprehensiveGenerativeStatcastPipeline (v2) was removed from "
            "this showcase repo. Use pa_outcome_pipeline.PAOutcomePipeline "
            "instead — same interface, ~1000× faster."
        )
