"""
Three-Stage Baseball Prediction Model Package

This package contains a complete three-stage baseball prediction system built from the ground up
with perfect feature consistency between training and inference.

Architecture:
- Stage 1: Plate Discipline Model (21 features) - Predicts pitch-by-pitch outcomes
- Stage 2: Batted Ball Physics Model (24 features) - Predicts exit velocity and launch angle  
- Stage 3: Expected Outcome Model (25 features) - Predicts final game outcomes

Components:
- three_stage_architecture: Core feature definitions and data processing
- three_stage_trainer: Complete training system for all three stages
- three_stage_predictor: Inference system using trained models
- three_stage_data_loader: Specialized data loading for the architecture
- three_stage_game_simulator: Full game simulation with consistent features

Usage:
    from three_stage_model import ThreeStageTrainer, ThreeStagePredictor
    
    # Train models
    trainer = ThreeStageTrainer()
    trainer.train_all_models()
    
    # Use for prediction
    predictor = ThreeStagePredictor()
    predictor.load_models()
    outcome = predictor.predict_outcome(player_data, game_context)
"""

from .three_stage_architecture import (
    StatcastEventProcessor, 
    StageFeatureMapping, 
    EventMappings, 
    FeatureValidator
)

from .three_stage_trainer import ThreeStageTrainer
from .three_stage_predictor import ThreeStagePredictor  
from .three_stage_data_loader import ThreeStageDataLoader

# Legacy imports for backward compatibility
from .three_stage_simulator import (
    ThreeStageAtBatSimulator,
    AtBatContext,
    AtBatResult,
    PitchResult,
    BattedBallPhysics
)

__all__ = [
    # New Ground-Up Architecture
    'StatcastEventProcessor',
    'StageFeatureMapping', 
    'EventMappings',
    'FeatureValidator',
    'ThreeStageTrainer',
    'ThreeStagePredictor',
    'ThreeStageDataLoader',
    
    # Legacy Components (for backward compatibility)
    'ThreeStageAtBatSimulator',
    'AtBatContext',
    'AtBatResult', 
    'PitchResult',
    'BattedBallPhysics'
]

__version__ = "2.0.0"
