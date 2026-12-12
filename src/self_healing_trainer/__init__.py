"""
Self-Healing Meta-Trainer

A meta-learning framework that supervises model training and automatically
intervenes when it detects problems like overfitting, gradient explosion,
or catastrophic forgetting.

Installation:
    pip install self-healing-trainer

Quick Start (PyTorch):
    from self_healing_trainer import MetaTrainer, TrainingState, ActionType

    meta = MetaTrainer.load("meta_trainer_model.json")
    action = meta.decide(state)

    if action.action_type == ActionType.ROLLBACK:
        load_checkpoint(action.rollback_to_step)
    elif action.action_type == ActionType.REDUCE_LR:
        lr *= 0.5

Quick Start (HuggingFace):
    from self_healing_trainer.callbacks import MetaTrainerCallback
    from transformers import Trainer

    trainer = Trainer(
        model=model,
        args=training_args,
        callbacks=[MetaTrainerCallback()]
    )
"""

# Core components
from .critic import Scorer, Comparator, Diagnoser, Score, ComparisonResult, Diagnosis
from .trainer import DataFilter, Curriculum, CurriculumStrategy, EarlyStopMonitor, StoppingCriteria
from .checkpoint import CheckpointManager, RollbackController, CheckpointDiff
from .self_correct import SelfCritiquer, ConfidenceGate, RevisionLoop
from .eval import BenchmarkSuite, RegressionDetector, DriftDetector

# Data loading
from .data import BatchLoader, TrainingExample, BatchInfo

# Meta-trainer (learns HOW to train)
from .meta_trainer import (
    MetaTrainer,
    TrainingState,
    TrainingAction,
    ActionType,
    TrainingScenario,
    ScenarioType,
    TrajectoryGenerator
)

# Training loop
from .loop import Orchestrator, TrainingConfig, TrainingResult, IncrementalTrainer, AdaptiveLR

# Callbacks for framework integration
try:
    from .callbacks import MetaTrainerCallback
    HAS_CALLBACKS = True
except ImportError:
    HAS_CALLBACKS = False
    MetaTrainerCallback = None

__version__ = "1.0.2"

__all__ = [
    # Critic
    'Scorer', 'Comparator', 'Diagnoser', 'Score', 'ComparisonResult', 'Diagnosis',

    # Trainer
    'DataFilter', 'Curriculum', 'CurriculumStrategy', 'EarlyStopMonitor', 'StoppingCriteria',

    # Checkpoint
    'CheckpointManager', 'RollbackController', 'CheckpointDiff',

    # Self-correct
    'SelfCritiquer', 'ConfidenceGate', 'RevisionLoop',

    # Eval
    'BenchmarkSuite', 'RegressionDetector', 'DriftDetector',

    # Data
    'BatchLoader', 'TrainingExample', 'BatchInfo',

    # Meta-trainer
    'MetaTrainer', 'TrainingState', 'TrainingAction', 'ActionType',
    'TrainingScenario', 'ScenarioType', 'TrajectoryGenerator',

    # Loop
    'Orchestrator', 'TrainingConfig', 'TrainingResult', 'IncrementalTrainer', 'AdaptiveLR',

    # Callbacks
    'MetaTrainerCallback'
]
