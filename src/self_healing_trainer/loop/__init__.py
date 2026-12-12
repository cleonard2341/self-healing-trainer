"""
Loop Module - The training loop

Components:
- Incremental: Small batch training with constant evaluation
- Adaptive: Adjust learning rate based on feedback
- Orchestrator: Ties everything together
"""

from .incremental import IncrementalTrainer, TrainStep, StepResult
from .adaptive import AdaptiveLR, LRDecision, LRStrategy
from .orchestrator import Orchestrator, TrainingConfig, TrainingResult, quick_train

__all__ = [
    'IncrementalTrainer', 'TrainStep', 'StepResult',
    'AdaptiveLR', 'LRDecision', 'LRStrategy',
    'Orchestrator', 'TrainingConfig', 'TrainingResult', 'quick_train'
]
