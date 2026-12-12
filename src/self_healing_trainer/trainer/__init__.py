"""
Trainer Module - Meta-trainer that guides training

Components:
- DataFilter: Filters good vs harmful training data
- Curriculum: Orders data from easy to hard
- Stopping: Detects overfitting, knows when to stop
"""

from .data_filter import DataFilter, DataQuality, FilterResult
from .curriculum import Curriculum, CurriculumStrategy
from .stopping import StoppingCriteria, StopReason, EarlyStopMonitor

__all__ = [
    'DataFilter', 'DataQuality', 'FilterResult',
    'Curriculum', 'CurriculumStrategy',
    'StoppingCriteria', 'StopReason', 'EarlyStopMonitor'
]
