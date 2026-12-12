"""
Checkpoint Module - Safety net for training

Components:
- Manager: Save/restore model checkpoints
- Rollback: Auto-rollback on quality drop
- Diff: Analyze what changed between checkpoints
"""

from .manager import CheckpointManager, Checkpoint
from .rollback import RollbackController, RollbackReason
from .diff import CheckpointDiff, DiffAnalysis

__all__ = [
    'CheckpointManager', 'Checkpoint',
    'RollbackController', 'RollbackReason',
    'CheckpointDiff', 'DiffAnalysis'
]
