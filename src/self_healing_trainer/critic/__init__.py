"""
Critic Module - Evaluates model outputs

Components:
- Scorer: Multi-dimensional quality scoring
- Comparator: Before/after quality comparison
- Diagnosis: Identifies why outputs are bad
"""

from .scorer import Scorer, Score, ScoringDimension
from .comparator import Comparator, ComparisonResult
from .diagnosis import Diagnoser, Diagnosis, Issue

__all__ = [
    'Scorer', 'Score', 'ScoringDimension',
    'Comparator', 'ComparisonResult',
    'Diagnoser', 'Diagnosis', 'Issue'
]
