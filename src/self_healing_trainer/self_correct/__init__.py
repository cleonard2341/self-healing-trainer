"""
Self-Correct Module - Runtime self-correction

Components:
- GenerateCritique: Generate -> Critique -> Revise loop
- ConfidenceGate: Only output if confident enough
"""

from .generate_critique import SelfCritiquer, CritiqueResult, RevisionLoop
from .confidence_gate import ConfidenceGate, GateDecision, GateAction

__all__ = [
    'SelfCritiquer', 'CritiqueResult', 'RevisionLoop',
    'ConfidenceGate', 'GateDecision', 'GateAction'
]
