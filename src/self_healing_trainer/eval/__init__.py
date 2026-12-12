"""
Eval Module - Evaluation suite for training

Components:
- Benchmarks: Standard tests to run before/after training
- Regression: Detect capability loss
- Drift: Detect personality/style drift
"""

from .benchmarks import BenchmarkSuite, BenchmarkResult, Benchmark
from .regression import RegressionDetector, RegressionReport, RegressionSeverity
from .drift import DriftDetector, DriftReport, DriftType, DriftSeverity

__all__ = [
    'BenchmarkSuite', 'BenchmarkResult', 'Benchmark',
    'RegressionDetector', 'RegressionReport', 'RegressionSeverity',
    'DriftDetector', 'DriftReport', 'DriftType', 'DriftSeverity'
]
