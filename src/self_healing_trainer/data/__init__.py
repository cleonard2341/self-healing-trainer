"""
Data module - Handles loading and managing training data batches.
"""

from pathlib import Path

from .loader import BatchLoader, TrainingExample, BatchInfo


def sample_data_dir() -> Path:
    """Return the directory of packaged sample JSONL batches."""
    return Path(__file__).resolve().parent / "samples"


__all__ = ["BatchLoader", "TrainingExample", "BatchInfo", "sample_data_dir"]
