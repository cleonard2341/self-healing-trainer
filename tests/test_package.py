"""Package layout, public imports, and packaged sample data."""

from pathlib import Path

import self_healing_trainer
from self_healing_trainer import (
    ActionType,
    AdaptiveLR,
    BatchLoader,
    BenchmarkSuite,
    CheckpointManager,
    ConfidenceGate,
    Curriculum,
    DataFilter,
    DriftDetector,
    EarlyStopMonitor,
    IncrementalTrainer,
    MetaTrainer,
    Orchestrator,
    RegressionDetector,
    RollbackController,
    Scorer,
    SelfCritiquer,
    TrainingState,
    TrajectoryGenerator,
)
from self_healing_trainer.data import sample_data_dir


def test_version_matches_project():
    assert self_healing_trainer.__version__ == "1.0.2"


def test_public_api_imports():
    assert MetaTrainer is not None
    assert TrainingState is not None
    assert ActionType.ROLLBACK.value == "rollback"
    assert TrajectoryGenerator is not None
    assert Scorer is not None
    assert DataFilter is not None
    assert Curriculum is not None
    assert EarlyStopMonitor is not None
    assert CheckpointManager is not None
    assert RollbackController is not None
    assert SelfCritiquer is not None
    assert ConfidenceGate is not None
    assert BenchmarkSuite is not None
    assert RegressionDetector is not None
    assert DriftDetector is not None
    assert Orchestrator is not None
    assert IncrementalTrainer is not None
    assert AdaptiveLR is not None
    assert BatchLoader is not None


def test_callbacks_module_imports():
    from self_healing_trainer.callbacks import MetaTrainerCallback

    assert MetaTrainerCallback is not None


def test_sample_batches_are_packaged():
    data_dir = sample_data_dir()
    files = sorted(p.name for p in data_dir.glob("*.jsonl"))
    assert files == [
        "batch_agi.jsonl",
        "batch_ai.jsonl",
        "batch_coding.jsonl",
        "batch_prolog.jsonl",
        "batch_reasoning.jsonl",
        "batch_stock_market.jsonl",
        "training_batch_001.jsonl",
    ]
    assert all(Path(data_dir, name).stat().st_size > 0 for name in files)
