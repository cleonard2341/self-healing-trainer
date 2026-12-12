"""Data filtering, curriculum order, and early stopping."""

from self_healing_trainer.trainer import (
    Curriculum,
    CurriculumStrategy,
    DataFilter,
    EarlyStopMonitor,
    StopReason,
    StoppingCriteria,
)


def test_data_filter_drops_empty_and_duplicate_examples():
    data_filter = DataFilter(min_quality_score=0.45, max_duplicates=1)
    examples = [
        {"prompt": "What is photosynthesis?", "response": "Photosynthesis turns light into chemical energy."},
        {"prompt": "What is photosynthesis?", "response": "Photosynthesis turns light into chemical energy."},
        {"prompt": "x", "response": ""},
    ]
    included, excluded, stats = data_filter.filter_dataset(examples)

    assert stats.total == 3
    assert stats.included >= 1
    assert stats.excluded >= 1
    assert included[0]["prompt"].startswith("What is")
    assert excluded


def test_curriculum_orders_easy_examples_first():
    curriculum = Curriculum(strategy=CurriculumStrategy.EASY_TO_HARD)
    examples = [
        {"prompt": "Derive the Navier-Stokes equations from conservation of momentum and discuss turbulence closures.", "response": "x" * 400},
        {"prompt": "Say hi", "response": "Hello."},
    ]
    ordered = curriculum.order_dataset(examples)
    stats = curriculum.get_statistics(examples)

    assert ordered[0]["prompt"] == "Say hi"
    assert stats["strategy"] == "easy_to_hard"
    assert stats["total"] == 2


def test_early_stopping_on_patience_and_divergence():
    patient = EarlyStopMonitor(StoppingCriteria(patience=2, min_steps=1, min_delta=0.01))
    patient.step(train_loss=1.0, val_loss=1.0)
    patient.step(train_loss=1.0, val_loss=1.0)
    decision = patient.step(train_loss=1.0, val_loss=1.0)
    assert decision.should_stop is True
    assert decision.reason == StopReason.PATIENCE_EXCEEDED

    diverged = EarlyStopMonitor(StoppingCriteria(min_steps=1, divergence_threshold=5.0, patience=100))
    decision = diverged.step(train_loss=20.0, val_loss=20.0)
    assert decision.reason == StopReason.DIVERGED
    assert "step" in diverged.get_summary() or diverged.stopped is True
