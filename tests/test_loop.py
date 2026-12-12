"""Incremental training, adaptive learning rate, and the orchestrator."""

from self_healing_trainer.loop import (
    AdaptiveLR,
    IncrementalTrainer,
    LRStrategy,
    Orchestrator,
    TrainingConfig,
)


def test_incremental_trainer_stops_when_loss_spikes():
    val_losses = iter([0.4, 1.0])

    trainer = IncrementalTrainer(
        train_fn=lambda batch: 0.5,
        eval_fn=lambda: {"val_loss": next(val_losses), "quality": 0.9},
        batch_size=1,
        eval_every=1,
        max_loss_increase=0.1,
    )
    data = [{"prompt": "a", "response": "b"}, {"prompt": "c", "response": "d"}]
    results = list(trainer.train_incremental(data, max_steps=2))

    assert results[0].success is True
    assert results[-1].should_continue is False
    assert trainer.get_summary()["total_steps"] >= 1


def test_adaptive_lr_reduces_on_a_plateau():
    scheduler = AdaptiveLR(
        initial_lr=1e-3,
        strategy=LRStrategy.REDUCE_ON_PLATEAU,
        patience=2,
        factor=0.5,
    )
    decisions = [scheduler.step(loss=1.0) for _ in range(4)]
    assert any(decision.should_adjust for decision in decisions)
    assert scheduler.get_lr() < 1e-3
    assert scheduler.get_summary()["current_lr"] == scheduler.get_lr()


def test_orchestrator_runs_a_short_session(tmp_path):
    seen = {"batches": 0}

    def train_fn(batch):
        seen["batches"] += 1
        return 0.5

    def eval_fn():
        return {"val_loss": 0.4, "quality": 0.8}

    data = [
        {"prompt": "What is two plus two?", "response": "Two plus two equals four."},
        {"prompt": "Name a primary color.", "response": "Red is a primary color."},
        {"prompt": "What language is this library written in?", "response": "It is written in Python."},
        {"prompt": "Give a short greeting.", "response": "Hello, how can I help you today?"},
    ]
    orchestrator = Orchestrator(
        train_fn,
        eval_fn,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        output_dir=str(tmp_path / "output"),
    )
    config = TrainingConfig(
        batch_size=2,
        max_steps=2,
        patience=50,
        checkpoint_every=1,
        eval_every=1,
        enable_rollback=False,
        min_quality=0.1,
    )
    result = orchestrator.train(data, config=config, run_id="unit")

    assert result.run_id == "unit"
    assert result.completed_steps == 2
    assert seen["batches"] == 2
    assert (tmp_path / "output" / "unit_result.json").exists()
    assert orchestrator.get_run_history()
