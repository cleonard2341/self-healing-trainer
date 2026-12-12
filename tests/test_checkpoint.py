"""Checkpoint save/load, rollback, and diff."""

from self_healing_trainer.checkpoint import (
    CheckpointDiff,
    CheckpointManager,
    RollbackController,
    RollbackReason,
)


def test_checkpoint_round_trip_and_best_selection(tmp_path):
    manager = CheckpointManager(str(tmp_path / "ckpts"), max_checkpoints=5)
    first = manager.save({"weights": [1, 2]}, step=1, val_loss=0.8, quality_score=0.4)
    second = manager.save({"weights": [3, 4]}, step=2, val_loss=0.3, quality_score=0.9)

    assert manager.best_checkpoint.checkpoint_id == second.checkpoint_id
    assert manager.load_latest() == {"weights": [3, 4]}
    assert manager.load(first) == {"weights": [1, 2]}

    reloaded = CheckpointManager(str(tmp_path / "ckpts"), max_checkpoints=5)
    assert reloaded.best_checkpoint.step == 2
    assert reloaded.load_best() == {"weights": [3, 4]}


def test_rollback_on_loss_spike_restores_best(tmp_path):
    manager = CheckpointManager(str(tmp_path / "ckpts"))
    manager.save({"weights": [1]}, step=10, val_loss=0.2, quality_score=0.95)
    manager.save({"weights": [9]}, step=40, val_loss=1.5, quality_score=0.2)

    controller = RollbackController(
        manager,
        loss_spike_threshold=0.5,
        cooldown_steps=5,
    )
    decision = controller.check_rollback(current_step=50, current_loss=1.5)
    assert decision.should_rollback is True
    assert decision.reason == RollbackReason.LOSS_SPIKE
    assert decision.target_checkpoint.step == 10

    restored = {}

    def load_model(state):
        restored["state"] = state

    event = controller.execute_rollback(decision, load_model_fn=load_model)
    assert restored["state"] == {"weights": [1]}
    assert event.to_step == 10
    assert controller.get_summary()["total_rollbacks"] == 1


def test_checkpoint_diff_reports_metric_change(tmp_path):
    manager = CheckpointManager(str(tmp_path / "ckpts"))
    early = manager.save({"layer": 1}, step=1, train_loss=1.0, val_loss=1.1, quality_score=0.4)
    late = manager.save({"layer": 2}, step=8, train_loss=0.4, val_loss=0.5, quality_score=0.8)
    analysis = CheckpointDiff(manager).diff(early, late)

    assert analysis.from_step == 1
    assert analysis.to_step == 8
    assert analysis.metric_changes["val_loss"] < 0
    assert analysis.summary
