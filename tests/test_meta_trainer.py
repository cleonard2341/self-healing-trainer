"""Meta-trainer decisions, trajectories, and persistence."""

from self_healing_trainer import (
    ActionType,
    MetaTrainer,
    ScenarioType,
    TrainingState,
    TrajectoryGenerator,
)


def _state(**overrides) -> TrainingState:
    values = dict(
        step=10,
        epoch=1,
        total_steps=100,
        train_loss=0.5,
        val_loss=0.55,
        train_loss_history=[0.9, 0.8, 0.7, 0.6, 0.5],
        val_loss_history=[0.95, 0.85, 0.75, 0.65, 0.55],
        learning_rate=1e-3,
        gradient_norm=1.0,
        best_val_loss=0.55,
        best_checkpoint_step=10,
        steps_since_improvement=0,
    )
    values.update(overrides)
    return TrainingState(**values)


def test_rule_based_decisions_cover_core_failures():
    meta = MetaTrainer()

    nan = meta.decide(_state(has_nan=True, train_loss=float("nan"), val_loss=float("nan")))
    assert nan.action_type == ActionType.STOP

    explosion = meta.decide(_state(gradient_norm=50.0))
    assert explosion.action_type == ActionType.CLIP_GRADIENTS
    assert explosion.clip_value == 1.0

    overfit = meta.decide(_state(
        train_loss=0.2,
        val_loss=1.4,
        train_loss_history=[1.0, 0.8, 0.6, 0.4, 0.2],
        val_loss_history=[0.5, 0.7, 0.9, 1.1, 1.4],
    ))
    assert overfit.action_type == ActionType.ROLLBACK
    assert overfit.rollback_to_step == 10

    underfit = meta.decide(_state(
        train_loss=2.0,
        val_loss=2.1,
        train_loss_history=[2.0, 2.0, 2.0, 2.0, 2.0],
        val_loss_history=[2.1, 2.1, 2.1, 2.1, 2.1],
        steps_since_improvement=40,
    ))
    assert underfit.action_type == ActionType.INCREASE_LR
    assert underfit.new_lr == 2e-3


def test_lr_floor_stops_instead_of_reducing_forever():
    meta = MetaTrainer()
    action = meta.decide(_state(
        learning_rate=1e-7,
        train_loss_history=[0.4, 0.8, 0.3, 0.9, 0.2, 1.0],
        gradient_norm=1.0,
        steps_since_improvement=0,
    ))
    # Oscillating loss asks for a smaller learning rate, which is already at the floor.
    assert action.action_type == ActionType.STOP


def test_learn_save_and_load_round_trip(tmp_path):
    generator = TrajectoryGenerator(seed=7)
    trajectory = generator.generate_healthy_trajectory(total_steps=25)
    meta = MetaTrainer()
    stats = meta.learn_from_trajectories([trajectory])

    assert stats["trajectories_processed"] == 1
    assert stats["steps_processed"] == 25
    assert stats["patterns_learned"] > 0

    path = tmp_path / "meta_trainer_model.json"
    meta.save(str(path))
    loaded = MetaTrainer.load(str(path))

    action = loaded.decide(trajectory.steps[5].state)
    assert isinstance(action.action_type, ActionType)
    assert loaded.knowledge.patterns


def test_named_scenarios_include_plateau_and_reject_unknown():
    generator = TrajectoryGenerator(seed=3)
    plateau = generator.generate_scenario("plateau")
    assert plateau is not None
    assert len(plateau.steps) > 10
    assert plateau.steps[0].scenario.scenario_type == ScenarioType.LOSS_PLATEAU

    overfit = generator.generate_scenario("overfitting")
    assert overfit.steps
    assert generator.generate_scenario("not-a-scenario") is None


def test_state_json_round_trip():
    state = _state(domain_scores={"math": 0.8})
    restored = TrainingState.from_dict(state.to_dict())
    assert restored.step == state.step
    assert restored.domain_scores == {"math": 0.8}
    assert restored.train_loss_trend == "decreasing"
