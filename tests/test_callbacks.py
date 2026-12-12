"""HuggingFace callback behavior without requiring torch or transformers."""

import copy
from types import SimpleNamespace

import pytest

from self_healing_trainer import ActionType, MetaTrainer, TrajectoryGenerator
from self_healing_trainer.callbacks import huggingface_callback as cb
from self_healing_trainer.meta_trainer.schema import TrainingAction


class _Model:
    def __init__(self, weights):
        self.weights = weights

    def state_dict(self):
        return copy.deepcopy(self.weights)

    def load_state_dict(self, state):
        self.weights = copy.deepcopy(state)

    def parameters(self):
        return []


class _Optimizer:
    def __init__(self, lr):
        self.param_groups = [{"lr": lr}]

    def state_dict(self):
        return {"param_groups": copy.deepcopy(self.param_groups)}

    def load_state_dict(self, state):
        self.param_groups = copy.deepcopy(state["param_groups"])


@pytest.fixture
def meta_path(tmp_path):
    generator = TrajectoryGenerator(seed=1)
    trajectory = generator.generate_healthy_trajectory(total_steps=12)
    meta = MetaTrainer()
    meta.learn_from_trajectories([trajectory])
    path = tmp_path / "meta.json"
    meta.save(str(path))
    return path


@pytest.fixture
def callback(meta_path, monkeypatch):
    monkeypatch.setattr(cb, "HAS_TORCH", True)
    monkeypatch.setattr(cb, "HAS_TRANSFORMERS", True)
    created = cb.MetaTrainerCallback(
        meta_trainer_path=str(meta_path),
        verbose=False,
        enable_online_learning=True,
        enable_dashboard=False,
        check_every_n_steps=1,
        max_lr=1.0,
    )
    created._model = _Model({"w": [1.0, 2.0]})
    created._optimizer = _Optimizer(0.01)
    created.current_lr = 0.01
    return created


def test_callback_imports_without_optional_frameworks():
    assert cb.MetaTrainerCallback.__name__ == "MetaTrainerCallback"


def test_in_memory_rollback_restores_weights_and_lowers_lr(callback):
    callback._save_in_memory_checkpoint(0, 0.4)
    callback._model.weights = {"w": [9.0, 9.0]}

    state = SimpleNamespace(global_step=8)
    control = SimpleNamespace(should_training_stop=False, should_save=False)
    action = TrainingAction(
        action_type=ActionType.ROLLBACK,
        rollback_to_step=0,
        reasoning="validation loss rose",
    )
    callback._execute_action(action, SimpleNamespace(learning_rate=0.01), state, control)

    assert callback._model.weights == {"w": [1.0, 2.0]}
    assert callback._optimizer.param_groups[0]["lr"] == pytest.approx(0.005)
    assert callback.stats.rollbacks_executed == 1
    assert callback.stats.lr_adjustments == 1


def test_stop_and_learning_rate_actions(callback):
    control = SimpleNamespace(should_training_stop=False, should_save=False)
    state = SimpleNamespace(global_step=4)
    args = SimpleNamespace(learning_rate=0.01)

    callback._execute_action(
        TrainingAction(action_type=ActionType.STOP, reasoning="diverged"),
        args,
        state,
        control,
    )
    assert control.should_training_stop is True
    assert callback.stats.early_stops == 1

    callback._execute_action(
        TrainingAction(action_type=ActionType.INCREASE_LR, new_lr=0.02, reasoning="underfitting"),
        args,
        state,
        control,
    )
    assert callback.current_lr == pytest.approx(0.02)


def test_logged_improvement_saves_checkpoint_and_online_update(callback):
    hf_state = SimpleNamespace(global_step=3, epoch=0, max_steps=20)
    args = SimpleNamespace(learning_rate=0.01)
    callback.on_log(args, hf_state, SimpleNamespace(), logs={"loss": 1.0, "eval_loss": 1.2})
    callback.on_log(args, hf_state, SimpleNamespace(), logs={"loss": 0.8, "eval_loss": 0.5})

    assert callback.best_eval_loss == pytest.approx(0.5)
    assert callback.best_step == 3
    assert 3 in callback.in_memory_checkpoints
    assert callback.train_loss_history == [1.0, 0.8]

    action = TrainingAction(action_type=ActionType.CONTINUE, reasoning="healthy", confidence=0.9)
    from self_healing_trainer.meta_trainer.schema import TrainingState

    observed = TrainingState(
        step=3,
        epoch=0,
        total_steps=20,
        train_loss=0.8,
        val_loss=0.5,
    )
    callback._record_trajectory_step(observed, action)
    callback._learn_from_run(SimpleNamespace(global_step=3))
    assert callback.meta.knowledge.patterns
    assert callback.get_stats()["trajectory_steps"] == 1
    assert callback.get_trajectory()[0].correct_action.action_type == ActionType.CONTINUE
