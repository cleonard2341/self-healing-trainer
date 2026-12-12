# Self-Healing Meta-Trainer

A meta-learning framework that supervises model training and automatically intervenes when it detects problems like overfitting, gradient explosion, or catastrophic forgetting.

**PyPI Package:** https://pypi.org/project/self-healing-trainer/
**Maintained by:** brody4321

## Installation

```bash
# Basic installation
pip install self-healing-trainer

# With PyTorch support
pip install self-healing-trainer[torch]

# With HuggingFace Trainer support
pip install self-healing-trainer[transformers]

# With live dashboard
pip install self-healing-trainer[dashboard]

# Everything
pip install self-healing-trainer[all]
```

Or install from source:
```bash
git clone https://github.com/cleonard2341/self-healing-trainer.git
cd self-healing-trainer
pip install -e .
```

## What It Does

The meta-trainer learns HOW to train models by observing training trajectories. It then supervises any training session and takes corrective action:

| Problem Detected | Action Taken |
|-----------------|--------------|
| Overfitting | **TRUE ROLLBACK** - restores model weights |
| Underfitting | Increase learning rate |
| Gradient Explosion | Clip gradients, reduce LR |
| Catastrophic Forgetting | Rollback + reduce LR |
| Training Plateau | Adjust learning rate |
| NaN/Inf Loss | Stop training |
| Oscillating Loss | Reduce learning rate |

## Key Features

### 1. TRUE Rollback
Actually restores model weights from in-memory checkpoints - not just a signal.

### 2. Direct Optimizer Control
Directly modifies the optimizer's learning rate, not just recommendations.

### 3. Online Learning
Meta-trainer improves from each training run - learns from real data, not just synthetic.

### 4. Live Dashboard
Rich terminal dashboard showing losses, actions, and decisions in real-time.

### 5. Pip Installable
Install with `pip install self-healing-trainer` - no sys.path hacks needed.

---

## Quick Start

### 1. Train the Meta-Trainer (one-time setup)

```bash
# CLI
meta-trainer train --output meta_trainer_model.json

# Or from Python
from self_healing_trainer import MetaTrainer, TrajectoryGenerator

generator = TrajectoryGenerator(seed=42)
trajectories = generator.generate_all_scenarios(variations_per_scenario=5)
meta = MetaTrainer()
meta.learn_from_trajectories(trajectories)
meta.save("meta_trainer_model.json")
```

### 2. Use in Your Training

#### Option A: HuggingFace Trainer (Recommended)

```python
from self_healing_trainer.callbacks import MetaTrainerCallback
from transformers import Trainer

callback = MetaTrainerCallback(
    meta_trainer_path="meta_trainer_model.json",
    enable_rollback=True,         # TRUE rollback with weight restoration
    enable_lr_adjust=True,        # Direct optimizer LR control
    enable_online_learning=True,  # Learn from this run
    enable_dashboard=True         # Live terminal dashboard
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    callbacks=[callback]
)
trainer.train()
```

#### Option B: PyTorch Training Loop

```python
from self_healing_trainer import MetaTrainer, TrainingState, ActionType

meta = MetaTrainer.load("meta_trainer_model.json")

for step in range(total_steps):
    loss = train_step(...)
    val_loss = evaluate(...)

    state = TrainingState(
        step=step,
        train_loss=loss,
        val_loss=val_loss,
        train_loss_history=train_losses[-20:],
        val_loss_history=val_losses[-20:],
        learning_rate=lr,
        gradient_norm=grad_norm,
        best_val_loss=best_val_loss,
        steps_since_improvement=steps_no_improve
    )

    action = meta.decide(state)

    if action.action_type == ActionType.STOP:
        break
    elif action.action_type == ActionType.ROLLBACK:
        model.load_state_dict(checkpoints[action.rollback_to_step])
        lr *= 0.5  # Reduce LR after rollback
    elif action.action_type == ActionType.REDUCE_LR:
        lr *= 0.5
    elif action.action_type == ActionType.INCREASE_LR:
        lr *= 2.0
    elif action.action_type == ActionType.CLIP_GRADIENTS:
        torch.nn.utils.clip_grad_norm_(model.parameters(), action.clip_value)
```

---

## CLI Commands

```bash
# Train a new meta-trainer
meta-trainer train --output meta_trainer_model.json --variations 5

# Test on scenarios
meta-trainer test --model meta_trainer_model.json

# Simulate a training scenario
meta-trainer simulate --scenario overfitting --model meta_trainer_model.json

# Launch dashboard demo
meta-trainer dashboard --model meta_trainer_model.json
```

---

## Dashboard

The live terminal dashboard shows:
- Loss curves (train + val) with sparklines
- Learning rate history
- Gradient norms
- Meta-trainer actions taken
- Real-time statistics

```python
from self_healing_trainer.dashboard import TerminalDashboard

dashboard = TerminalDashboard(title="My Training")
dashboard.start()

# In training loop:
dashboard.update(step=100, train_loss=0.5, val_loss=0.6, ...)
dashboard.log_action("rollback", "Overfitting detected")

dashboard.stop()
```

Or run the demo:
```bash
meta-trainer dashboard
```

---

## API Reference

### MetaTrainerCallback

```python
MetaTrainerCallback(
    meta_trainer_path: str = None,      # Path to trained model
    check_every_n_steps: int = 10,      # How often to check
    verbose: bool = True,               # Print actions
    enable_rollback: bool = True,       # TRUE rollback (restores weights)
    enable_lr_adjust: bool = True,      # Direct optimizer control
    enable_early_stop: bool = True,     # Allow early stopping
    enable_online_learning: bool = True, # Learn from this run
    enable_dashboard: bool = False,     # Show live dashboard
    min_lr: float = 1e-7,              # Minimum learning rate
    max_lr: float = 1e-3,              # Maximum learning rate
    max_in_memory_checkpoints: int = 3, # Checkpoints to keep
    checkpoint_on_improvement: bool = True  # Auto-save on improvement
)
```

### TrainingState

```python
@dataclass
class TrainingState:
    step: int
    epoch: int
    total_steps: int
    train_loss: float
    val_loss: float
    train_loss_history: List[float]
    val_loss_history: List[float]
    learning_rate: float
    gradient_norm: float
    gradient_norm_history: List[float]
    best_val_loss: float
    best_checkpoint_step: int
    steps_since_improvement: int
```

### TrainingAction

```python
@dataclass
class TrainingAction:
    action_type: ActionType
    reasoning: str
    confidence: float
    new_lr: float
    rollback_to_step: int
    clip_value: float
```

### ActionType

```python
class ActionType(Enum):
    CONTINUE = "continue"
    STOP = "stop"
    ROLLBACK = "rollback"
    REDUCE_LR = "reduce_lr"
    INCREASE_LR = "increase_lr"
    CHECKPOINT = "checkpoint"
    CLIP_GRADIENTS = "clip_gradients"
```

---

## Sample data

Seven small JSONL batches ship with the package. Load them without a local `data/` directory:

```python
from self_healing_trainer.data import BatchLoader, sample_data_dir

loader = BatchLoader(sample_data_dir())
examples = loader.load_all()
```

The PyTorch examples use that directory by default:

```bash
python examples/pytorch/train_baseline.py
python examples/pytorch/train_supervised.py
```

## File Structure

```
self-healing-trainer/
├── README.md
├── pyproject.toml
├── src/self_healing_trainer/          # Installable package
│   ├── __init__.py
│   ├── cli.py                         # meta-trainer console script
│   ├── meta_trainer/                  # Decision model and trajectories
│   ├── callbacks/                     # HuggingFace Trainer callback
│   ├── checkpoint/                    # Checkpoints, rollback, diffs
│   ├── critic/                        # Scoring, comparison, diagnosis
│   ├── dashboard/                     # Rich terminal dashboard
│   ├── data/                          # Batch loader + samples/*.jsonl
│   ├── eval/                          # Benchmarks, regression, drift
│   ├── loop/                          # Incremental loop and orchestrator
│   ├── self_correct/                  # Critique loop and confidence gate
│   └── trainer/                       # Filter, curriculum, early stopping
├── examples/                          # Scripts that import the package
└── tests/
```

---

## Tested Scenarios

All stress tests pass:
- Catastrophic forgetting
- Severe overfitting
- Gradient explosion
- NaN/Inf loss
- Loss oscillation
- Underfitting
- Perfect training
- Mixed scenarios
- Edge cases
- Long sequences

---

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Support

If this tool helped you, consider supporting:

[![Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/brody4321)

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20A%20Coffee-support-yellow?logo=buymeacoffee)](https://buymeacoffee.com/brody4321)

## License

MIT
