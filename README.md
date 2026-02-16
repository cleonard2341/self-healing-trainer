# Self-Healing Meta-Trainer

A meta-learning framework that supervises model training and automatically intervenes when it detects problems like overfitting, gradient explosion, or catastrophic forgetting.

**PyPI Package:** https://pypi.org/project/self-healing-trainer/
**Maintained by:** brody4321

## Installation

```bash
pip install self-healing-trainer
```

## Features

- **TRUE Rollback** - Actually restores model weights from in-memory checkpoints
- **Direct Optimizer Control** - Directly modifies the optimizer's learning rate
- **Online Learning** - Meta-trainer improves from each training run
- **Live Dashboard** - Rich terminal dashboard showing losses, actions, and decisions in real-time
- **Framework Support** - Works with HuggingFace Trainer and PyTorch

## Quick Start

### HuggingFace Trainer

```python
from callbacks import MetaTrainerCallback
from transformers import Trainer

callback = MetaTrainerCallback(
    meta_trainer_path="meta_trainer_model.json",
    enable_rollback=True,
    enable_lr_adjust=True,
    enable_dashboard=True
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    callbacks=[callback]
)
trainer.train()
```

### PyTorch

```python
from meta_trainer import MetaTrainer, TrainingState, ActionType

meta = MetaTrainer.load("meta_trainer_model.json")

for step in range(total_steps):
    loss = train_step(...)
    val_loss = evaluate(...)

    state = TrainingState(
        step=step,
        train_loss=loss,
        val_loss=val_loss,
        # ... other metrics
    )

    action = meta.decide(state)

    if action.action_type == ActionType.ROLLBACK:
        model.load_state_dict(checkpoints[action.rollback_to_step])
```

## Documentation

For full documentation, installation options, and API reference, see the [PyPI package page](https://pypi.org/project/self-healing-trainer/).

## Support

If this tool helped you, consider supporting:

[![Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/brody4321)

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20A%20Coffee-support-yellow?logo=buymeacoffee)](https://buymeacoffee.com/brody4321)

## License

MIT License - see LICENSE file for details.
