#!/usr/bin/env python3
"""
Supervised Training - PyTorch training WITH meta-trainer

This demonstrates the meta-trainer catching issues and taking action:
- Detects overfitting -> rolls back
- Detects gradient issues -> clips or adjusts LR
- Detects plateau -> adjusts LR
- Saves checkpoints at good moments

Run train_baseline.py first, then this to compare.
"""

import argparse
import json
import copy
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import create_dataloaders, default_data_dir, get_data_stats
from model import get_model, count_parameters

# Import meta-trainer
from self_healing_trainer import MetaTrainer, TrainingState, ActionType


class CheckpointManager:
    """Simple checkpoint manager for the training loop."""

    def __init__(self, model, optimizer, max_checkpoints: int = 5):
        self.model = model
        self.optimizer = optimizer
        self.checkpoints = {}  # step -> state_dict
        self.max_checkpoints = max_checkpoints

    def save(self, step: int, val_loss: float):
        """Save a checkpoint."""
        self.checkpoints[step] = {
            "model_state": copy.deepcopy(self.model.state_dict()),
            "optimizer_state": copy.deepcopy(self.optimizer.state_dict()),
            "val_loss": val_loss,
            "timestamp": datetime.now().isoformat()
        }

        # Keep only most recent checkpoints
        if len(self.checkpoints) > self.max_checkpoints:
            oldest = min(self.checkpoints.keys())
            del self.checkpoints[oldest]

        return step

    def load(self, step: int):
        """Load a checkpoint."""
        if step not in self.checkpoints:
            # Find closest checkpoint
            available = list(self.checkpoints.keys())
            if not available:
                return False
            step = max(s for s in available if s <= step) if any(s <= step for s in available) else min(available)

        ckpt = self.checkpoints[step]
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        return True

    def get_best_step(self) -> int:
        """Get step with best val_loss."""
        if not self.checkpoints:
            return 0
        return min(self.checkpoints.keys(), key=lambda s: self.checkpoints[s]["val_loss"])


def train_step(model, batch_x, batch_y, optimizer, criterion, device, lr):
    """Single training step."""
    model.train()
    batch_x = batch_x.to(device)
    batch_y = batch_y.to(device)

    # Update learning rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    optimizer.zero_grad()
    logits = model(batch_x)
    loss = criterion(logits, batch_y)
    loss.backward()

    # Get gradient norm before stepping
    grad_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            grad_norm += p.grad.data.norm(2).item() ** 2
    grad_norm = grad_norm ** 0.5

    optimizer.step()

    preds = logits.argmax(dim=-1)
    accuracy = (preds == batch_y).float().mean().item()

    return loss.item(), accuracy, grad_norm


def evaluate(model, val_loader, criterion, device):
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="Supervised training WITH meta-trainer")
    parser.add_argument("--data-dir", default=None,
                       help="Data directory (default: packaged sample batches)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--overfit-prone", action="store_true",
                       help="Use model prone to overfitting")
    parser.add_argument("--meta-trainer", default="meta_trainer_model.json",
                       help="Path to trained meta-trainer")
    parser.add_argument("--output", default="supervised_results.json",
                       help="Output file for results")

    args = parser.parse_args()
    if args.data_dir is None:
        args.data_dir = default_data_dir()

    print("=" * 60)
    print("SUPERVISED TRAINING (With Meta-Trainer)")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # Load meta-trainer
    meta_trainer_path = Path(args.meta_trainer)
    if meta_trainer_path.exists():
        print(f"\nLoading meta-trainer from {meta_trainer_path}...")
        meta = MetaTrainer.load(str(meta_trainer_path))
        print(f"  Loaded with {len(meta.knowledge.patterns)} patterns")
    else:
        print(f"\nMeta-trainer not found at {meta_trainer_path}")
        print("Training one now...")
        from self_healing_trainer.meta_trainer import TrajectoryGenerator
        generator = TrajectoryGenerator(seed=42)
        trajectories = generator.generate_all_scenarios(variations_per_scenario=3)
        meta = MetaTrainer()
        meta.learn_from_trajectories(trajectories)
        meta.save(str(meta_trainer_path))
        print(f"  Created and saved meta-trainer")

    # Load data
    print(f"\nLoading data from {args.data_dir}...")
    stats = get_data_stats(args.data_dir)
    print(f"  Total examples: {stats['total_examples']}")

    train_loader, val_loader, train_dataset = create_dataloaders(
        args.data_dir,
        batch_size=args.batch_size
    )

    # Create model
    model = get_model(
        train_dataset.vocab_size,
        train_dataset.num_classes,
        overfit_prone=args.overfit_prone
    )
    model = model.to(device)

    print(f"\nModel: {'OverfittingTextClassifier' if args.overfit_prone else 'TextClassifier'}")
    print(f"  Parameters: {count_parameters(model):,}")

    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Checkpoint manager
    ckpt_manager = CheckpointManager(model, optimizer)

    print(f"\nTraining config:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Initial learning rate: {args.lr}")

    # Training state tracking
    train_loss_history = []
    val_loss_history = []
    grad_norm_history = []
    lr = args.lr
    best_val_loss = float('inf')
    best_step = 0
    steps_since_improvement = 0
    total_steps = args.epochs * len(train_loader)

    # Counters
    rollbacks = 0
    lr_adjustments = 0
    checkpoints_saved = 0

    # Training loop
    print(f"\n{'='*70}")
    print("Starting supervised training...")
    print(f"{'='*70}")
    print(f"\n{'Step':>5} | {'Train':>7} | {'Val':>7} | {'LR':>10} | {'Action':>15} | Notes")
    print("-" * 70)

    history = []
    step = 0
    epoch = 0

    while epoch < args.epochs:
        for batch_x, batch_y in train_loader:
            # Training step
            train_loss, train_acc, grad_norm = train_step(
                model, batch_x, batch_y, optimizer, criterion, device, lr
            )
            train_loss_history.append(train_loss)
            grad_norm_history.append(grad_norm)

            # Evaluate periodically
            if step % 5 == 0:
                val_loss, val_acc = evaluate(model, val_loader, criterion, device)
                val_loss_history.append(val_loss)

                # Track best and AUTO-SAVE checkpoint on improvement
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_step = step
                    steps_since_improvement = 0
                    # Auto-save checkpoint when we improve
                    ckpt_manager.save(step, val_loss)
                    checkpoints_saved += 1
                else:
                    steps_since_improvement += 1

                # Build state for meta-trainer
                state = TrainingState(
                    step=step,
                    epoch=epoch,
                    total_steps=total_steps,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    train_loss_history=train_loss_history[-20:],
                    val_loss_history=val_loss_history[-20:],
                    learning_rate=lr,
                    gradient_norm=grad_norm,
                    gradient_norm_history=grad_norm_history[-20:],
                    quality_score=val_acc,
                    best_val_loss=best_val_loss,
                    best_checkpoint_step=best_step,
                    steps_since_improvement=steps_since_improvement,
                    last_checkpoint_step=ckpt_manager.get_best_step() if ckpt_manager.checkpoints else 0
                )

                # Get meta-trainer decision
                action = meta.decide(state)

                # Execute action
                action_name = action.action_type.value
                notes = ""

                if action.action_type == ActionType.STOP:
                    print(f"{step:>5} | {train_loss:>7.4f} | {val_loss:>7.4f} | {lr:>10.6f} | {'STOP':>15} | {action.reasoning[:30]}")
                    break

                elif action.action_type == ActionType.ROLLBACK:
                    if ckpt_manager.checkpoints:
                        rollback_step = action.rollback_to_step or best_step
                        ckpt_manager.load(rollback_step)
                        rollbacks += 1
                        notes = f"-> step {rollback_step}"
                        # Reset history to rollback point
                        train_loss_history = train_loss_history[:rollback_step+1] if rollback_step < len(train_loss_history) else train_loss_history
                        val_loss_history = val_loss_history[:rollback_step//5+1] if rollback_step//5 < len(val_loss_history) else val_loss_history

                elif action.action_type == ActionType.REDUCE_LR:
                    new_lr = action.new_lr or lr * 0.5
                    notes = f"{lr:.6f} -> {new_lr:.6f}"
                    lr = new_lr
                    lr_adjustments += 1

                elif action.action_type == ActionType.INCREASE_LR:
                    new_lr = action.new_lr or lr * 2.0
                    notes = f"{lr:.6f} -> {new_lr:.6f}"
                    lr = new_lr
                    lr_adjustments += 1

                elif action.action_type == ActionType.CHECKPOINT:
                    ckpt_manager.save(step, val_loss)
                    checkpoints_saved += 1
                    notes = "saved"

                elif action.action_type == ActionType.CLIP_GRADIENTS:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), action.clip_value or 1.0)
                    notes = f"norm={action.clip_value or 1.0}"

                # Record history
                history.append({
                    "step": step,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "lr": lr,
                    "action": action_name,
                    "grad_norm": grad_norm
                })

                # Print progress
                if action.action_type != ActionType.CONTINUE or step % 20 == 0:
                    print(f"{step:>5} | {train_loss:>7.4f} | {val_loss:>7.4f} | {lr:>10.6f} | {action_name:>15} | {notes}")

            step += 1

            # Check if stopped
            if action.action_type == ActionType.STOP:
                break

        # Check if stopped
        if action.action_type == ActionType.STOP:
            break

        epoch += 1

    # Final evaluation
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)

    print(f"\n{'='*70}")
    print("Training complete!")
    print(f"{'='*70}")

    print(f"\nFinal Results:")
    print(f"  Train Loss: {train_loss_history[-1]:.4f}")
    print(f"  Val Loss: {val_loss:.4f}")
    print(f"  Val Accuracy: {val_acc:.1%}")

    print(f"\nMeta-Trainer Actions:")
    print(f"  Rollbacks: {rollbacks}")
    print(f"  LR Adjustments: {lr_adjustments}")
    print(f"  Checkpoints Saved: {checkpoints_saved}")
    print(f"  Final LR: {lr:.6f}")

    print(f"\nBest validation loss: {best_val_loss:.4f} at step {best_step}")

    # Compare to best
    if val_loss <= best_val_loss * 1.1:
        print(f"\n✓ Final model is within 10% of best!")
    else:
        print(f"\n⚠️  Final model is {val_loss/best_val_loss:.1f}x worse than best")

    # Save results
    results = {
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "initial_learning_rate": args.lr,
            "overfit_prone": args.overfit_prone
        },
        "final": {
            "train_loss": train_loss_history[-1],
            "val_loss": val_loss,
            "val_acc": val_acc,
            "learning_rate": lr
        },
        "meta_trainer_actions": {
            "rollbacks": rollbacks,
            "lr_adjustments": lr_adjustments,
            "checkpoints_saved": checkpoints_saved
        },
        "best_val_loss": best_val_loss,
        "best_step": best_step,
        "total_steps": step,
        "history": history
    }

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
