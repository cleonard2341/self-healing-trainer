#!/usr/bin/env python3
"""
Baseline Training - Standard PyTorch training WITHOUT meta-trainer

This shows what happens when you train without supervision:
- No automatic rollback on overfitting
- No adaptive learning rate
- No early stopping based on quality

Run this first, then run train_supervised.py to compare.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import create_dataloaders, default_data_dir, get_data_stats
from model import get_model, count_parameters


def train_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = logits.argmax(dim=-1)
        correct += (preds == batch_y).sum().item()
        total += batch_y.size(0)

    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total
    return avg_loss, accuracy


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


def get_gradient_norm(model):
    """Calculate total gradient norm."""
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return total_norm ** 0.5


def main():
    parser = argparse.ArgumentParser(description="Baseline training (no meta-trainer)")
    parser.add_argument("--data-dir", default=None,
                       help="Data directory (default: packaged sample batches)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--overfit-prone", action="store_true",
                       help="Use model prone to overfitting")
    parser.add_argument("--output", default="baseline_results.json",
                       help="Output file for results")

    args = parser.parse_args()
    if args.data_dir is None:
        args.data_dir = default_data_dir()

    print("=" * 60)
    print("BASELINE TRAINING (No Meta-Trainer)")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # Load data
    print(f"\nLoading data from {args.data_dir}...")
    stats = get_data_stats(args.data_dir)
    print(f"  Total examples: {stats['total_examples']}")
    print(f"  Categories: {list(stats['categories'].keys())}")

    train_loader, val_loader, train_dataset = create_dataloaders(
        args.data_dir,
        batch_size=args.batch_size
    )

    print(f"\n  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Vocab size: {train_dataset.vocab_size}")
    print(f"  Num classes: {train_dataset.num_classes}")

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

    print(f"\nTraining config:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")

    # Training loop
    print(f"\n{'='*60}")
    print("Starting training...")
    print(f"{'='*60}")
    print(f"\n{'Epoch':>5} | {'Train Loss':>10} | {'Val Loss':>10} | {'Train Acc':>9} | {'Val Acc':>9} | {'Gap':>6}")
    print("-" * 60)

    history = []
    best_val_loss = float('inf')
    best_epoch = 0

    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        gap = val_loss - train_loss  # Positive gap = potential overfitting

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "gap": gap
        })

        # Track best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch

        # Print progress
        overfit_marker = " ⚠️" if gap > 0.5 else ""
        print(f"{epoch:>5} | {train_loss:>10.4f} | {val_loss:>10.4f} | {train_acc:>8.1%} | {val_acc:>8.1%} | {gap:>+6.2f}{overfit_marker}")

    print(f"\n{'='*60}")
    print("Training complete!")
    print(f"{'='*60}")

    # Summary
    final = history[-1]
    print(f"\nFinal Results:")
    print(f"  Train Loss: {final['train_loss']:.4f}")
    print(f"  Val Loss: {final['val_loss']:.4f}")
    print(f"  Train Accuracy: {final['train_acc']:.1%}")
    print(f"  Val Accuracy: {final['val_acc']:.1%}")
    print(f"  Gap (val - train): {final['gap']:+.2f}")

    print(f"\nBest validation loss: {best_val_loss:.4f} at epoch {best_epoch}")

    # Check for overfitting
    if final['gap'] > 0.5:
        print(f"\n⚠️  WARNING: Model appears to be OVERFITTING!")
        print(f"    Train loss went down but val loss is much higher.")
        print(f"    A meta-trainer would have caught this and rolled back.")

    if final['val_loss'] > best_val_loss * 1.5:
        print(f"\n⚠️  WARNING: Final val_loss is {final['val_loss']/best_val_loss:.1f}x worse than best!")
        print(f"    Training continued past the optimal point.")

    # Save results
    results = {
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "overfit_prone": args.overfit_prone
        },
        "final": final,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "history": history
    }

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
