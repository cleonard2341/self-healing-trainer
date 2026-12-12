"""
Checkpoint Manager - Save and restore model checkpoints

Handles:
- Saving model state
- Loading checkpoints
- Managing checkpoint history
- Cleanup of old checkpoints
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime
import json
import shutil


@dataclass
class Checkpoint:
    """A saved checkpoint."""

    checkpoint_id: str
    step: int
    timestamp: str
    path: str

    # Metrics at checkpoint time
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None
    quality_score: Optional[float] = None

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Status
    is_best: bool = False
    is_latest: bool = False

    def to_dict(self) -> Dict:
        return {
            "checkpoint_id": self.checkpoint_id,
            "step": self.step,
            "timestamp": self.timestamp,
            "path": self.path,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "quality_score": self.quality_score,
            "metadata": self.metadata,
            "is_best": self.is_best,
            "is_latest": self.is_latest
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'Checkpoint':
        return cls(**data)


class CheckpointManager:
    """
    Manages model checkpoints during training.

    Features:
    - Save checkpoints at regular intervals
    - Keep track of best checkpoint
    - Automatic cleanup of old checkpoints
    - Checkpoint metadata and metrics
    """

    def __init__(
        self,
        checkpoint_dir: str,
        max_checkpoints: int = 5,
        keep_best: bool = True,
        save_fn: callable = None,
        load_fn: callable = None
    ):
        """
        Args:
            checkpoint_dir: Directory to store checkpoints
            max_checkpoints: Maximum checkpoints to keep
            keep_best: Always keep the best checkpoint
            save_fn: Function to save model state (model, path) -> None
            load_fn: Function to load model state (path) -> model_state
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.max_checkpoints = max_checkpoints
        self.keep_best = keep_best
        self.save_fn = save_fn
        self.load_fn = load_fn

        # State
        self.checkpoints: List[Checkpoint] = []
        self.best_checkpoint: Optional[Checkpoint] = None
        self.latest_checkpoint: Optional[Checkpoint] = None

        # Metrics to track for "best"
        self.best_metric: str = "val_loss"  # or "quality_score"
        self.best_mode: str = "min"  # "min" for loss, "max" for quality

        # Load existing checkpoints
        self._load_registry()

    def save(
        self,
        model_state: Any,
        step: int,
        train_loss: float = None,
        val_loss: float = None,
        quality_score: float = None,
        metadata: Dict = None
    ) -> Checkpoint:
        """
        Save a new checkpoint.

        Args:
            model_state: The model state to save (weights, optimizer, etc.)
            step: Current training step
            train_loss: Training loss
            val_loss: Validation loss
            quality_score: Quality score
            metadata: Additional metadata

        Returns:
            The created Checkpoint
        """
        checkpoint_id = f"ckpt_{step}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        checkpoint_path = self.checkpoint_dir / checkpoint_id

        # Create checkpoint directory
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        # Save model state
        if self.save_fn:
            self.save_fn(model_state, str(checkpoint_path / "model"))
        else:
            # Default: try to save as JSON (for simple states)
            self._default_save(model_state, checkpoint_path / "model_state.json")

        # Create checkpoint object
        checkpoint = Checkpoint(
            checkpoint_id=checkpoint_id,
            step=step,
            timestamp=datetime.now().isoformat(),
            path=str(checkpoint_path),
            train_loss=train_loss,
            val_loss=val_loss,
            quality_score=quality_score,
            metadata=metadata or {},
            is_latest=True
        )

        # Update previous latest
        if self.latest_checkpoint:
            self.latest_checkpoint.is_latest = False

        self.latest_checkpoint = checkpoint

        # Check if this is the best
        is_best = self._is_best(checkpoint)
        if is_best:
            if self.best_checkpoint:
                self.best_checkpoint.is_best = False
            checkpoint.is_best = True
            self.best_checkpoint = checkpoint

        # Add to list
        self.checkpoints.append(checkpoint)

        # Save checkpoint metadata
        with open(checkpoint_path / "checkpoint.json", 'w') as f:
            json.dump(checkpoint.to_dict(), f, indent=2)

        # Cleanup old checkpoints
        self._cleanup()

        # Save registry
        self._save_registry()

        return checkpoint

    def load(self, checkpoint: Checkpoint = None, checkpoint_id: str = None) -> Any:
        """
        Load a checkpoint.

        Args:
            checkpoint: Checkpoint object to load
            checkpoint_id: Or checkpoint ID to load

        Returns:
            Model state
        """
        if checkpoint is None:
            if checkpoint_id:
                checkpoint = self.get_by_id(checkpoint_id)
            else:
                checkpoint = self.latest_checkpoint

        if checkpoint is None:
            raise ValueError("No checkpoint to load")

        checkpoint_path = Path(checkpoint.path)

        if self.load_fn:
            return self.load_fn(str(checkpoint_path / "model"))
        else:
            return self._default_load(checkpoint_path / "model_state.json")

    def load_best(self) -> Any:
        """Load the best checkpoint."""
        if self.best_checkpoint is None:
            raise ValueError("No best checkpoint found")
        return self.load(self.best_checkpoint)

    def load_latest(self) -> Any:
        """Load the latest checkpoint."""
        if self.latest_checkpoint is None:
            raise ValueError("No checkpoint found")
        return self.load(self.latest_checkpoint)

    def get_by_id(self, checkpoint_id: str) -> Optional[Checkpoint]:
        """Get checkpoint by ID."""
        for ckpt in self.checkpoints:
            if ckpt.checkpoint_id == checkpoint_id:
                return ckpt
        return None

    def get_by_step(self, step: int) -> Optional[Checkpoint]:
        """Get checkpoint closest to a step."""
        if not self.checkpoints:
            return None

        closest = min(self.checkpoints, key=lambda c: abs(c.step - step))
        return closest

    def list_checkpoints(self) -> List[Dict]:
        """List all checkpoints with their metrics."""
        return [c.to_dict() for c in sorted(self.checkpoints, key=lambda c: c.step)]

    def _is_best(self, checkpoint: Checkpoint) -> bool:
        """Check if this checkpoint is the best so far."""
        if self.best_checkpoint is None:
            return True

        current_metric = getattr(checkpoint, self.best_metric)
        best_metric = getattr(self.best_checkpoint, self.best_metric)

        if current_metric is None:
            return False
        if best_metric is None:
            return True

        if self.best_mode == "min":
            return current_metric < best_metric
        else:
            return current_metric > best_metric

    def _cleanup(self):
        """Remove old checkpoints, keeping max_checkpoints."""
        if len(self.checkpoints) <= self.max_checkpoints:
            return

        # Sort by step (oldest first)
        sorted_checkpoints = sorted(self.checkpoints, key=lambda c: c.step)

        # Identify checkpoints to remove
        to_remove = []
        for ckpt in sorted_checkpoints:
            if len(self.checkpoints) - len(to_remove) <= self.max_checkpoints:
                break

            # Don't remove best if keep_best is True
            if self.keep_best and ckpt.is_best:
                continue

            # Don't remove latest
            if ckpt.is_latest:
                continue

            to_remove.append(ckpt)

        # Remove checkpoints
        for ckpt in to_remove:
            self._delete_checkpoint(ckpt)

    def _delete_checkpoint(self, checkpoint: Checkpoint):
        """Delete a checkpoint from disk and registry."""
        # Remove from disk
        checkpoint_path = Path(checkpoint.path)
        if checkpoint_path.exists():
            shutil.rmtree(checkpoint_path)

        # Remove from list
        self.checkpoints.remove(checkpoint)

    def _save_registry(self):
        """Save checkpoint registry to disk."""
        registry = {
            "checkpoints": [c.to_dict() for c in self.checkpoints],
            "best_id": self.best_checkpoint.checkpoint_id if self.best_checkpoint else None,
            "latest_id": self.latest_checkpoint.checkpoint_id if self.latest_checkpoint else None,
            "best_metric": self.best_metric,
            "best_mode": self.best_mode
        }

        with open(self.checkpoint_dir / "registry.json", 'w') as f:
            json.dump(registry, f, indent=2)

    def _load_registry(self):
        """Load checkpoint registry from disk."""
        registry_path = self.checkpoint_dir / "registry.json"

        if not registry_path.exists():
            return

        with open(registry_path) as f:
            registry = json.load(f)

        self.checkpoints = [
            Checkpoint.from_dict(c) for c in registry.get("checkpoints", [])
        ]

        best_id = registry.get("best_id")
        latest_id = registry.get("latest_id")

        self.best_checkpoint = self.get_by_id(best_id) if best_id else None
        self.latest_checkpoint = self.get_by_id(latest_id) if latest_id else None
        self.best_metric = registry.get("best_metric", "val_loss")
        self.best_mode = registry.get("best_mode", "min")

    def _default_save(self, state: Any, path: Path):
        """Default save function for JSON-serializable states."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(state, f, indent=2, default=str)

    def _default_load(self, path: Path) -> Any:
        """Default load function for JSON states."""
        with open(path) as f:
            return json.load(f)

    def get_summary(self) -> Dict:
        """Get summary of checkpoint state."""
        return {
            "total_checkpoints": len(self.checkpoints),
            "best_checkpoint": self.best_checkpoint.to_dict() if self.best_checkpoint else None,
            "latest_checkpoint": self.latest_checkpoint.to_dict() if self.latest_checkpoint else None,
            "checkpoint_dir": str(self.checkpoint_dir),
            "max_checkpoints": self.max_checkpoints
        }
