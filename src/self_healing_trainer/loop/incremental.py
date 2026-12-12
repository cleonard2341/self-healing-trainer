"""
Incremental Trainer - Small batch training with constant evaluation

Train in small increments with evaluation between each step:
- Enables early detection of problems
- Allows for course correction
- Prevents catastrophic failures
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any, Generator
from datetime import datetime
from enum import Enum


class StepStatus(Enum):
    """Status of a training step."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


@dataclass
class TrainStep:
    """A single training step."""

    step_id: int
    batch_indices: List[int]
    batch_size: int
    timestamp: str

    # Results
    status: StepStatus = StepStatus.PENDING
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None
    quality_score: Optional[float] = None

    # Timing
    duration_seconds: Optional[float] = None

    # Metadata
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "step_id": self.step_id,
            "batch_size": self.batch_size,
            "timestamp": self.timestamp,
            "status": self.status.value,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "quality_score": self.quality_score,
            "duration_seconds": self.duration_seconds
        }


@dataclass
class StepResult:
    """Result of executing a training step."""

    step: TrainStep
    success: bool
    should_continue: bool
    message: str

    # Comparison with previous
    loss_delta: Optional[float] = None
    quality_delta: Optional[float] = None

    # Recommendations
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "step": self.step.to_dict(),
            "success": self.success,
            "should_continue": self.should_continue,
            "message": self.message,
            "loss_delta": self.loss_delta,
            "quality_delta": self.quality_delta,
            "recommendations": self.recommendations
        }


class IncrementalTrainer:
    """
    Trains in small increments with evaluation between steps.

    Flow:
    1. Take small batch
    2. Train on batch
    3. Evaluate
    4. Decide: continue, pause, or rollback
    5. Repeat
    """

    def __init__(
        self,
        train_fn: Callable[[List[Dict]], float] = None,
        eval_fn: Callable[[], Dict] = None,
        batch_size: int = 32,
        eval_every: int = 1,
        max_loss_increase: float = 0.1,
        min_quality: float = 0.3
    ):
        """
        Args:
            train_fn: Function to train on a batch, returns loss
            eval_fn: Function to evaluate, returns {"val_loss": ..., "quality": ...}
            batch_size: Examples per training step
            eval_every: Evaluate every N steps
            max_loss_increase: Stop if loss increases by this much
            min_quality: Stop if quality drops below this
        """
        self.train_fn = train_fn
        self.eval_fn = eval_fn
        self.batch_size = batch_size
        self.eval_every = eval_every
        self.max_loss_increase = max_loss_increase
        self.min_quality = min_quality

        # State
        self.steps: List[TrainStep] = []
        self.current_step: int = 0
        self.paused: bool = False
        self.stopped: bool = False

        # Baselines
        self.baseline_loss: Optional[float] = None
        self.baseline_quality: Optional[float] = None

        # Callbacks
        self.on_step_complete: Optional[Callable[[StepResult], None]] = None
        self.on_issue_detected: Optional[Callable[[str], None]] = None

    def create_batches(
        self,
        data: List[Dict],
        shuffle: bool = True
    ) -> List[List[Dict]]:
        """Create batches from training data."""
        import random

        indices = list(range(len(data)))
        if shuffle:
            random.shuffle(indices)

        batches = []
        for i in range(0, len(indices), self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            batch = [data[j] for j in batch_indices]
            batches.append(batch)

        return batches

    def train_step(
        self,
        batch: List[Dict],
        step_id: int = None
    ) -> StepResult:
        """
        Execute a single training step.

        Args:
            batch: Training batch
            step_id: Optional step ID

        Returns:
            StepResult
        """
        if step_id is None:
            step_id = self.current_step

        start_time = datetime.now()

        step = TrainStep(
            step_id=step_id,
            batch_indices=list(range(len(batch))),  # Simplified
            batch_size=len(batch),
            timestamp=start_time.isoformat(),
            status=StepStatus.RUNNING
        )

        try:
            # Train on batch
            if self.train_fn:
                train_loss = self.train_fn(batch)
                step.train_loss = train_loss
            else:
                train_loss = None

            # Evaluate if needed
            if step_id % self.eval_every == 0 and self.eval_fn:
                eval_results = self.eval_fn()
                step.val_loss = eval_results.get("val_loss")
                step.quality_score = eval_results.get("quality")

            step.status = StepStatus.COMPLETED
            step.duration_seconds = (datetime.now() - start_time).total_seconds()

        except Exception as e:
            step.status = StepStatus.FAILED
            step.metadata["error"] = str(e)
            step.duration_seconds = (datetime.now() - start_time).total_seconds()

            return StepResult(
                step=step,
                success=False,
                should_continue=False,
                message=f"Training failed: {str(e)}",
                recommendations=["Check training function", "Review batch data"]
            )

        # Check for issues
        should_continue, message, recommendations = self._check_step(step)

        # Calculate deltas
        loss_delta = None
        quality_delta = None

        if step.val_loss is not None and self.baseline_loss is not None:
            loss_delta = step.val_loss - self.baseline_loss

        if step.quality_score is not None and self.baseline_quality is not None:
            quality_delta = step.quality_score - self.baseline_quality

        # Update baselines if this is the first step
        if self.baseline_loss is None and step.val_loss is not None:
            self.baseline_loss = step.val_loss

        if self.baseline_quality is None and step.quality_score is not None:
            self.baseline_quality = step.quality_score

        # Record step
        self.steps.append(step)
        self.current_step += 1

        result = StepResult(
            step=step,
            success=step.status == StepStatus.COMPLETED,
            should_continue=should_continue,
            message=message,
            loss_delta=loss_delta,
            quality_delta=quality_delta,
            recommendations=recommendations
        )

        # Callbacks
        if self.on_step_complete:
            self.on_step_complete(result)

        if not should_continue and self.on_issue_detected:
            self.on_issue_detected(message)

        return result

    def train_incremental(
        self,
        data: List[Dict],
        max_steps: int = None
    ) -> Generator[StepResult, None, None]:
        """
        Generator that yields results after each training step.

        Args:
            data: Full training data
            max_steps: Maximum steps (None = all data)

        Yields:
            StepResult after each step
        """
        batches = self.create_batches(data)

        if max_steps is not None:
            batches = batches[:max_steps]

        for i, batch in enumerate(batches):
            if self.paused:
                yield StepResult(
                    step=TrainStep(i, [], 0, datetime.now().isoformat()),
                    success=False,
                    should_continue=False,
                    message="Training paused"
                )
                break

            if self.stopped:
                yield StepResult(
                    step=TrainStep(i, [], 0, datetime.now().isoformat()),
                    success=False,
                    should_continue=False,
                    message="Training stopped"
                )
                break

            result = self.train_step(batch, step_id=i)
            yield result

            if not result.should_continue:
                break

    def _check_step(self, step: TrainStep) -> tuple:
        """
        Check if step results indicate problems.

        Returns:
            (should_continue, message, recommendations)
        """
        recommendations = []

        # Check for loss increase
        if step.val_loss is not None and self.baseline_loss is not None:
            loss_increase = step.val_loss - self.baseline_loss
            if loss_increase > self.max_loss_increase:
                recommendations.append("Consider reducing learning rate")
                recommendations.append("Check recent training data quality")
                return (
                    False,
                    f"Loss increased by {loss_increase:.3f} (threshold: {self.max_loss_increase})",
                    recommendations
                )

        # Check for quality drop
        if step.quality_score is not None:
            if step.quality_score < self.min_quality:
                recommendations.append("Rollback to previous checkpoint")
                recommendations.append("Review training data")
                return (
                    False,
                    f"Quality dropped to {step.quality_score:.2f} (min: {self.min_quality})",
                    recommendations
                )

        # All good
        return (True, "Step completed successfully", [])

    def pause(self):
        """Pause training."""
        self.paused = True

    def resume(self):
        """Resume training."""
        self.paused = False

    def stop(self):
        """Stop training."""
        self.stopped = True

    def reset(self):
        """Reset trainer state."""
        self.steps.clear()
        self.current_step = 0
        self.paused = False
        self.stopped = False
        self.baseline_loss = None
        self.baseline_quality = None

    def get_summary(self) -> Dict:
        """Get training summary."""
        completed = [s for s in self.steps if s.status == StepStatus.COMPLETED]
        failed = [s for s in self.steps if s.status == StepStatus.FAILED]

        losses = [s.train_loss for s in completed if s.train_loss is not None]
        qualities = [s.quality_score for s in completed if s.quality_score is not None]

        return {
            "total_steps": len(self.steps),
            "completed_steps": len(completed),
            "failed_steps": len(failed),
            "current_step": self.current_step,
            "paused": self.paused,
            "stopped": self.stopped,
            "avg_loss": sum(losses) / len(losses) if losses else None,
            "avg_quality": sum(qualities) / len(qualities) if qualities else None,
            "baseline_loss": self.baseline_loss,
            "baseline_quality": self.baseline_quality
        }

    def get_history(self) -> List[Dict]:
        """Get step history."""
        return [s.to_dict() for s in self.steps]
