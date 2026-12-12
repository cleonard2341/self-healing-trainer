"""
Stopping - Detects when to stop training

Implements early stopping strategies:
- Validation loss monitoring
- Quality regression detection
- Overfitting detection
- Patience-based stopping
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
import statistics


class StopReason(Enum):
    """Reasons for stopping training."""
    NOT_STOPPED = "not_stopped"
    MAX_STEPS = "max_steps"
    PATIENCE_EXCEEDED = "patience_exceeded"
    QUALITY_REGRESSION = "quality_regression"
    OVERFITTING = "overfitting"
    CONVERGED = "converged"
    DIVERGED = "diverged"
    MANUAL = "manual"


@dataclass
class StoppingDecision:
    """Decision about whether to stop training."""

    should_stop: bool
    reason: StopReason
    explanation: str
    metrics: Dict[str, float]
    recommendation: str

    def to_dict(self) -> Dict:
        return {
            "should_stop": self.should_stop,
            "reason": self.reason.value,
            "explanation": self.explanation,
            "metrics": self.metrics,
            "recommendation": self.recommendation
        }


@dataclass
class StoppingCriteria:
    """Configuration for stopping criteria."""

    # Patience-based
    patience: int = 5                    # Steps without improvement
    min_delta: float = 0.001             # Minimum improvement to count

    # Loss-based
    max_loss_increase: float = 0.1       # Stop if loss increases by this much
    divergence_threshold: float = 10.0   # Stop if loss exceeds this

    # Quality-based
    min_quality: float = 0.3             # Stop if quality drops below
    quality_regression_threshold: float = 0.1  # Quality drop threshold

    # Overfitting
    train_val_gap_threshold: float = 0.2  # Gap between train/val loss

    # Steps
    max_steps: int = 10000               # Maximum training steps
    min_steps: int = 100                 # Minimum before stopping allowed

    # Convergence
    convergence_window: int = 10         # Window for convergence check
    convergence_threshold: float = 0.001  # Variance threshold for convergence


class EarlyStopMonitor:
    """
    Monitors training and decides when to stop.

    Tracks:
    1. Training loss
    2. Validation loss
    3. Quality scores
    4. Learning dynamics
    """

    def __init__(self, criteria: StoppingCriteria = None):
        """
        Args:
            criteria: Stopping criteria configuration
        """
        self.criteria = criteria or StoppingCriteria()

        # History tracking
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.quality_scores: List[float] = []
        self.steps: int = 0

        # Best values
        self.best_val_loss: float = float('inf')
        self.best_quality: float = 0.0
        self.best_step: int = 0

        # Patience counter
        self.patience_counter: int = 0

        # State
        self.stopped: bool = False
        self.stop_reason: StopReason = StopReason.NOT_STOPPED

    def step(
        self,
        train_loss: float = None,
        val_loss: float = None,
        quality_score: float = None
    ) -> StoppingDecision:
        """
        Record a training step and check stopping criteria.

        Args:
            train_loss: Training loss for this step
            val_loss: Validation loss for this step
            quality_score: Quality score from evaluation

        Returns:
            StoppingDecision
        """
        self.steps += 1

        # Record metrics
        if train_loss is not None:
            self.train_losses.append(train_loss)

        if val_loss is not None:
            self.val_losses.append(val_loss)

            # Check for improvement
            if val_loss < self.best_val_loss - self.criteria.min_delta:
                self.best_val_loss = val_loss
                self.best_step = self.steps
                self.patience_counter = 0
            else:
                self.patience_counter += 1

        if quality_score is not None:
            self.quality_scores.append(quality_score)

            if quality_score > self.best_quality:
                self.best_quality = quality_score

        # Check all stopping criteria
        return self._check_criteria()

    def _check_criteria(self) -> StoppingDecision:
        """Check all stopping criteria."""

        metrics = self._get_current_metrics()

        # Already stopped
        if self.stopped:
            return StoppingDecision(
                should_stop=True,
                reason=self.stop_reason,
                explanation="Training already stopped",
                metrics=metrics,
                recommendation="Training has ended"
            )

        # Minimum steps not reached
        if self.steps < self.criteria.min_steps:
            return StoppingDecision(
                should_stop=False,
                reason=StopReason.NOT_STOPPED,
                explanation=f"Below minimum steps ({self.steps}/{self.criteria.min_steps})",
                metrics=metrics,
                recommendation="Continue training"
            )

        # Check max steps
        if self.steps >= self.criteria.max_steps:
            self._stop(StopReason.MAX_STEPS)
            return StoppingDecision(
                should_stop=True,
                reason=StopReason.MAX_STEPS,
                explanation=f"Reached maximum steps ({self.criteria.max_steps})",
                metrics=metrics,
                recommendation="Training complete - max steps reached"
            )

        # Check patience
        if self.patience_counter >= self.criteria.patience:
            self._stop(StopReason.PATIENCE_EXCEEDED)
            return StoppingDecision(
                should_stop=True,
                reason=StopReason.PATIENCE_EXCEEDED,
                explanation=f"No improvement for {self.criteria.patience} steps",
                metrics=metrics,
                recommendation=f"Restore checkpoint from step {self.best_step}"
            )

        # Check divergence
        if self.val_losses and self.val_losses[-1] > self.criteria.divergence_threshold:
            self._stop(StopReason.DIVERGED)
            return StoppingDecision(
                should_stop=True,
                reason=StopReason.DIVERGED,
                explanation=f"Loss diverged ({self.val_losses[-1]:.3f})",
                metrics=metrics,
                recommendation="Reduce learning rate and restart"
            )

        # Check quality regression
        if self._check_quality_regression():
            self._stop(StopReason.QUALITY_REGRESSION)
            return StoppingDecision(
                should_stop=True,
                reason=StopReason.QUALITY_REGRESSION,
                explanation="Quality score dropped significantly",
                metrics=metrics,
                recommendation=f"Restore checkpoint from step {self.best_step}"
            )

        # Check overfitting
        overfitting_gap = self._check_overfitting()
        if overfitting_gap and overfitting_gap > self.criteria.train_val_gap_threshold:
            self._stop(StopReason.OVERFITTING)
            return StoppingDecision(
                should_stop=True,
                reason=StopReason.OVERFITTING,
                explanation=f"Train/val gap: {overfitting_gap:.3f}",
                metrics=metrics,
                recommendation="Add regularization or reduce model capacity"
            )

        # Check convergence
        if self._check_convergence():
            self._stop(StopReason.CONVERGED)
            return StoppingDecision(
                should_stop=True,
                reason=StopReason.CONVERGED,
                explanation="Training has converged",
                metrics=metrics,
                recommendation="Training complete - model has converged"
            )

        # Continue training
        return StoppingDecision(
            should_stop=False,
            reason=StopReason.NOT_STOPPED,
            explanation="All criteria passed",
            metrics=metrics,
            recommendation="Continue training"
        )

    def _check_quality_regression(self) -> bool:
        """Check if quality has regressed significantly."""
        if len(self.quality_scores) < 5:
            return False

        # Compare recent quality to best
        recent_quality = statistics.mean(self.quality_scores[-5:])
        quality_drop = self.best_quality - recent_quality

        return quality_drop > self.criteria.quality_regression_threshold

    def _check_overfitting(self) -> Optional[float]:
        """Check for overfitting (train/val gap)."""
        if len(self.train_losses) < 10 or len(self.val_losses) < 10:
            return None

        recent_train = statistics.mean(self.train_losses[-10:])
        recent_val = statistics.mean(self.val_losses[-10:])

        # Overfitting = val loss much higher than train loss
        if recent_train > 0:
            gap = (recent_val - recent_train) / recent_train
            return gap

        return None

    def _check_convergence(self) -> bool:
        """Check if training has converged."""
        window = self.criteria.convergence_window

        if len(self.val_losses) < window:
            return False

        recent = self.val_losses[-window:]
        variance = statistics.variance(recent) if len(recent) > 1 else float('inf')

        return variance < self.criteria.convergence_threshold

    def _stop(self, reason: StopReason):
        """Mark training as stopped."""
        self.stopped = True
        self.stop_reason = reason

    def _get_current_metrics(self) -> Dict[str, float]:
        """Get current training metrics."""
        metrics = {
            "steps": self.steps,
            "patience_counter": self.patience_counter,
            "best_step": self.best_step
        }

        if self.train_losses:
            metrics["train_loss"] = self.train_losses[-1]
            metrics["train_loss_mean"] = statistics.mean(self.train_losses[-10:]) if len(self.train_losses) >= 10 else statistics.mean(self.train_losses)

        if self.val_losses:
            metrics["val_loss"] = self.val_losses[-1]
            metrics["best_val_loss"] = self.best_val_loss
            metrics["val_loss_mean"] = statistics.mean(self.val_losses[-10:]) if len(self.val_losses) >= 10 else statistics.mean(self.val_losses)

        if self.quality_scores:
            metrics["quality"] = self.quality_scores[-1]
            metrics["best_quality"] = self.best_quality

        return metrics

    def get_summary(self) -> Dict:
        """Get summary of training progress."""
        return {
            "steps": self.steps,
            "stopped": self.stopped,
            "stop_reason": self.stop_reason.value,
            "best_step": self.best_step,
            "best_val_loss": self.best_val_loss,
            "best_quality": self.best_quality,
            "patience_counter": self.patience_counter,
            "metrics_history": {
                "train_losses": len(self.train_losses),
                "val_losses": len(self.val_losses),
                "quality_scores": len(self.quality_scores)
            }
        }

    def should_save_checkpoint(self) -> bool:
        """Check if we should save a checkpoint (best so far)."""
        if not self.val_losses:
            return False

        return self.val_losses[-1] <= self.best_val_loss

    def reset(self):
        """Reset the monitor for a new training run."""
        self.train_losses.clear()
        self.val_losses.clear()
        self.quality_scores.clear()
        self.steps = 0
        self.best_val_loss = float('inf')
        self.best_quality = 0.0
        self.best_step = 0
        self.patience_counter = 0
        self.stopped = False
        self.stop_reason = StopReason.NOT_STOPPED


def create_aggressive_criteria() -> StoppingCriteria:
    """Create criteria that stops early to prevent overfitting."""
    return StoppingCriteria(
        patience=3,
        min_delta=0.005,
        max_loss_increase=0.05,
        quality_regression_threshold=0.05,
        train_val_gap_threshold=0.1
    )


def create_patient_criteria() -> StoppingCriteria:
    """Create criteria that allows more training."""
    return StoppingCriteria(
        patience=10,
        min_delta=0.0001,
        max_loss_increase=0.2,
        quality_regression_threshold=0.2,
        train_val_gap_threshold=0.3
    )
