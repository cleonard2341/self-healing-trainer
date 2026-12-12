"""
Rollback Controller - Automatic rollback on quality drop

Handles:
- Detecting when rollback is needed
- Executing rollback
- Tracking rollback history
- Preventing rollback loops
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any
from datetime import datetime
from enum import Enum

from .manager import CheckpointManager, Checkpoint


class RollbackReason(Enum):
    """Reasons for triggering a rollback."""
    QUALITY_DROP = "quality_drop"
    LOSS_SPIKE = "loss_spike"
    DIVERGENCE = "divergence"
    CAPABILITY_LOSS = "capability_loss"
    MANUAL = "manual"
    OVERFITTING = "overfitting"


@dataclass
class RollbackEvent:
    """A rollback event."""

    event_id: str
    timestamp: str
    reason: RollbackReason
    explanation: str

    # What we rolled back from/to
    from_step: int
    to_step: int
    from_checkpoint: str
    to_checkpoint: str

    # Metrics at rollback time
    metrics_before: Dict[str, float]
    metrics_after: Dict[str, float]

    # Adjustments made
    adjustments: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "reason": self.reason.value,
            "explanation": self.explanation,
            "from_step": self.from_step,
            "to_step": self.to_step,
            "from_checkpoint": self.from_checkpoint,
            "to_checkpoint": self.to_checkpoint,
            "metrics_before": self.metrics_before,
            "metrics_after": self.metrics_after,
            "adjustments": self.adjustments
        }


@dataclass
class RollbackDecision:
    """Decision about whether to rollback."""

    should_rollback: bool
    reason: Optional[RollbackReason]
    explanation: str
    target_checkpoint: Optional[Checkpoint]
    suggested_adjustments: List[str]
    confidence: float


class RollbackController:
    """
    Controls automatic rollback during training.

    Monitors metrics and triggers rollback when:
    1. Quality drops significantly
    2. Loss spikes
    3. Model diverges
    4. Specific capabilities are lost
    """

    def __init__(
        self,
        checkpoint_manager: CheckpointManager,
        quality_threshold: float = 0.1,  # Quality drop to trigger
        loss_spike_threshold: float = 0.5,  # Loss increase to trigger
        max_rollbacks: int = 3,  # Max rollbacks per training run
        cooldown_steps: int = 100  # Steps between rollbacks
    ):
        """
        Args:
            checkpoint_manager: Checkpoint manager to use
            quality_threshold: Quality drop threshold for rollback
            loss_spike_threshold: Loss spike threshold for rollback
            max_rollbacks: Maximum rollbacks allowed
            cooldown_steps: Minimum steps between rollbacks
        """
        self.checkpoint_manager = checkpoint_manager
        self.quality_threshold = quality_threshold
        self.loss_spike_threshold = loss_spike_threshold
        self.max_rollbacks = max_rollbacks
        self.cooldown_steps = cooldown_steps

        # State
        self.rollback_history: List[RollbackEvent] = []
        self.current_step: int = 0
        self.last_rollback_step: int = -self.cooldown_steps  # Allow immediate rollback

        # Baseline metrics (from best checkpoint)
        self.baseline_quality: Optional[float] = None
        self.baseline_loss: Optional[float] = None

        # Callbacks
        self.on_rollback: Optional[Callable[[RollbackEvent], None]] = None

    def check_rollback(
        self,
        current_step: int,
        current_quality: float = None,
        current_loss: float = None,
        additional_metrics: Dict[str, float] = None
    ) -> RollbackDecision:
        """
        Check if rollback should be triggered.

        Args:
            current_step: Current training step
            current_quality: Current quality score
            current_loss: Current validation loss
            additional_metrics: Any additional metrics to consider

        Returns:
            RollbackDecision
        """
        self.current_step = current_step

        # Check if we're in cooldown
        if current_step - self.last_rollback_step < self.cooldown_steps:
            return RollbackDecision(
                should_rollback=False,
                reason=None,
                explanation=f"In cooldown ({current_step - self.last_rollback_step}/{self.cooldown_steps} steps)",
                target_checkpoint=None,
                suggested_adjustments=[],
                confidence=0.0
            )

        # Check if we've hit max rollbacks
        if len(self.rollback_history) >= self.max_rollbacks:
            return RollbackDecision(
                should_rollback=False,
                reason=None,
                explanation=f"Max rollbacks reached ({self.max_rollbacks})",
                target_checkpoint=None,
                suggested_adjustments=["Consider stopping training or adjusting hyperparameters"],
                confidence=0.0
            )

        # Update baselines from best checkpoint if needed
        self._update_baselines()

        # Check various rollback conditions
        decisions = []

        # 1. Quality drop
        if current_quality is not None and self.baseline_quality is not None:
            quality_drop = self.baseline_quality - current_quality
            if quality_drop > self.quality_threshold:
                decisions.append(RollbackDecision(
                    should_rollback=True,
                    reason=RollbackReason.QUALITY_DROP,
                    explanation=f"Quality dropped by {quality_drop:.3f} (threshold: {self.quality_threshold})",
                    target_checkpoint=self.checkpoint_manager.best_checkpoint,
                    suggested_adjustments=[
                        "Reduce learning rate",
                        "Increase regularization",
                        "Review recent training data"
                    ],
                    confidence=min(quality_drop / self.quality_threshold, 1.0)
                ))

        # 2. Loss spike
        if current_loss is not None and self.baseline_loss is not None:
            if self.baseline_loss > 0:
                loss_increase = (current_loss - self.baseline_loss) / self.baseline_loss
                if loss_increase > self.loss_spike_threshold:
                    decisions.append(RollbackDecision(
                        should_rollback=True,
                        reason=RollbackReason.LOSS_SPIKE,
                        explanation=f"Loss increased by {loss_increase:.1%} (threshold: {self.loss_spike_threshold:.1%})",
                        target_checkpoint=self.checkpoint_manager.best_checkpoint,
                        suggested_adjustments=[
                            "Reduce learning rate significantly",
                            "Check for corrupted training data",
                            "Verify gradient clipping is enabled"
                        ],
                        confidence=min(loss_increase / self.loss_spike_threshold, 1.0)
                    ))

        # 3. Divergence (loss too high)
        if current_loss is not None and current_loss > 10.0:
            decisions.append(RollbackDecision(
                should_rollback=True,
                reason=RollbackReason.DIVERGENCE,
                explanation=f"Model diverged (loss: {current_loss:.3f})",
                target_checkpoint=self.checkpoint_manager.best_checkpoint,
                suggested_adjustments=[
                    "Reduce learning rate drastically",
                    "Reset optimizer state",
                    "Check for NaN in gradients"
                ],
                confidence=1.0
            ))

        # Return highest confidence decision
        if decisions:
            return max(decisions, key=lambda d: d.confidence)

        return RollbackDecision(
            should_rollback=False,
            reason=None,
            explanation="All metrics within acceptable range",
            target_checkpoint=None,
            suggested_adjustments=[],
            confidence=0.0
        )

    def execute_rollback(
        self,
        decision: RollbackDecision,
        load_model_fn: Callable[[Any], None] = None
    ) -> RollbackEvent:
        """
        Execute a rollback.

        Args:
            decision: The rollback decision
            load_model_fn: Function to load model state

        Returns:
            RollbackEvent
        """
        if not decision.should_rollback or decision.target_checkpoint is None:
            raise ValueError("Cannot execute rollback: decision does not recommend rollback")

        target = decision.target_checkpoint

        # Load the checkpoint
        model_state = self.checkpoint_manager.load(target)

        # Apply to model if callback provided
        if load_model_fn:
            load_model_fn(model_state)

        # Create rollback event
        current_checkpoint = self.checkpoint_manager.latest_checkpoint
        event = RollbackEvent(
            event_id=f"rollback_{len(self.rollback_history)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            timestamp=datetime.now().isoformat(),
            reason=decision.reason,
            explanation=decision.explanation,
            from_step=self.current_step,
            to_step=target.step,
            from_checkpoint=current_checkpoint.checkpoint_id if current_checkpoint else "unknown",
            to_checkpoint=target.checkpoint_id,
            metrics_before={
                "quality": self.baseline_quality,
                "loss": self.baseline_loss
            },
            metrics_after={
                "quality": target.quality_score,
                "loss": target.val_loss
            },
            adjustments=decision.suggested_adjustments
        )

        # Record
        self.rollback_history.append(event)
        self.last_rollback_step = self.current_step

        # Callback
        if self.on_rollback:
            self.on_rollback(event)

        return event

    def manual_rollback(
        self,
        target_checkpoint: Checkpoint = None,
        target_step: int = None,
        reason: str = "Manual rollback requested",
        load_model_fn: Callable[[Any], None] = None
    ) -> RollbackEvent:
        """
        Manually trigger a rollback.

        Args:
            target_checkpoint: Checkpoint to rollback to
            target_step: Or step number to rollback to
            reason: Reason for rollback
            load_model_fn: Function to load model state
        """
        if target_checkpoint is None:
            if target_step is not None:
                target_checkpoint = self.checkpoint_manager.get_by_step(target_step)
            else:
                target_checkpoint = self.checkpoint_manager.best_checkpoint

        if target_checkpoint is None:
            raise ValueError("No valid checkpoint found for rollback")

        decision = RollbackDecision(
            should_rollback=True,
            reason=RollbackReason.MANUAL,
            explanation=reason,
            target_checkpoint=target_checkpoint,
            suggested_adjustments=[],
            confidence=1.0
        )

        return self.execute_rollback(decision, load_model_fn)

    def _update_baselines(self):
        """Update baseline metrics from best checkpoint."""
        best = self.checkpoint_manager.best_checkpoint

        if best:
            if best.quality_score is not None:
                self.baseline_quality = best.quality_score
            if best.val_loss is not None:
                self.baseline_loss = best.val_loss

    def get_history(self) -> List[Dict]:
        """Get rollback history."""
        return [e.to_dict() for e in self.rollback_history]

    def get_summary(self) -> Dict:
        """Get summary of rollback state."""
        return {
            "total_rollbacks": len(self.rollback_history),
            "max_rollbacks": self.max_rollbacks,
            "remaining_rollbacks": self.max_rollbacks - len(self.rollback_history),
            "last_rollback_step": self.last_rollback_step,
            "cooldown_remaining": max(0, self.cooldown_steps - (self.current_step - self.last_rollback_step)),
            "baseline_quality": self.baseline_quality,
            "baseline_loss": self.baseline_loss,
            "rollback_reasons": [e.reason.value for e in self.rollback_history]
        }

    def reset(self):
        """Reset rollback state for new training run."""
        self.rollback_history.clear()
        self.current_step = 0
        self.last_rollback_step = -self.cooldown_steps
        self.baseline_quality = None
        self.baseline_loss = None
