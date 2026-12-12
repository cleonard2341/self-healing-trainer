"""
Adaptive Learning Rate - Adjust learning rate based on feedback

Implements adaptive learning rate strategies:
- Reduce on plateau
- Warmup
- Cyclical
- Loss-based adjustment
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
from enum import Enum
import math


class LRStrategy(Enum):
    """Learning rate adjustment strategies."""
    CONSTANT = "constant"
    REDUCE_ON_PLATEAU = "reduce_on_plateau"
    WARMUP_DECAY = "warmup_decay"
    CYCLICAL = "cyclical"
    COSINE_ANNEALING = "cosine_annealing"
    ADAPTIVE = "adaptive"  # Based on loss feedback


@dataclass
class LRDecision:
    """Decision about learning rate adjustment."""

    new_lr: float
    old_lr: float
    reason: str
    should_adjust: bool

    def to_dict(self) -> Dict:
        return {
            "new_lr": self.new_lr,
            "old_lr": self.old_lr,
            "reason": self.reason,
            "should_adjust": self.should_adjust
        }


@dataclass
class LRState:
    """State for learning rate scheduler."""

    current_lr: float
    initial_lr: float
    step: int
    best_loss: float
    patience_counter: int
    num_bad_steps: int


class AdaptiveLR:
    """
    Adaptive learning rate scheduler.

    Adjusts learning rate based on:
    - Loss trends
    - Quality feedback
    - Training dynamics
    """

    def __init__(
        self,
        initial_lr: float = 1e-4,
        strategy: LRStrategy = LRStrategy.REDUCE_ON_PLATEAU,
        min_lr: float = 1e-7,
        max_lr: float = 1e-2,
        patience: int = 5,
        factor: float = 0.5,
        warmup_steps: int = 100,
        total_steps: int = 10000
    ):
        """
        Args:
            initial_lr: Starting learning rate
            strategy: LR adjustment strategy
            min_lr: Minimum learning rate
            max_lr: Maximum learning rate
            patience: Steps without improvement before reducing
            factor: Factor to reduce LR by
            warmup_steps: Steps for warmup phase
            total_steps: Total expected training steps
        """
        self.initial_lr = initial_lr
        self.strategy = strategy
        self.min_lr = min_lr
        self.max_lr = max_lr
        self.patience = patience
        self.factor = factor
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps

        # State
        self.state = LRState(
            current_lr=initial_lr,
            initial_lr=initial_lr,
            step=0,
            best_loss=float('inf'),
            patience_counter=0,
            num_bad_steps=0
        )

        # History
        self.lr_history: List[float] = [initial_lr]
        self.loss_history: List[float] = []

    def step(
        self,
        loss: float = None,
        quality: float = None
    ) -> LRDecision:
        """
        Take a step and potentially adjust learning rate.

        Args:
            loss: Current loss value
            quality: Current quality score

        Returns:
            LRDecision
        """
        self.state.step += 1
        old_lr = self.state.current_lr

        if loss is not None:
            self.loss_history.append(loss)

        # Apply strategy
        if self.strategy == LRStrategy.CONSTANT:
            new_lr = self.initial_lr
            reason = "Constant LR"
            should_adjust = False

        elif self.strategy == LRStrategy.REDUCE_ON_PLATEAU:
            new_lr, reason, should_adjust = self._reduce_on_plateau(loss)

        elif self.strategy == LRStrategy.WARMUP_DECAY:
            new_lr, reason, should_adjust = self._warmup_decay()

        elif self.strategy == LRStrategy.CYCLICAL:
            new_lr, reason, should_adjust = self._cyclical()

        elif self.strategy == LRStrategy.COSINE_ANNEALING:
            new_lr, reason, should_adjust = self._cosine_annealing()

        elif self.strategy == LRStrategy.ADAPTIVE:
            new_lr, reason, should_adjust = self._adaptive(loss, quality)

        else:
            new_lr = self.state.current_lr
            reason = "Unknown strategy"
            should_adjust = False

        # Clamp to bounds
        new_lr = max(self.min_lr, min(self.max_lr, new_lr))

        if should_adjust:
            self.state.current_lr = new_lr
            self.lr_history.append(new_lr)

        return LRDecision(
            new_lr=new_lr,
            old_lr=old_lr,
            reason=reason,
            should_adjust=should_adjust
        )

    def _reduce_on_plateau(self, loss: float) -> tuple:
        """Reduce LR when loss stops improving."""
        if loss is None:
            return self.state.current_lr, "No loss provided", False

        if loss < self.state.best_loss:
            self.state.best_loss = loss
            self.state.patience_counter = 0
            return self.state.current_lr, "Loss improved", False

        self.state.patience_counter += 1

        if self.state.patience_counter >= self.patience:
            new_lr = self.state.current_lr * self.factor
            self.state.patience_counter = 0
            return new_lr, f"Reduced LR after {self.patience} steps without improvement", True

        return self.state.current_lr, f"Patience {self.state.patience_counter}/{self.patience}", False

    def _warmup_decay(self) -> tuple:
        """Warmup then decay."""
        step = self.state.step

        if step < self.warmup_steps:
            # Linear warmup
            progress = step / self.warmup_steps
            new_lr = self.initial_lr * progress
            return new_lr, f"Warmup: {step}/{self.warmup_steps}", True

        else:
            # Linear decay
            decay_steps = self.total_steps - self.warmup_steps
            progress = (step - self.warmup_steps) / decay_steps
            new_lr = self.initial_lr * (1 - progress)
            return max(new_lr, self.min_lr), f"Decay: step {step}", True

    def _cyclical(self) -> tuple:
        """Cyclical learning rate (triangular)."""
        step = self.state.step
        cycle_length = 2000  # Steps per cycle

        cycle_position = step % cycle_length
        half_cycle = cycle_length // 2

        if cycle_position < half_cycle:
            # Increasing phase
            progress = cycle_position / half_cycle
            new_lr = self.min_lr + (self.max_lr - self.min_lr) * progress
        else:
            # Decreasing phase
            progress = (cycle_position - half_cycle) / half_cycle
            new_lr = self.max_lr - (self.max_lr - self.min_lr) * progress

        return new_lr, f"Cyclical: step {step}", True

    def _cosine_annealing(self) -> tuple:
        """Cosine annealing schedule."""
        step = self.state.step
        progress = min(step / self.total_steps, 1.0)

        # Cosine decay from initial to min
        new_lr = self.min_lr + (self.initial_lr - self.min_lr) * (
            1 + math.cos(math.pi * progress)
        ) / 2

        return new_lr, f"Cosine annealing: {progress:.1%}", True

    def _adaptive(self, loss: float, quality: float) -> tuple:
        """Adaptive LR based on loss and quality trends."""
        # Look at recent loss trend
        if len(self.loss_history) < 5:
            return self.state.current_lr, "Insufficient history", False

        recent_losses = self.loss_history[-5:]
        trend = recent_losses[-1] - recent_losses[0]

        # Loss increasing - reduce LR
        if trend > 0.1:
            new_lr = self.state.current_lr * 0.5
            self.state.num_bad_steps += 1
            return new_lr, f"Loss trending up, reducing LR", True

        # Loss decreasing steadily - might increase LR
        if trend < -0.05 and self.state.num_bad_steps == 0:
            # Only increase if we've been stable
            if all(recent_losses[i] >= recent_losses[i+1] for i in range(len(recent_losses)-1)):
                new_lr = min(self.state.current_lr * 1.1, self.max_lr)
                return new_lr, "Loss steadily decreasing, increasing LR", True

        # Loss stable
        self.state.num_bad_steps = max(0, self.state.num_bad_steps - 1)
        return self.state.current_lr, "Loss stable", False

    def get_lr(self) -> float:
        """Get current learning rate."""
        return self.state.current_lr

    def set_lr(self, lr: float):
        """Manually set learning rate."""
        self.state.current_lr = lr
        self.lr_history.append(lr)

    def reset(self):
        """Reset scheduler state."""
        self.state = LRState(
            current_lr=self.initial_lr,
            initial_lr=self.initial_lr,
            step=0,
            best_loss=float('inf'),
            patience_counter=0,
            num_bad_steps=0
        )
        self.lr_history = [self.initial_lr]
        self.loss_history = []

    def get_summary(self) -> Dict:
        """Get scheduler summary."""
        return {
            "current_lr": self.state.current_lr,
            "initial_lr": self.initial_lr,
            "step": self.state.step,
            "strategy": self.strategy.value,
            "best_loss": self.state.best_loss if self.state.best_loss != float('inf') else None,
            "patience_counter": self.state.patience_counter,
            "lr_history_length": len(self.lr_history)
        }


def create_warmup_cosine_scheduler(
    initial_lr: float,
    warmup_steps: int,
    total_steps: int
) -> AdaptiveLR:
    """Create a warmup + cosine annealing scheduler."""
    # Custom scheduler that combines warmup and cosine
    scheduler = AdaptiveLR(
        initial_lr=initial_lr,
        strategy=LRStrategy.WARMUP_DECAY,  # Will use custom logic
        warmup_steps=warmup_steps,
        total_steps=total_steps
    )

    # Override step method with custom logic
    original_step = scheduler.step

    def custom_step(loss=None, quality=None):
        step = scheduler.state.step + 1

        if step <= warmup_steps:
            # Linear warmup
            progress = step / warmup_steps
            new_lr = initial_lr * progress
            scheduler.state.current_lr = new_lr
            scheduler.state.step = step
            scheduler.lr_history.append(new_lr)
            if loss:
                scheduler.loss_history.append(loss)
            return LRDecision(new_lr, scheduler.state.current_lr, f"Warmup {step}/{warmup_steps}", True)
        else:
            # Cosine annealing for remaining steps
            remaining_steps = total_steps - warmup_steps
            progress = min((step - warmup_steps) / remaining_steps, 1.0)
            new_lr = scheduler.min_lr + (initial_lr - scheduler.min_lr) * (
                1 + math.cos(math.pi * progress)
            ) / 2
            scheduler.state.current_lr = new_lr
            scheduler.state.step = step
            scheduler.lr_history.append(new_lr)
            if loss:
                scheduler.loss_history.append(loss)
            return LRDecision(new_lr, scheduler.state.current_lr, f"Cosine {progress:.1%}", True)

    scheduler.step = custom_step
    return scheduler
