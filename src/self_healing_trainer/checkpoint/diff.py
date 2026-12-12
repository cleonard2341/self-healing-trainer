"""
Checkpoint Diff - Analyze what changed between checkpoints

Helps understand:
- What changed between checkpoints
- Why performance improved or degraded
- Which layers/components changed most
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum
import json

from .manager import Checkpoint, CheckpointManager


class ChangeType(Enum):
    """Types of changes between checkpoints."""
    NO_CHANGE = "no_change"
    SMALL_CHANGE = "small_change"
    MODERATE_CHANGE = "moderate_change"
    LARGE_CHANGE = "large_change"
    COMPLETE_CHANGE = "complete_change"


@dataclass
class ComponentDiff:
    """Diff for a single model component."""

    component_name: str
    change_type: ChangeType
    change_magnitude: float  # 0-1
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "component_name": self.component_name,
            "change_type": self.change_type.value,
            "change_magnitude": self.change_magnitude,
            "details": self.details
        }


@dataclass
class DiffAnalysis:
    """Complete analysis of changes between checkpoints."""

    from_checkpoint: str
    to_checkpoint: str
    from_step: int
    to_step: int
    steps_between: int

    # Overall change
    overall_change: ChangeType
    overall_magnitude: float

    # Per-component changes
    component_diffs: List[ComponentDiff]

    # Metrics changes
    metric_changes: Dict[str, float]

    # Analysis
    summary: str
    most_changed: List[str]
    least_changed: List[str]
    recommendations: List[str]

    def to_dict(self) -> Dict:
        return {
            "from_checkpoint": self.from_checkpoint,
            "to_checkpoint": self.to_checkpoint,
            "from_step": self.from_step,
            "to_step": self.to_step,
            "steps_between": self.steps_between,
            "overall_change": self.overall_change.value,
            "overall_magnitude": self.overall_magnitude,
            "component_diffs": [c.to_dict() for c in self.component_diffs],
            "metric_changes": self.metric_changes,
            "summary": self.summary,
            "most_changed": self.most_changed,
            "least_changed": self.least_changed,
            "recommendations": self.recommendations
        }


class CheckpointDiff:
    """
    Analyzes differences between checkpoints.

    Can analyze:
    1. Metric changes (loss, quality)
    2. Weight changes (if accessible)
    3. Behavior changes (output comparison)
    """

    def __init__(
        self,
        checkpoint_manager: CheckpointManager,
        weight_diff_fn: callable = None
    ):
        """
        Args:
            checkpoint_manager: Checkpoint manager
            weight_diff_fn: Optional function to diff model weights
        """
        self.checkpoint_manager = checkpoint_manager
        self.weight_diff_fn = weight_diff_fn

        # Thresholds for change classification
        self.thresholds = {
            ChangeType.NO_CHANGE: 0.001,
            ChangeType.SMALL_CHANGE: 0.01,
            ChangeType.MODERATE_CHANGE: 0.1,
            ChangeType.LARGE_CHANGE: 0.5,
        }

    def diff(
        self,
        checkpoint_a: Checkpoint = None,
        checkpoint_b: Checkpoint = None,
        checkpoint_id_a: str = None,
        checkpoint_id_b: str = None
    ) -> DiffAnalysis:
        """
        Analyze differences between two checkpoints.

        Args:
            checkpoint_a: First checkpoint (earlier)
            checkpoint_b: Second checkpoint (later)
            checkpoint_id_a: Or ID of first checkpoint
            checkpoint_id_b: Or ID of second checkpoint

        Returns:
            DiffAnalysis
        """
        # Resolve checkpoints
        if checkpoint_a is None and checkpoint_id_a:
            checkpoint_a = self.checkpoint_manager.get_by_id(checkpoint_id_a)
        if checkpoint_b is None and checkpoint_id_b:
            checkpoint_b = self.checkpoint_manager.get_by_id(checkpoint_id_b)

        if checkpoint_a is None or checkpoint_b is None:
            raise ValueError("Both checkpoints must be provided")

        # Ensure a is earlier than b
        if checkpoint_a.step > checkpoint_b.step:
            checkpoint_a, checkpoint_b = checkpoint_b, checkpoint_a

        # Calculate metric changes
        metric_changes = self._calculate_metric_changes(checkpoint_a, checkpoint_b)

        # Calculate component diffs if possible
        component_diffs = []
        if self.weight_diff_fn:
            state_a = self.checkpoint_manager.load(checkpoint_a)
            state_b = self.checkpoint_manager.load(checkpoint_b)
            component_diffs = self._calculate_weight_diffs(state_a, state_b)

        # Calculate overall change
        if component_diffs:
            magnitudes = [c.change_magnitude for c in component_diffs]
            overall_magnitude = sum(magnitudes) / len(magnitudes)
        else:
            # Use metric changes as proxy
            metric_magnitudes = [abs(v) for v in metric_changes.values() if v is not None]
            overall_magnitude = sum(metric_magnitudes) / len(metric_magnitudes) if metric_magnitudes else 0

        overall_change = self._magnitude_to_change_type(overall_magnitude)

        # Find most and least changed
        if component_diffs:
            sorted_components = sorted(component_diffs, key=lambda c: c.change_magnitude, reverse=True)
            most_changed = [c.component_name for c in sorted_components[:3]]
            least_changed = [c.component_name for c in sorted_components[-3:]]
        else:
            most_changed = []
            least_changed = []

        # Generate recommendations
        recommendations = self._generate_recommendations(
            overall_change, metric_changes, component_diffs
        )

        # Generate summary
        summary = self._generate_summary(
            checkpoint_a, checkpoint_b, overall_change, metric_changes
        )

        return DiffAnalysis(
            from_checkpoint=checkpoint_a.checkpoint_id,
            to_checkpoint=checkpoint_b.checkpoint_id,
            from_step=checkpoint_a.step,
            to_step=checkpoint_b.step,
            steps_between=checkpoint_b.step - checkpoint_a.step,
            overall_change=overall_change,
            overall_magnitude=overall_magnitude,
            component_diffs=component_diffs,
            metric_changes=metric_changes,
            summary=summary,
            most_changed=most_changed,
            least_changed=least_changed,
            recommendations=recommendations
        )

    def diff_from_best(self, current_checkpoint: Checkpoint = None) -> DiffAnalysis:
        """Diff current/latest checkpoint from best."""
        if current_checkpoint is None:
            current_checkpoint = self.checkpoint_manager.latest_checkpoint

        best = self.checkpoint_manager.best_checkpoint

        if best is None or current_checkpoint is None:
            raise ValueError("Need both current and best checkpoints")

        return self.diff(best, current_checkpoint)

    def track_progression(self, last_n: int = 5) -> List[DiffAnalysis]:
        """
        Track how model changed over recent checkpoints.

        Returns list of diffs between consecutive checkpoints.
        """
        checkpoints = sorted(
            self.checkpoint_manager.checkpoints,
            key=lambda c: c.step
        )[-last_n:]

        diffs = []
        for i in range(1, len(checkpoints)):
            diff = self.diff(checkpoints[i-1], checkpoints[i])
            diffs.append(diff)

        return diffs

    def _calculate_metric_changes(
        self,
        checkpoint_a: Checkpoint,
        checkpoint_b: Checkpoint
    ) -> Dict[str, float]:
        """Calculate changes in metrics."""
        changes = {}

        # Training loss
        if checkpoint_a.train_loss is not None and checkpoint_b.train_loss is not None:
            changes["train_loss"] = checkpoint_b.train_loss - checkpoint_a.train_loss

        # Validation loss
        if checkpoint_a.val_loss is not None and checkpoint_b.val_loss is not None:
            changes["val_loss"] = checkpoint_b.val_loss - checkpoint_a.val_loss

        # Quality score
        if checkpoint_a.quality_score is not None and checkpoint_b.quality_score is not None:
            changes["quality_score"] = checkpoint_b.quality_score - checkpoint_a.quality_score

        return changes

    def _calculate_weight_diffs(
        self,
        state_a: Any,
        state_b: Any
    ) -> List[ComponentDiff]:
        """Calculate per-component weight differences."""
        if not self.weight_diff_fn:
            return []

        try:
            return self.weight_diff_fn(state_a, state_b)
        except Exception as e:
            return [ComponentDiff(
                component_name="error",
                change_type=ChangeType.NO_CHANGE,
                change_magnitude=0,
                details={"error": str(e)}
            )]

    def _magnitude_to_change_type(self, magnitude: float) -> ChangeType:
        """Convert magnitude to change type."""
        if magnitude < self.thresholds[ChangeType.NO_CHANGE]:
            return ChangeType.NO_CHANGE
        elif magnitude < self.thresholds[ChangeType.SMALL_CHANGE]:
            return ChangeType.SMALL_CHANGE
        elif magnitude < self.thresholds[ChangeType.MODERATE_CHANGE]:
            return ChangeType.MODERATE_CHANGE
        elif magnitude < self.thresholds[ChangeType.LARGE_CHANGE]:
            return ChangeType.LARGE_CHANGE
        else:
            return ChangeType.COMPLETE_CHANGE

    def _generate_recommendations(
        self,
        overall_change: ChangeType,
        metric_changes: Dict[str, float],
        component_diffs: List[ComponentDiff]
    ) -> List[str]:
        """Generate recommendations based on diff analysis."""
        recommendations = []

        # Check metric changes
        val_loss_change = metric_changes.get("val_loss", 0)
        quality_change = metric_changes.get("quality_score", 0)

        if val_loss_change > 0.1:
            recommendations.append("Validation loss increased - consider rollback")

        if quality_change < -0.1:
            recommendations.append("Quality dropped - review recent training data")

        if val_loss_change < 0 and quality_change < 0:
            recommendations.append("Loss improved but quality dropped - possible metric mismatch")

        # Check overall change magnitude
        if overall_change == ChangeType.LARGE_CHANGE:
            recommendations.append("Large changes detected - increase checkpoint frequency")

        if overall_change == ChangeType.COMPLETE_CHANGE:
            recommendations.append("Dramatic changes - model may have lost prior knowledge")

        if overall_change == ChangeType.NO_CHANGE:
            recommendations.append("Minimal change - learning rate may be too low")

        # Component-specific recommendations
        if component_diffs:
            high_change_components = [
                c.component_name for c in component_diffs
                if c.change_type in [ChangeType.LARGE_CHANGE, ChangeType.COMPLETE_CHANGE]
            ]
            if high_change_components:
                recommendations.append(
                    f"Large changes in: {', '.join(high_change_components[:3])} - "
                    "consider freezing these layers"
                )

        return recommendations

    def _generate_summary(
        self,
        checkpoint_a: Checkpoint,
        checkpoint_b: Checkpoint,
        overall_change: ChangeType,
        metric_changes: Dict[str, float]
    ) -> str:
        """Generate human-readable summary."""
        parts = [
            f"Steps {checkpoint_a.step} → {checkpoint_b.step}",
            f"({checkpoint_b.step - checkpoint_a.step} steps)",
            f"Change: {overall_change.value}"
        ]

        if "val_loss" in metric_changes:
            delta = metric_changes["val_loss"]
            direction = "↓" if delta < 0 else "↑"
            parts.append(f"Val loss: {direction}{abs(delta):.4f}")

        if "quality_score" in metric_changes:
            delta = metric_changes["quality_score"]
            direction = "↑" if delta > 0 else "↓"
            parts.append(f"Quality: {direction}{abs(delta):.4f}")

        return " | ".join(parts)


def create_pytorch_diff_fn():
    """
    Create a diff function for PyTorch models.

    Returns a function that compares two state dicts.
    """
    def diff_pytorch_states(state_a: Dict, state_b: Dict) -> List[ComponentDiff]:
        """Compare two PyTorch state dicts."""
        import torch

        diffs = []

        all_keys = set(state_a.keys()) | set(state_b.keys())

        for key in all_keys:
            if key not in state_a:
                diffs.append(ComponentDiff(
                    component_name=key,
                    change_type=ChangeType.COMPLETE_CHANGE,
                    change_magnitude=1.0,
                    details={"status": "added"}
                ))
                continue

            if key not in state_b:
                diffs.append(ComponentDiff(
                    component_name=key,
                    change_type=ChangeType.COMPLETE_CHANGE,
                    change_magnitude=1.0,
                    details={"status": "removed"}
                ))
                continue

            # Both exist - compare values
            tensor_a = state_a[key]
            tensor_b = state_b[key]

            if isinstance(tensor_a, torch.Tensor) and isinstance(tensor_b, torch.Tensor):
                # Calculate relative change
                diff = (tensor_b - tensor_a).abs()
                magnitude = diff.mean().item()

                # Normalize by original scale
                scale = tensor_a.abs().mean().item()
                if scale > 0:
                    relative_magnitude = magnitude / scale
                else:
                    relative_magnitude = magnitude

                # Classify change
                if relative_magnitude < 0.001:
                    change_type = ChangeType.NO_CHANGE
                elif relative_magnitude < 0.01:
                    change_type = ChangeType.SMALL_CHANGE
                elif relative_magnitude < 0.1:
                    change_type = ChangeType.MODERATE_CHANGE
                elif relative_magnitude < 0.5:
                    change_type = ChangeType.LARGE_CHANGE
                else:
                    change_type = ChangeType.COMPLETE_CHANGE

                diffs.append(ComponentDiff(
                    component_name=key,
                    change_type=change_type,
                    change_magnitude=min(relative_magnitude, 1.0),
                    details={
                        "absolute_change": magnitude,
                        "relative_change": relative_magnitude,
                        "shape": list(tensor_a.shape)
                    }
                ))

        return diffs

    return diff_pytorch_states
