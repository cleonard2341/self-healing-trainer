"""
Comparator - Compares model quality before and after training

Detects:
- Improvement: Model got better
- Regression: Model got worse
- Drift: Model changed in unexpected ways
- Stability: Model stayed the same
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
import statistics

from .scorer import Scorer, Score, ScoringDimension


class ComparisonOutcome(Enum):
    """Possible outcomes of comparison."""
    IMPROVED = "improved"
    REGRESSED = "regressed"
    STABLE = "stable"
    MIXED = "mixed"  # Some dimensions better, some worse
    UNKNOWN = "unknown"


@dataclass
class ComparisonResult:
    """Result of comparing before/after quality."""

    outcome: ComparisonOutcome
    overall_delta: float  # Positive = improvement
    dimension_deltas: Dict[ScoringDimension, float]
    confidence: float
    explanation: str
    should_rollback: bool

    # Detailed stats
    before_mean: float
    after_mean: float
    before_std: float
    after_std: float

    # Per-example comparisons
    example_comparisons: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "outcome": self.outcome.value,
            "overall_delta": self.overall_delta,
            "dimension_deltas": {d.value: v for d, v in self.dimension_deltas.items()},
            "confidence": self.confidence,
            "explanation": self.explanation,
            "should_rollback": self.should_rollback,
            "before_mean": self.before_mean,
            "after_mean": self.after_mean
        }


class Comparator:
    """
    Compares model quality before and after training.

    Uses a held-out evaluation set to:
    1. Score outputs before training
    2. Score outputs after training
    3. Compare and decide if training helped
    """

    def __init__(
        self,
        scorer: Scorer = None,
        improvement_threshold: float = 0.02,  # 2% improvement to count
        regression_threshold: float = -0.05,  # 5% drop triggers rollback
        min_samples: int = 10
    ):
        """
        Args:
            scorer: Scorer instance for evaluating outputs
            improvement_threshold: Min delta to count as improvement
            regression_threshold: Delta below this triggers rollback warning
            min_samples: Minimum samples needed for reliable comparison
        """
        self.scorer = scorer or Scorer()
        self.improvement_threshold = improvement_threshold
        self.regression_threshold = regression_threshold
        self.min_samples = min_samples

        # History
        self.comparison_history: List[ComparisonResult] = []

    def compare(
        self,
        eval_set: List[Dict[str, str]],
        before_outputs: List[str],
        after_outputs: List[str],
        references: List[str] = None
    ) -> ComparisonResult:
        """
        Compare model outputs before and after training.

        Args:
            eval_set: List of {"prompt": "..."} dicts
            before_outputs: Outputs from model before training
            after_outputs: Outputs from model after training
            references: Optional gold references
        """
        if len(eval_set) != len(before_outputs) != len(after_outputs):
            raise ValueError("All lists must have same length")

        if len(eval_set) < self.min_samples:
            return ComparisonResult(
                outcome=ComparisonOutcome.UNKNOWN,
                overall_delta=0.0,
                dimension_deltas={},
                confidence=0.0,
                explanation=f"Need at least {self.min_samples} samples, got {len(eval_set)}",
                should_rollback=False,
                before_mean=0.0,
                after_mean=0.0,
                before_std=0.0,
                after_std=0.0
            )

        # Score before outputs
        before_scores = []
        for i, (ex, output) in enumerate(zip(eval_set, before_outputs)):
            ref = references[i] if references else None
            score = self.scorer.score(
                prompt=ex.get("prompt", ""),
                output=output,
                reference=ref
            )
            before_scores.append(score)

        # Score after outputs
        after_scores = []
        for i, (ex, output) in enumerate(zip(eval_set, after_outputs)):
            ref = references[i] if references else None
            score = self.scorer.score(
                prompt=ex.get("prompt", ""),
                output=output,
                reference=ref
            )
            after_scores.append(score)

        # Calculate statistics
        before_overall = [s.overall for s in before_scores]
        after_overall = [s.overall for s in after_scores]

        before_mean = statistics.mean(before_overall)
        after_mean = statistics.mean(after_overall)
        before_std = statistics.stdev(before_overall) if len(before_overall) > 1 else 0
        after_std = statistics.stdev(after_overall) if len(after_overall) > 1 else 0

        overall_delta = after_mean - before_mean

        # Calculate per-dimension deltas
        dimension_deltas = self._calculate_dimension_deltas(before_scores, after_scores)

        # Determine outcome
        outcome = self._determine_outcome(overall_delta, dimension_deltas)

        # Should we rollback?
        should_rollback = overall_delta < self.regression_threshold

        # Calculate confidence
        confidence = self._calculate_confidence(
            before_overall, after_overall, overall_delta
        )

        # Per-example comparisons
        example_comparisons = [
            {
                "prompt": eval_set[i].get("prompt", "")[:100],
                "before_score": before_scores[i].overall,
                "after_score": after_scores[i].overall,
                "delta": after_scores[i].overall - before_scores[i].overall
            }
            for i in range(len(eval_set))
        ]

        # Generate explanation
        explanation = self._generate_explanation(
            outcome, overall_delta, dimension_deltas, should_rollback
        )

        result = ComparisonResult(
            outcome=outcome,
            overall_delta=overall_delta,
            dimension_deltas=dimension_deltas,
            confidence=confidence,
            explanation=explanation,
            should_rollback=should_rollback,
            before_mean=before_mean,
            after_mean=after_mean,
            before_std=before_std,
            after_std=after_std,
            example_comparisons=example_comparisons
        )

        self.comparison_history.append(result)
        return result

    def quick_compare(
        self,
        before_scores: List[float],
        after_scores: List[float]
    ) -> ComparisonResult:
        """
        Quick comparison using pre-computed scores.

        Useful when you already have scores from another system.
        """
        if len(before_scores) != len(after_scores):
            raise ValueError("Score lists must have same length")

        before_mean = statistics.mean(before_scores)
        after_mean = statistics.mean(after_scores)
        before_std = statistics.stdev(before_scores) if len(before_scores) > 1 else 0
        after_std = statistics.stdev(after_scores) if len(after_scores) > 1 else 0

        overall_delta = after_mean - before_mean

        if overall_delta > self.improvement_threshold:
            outcome = ComparisonOutcome.IMPROVED
        elif overall_delta < self.regression_threshold:
            outcome = ComparisonOutcome.REGRESSED
        else:
            outcome = ComparisonOutcome.STABLE

        should_rollback = overall_delta < self.regression_threshold
        confidence = self._calculate_confidence(before_scores, after_scores, overall_delta)

        return ComparisonResult(
            outcome=outcome,
            overall_delta=overall_delta,
            dimension_deltas={},
            confidence=confidence,
            explanation=f"Delta: {overall_delta:+.3f} ({outcome.value})",
            should_rollback=should_rollback,
            before_mean=before_mean,
            after_mean=after_mean,
            before_std=before_std,
            after_std=after_std
        )

    def _calculate_dimension_deltas(
        self,
        before_scores: List[Score],
        after_scores: List[Score]
    ) -> Dict[ScoringDimension, float]:
        """Calculate delta for each scoring dimension."""
        deltas = {}

        for dim in ScoringDimension:
            before_vals = [
                s.dimensions.get(dim, 0.5) for s in before_scores
                if dim in s.dimensions
            ]
            after_vals = [
                s.dimensions.get(dim, 0.5) for s in after_scores
                if dim in s.dimensions
            ]

            if before_vals and after_vals:
                deltas[dim] = statistics.mean(after_vals) - statistics.mean(before_vals)

        return deltas

    def _determine_outcome(
        self,
        overall_delta: float,
        dimension_deltas: Dict[ScoringDimension, float]
    ) -> ComparisonOutcome:
        """Determine the overall outcome of comparison."""

        if overall_delta > self.improvement_threshold:
            # Check if any dimensions regressed significantly
            regressions = [d for d, v in dimension_deltas.items() if v < -0.1]
            if regressions:
                return ComparisonOutcome.MIXED
            return ComparisonOutcome.IMPROVED

        elif overall_delta < self.regression_threshold:
            return ComparisonOutcome.REGRESSED

        else:
            # Small change - check dimensions
            improvements = sum(1 for v in dimension_deltas.values() if v > 0.02)
            regressions = sum(1 for v in dimension_deltas.values() if v < -0.02)

            if improvements > 0 and regressions > 0:
                return ComparisonOutcome.MIXED

            return ComparisonOutcome.STABLE

    def _calculate_confidence(
        self,
        before_scores: List[float],
        after_scores: List[float],
        delta: float
    ) -> float:
        """
        Calculate confidence in the comparison result.

        Uses effect size and sample size.
        """
        n = len(before_scores)

        # More samples = more confidence
        sample_confidence = min(n / 50, 1.0)  # Max confidence at 50 samples

        # Larger effect size = more confidence
        if before_scores and after_scores:
            pooled_std = (
                statistics.stdev(before_scores + after_scores)
                if len(before_scores) + len(after_scores) > 1 else 1.0
            )
            effect_size = abs(delta) / max(pooled_std, 0.01)
            effect_confidence = min(effect_size / 0.5, 1.0)  # Max at effect size 0.5
        else:
            effect_confidence = 0.0

        return (sample_confidence + effect_confidence) / 2

    def _generate_explanation(
        self,
        outcome: ComparisonOutcome,
        overall_delta: float,
        dimension_deltas: Dict[ScoringDimension, float],
        should_rollback: bool
    ) -> str:
        """Generate human-readable explanation."""
        parts = [f"Outcome: {outcome.value}"]
        parts.append(f"Overall delta: {overall_delta:+.3f}")

        if dimension_deltas:
            # Best and worst dimensions
            best_dim = max(dimension_deltas.items(), key=lambda x: x[1])
            worst_dim = min(dimension_deltas.items(), key=lambda x: x[1])

            parts.append(f"Best: {best_dim[0].value} ({best_dim[1]:+.3f})")
            parts.append(f"Worst: {worst_dim[0].value} ({worst_dim[1]:+.3f})")

        if should_rollback:
            parts.append("⚠️ ROLLBACK RECOMMENDED")

        return " | ".join(parts)

    def get_trend(self, last_n: int = 5) -> Dict:
        """Get trend from recent comparisons."""
        if not self.comparison_history:
            return {"trend": "unknown", "comparisons": 0}

        recent = self.comparison_history[-last_n:]

        deltas = [c.overall_delta for c in recent]
        outcomes = [c.outcome for c in recent]

        improving = sum(1 for o in outcomes if o == ComparisonOutcome.IMPROVED)
        regressing = sum(1 for o in outcomes if o == ComparisonOutcome.REGRESSED)

        if improving > regressing:
            trend = "improving"
        elif regressing > improving:
            trend = "regressing"
        else:
            trend = "stable"

        return {
            "trend": trend,
            "comparisons": len(recent),
            "improving": improving,
            "regressing": regressing,
            "mean_delta": statistics.mean(deltas) if deltas else 0
        }
