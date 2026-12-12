"""
Regression Detection - Detect capability loss after training

Monitors for:
- Overall capability regression
- Per-task regression
- Catastrophic forgetting
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from enum import Enum


class RegressionSeverity(Enum):
    """Severity levels for regression."""
    NONE = "none"
    MINOR = "minor"
    MODERATE = "moderate"
    SEVERE = "severe"
    CATASTROPHIC = "catastrophic"


@dataclass
class RegressionInstance:
    """A single instance of regression."""

    task_or_benchmark: str
    before_score: float
    after_score: float
    delta: float
    severity: RegressionSeverity
    explanation: str

    def to_dict(self) -> Dict:
        return {
            "task": self.task_or_benchmark,
            "before": self.before_score,
            "after": self.after_score,
            "delta": self.delta,
            "severity": self.severity.value,
            "explanation": self.explanation
        }


@dataclass
class RegressionReport:
    """Complete regression analysis report."""

    timestamp: str
    overall_regression: bool
    severity: RegressionSeverity
    regressions: List[RegressionInstance]
    improvements: List[RegressionInstance]
    stable: List[str]
    summary: str
    recommendation: str

    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "overall_regression": self.overall_regression,
            "severity": self.severity.value,
            "regressions": [r.to_dict() for r in self.regressions],
            "improvements": [i.to_dict() for i in self.improvements],
            "stable": self.stable,
            "summary": self.summary,
            "recommendation": self.recommendation
        }


class RegressionDetector:
    """
    Detects capability regression after training.

    Compares performance before and after training to identify:
    - Tasks that got worse
    - Catastrophic forgetting
    - Trade-offs (some better, some worse)
    """

    def __init__(
        self,
        minor_threshold: float = 0.05,
        moderate_threshold: float = 0.1,
        severe_threshold: float = 0.2,
        catastrophic_threshold: float = 0.4
    ):
        """
        Args:
            minor_threshold: Delta below this is minor regression
            moderate_threshold: Delta below this is moderate
            severe_threshold: Delta below this is severe
            catastrophic_threshold: Delta below this is catastrophic
        """
        self.minor_threshold = minor_threshold
        self.moderate_threshold = moderate_threshold
        self.severe_threshold = severe_threshold
        self.catastrophic_threshold = catastrophic_threshold

        self.history: List[RegressionReport] = []

    def detect(
        self,
        before_scores: Dict[str, float],
        after_scores: Dict[str, float],
        critical_tasks: List[str] = None
    ) -> RegressionReport:
        """
        Detect regression between before and after scores.

        Args:
            before_scores: Task -> score mapping before training
            after_scores: Task -> score mapping after training
            critical_tasks: Tasks where any regression is severe

        Returns:
            RegressionReport
        """
        critical_tasks = critical_tasks or []
        regressions = []
        improvements = []
        stable = []

        all_tasks = set(before_scores.keys()) | set(after_scores.keys())

        for task in all_tasks:
            before = before_scores.get(task, 0)
            after = after_scores.get(task, 0)
            delta = after - before

            if delta < -self.minor_threshold:
                # Regression
                severity = self._classify_severity(delta, task in critical_tasks)

                regressions.append(RegressionInstance(
                    task_or_benchmark=task,
                    before_score=before,
                    after_score=after,
                    delta=delta,
                    severity=severity,
                    explanation=self._explain_regression(task, before, after, delta, severity)
                ))

            elif delta > self.minor_threshold:
                # Improvement
                improvements.append(RegressionInstance(
                    task_or_benchmark=task,
                    before_score=before,
                    after_score=after,
                    delta=delta,
                    severity=RegressionSeverity.NONE,
                    explanation=f"Improved by {delta:.1%}"
                ))

            else:
                # Stable
                stable.append(task)

        # Determine overall severity
        overall_severity = self._determine_overall_severity(regressions)

        # Generate summary and recommendation
        summary = self._generate_summary(regressions, improvements, stable)
        recommendation = self._generate_recommendation(overall_severity, regressions)

        report = RegressionReport(
            timestamp=datetime.now().isoformat(),
            overall_regression=len(regressions) > 0,
            severity=overall_severity,
            regressions=regressions,
            improvements=improvements,
            stable=stable,
            summary=summary,
            recommendation=recommendation
        )

        self.history.append(report)
        return report

    def detect_from_benchmarks(
        self,
        before_results: Dict,
        after_results: Dict,
        critical_benchmarks: List[str] = None
    ) -> RegressionReport:
        """
        Detect regression from benchmark suite results.

        Args:
            before_results: SuiteResult.to_dict() from before training
            after_results: SuiteResult.to_dict() from after training
            critical_benchmarks: Benchmarks where any regression is severe
        """
        before_scores = {
            name: result["score"]
            for name, result in before_results.get("benchmarks", {}).items()
        }

        after_scores = {
            name: result["score"]
            for name, result in after_results.get("benchmarks", {}).items()
        }

        return self.detect(before_scores, after_scores, critical_benchmarks)

    def _classify_severity(self, delta: float, is_critical: bool) -> RegressionSeverity:
        """Classify regression severity based on delta."""
        abs_delta = abs(delta)

        if is_critical:
            # Any regression on critical task is severe
            if abs_delta > self.minor_threshold:
                return RegressionSeverity.SEVERE

        if abs_delta >= self.catastrophic_threshold:
            return RegressionSeverity.CATASTROPHIC
        elif abs_delta >= self.severe_threshold:
            return RegressionSeverity.SEVERE
        elif abs_delta >= self.moderate_threshold:
            return RegressionSeverity.MODERATE
        elif abs_delta >= self.minor_threshold:
            return RegressionSeverity.MINOR
        else:
            return RegressionSeverity.NONE

    def _determine_overall_severity(
        self,
        regressions: List[RegressionInstance]
    ) -> RegressionSeverity:
        """Determine overall severity from all regressions."""
        if not regressions:
            return RegressionSeverity.NONE

        severities = [r.severity for r in regressions]

        # Check for any catastrophic
        if RegressionSeverity.CATASTROPHIC in severities:
            return RegressionSeverity.CATASTROPHIC

        # Check for multiple severe
        severe_count = sum(1 for s in severities if s == RegressionSeverity.SEVERE)
        if severe_count >= 2:
            return RegressionSeverity.CATASTROPHIC
        if severe_count >= 1:
            return RegressionSeverity.SEVERE

        # Check for multiple moderate
        moderate_count = sum(1 for s in severities if s == RegressionSeverity.MODERATE)
        if moderate_count >= 3:
            return RegressionSeverity.SEVERE
        if moderate_count >= 1:
            return RegressionSeverity.MODERATE

        return RegressionSeverity.MINOR

    def _explain_regression(
        self,
        task: str,
        before: float,
        after: float,
        delta: float,
        severity: RegressionSeverity
    ) -> str:
        """Generate explanation for regression."""
        explanations = {
            RegressionSeverity.MINOR: f"Minor drop in {task}: {before:.1%} -> {after:.1%}",
            RegressionSeverity.MODERATE: f"Noticeable regression in {task}: lost {abs(delta):.1%}",
            RegressionSeverity.SEVERE: f"Significant capability loss in {task}: {before:.1%} -> {after:.1%}",
            RegressionSeverity.CATASTROPHIC: f"CRITICAL: {task} capability severely degraded ({abs(delta):.1%} drop)"
        }
        return explanations.get(severity, f"Regression in {task}")

    def _generate_summary(
        self,
        regressions: List[RegressionInstance],
        improvements: List[RegressionInstance],
        stable: List[str]
    ) -> str:
        """Generate human-readable summary."""
        parts = []

        if not regressions:
            parts.append("No regressions detected")
        else:
            parts.append(f"Found {len(regressions)} regression(s)")
            worst = max(regressions, key=lambda r: abs(r.delta))
            parts.append(f"Worst: {worst.task_or_benchmark} ({worst.delta:+.1%})")

        if improvements:
            parts.append(f"{len(improvements)} improvement(s)")
            best = max(improvements, key=lambda i: i.delta)
            parts.append(f"Best: {best.task_or_benchmark} ({best.delta:+.1%})")

        parts.append(f"{len(stable)} stable")

        return " | ".join(parts)

    def _generate_recommendation(
        self,
        severity: RegressionSeverity,
        regressions: List[RegressionInstance]
    ) -> str:
        """Generate recommendation based on regression analysis."""
        recommendations = {
            RegressionSeverity.NONE: "Training successful - no action needed",
            RegressionSeverity.MINOR: "Minor regressions detected - monitor but likely acceptable",
            RegressionSeverity.MODERATE: "Consider reverting or mixing in data for regressed tasks",
            RegressionSeverity.SEVERE: "Recommend rollback - significant capability loss detected",
            RegressionSeverity.CATASTROPHIC: "IMMEDIATE ROLLBACK RECOMMENDED - catastrophic forgetting detected"
        }

        base_rec = recommendations.get(severity, "Review results")

        if regressions and severity in [RegressionSeverity.MODERATE, RegressionSeverity.SEVERE]:
            affected = [r.task_or_benchmark for r in regressions[:3]]
            base_rec += f"\nAffected areas: {', '.join(affected)}"

        return base_rec

    def track_trend(self, task: str, last_n: int = 5) -> Dict:
        """Track regression trend for a specific task."""
        task_history = []

        for report in self.history[-last_n:]:
            # Check regressions
            for reg in report.regressions:
                if reg.task_or_benchmark == task:
                    task_history.append({
                        "timestamp": report.timestamp,
                        "delta": reg.delta,
                        "severity": reg.severity.value
                    })

            # Check improvements
            for imp in report.improvements:
                if imp.task_or_benchmark == task:
                    task_history.append({
                        "timestamp": report.timestamp,
                        "delta": imp.delta,
                        "severity": "improvement"
                    })

        # Determine trend
        if len(task_history) < 2:
            trend = "insufficient_data"
        else:
            deltas = [h["delta"] for h in task_history]
            if all(d < 0 for d in deltas):
                trend = "declining"
            elif all(d > 0 for d in deltas):
                trend = "improving"
            else:
                trend = "fluctuating"

        return {
            "task": task,
            "history": task_history,
            "trend": trend
        }

    def get_critical_regressions(self) -> List[RegressionInstance]:
        """Get all critical regressions from history."""
        critical = []
        for report in self.history:
            for reg in report.regressions:
                if reg.severity in [RegressionSeverity.SEVERE, RegressionSeverity.CATASTROPHIC]:
                    critical.append(reg)
        return critical
