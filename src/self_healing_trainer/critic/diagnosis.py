"""
Diagnosis - Identifies WHY model outputs are bad

Goes beyond scoring to understand root causes:
- Training data issues
- Overfitting symptoms
- Capability gaps
- Distribution shift
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
from enum import Enum

from .scorer import Score, ScoringDimension
from .comparator import ComparisonResult, ComparisonOutcome


class IssueType(Enum):
    """Types of issues that can be diagnosed."""

    # Training issues
    OVERFITTING = "overfitting"
    UNDERFITTING = "underfitting"
    DATA_QUALITY = "data_quality"
    DATA_IMBALANCE = "data_imbalance"
    CATASTROPHIC_FORGETTING = "catastrophic_forgetting"

    # Output issues
    REPETITION = "repetition"
    INCOHERENCE = "incoherence"
    OFF_TOPIC = "off_topic"
    REFUSAL = "refusal"
    HALLUCINATION = "hallucination"

    # Style issues
    STYLE_DRIFT = "style_drift"
    TONE_MISMATCH = "tone_mismatch"
    VERBOSITY = "verbosity"
    TERSENESS = "terseness"

    # Capability issues
    CAPABILITY_GAP = "capability_gap"
    REASONING_FAILURE = "reasoning_failure"
    INSTRUCTION_FOLLOWING = "instruction_following"


class Severity(Enum):
    """Severity levels for issues."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Issue:
    """A diagnosed issue."""

    issue_type: IssueType
    severity: Severity
    description: str
    evidence: List[str]
    suggested_fixes: List[str]
    affected_dimensions: List[ScoringDimension]
    confidence: float

    def to_dict(self) -> Dict:
        return {
            "type": self.issue_type.value,
            "severity": self.severity.value,
            "description": self.description,
            "evidence": self.evidence,
            "suggested_fixes": self.suggested_fixes,
            "affected_dimensions": [d.value for d in self.affected_dimensions],
            "confidence": self.confidence
        }


@dataclass
class Diagnosis:
    """Complete diagnosis of model issues."""

    issues: List[Issue]
    summary: str
    overall_health: float  # 0-1, 1 = healthy
    priority_actions: List[str]

    # Training recommendations
    should_continue_training: bool
    should_rollback: bool
    should_adjust_data: bool

    metadata: Dict = field(default_factory=dict)

    def get_critical_issues(self) -> List[Issue]:
        return [i for i in self.issues if i.severity == Severity.CRITICAL]

    def get_issues_by_type(self, issue_type: IssueType) -> List[Issue]:
        return [i for i in self.issues if i.issue_type == issue_type]

    def to_dict(self) -> Dict:
        return {
            "issues": [i.to_dict() for i in self.issues],
            "summary": self.summary,
            "overall_health": self.overall_health,
            "priority_actions": self.priority_actions,
            "should_continue_training": self.should_continue_training,
            "should_rollback": self.should_rollback,
            "should_adjust_data": self.should_adjust_data
        }


class Diagnoser:
    """
    Diagnoses issues with model outputs and training.

    Analyzes:
    1. Individual output scores
    2. Before/after comparisons
    3. Training data patterns
    4. Output patterns across examples
    """

    def __init__(self):
        self.diagnosis_history: List[Diagnosis] = []

        # Thresholds for detecting issues
        self.thresholds = {
            "repetition_ratio": 0.3,  # Word uniqueness below this = repetitive
            "min_output_length": 20,
            "max_reasonable_length": 5000,
            "score_drop_threshold": 0.1,
            "variance_threshold": 0.3,  # High variance indicates instability
        }

    def diagnose_outputs(
        self,
        scores: List[Score],
        outputs: List[str],
        prompts: List[str] = None
    ) -> Diagnosis:
        """
        Diagnose issues from a batch of scored outputs.
        """
        issues = []

        # Check for repetition issues
        repetition_issues = self._check_repetition(outputs)
        issues.extend(repetition_issues)

        # Check for length issues
        length_issues = self._check_lengths(outputs)
        issues.extend(length_issues)

        # Check score patterns
        score_issues = self._check_score_patterns(scores)
        issues.extend(score_issues)

        # Check for refusals
        refusal_issues = self._check_refusals(outputs)
        issues.extend(refusal_issues)

        # Check relevance if prompts provided
        if prompts:
            relevance_issues = self._check_relevance(prompts, outputs, scores)
            issues.extend(relevance_issues)

        # Calculate overall health
        overall_health = self._calculate_health(scores, issues)

        # Generate recommendations
        priority_actions = self._generate_priority_actions(issues)

        diagnosis = Diagnosis(
            issues=issues,
            summary=self._generate_summary(issues, overall_health),
            overall_health=overall_health,
            priority_actions=priority_actions,
            should_continue_training=overall_health > 0.4,
            should_rollback=any(i.severity == Severity.CRITICAL for i in issues),
            should_adjust_data=any(
                i.issue_type in [IssueType.DATA_QUALITY, IssueType.DATA_IMBALANCE]
                for i in issues
            )
        )

        self.diagnosis_history.append(diagnosis)
        return diagnosis

    def diagnose_comparison(
        self,
        comparison: ComparisonResult,
        before_outputs: List[str] = None,
        after_outputs: List[str] = None
    ) -> Diagnosis:
        """
        Diagnose issues from a before/after comparison.
        """
        issues = []

        # Check for regression
        if comparison.outcome == ComparisonOutcome.REGRESSED:
            # Determine type of regression
            if comparison.overall_delta < -0.2:
                severity = Severity.CRITICAL
            elif comparison.overall_delta < -0.1:
                severity = Severity.HIGH
            else:
                severity = Severity.MEDIUM

            # Check which dimensions regressed most
            worst_dims = sorted(
                comparison.dimension_deltas.items(),
                key=lambda x: x[1]
            )[:3]

            issues.append(Issue(
                issue_type=IssueType.CATASTROPHIC_FORGETTING,
                severity=severity,
                description=f"Model quality dropped by {abs(comparison.overall_delta):.1%}",
                evidence=[
                    f"Before mean: {comparison.before_mean:.3f}",
                    f"After mean: {comparison.after_mean:.3f}",
                    f"Worst dimensions: {[d[0].value for d in worst_dims]}"
                ],
                suggested_fixes=[
                    "Rollback to previous checkpoint",
                    "Reduce learning rate",
                    "Add regularization",
                    "Mix in more diverse data"
                ],
                affected_dimensions=[d[0] for d in worst_dims],
                confidence=comparison.confidence
            ))

        # Check for overfitting signs
        if before_outputs and after_outputs:
            overfit_issues = self._check_overfitting_signs(
                before_outputs, after_outputs, comparison
            )
            issues.extend(overfit_issues)

        # Check for mixed results (some better, some worse)
        if comparison.outcome == ComparisonOutcome.MIXED:
            improved_dims = [d for d, v in comparison.dimension_deltas.items() if v > 0.02]
            regressed_dims = [d for d, v in comparison.dimension_deltas.items() if v < -0.02]

            issues.append(Issue(
                issue_type=IssueType.DATA_IMBALANCE,
                severity=Severity.MEDIUM,
                description="Training improved some capabilities while hurting others",
                evidence=[
                    f"Improved: {[d.value for d in improved_dims]}",
                    f"Regressed: {[d.value for d in regressed_dims]}"
                ],
                suggested_fixes=[
                    "Balance training data across different skills",
                    "Use multi-task learning",
                    "Train on regressed dimensions specifically"
                ],
                affected_dimensions=regressed_dims,
                confidence=comparison.confidence
            ))

        # Calculate health
        overall_health = 0.5 + comparison.overall_delta  # Center at 0.5, adjust by delta
        overall_health = max(0, min(1, overall_health))

        priority_actions = self._generate_priority_actions(issues)

        diagnosis = Diagnosis(
            issues=issues,
            summary=self._generate_summary(issues, overall_health),
            overall_health=overall_health,
            priority_actions=priority_actions,
            should_continue_training=comparison.outcome != ComparisonOutcome.REGRESSED,
            should_rollback=comparison.should_rollback,
            should_adjust_data=comparison.outcome == ComparisonOutcome.MIXED
        )

        self.diagnosis_history.append(diagnosis)
        return diagnosis

    def _check_repetition(self, outputs: List[str]) -> List[Issue]:
        """Check for repetitive outputs."""
        issues = []
        repetitive_count = 0

        for output in outputs:
            words = output.lower().split()
            if len(words) > 10:
                unique_ratio = len(set(words)) / len(words)
                if unique_ratio < self.thresholds["repetition_ratio"]:
                    repetitive_count += 1

        if repetitive_count > len(outputs) * 0.2:  # More than 20% repetitive
            issues.append(Issue(
                issue_type=IssueType.REPETITION,
                severity=Severity.HIGH if repetitive_count > len(outputs) * 0.5 else Severity.MEDIUM,
                description=f"{repetitive_count}/{len(outputs)} outputs are repetitive",
                evidence=[f"Repetitive outputs: {repetitive_count}"],
                suggested_fixes=[
                    "Increase temperature during generation",
                    "Add repetition penalty",
                    "Check training data for duplicates",
                    "Reduce training epochs"
                ],
                affected_dimensions=[ScoringDimension.COHERENCE, ScoringDimension.STYLE],
                confidence=0.9
            ))

        return issues

    def _check_lengths(self, outputs: List[str]) -> List[Issue]:
        """Check for length issues."""
        issues = []

        lengths = [len(o) for o in outputs]
        too_short = sum(1 for l in lengths if l < self.thresholds["min_output_length"])
        too_long = sum(1 for l in lengths if l > self.thresholds["max_reasonable_length"])

        if too_short > len(outputs) * 0.3:
            issues.append(Issue(
                issue_type=IssueType.TERSENESS,
                severity=Severity.MEDIUM,
                description=f"{too_short}/{len(outputs)} outputs are too short",
                evidence=[f"Outputs under {self.thresholds['min_output_length']} chars: {too_short}"],
                suggested_fixes=[
                    "Check for premature EOS in training data",
                    "Increase max tokens during generation",
                    "Add examples with longer responses to training"
                ],
                affected_dimensions=[ScoringDimension.COMPLETENESS],
                confidence=0.85
            ))

        if too_long > len(outputs) * 0.3:
            issues.append(Issue(
                issue_type=IssueType.VERBOSITY,
                severity=Severity.LOW,
                description=f"{too_long}/{len(outputs)} outputs are excessively long",
                evidence=[f"Outputs over {self.thresholds['max_reasonable_length']} chars: {too_long}"],
                suggested_fixes=[
                    "Add conciseness examples to training",
                    "Reduce max tokens",
                    "Add length penalty"
                ],
                affected_dimensions=[ScoringDimension.CONCISENESS],
                confidence=0.85
            ))

        return issues

    def _check_score_patterns(self, scores: List[Score]) -> List[Issue]:
        """Check for patterns in scores."""
        issues = []

        if not scores:
            return issues

        overall_scores = [s.overall for s in scores]
        mean_score = sum(overall_scores) / len(overall_scores)

        # Check for consistently low scores
        if mean_score < 0.4:
            issues.append(Issue(
                issue_type=IssueType.CAPABILITY_GAP,
                severity=Severity.HIGH,
                description=f"Consistently low scores (mean: {mean_score:.2f})",
                evidence=[
                    f"Mean score: {mean_score:.2f}",
                    f"Min score: {min(overall_scores):.2f}"
                ],
                suggested_fixes=[
                    "Review and improve training data quality",
                    "Add more diverse examples",
                    "Check if task is too difficult for model size"
                ],
                affected_dimensions=list(ScoringDimension),
                confidence=0.8
            ))

        # Check for high variance
        if len(overall_scores) > 5:
            variance = sum((s - mean_score)**2 for s in overall_scores) / len(overall_scores)
            if variance > self.thresholds["variance_threshold"]:
                issues.append(Issue(
                    issue_type=IssueType.UNDERFITTING,
                    severity=Severity.MEDIUM,
                    description=f"High variance in output quality (var: {variance:.2f})",
                    evidence=[f"Score variance: {variance:.2f}"],
                    suggested_fixes=[
                        "Model may be underfitting - train longer",
                        "Increase model capacity",
                        "Check for inconsistent training data"
                    ],
                    affected_dimensions=[],
                    confidence=0.7
                ))

        return issues

    def _check_refusals(self, outputs: List[str]) -> List[Issue]:
        """Check for excessive refusals."""
        issues = []

        refusal_patterns = [
            "i cannot", "i can't", "i'm unable", "i am unable",
            "i won't", "i will not", "i'm not able", "i am not able",
            "sorry, but i", "i apologize, but"
        ]

        refusal_count = 0
        for output in outputs:
            output_lower = output.lower()
            if any(p in output_lower for p in refusal_patterns):
                refusal_count += 1

        if refusal_count > len(outputs) * 0.2:
            issues.append(Issue(
                issue_type=IssueType.REFUSAL,
                severity=Severity.MEDIUM,
                description=f"{refusal_count}/{len(outputs)} outputs contain refusals",
                evidence=[f"Refusal rate: {refusal_count/len(outputs):.1%}"],
                suggested_fixes=[
                    "Check if training data contains many refusals",
                    "Balance helpful responses with appropriate boundaries",
                    "Review prompts that trigger refusals"
                ],
                affected_dimensions=[ScoringDimension.HELPFULNESS],
                confidence=0.9
            ))

        return issues

    def _check_relevance(
        self,
        prompts: List[str],
        outputs: List[str],
        scores: List[Score]
    ) -> List[Issue]:
        """Check for relevance issues."""
        issues = []

        low_relevance_count = sum(
            1 for s in scores
            if s.dimensions.get(ScoringDimension.RELEVANCE, 1.0) < 0.4
        )

        if low_relevance_count > len(scores) * 0.3:
            issues.append(Issue(
                issue_type=IssueType.OFF_TOPIC,
                severity=Severity.HIGH,
                description=f"{low_relevance_count}/{len(scores)} outputs are off-topic",
                evidence=[f"Low relevance rate: {low_relevance_count/len(scores):.1%}"],
                suggested_fixes=[
                    "Check training data prompt-response alignment",
                    "Add instruction-following examples",
                    "Ensure prompts are clear in training data"
                ],
                affected_dimensions=[ScoringDimension.RELEVANCE, ScoringDimension.HELPFULNESS],
                confidence=0.85
            ))

        return issues

    def _check_overfitting_signs(
        self,
        before_outputs: List[str],
        after_outputs: List[str],
        comparison: ComparisonResult
    ) -> List[Issue]:
        """Check for signs of overfitting."""
        issues = []

        # Sign 1: Outputs became more similar to each other (less diverse)
        before_unique = len(set(before_outputs))
        after_unique = len(set(after_outputs))

        if after_unique < before_unique * 0.7:
            issues.append(Issue(
                issue_type=IssueType.OVERFITTING,
                severity=Severity.HIGH,
                description="Output diversity decreased significantly after training",
                evidence=[
                    f"Unique outputs before: {before_unique}",
                    f"Unique outputs after: {after_unique}"
                ],
                suggested_fixes=[
                    "Reduce training epochs",
                    "Add dropout or other regularization",
                    "Increase training data diversity",
                    "Use early stopping"
                ],
                affected_dimensions=[ScoringDimension.STYLE],
                confidence=0.8
            ))

        # Sign 2: Variance in output lengths decreased (outputs became templated)
        before_lengths = [len(o) for o in before_outputs]
        after_lengths = [len(o) for o in after_outputs]

        if len(before_lengths) > 5 and len(after_lengths) > 5:
            before_var = sum((l - sum(before_lengths)/len(before_lengths))**2 for l in before_lengths)
            after_var = sum((l - sum(after_lengths)/len(after_lengths))**2 for l in after_lengths)

            if after_var < before_var * 0.3:
                issues.append(Issue(
                    issue_type=IssueType.OVERFITTING,
                    severity=Severity.MEDIUM,
                    description="Output lengths became more uniform (possible templating)",
                    evidence=[
                        f"Length variance before: {before_var:.0f}",
                        f"Length variance after: {after_var:.0f}"
                    ],
                    suggested_fixes=[
                        "Model may be memorizing templates",
                        "Add more diverse examples",
                        "Reduce training steps"
                    ],
                    affected_dimensions=[ScoringDimension.STYLE],
                    confidence=0.7
                ))

        return issues

    def _calculate_health(self, scores: List[Score], issues: List[Issue]) -> float:
        """Calculate overall health score."""
        if not scores:
            return 0.5

        # Start with mean score
        health = sum(s.overall for s in scores) / len(scores)

        # Penalize for issues
        for issue in issues:
            if issue.severity == Severity.CRITICAL:
                health -= 0.3
            elif issue.severity == Severity.HIGH:
                health -= 0.15
            elif issue.severity == Severity.MEDIUM:
                health -= 0.05

        return max(0, min(1, health))

    def _generate_priority_actions(self, issues: List[Issue]) -> List[str]:
        """Generate prioritized action list."""
        actions = []

        # Sort issues by severity
        sorted_issues = sorted(
            issues,
            key=lambda i: [Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM, Severity.LOW].index(i.severity)
        )

        for issue in sorted_issues[:3]:  # Top 3 issues
            if issue.suggested_fixes:
                actions.append(f"[{issue.severity.value.upper()}] {issue.suggested_fixes[0]}")

        return actions

    def _generate_summary(self, issues: List[Issue], health: float) -> str:
        """Generate human-readable summary."""
        if not issues:
            return f"No issues detected. Health: {health:.0%}"

        critical = sum(1 for i in issues if i.severity == Severity.CRITICAL)
        high = sum(1 for i in issues if i.severity == Severity.HIGH)

        parts = [f"Health: {health:.0%}"]
        parts.append(f"Issues: {len(issues)}")

        if critical:
            parts.append(f"⚠️ {critical} CRITICAL")
        if high:
            parts.append(f"⚡ {high} HIGH")

        return " | ".join(parts)
