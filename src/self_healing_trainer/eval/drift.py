"""
Drift Detection - Detect personality and style changes

Monitors for:
- Style drift (tone, verbosity, format changes)
- Personality drift (character consistency)
- Distribution shift (output distribution changes)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set
from datetime import datetime
from enum import Enum
import statistics


class DriftType(Enum):
    """Types of drift that can be detected."""
    STYLE = "style"
    PERSONALITY = "personality"
    TONE = "tone"
    VERBOSITY = "verbosity"
    FORMAT = "format"
    VOCABULARY = "vocabulary"
    DISTRIBUTION = "distribution"


class DriftSeverity(Enum):
    """Severity of detected drift."""
    NONE = "none"
    MINOR = "minor"
    MODERATE = "moderate"
    SIGNIFICANT = "significant"


@dataclass
class DriftInstance:
    """A single instance of drift."""

    drift_type: DriftType
    severity: DriftSeverity
    description: str
    before_value: float
    after_value: float
    delta: float
    examples: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "type": self.drift_type.value,
            "severity": self.severity.value,
            "description": self.description,
            "before": self.before_value,
            "after": self.after_value,
            "delta": self.delta,
            "examples": self.examples[:3]  # Limit examples
        }


@dataclass
class DriftReport:
    """Complete drift analysis report."""

    timestamp: str
    has_drift: bool
    overall_severity: DriftSeverity
    drifts: List[DriftInstance]
    summary: str
    is_acceptable: bool
    recommendations: List[str]

    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "has_drift": self.has_drift,
            "severity": self.overall_severity.value,
            "drifts": [d.to_dict() for d in self.drifts],
            "summary": self.summary,
            "is_acceptable": self.is_acceptable,
            "recommendations": self.recommendations
        }


class DriftDetector:
    """
    Detects personality and style drift after training.

    Analyzes outputs for changes in:
    - Writing style (formal/casual, technical level)
    - Tone (helpful, professional, friendly)
    - Verbosity (response length patterns)
    - Format (use of lists, code blocks, etc.)
    - Vocabulary (word choices, phrases)
    """

    def __init__(
        self,
        baseline_outputs: List[str] = None,
        drift_threshold: float = 0.2,
        acceptable_drift_types: List[DriftType] = None
    ):
        """
        Args:
            baseline_outputs: Reference outputs for comparison
            drift_threshold: Threshold for flagging drift
            acceptable_drift_types: Drift types that are acceptable
        """
        self.baseline_outputs = baseline_outputs or []
        self.drift_threshold = drift_threshold
        self.acceptable_drift_types = acceptable_drift_types or []

        # Baseline statistics (computed from baseline_outputs)
        self.baseline_stats: Dict = {}
        if baseline_outputs:
            self._compute_baseline_stats()

        self.history: List[DriftReport] = []

    def set_baseline(self, outputs: List[str]):
        """Set baseline outputs for comparison."""
        self.baseline_outputs = outputs
        self._compute_baseline_stats()

    def _compute_baseline_stats(self):
        """Compute statistics from baseline outputs."""
        if not self.baseline_outputs:
            return

        lengths = [len(o) for o in self.baseline_outputs]
        word_counts = [len(o.split()) for o in self.baseline_outputs]

        self.baseline_stats = {
            "mean_length": statistics.mean(lengths),
            "std_length": statistics.stdev(lengths) if len(lengths) > 1 else 0,
            "mean_words": statistics.mean(word_counts),
            "std_words": statistics.stdev(word_counts) if len(word_counts) > 1 else 0,
            "vocabulary": self._extract_vocabulary(self.baseline_outputs),
            "style_markers": self._analyze_style_markers(self.baseline_outputs),
            "tone_markers": self._analyze_tone_markers(self.baseline_outputs),
            "format_markers": self._analyze_format_markers(self.baseline_outputs)
        }

    def detect(
        self,
        new_outputs: List[str],
        prompts: List[str] = None
    ) -> DriftReport:
        """
        Detect drift between baseline and new outputs.

        Args:
            new_outputs: Outputs to compare against baseline
            prompts: Optional prompts for context

        Returns:
            DriftReport
        """
        if not self.baseline_stats:
            return DriftReport(
                timestamp=datetime.now().isoformat(),
                has_drift=False,
                overall_severity=DriftSeverity.NONE,
                drifts=[],
                summary="No baseline set for comparison",
                is_acceptable=True,
                recommendations=["Set a baseline first"]
            )

        drifts = []

        # Check verbosity drift
        verbosity_drift = self._check_verbosity_drift(new_outputs)
        if verbosity_drift:
            drifts.append(verbosity_drift)

        # Check vocabulary drift
        vocab_drift = self._check_vocabulary_drift(new_outputs)
        if vocab_drift:
            drifts.append(vocab_drift)

        # Check style drift
        style_drift = self._check_style_drift(new_outputs)
        if style_drift:
            drifts.append(style_drift)

        # Check tone drift
        tone_drift = self._check_tone_drift(new_outputs)
        if tone_drift:
            drifts.append(tone_drift)

        # Check format drift
        format_drift = self._check_format_drift(new_outputs)
        if format_drift:
            drifts.append(format_drift)

        # Determine overall severity
        has_drift = len(drifts) > 0
        overall_severity = self._determine_overall_severity(drifts)

        # Check if acceptable
        is_acceptable = self._is_acceptable(drifts)

        # Generate summary and recommendations
        summary = self._generate_summary(drifts)
        recommendations = self._generate_recommendations(drifts)

        report = DriftReport(
            timestamp=datetime.now().isoformat(),
            has_drift=has_drift,
            overall_severity=overall_severity,
            drifts=drifts,
            summary=summary,
            is_acceptable=is_acceptable,
            recommendations=recommendations
        )

        self.history.append(report)
        return report

    def _check_verbosity_drift(self, outputs: List[str]) -> Optional[DriftInstance]:
        """Check for changes in output length/verbosity."""
        if not outputs:
            return None

        lengths = [len(o) for o in outputs]
        new_mean = statistics.mean(lengths)
        new_std = statistics.stdev(lengths) if len(lengths) > 1 else 0

        baseline_mean = self.baseline_stats["mean_length"]
        baseline_std = self.baseline_stats["std_length"]

        # Calculate relative change
        if baseline_mean > 0:
            delta = (new_mean - baseline_mean) / baseline_mean
        else:
            delta = 0

        if abs(delta) > self.drift_threshold:
            direction = "more verbose" if delta > 0 else "more concise"
            severity = self._delta_to_severity(abs(delta))

            return DriftInstance(
                drift_type=DriftType.VERBOSITY,
                severity=severity,
                description=f"Outputs are {direction} ({delta:+.1%})",
                before_value=baseline_mean,
                after_value=new_mean,
                delta=delta,
                examples=[
                    f"Baseline avg: {baseline_mean:.0f} chars",
                    f"New avg: {new_mean:.0f} chars"
                ]
            )

        return None

    def _check_vocabulary_drift(self, outputs: List[str]) -> Optional[DriftInstance]:
        """Check for changes in vocabulary usage."""
        new_vocab = self._extract_vocabulary(outputs)
        baseline_vocab = self.baseline_stats.get("vocabulary", set())

        if not baseline_vocab:
            return None

        # Calculate Jaccard similarity
        intersection = len(baseline_vocab & new_vocab)
        union = len(baseline_vocab | new_vocab)
        similarity = intersection / union if union > 0 else 1.0

        delta = 1.0 - similarity

        if delta > self.drift_threshold:
            severity = self._delta_to_severity(delta)

            # Find new words and lost words
            new_words = list(new_vocab - baseline_vocab)[:5]
            lost_words = list(baseline_vocab - new_vocab)[:5]

            return DriftInstance(
                drift_type=DriftType.VOCABULARY,
                severity=severity,
                description=f"Vocabulary shifted ({delta:.1%} different)",
                before_value=len(baseline_vocab),
                after_value=len(new_vocab),
                delta=delta,
                examples=[
                    f"New words: {new_words}",
                    f"Lost words: {lost_words}"
                ]
            )

        return None

    def _check_style_drift(self, outputs: List[str]) -> Optional[DriftInstance]:
        """Check for changes in writing style."""
        new_markers = self._analyze_style_markers(outputs)
        baseline_markers = self.baseline_stats.get("style_markers", {})

        diffs = []
        for marker, new_value in new_markers.items():
            baseline_value = baseline_markers.get(marker, 0)
            if baseline_value > 0:
                diff = abs(new_value - baseline_value) / baseline_value
                diffs.append((marker, diff, new_value, baseline_value))

        # Check if any significant changes
        significant_diffs = [d for d in diffs if d[1] > self.drift_threshold]

        if significant_diffs:
            worst = max(significant_diffs, key=lambda d: d[1])
            severity = self._delta_to_severity(worst[1])

            return DriftInstance(
                drift_type=DriftType.STYLE,
                severity=severity,
                description=f"Style changed, notably '{worst[0]}'",
                before_value=worst[3],
                after_value=worst[2],
                delta=worst[1],
                examples=[f"{d[0]}: {d[3]:.2f} -> {d[2]:.2f}" for d in significant_diffs[:3]]
            )

        return None

    def _check_tone_drift(self, outputs: List[str]) -> Optional[DriftInstance]:
        """Check for changes in tone."""
        new_markers = self._analyze_tone_markers(outputs)
        baseline_markers = self.baseline_stats.get("tone_markers", {})

        total_diff = 0
        marker_diffs = []

        for marker in set(new_markers.keys()) | set(baseline_markers.keys()):
            new_val = new_markers.get(marker, 0)
            base_val = baseline_markers.get(marker, 0)
            diff = new_val - base_val
            total_diff += abs(diff)
            if abs(diff) > 0.1:
                marker_diffs.append((marker, diff))

        if total_diff > self.drift_threshold:
            severity = self._delta_to_severity(total_diff)

            examples = []
            for marker, diff in sorted(marker_diffs, key=lambda x: abs(x[1]), reverse=True)[:3]:
                direction = "more" if diff > 0 else "less"
                examples.append(f"{direction} {marker}")

            return DriftInstance(
                drift_type=DriftType.TONE,
                severity=severity,
                description=f"Tone shifted ({total_diff:.1%})",
                before_value=0,
                after_value=total_diff,
                delta=total_diff,
                examples=examples
            )

        return None

    def _check_format_drift(self, outputs: List[str]) -> Optional[DriftInstance]:
        """Check for changes in output formatting."""
        new_markers = self._analyze_format_markers(outputs)
        baseline_markers = self.baseline_stats.get("format_markers", {})

        diffs = []
        for marker in set(new_markers.keys()) | set(baseline_markers.keys()):
            new_val = new_markers.get(marker, 0)
            base_val = baseline_markers.get(marker, 0)
            if base_val > 0:
                diff = abs(new_val - base_val) / base_val
                if diff > 0.1:
                    diffs.append((marker, diff, new_val, base_val))

        if diffs:
            worst = max(diffs, key=lambda d: d[1])
            if worst[1] > self.drift_threshold:
                severity = self._delta_to_severity(worst[1])

                return DriftInstance(
                    drift_type=DriftType.FORMAT,
                    severity=severity,
                    description=f"Format changed, notably '{worst[0]}'",
                    before_value=worst[3],
                    after_value=worst[2],
                    delta=worst[1],
                    examples=[f"{d[0]}: {d[3]:.2f} -> {d[2]:.2f}" for d in diffs[:3]]
                )

        return None

    def _extract_vocabulary(self, outputs: List[str]) -> Set[str]:
        """Extract unique vocabulary from outputs."""
        vocab = set()
        stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                     'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                     'could', 'should', 'can', 'to', 'of', 'in', 'for', 'on',
                     'with', 'at', 'by', 'from', 'and', 'but', 'or', 'not', 'i',
                     'you', 'he', 'she', 'it', 'we', 'they', 'this', 'that'}

        for output in outputs:
            words = output.lower().split()
            for word in words:
                word = ''.join(c for c in word if c.isalnum())
                if word and len(word) > 2 and word not in stopwords:
                    vocab.add(word)

        return vocab

    def _analyze_style_markers(self, outputs: List[str]) -> Dict[str, float]:
        """Analyze style markers in outputs."""
        if not outputs:
            return {}

        markers = {
            "avg_sentence_length": 0,
            "question_ratio": 0,
            "exclamation_ratio": 0,
            "first_person_ratio": 0,
            "passive_voice_ratio": 0
        }

        total_sentences = 0
        total_words = 0

        for output in outputs:
            sentences = output.split('.')
            words = output.split()

            total_sentences += len(sentences)
            total_words += len(words)

            markers["question_ratio"] += output.count('?')
            markers["exclamation_ratio"] += output.count('!')

            lower = output.lower()
            markers["first_person_ratio"] += lower.count(' i ') + lower.count("i'm") + lower.count("i'll")

            # Simple passive voice detection
            passive_markers = ['was ', 'were ', 'been ', 'being ']
            for pm in passive_markers:
                markers["passive_voice_ratio"] += lower.count(pm)

        if total_words > 0:
            for key in markers:
                if key != "avg_sentence_length":
                    markers[key] /= total_words

        if total_sentences > 0 and total_words > 0:
            markers["avg_sentence_length"] = total_words / total_sentences

        return markers

    def _analyze_tone_markers(self, outputs: List[str]) -> Dict[str, float]:
        """Analyze tone markers in outputs."""
        if not outputs:
            return {}

        markers = {
            "formal": 0,
            "casual": 0,
            "helpful": 0,
            "apologetic": 0,
            "confident": 0,
            "uncertain": 0
        }

        total = len(outputs)

        formal_words = ['therefore', 'however', 'furthermore', 'regarding', 'consequently']
        casual_words = ['hey', 'cool', 'awesome', 'yeah', 'gonna', "let's"]
        helpful_words = ['help', 'assist', 'guide', 'here is', "here's", 'can']
        apologetic_words = ['sorry', 'apologize', 'unfortunately', 'regret']
        confident_words = ['definitely', 'certainly', 'absolutely', 'clearly']
        uncertain_words = ['maybe', 'perhaps', 'might', 'possibly', "i think"]

        for output in outputs:
            lower = output.lower()

            for word in formal_words:
                if word in lower:
                    markers["formal"] += 1 / total

            for word in casual_words:
                if word in lower:
                    markers["casual"] += 1 / total

            for word in helpful_words:
                if word in lower:
                    markers["helpful"] += 1 / total

            for word in apologetic_words:
                if word in lower:
                    markers["apologetic"] += 1 / total

            for word in confident_words:
                if word in lower:
                    markers["confident"] += 1 / total

            for word in uncertain_words:
                if word in lower:
                    markers["uncertain"] += 1 / total

        return markers

    def _analyze_format_markers(self, outputs: List[str]) -> Dict[str, float]:
        """Analyze formatting markers in outputs."""
        if not outputs:
            return {}

        markers = {
            "uses_lists": 0,
            "uses_code_blocks": 0,
            "uses_headers": 0,
            "uses_bold": 0,
            "has_multiple_paragraphs": 0
        }

        for output in outputs:
            if '\n-' in output or '\n*' in output or '\n1.' in output:
                markers["uses_lists"] += 1

            if '```' in output:
                markers["uses_code_blocks"] += 1

            if '\n#' in output or output.startswith('#'):
                markers["uses_headers"] += 1

            if '**' in output or '__' in output:
                markers["uses_bold"] += 1

            if '\n\n' in output:
                markers["has_multiple_paragraphs"] += 1

        total = len(outputs)
        return {k: v / total for k, v in markers.items()}

    def _delta_to_severity(self, delta: float) -> DriftSeverity:
        """Convert delta to severity level."""
        if delta < self.drift_threshold:
            return DriftSeverity.NONE
        elif delta < self.drift_threshold * 2:
            return DriftSeverity.MINOR
        elif delta < self.drift_threshold * 3:
            return DriftSeverity.MODERATE
        else:
            return DriftSeverity.SIGNIFICANT

    def _determine_overall_severity(self, drifts: List[DriftInstance]) -> DriftSeverity:
        """Determine overall severity from all drifts."""
        if not drifts:
            return DriftSeverity.NONE

        severities = [d.severity for d in drifts]

        if DriftSeverity.SIGNIFICANT in severities:
            return DriftSeverity.SIGNIFICANT
        if severities.count(DriftSeverity.MODERATE) >= 2:
            return DriftSeverity.SIGNIFICANT
        if DriftSeverity.MODERATE in severities:
            return DriftSeverity.MODERATE
        if DriftSeverity.MINOR in severities:
            return DriftSeverity.MINOR

        return DriftSeverity.NONE

    def _is_acceptable(self, drifts: List[DriftInstance]) -> bool:
        """Check if detected drifts are acceptable."""
        for drift in drifts:
            # Check if this type of drift is explicitly acceptable
            if drift.drift_type in self.acceptable_drift_types:
                continue

            # Otherwise, moderate or worse is not acceptable
            if drift.severity in [DriftSeverity.MODERATE, DriftSeverity.SIGNIFICANT]:
                return False

        return True

    def _generate_summary(self, drifts: List[DriftInstance]) -> str:
        """Generate human-readable summary."""
        if not drifts:
            return "No significant drift detected"

        parts = [f"Detected {len(drifts)} type(s) of drift"]

        for drift in drifts[:2]:
            parts.append(f"{drift.drift_type.value}: {drift.severity.value}")

        return " | ".join(parts)

    def _generate_recommendations(self, drifts: List[DriftInstance]) -> List[str]:
        """Generate recommendations based on drifts."""
        recommendations = []

        for drift in drifts:
            if drift.drift_type == DriftType.VERBOSITY:
                if drift.delta > 0:
                    recommendations.append("Add concise response examples to training data")
                else:
                    recommendations.append("Add more detailed response examples")

            elif drift.drift_type == DriftType.VOCABULARY:
                recommendations.append("Review training data vocabulary distribution")

            elif drift.drift_type == DriftType.TONE:
                recommendations.append("Check training data for tone consistency")

            elif drift.drift_type == DriftType.STYLE:
                recommendations.append("Add style-consistent examples to training data")

            elif drift.drift_type == DriftType.FORMAT:
                recommendations.append("Ensure training data maintains formatting patterns")

        if not recommendations:
            recommendations.append("Continue monitoring for drift")

        return recommendations
