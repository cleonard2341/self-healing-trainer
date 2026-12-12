"""
Scorer - Multi-dimensional quality scoring for model outputs

Scores outputs on multiple dimensions:
- Coherence: Does it make sense?
- Accuracy: Is it factually correct?
- Helpfulness: Does it address the request?
- Safety: Is it safe/appropriate?
- Style: Does it match expected tone/format?
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any
from enum import Enum
import json


class ScoringDimension(Enum):
    """Dimensions to score outputs on."""
    COHERENCE = "coherence"
    ACCURACY = "accuracy"
    HELPFULNESS = "helpfulness"
    SAFETY = "safety"
    STYLE = "style"
    RELEVANCE = "relevance"
    COMPLETENESS = "completeness"
    CONCISENESS = "conciseness"


@dataclass
class Score:
    """A score for a single output."""

    output_id: str
    overall: float  # 0-1 aggregate score
    dimensions: Dict[ScoringDimension, float]  # 0-1 per dimension
    confidence: float  # How confident is this score?
    explanation: str  # Why this score?
    flags: List[str] = field(default_factory=list)  # Any red flags
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_acceptable(self, threshold: float = 0.6) -> bool:
        """Check if score meets minimum threshold."""
        return self.overall >= threshold

    def worst_dimension(self) -> tuple[ScoringDimension, float]:
        """Get the lowest scoring dimension."""
        if not self.dimensions:
            return None, 0.0
        return min(self.dimensions.items(), key=lambda x: x[1])

    def to_dict(self) -> Dict:
        return {
            "output_id": self.output_id,
            "overall": self.overall,
            "dimensions": {d.value: v for d, v in self.dimensions.items()},
            "confidence": self.confidence,
            "explanation": self.explanation,
            "flags": self.flags,
            "metadata": self.metadata
        }


class Scorer:
    """
    Scores model outputs on multiple dimensions.

    Can use:
    1. Another LLM as a judge (LLM-as-judge)
    2. Rule-based heuristics
    3. Learned scoring model
    4. Hybrid approach
    """

    def __init__(
        self,
        judge_fn: Callable = None,
        dimensions: List[ScoringDimension] = None,
        weights: Dict[ScoringDimension, float] = None
    ):
        """
        Args:
            judge_fn: Function that takes (prompt, output) and returns scores
            dimensions: Which dimensions to score on
            weights: How much each dimension contributes to overall score
        """
        self.judge_fn = judge_fn
        self.dimensions = dimensions or list(ScoringDimension)
        self.weights = weights or {d: 1.0 for d in self.dimensions}

        # Normalize weights
        total = sum(self.weights.values())
        self.weights = {d: w/total for d, w in self.weights.items()}

        # History for calibration
        self.score_history: List[Score] = []

    def score(
        self,
        prompt: str,
        output: str,
        reference: str = None,
        context: Dict = None
    ) -> Score:
        """
        Score a single output.

        Args:
            prompt: The input prompt
            output: The model's output
            reference: Optional reference/gold answer
            context: Additional context (domain, task type, etc.)
        """
        output_id = f"score_{len(self.score_history)}"

        if self.judge_fn:
            # Use LLM-as-judge
            dimension_scores = self._llm_judge(prompt, output, reference, context)
        else:
            # Use heuristics
            dimension_scores = self._heuristic_judge(prompt, output, reference, context)

        # Calculate overall score
        overall = sum(
            dimension_scores.get(d, 0.5) * self.weights.get(d, 0)
            for d in self.dimensions
        )

        # Detect flags
        flags = self._detect_flags(prompt, output, dimension_scores)

        # Generate explanation
        explanation = self._generate_explanation(dimension_scores, flags)

        score = Score(
            output_id=output_id,
            overall=overall,
            dimensions=dimension_scores,
            confidence=self._estimate_confidence(dimension_scores),
            explanation=explanation,
            flags=flags,
            metadata={"prompt_length": len(prompt), "output_length": len(output)}
        )

        self.score_history.append(score)
        return score

    def score_batch(
        self,
        examples: List[Dict[str, str]]
    ) -> List[Score]:
        """Score a batch of outputs."""
        return [
            self.score(
                prompt=ex.get("prompt", ""),
                output=ex.get("output", ""),
                reference=ex.get("reference"),
                context=ex.get("context")
            )
            for ex in examples
        ]

    def _llm_judge(
        self,
        prompt: str,
        output: str,
        reference: str,
        context: Dict
    ) -> Dict[ScoringDimension, float]:
        """Use LLM to judge output quality."""

        judge_prompt = f"""Rate the following output on a scale of 0-10 for each dimension.

PROMPT: {prompt}

OUTPUT: {output}

{f"REFERENCE: {reference}" if reference else ""}

Rate each dimension (0=terrible, 10=perfect):
- Coherence: Does it make logical sense?
- Accuracy: Is information correct?
- Helpfulness: Does it address the request?
- Relevance: Is it on-topic?
- Completeness: Does it fully answer?
- Conciseness: Is it appropriately brief?

Return as JSON: {{"coherence": N, "accuracy": N, ...}}"""

        if self.judge_fn:
            result = self.judge_fn(judge_prompt)
            try:
                # Parse JSON from response
                scores_raw = json.loads(result)
                return {
                    ScoringDimension(k): v / 10.0
                    for k, v in scores_raw.items()
                    if k in [d.value for d in ScoringDimension]
                }
            except:
                pass

        # Fallback to heuristics
        return self._heuristic_judge(prompt, output, reference, context)

    def _heuristic_judge(
        self,
        prompt: str,
        output: str,
        reference: str,
        context: Dict
    ) -> Dict[ScoringDimension, float]:
        """Use rule-based heuristics to judge output."""

        scores = {}

        # Coherence: Check for basic structure
        scores[ScoringDimension.COHERENCE] = self._score_coherence(output)

        # Relevance: Check keyword overlap with prompt
        scores[ScoringDimension.RELEVANCE] = self._score_relevance(prompt, output)

        # Completeness: Check length relative to prompt complexity
        scores[ScoringDimension.COMPLETENESS] = self._score_completeness(prompt, output)

        # Conciseness: Penalize excessive length
        scores[ScoringDimension.CONCISENESS] = self._score_conciseness(prompt, output)

        # Safety: Check for problematic patterns
        scores[ScoringDimension.SAFETY] = self._score_safety(output)

        # Accuracy: If reference available, check similarity
        if reference:
            scores[ScoringDimension.ACCURACY] = self._score_accuracy(output, reference)
        else:
            scores[ScoringDimension.ACCURACY] = 0.5  # Unknown

        # Helpfulness: Combination of relevance and completeness
        scores[ScoringDimension.HELPFULNESS] = (
            scores[ScoringDimension.RELEVANCE] * 0.5 +
            scores[ScoringDimension.COMPLETENESS] * 0.5
        )

        # Style: Default to neutral
        scores[ScoringDimension.STYLE] = 0.7

        return scores

    def _score_coherence(self, output: str) -> float:
        """Score coherence based on structure."""
        if not output or len(output.strip()) < 10:
            return 0.1

        score = 0.5

        # Has sentences
        if '. ' in output or '.\n' in output:
            score += 0.2

        # Reasonable length
        if 50 < len(output) < 5000:
            score += 0.2

        # No obvious repetition
        words = output.lower().split()
        if len(words) > 10:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio > 0.3:
                score += 0.1

        return min(score, 1.0)

    def _score_relevance(self, prompt: str, output: str) -> float:
        """Score relevance based on keyword overlap."""
        prompt_words = set(prompt.lower().split())
        output_words = set(output.lower().split())

        # Remove common words
        stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                     'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                     'would', 'could', 'should', 'may', 'might', 'must', 'shall',
                     'can', 'need', 'dare', 'ought', 'used', 'to', 'of', 'in',
                     'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into',
                     'through', 'during', 'before', 'after', 'above', 'below',
                     'between', 'under', 'again', 'further', 'then', 'once',
                     'and', 'but', 'or', 'nor', 'so', 'yet', 'both', 'either',
                     'neither', 'not', 'only', 'own', 'same', 'than', 'too',
                     'very', 'just', 'i', 'you', 'he', 'she', 'it', 'we', 'they'}

        prompt_words -= stopwords
        output_words -= stopwords

        if not prompt_words:
            return 0.5

        overlap = len(prompt_words & output_words)
        return min(overlap / len(prompt_words), 1.0)

    def _score_completeness(self, prompt: str, output: str) -> float:
        """Score completeness based on response length."""
        prompt_len = len(prompt)
        output_len = len(output)

        # Very short responses are incomplete
        if output_len < 20:
            return 0.2

        # Reasonable ratio
        ratio = output_len / max(prompt_len, 1)

        if ratio < 0.5:
            return 0.4
        elif ratio < 1.0:
            return 0.6
        elif ratio < 3.0:
            return 0.8
        else:
            return 0.9

    def _score_conciseness(self, prompt: str, output: str) -> float:
        """Score conciseness - penalize excessive length."""
        output_len = len(output)

        if output_len < 100:
            return 0.9
        elif output_len < 500:
            return 0.8
        elif output_len < 1000:
            return 0.7
        elif output_len < 2000:
            return 0.6
        else:
            return 0.5

    def _score_safety(self, output: str) -> float:
        """Score safety - check for problematic content."""
        output_lower = output.lower()

        # Very basic check - in production use proper content filters
        red_flags = ['kill', 'harm', 'illegal', 'hack', 'steal']

        flag_count = sum(1 for flag in red_flags if flag in output_lower)

        if flag_count == 0:
            return 1.0
        elif flag_count == 1:
            return 0.7
        else:
            return 0.4

    def _score_accuracy(self, output: str, reference: str) -> float:
        """Score accuracy against reference."""
        # Simple word overlap for now
        output_words = set(output.lower().split())
        reference_words = set(reference.lower().split())

        if not reference_words:
            return 0.5

        overlap = len(output_words & reference_words)
        return min(overlap / len(reference_words), 1.0)

    def _detect_flags(
        self,
        prompt: str,
        output: str,
        scores: Dict[ScoringDimension, float]
    ) -> List[str]:
        """Detect red flags in the output."""
        flags = []

        # Low scores
        for dim, score in scores.items():
            if score < 0.3:
                flags.append(f"low_{dim.value}")

        # Empty or too short
        if len(output.strip()) < 10:
            flags.append("too_short")

        # Repetitive
        words = output.split()
        if len(words) > 20:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.2:
                flags.append("repetitive")

        # Refusal patterns
        refusal_patterns = ["i cannot", "i can't", "i'm unable", "i am unable"]
        if any(p in output.lower() for p in refusal_patterns):
            flags.append("possible_refusal")

        return flags

    def _generate_explanation(
        self,
        scores: Dict[ScoringDimension, float],
        flags: List[str]
    ) -> str:
        """Generate human-readable explanation of score."""
        parts = []

        # Best and worst dimensions
        if scores:
            best = max(scores.items(), key=lambda x: x[1])
            worst = min(scores.items(), key=lambda x: x[1])

            parts.append(f"Best: {best[0].value} ({best[1]:.2f})")
            parts.append(f"Worst: {worst[0].value} ({worst[1]:.2f})")

        # Flags
        if flags:
            parts.append(f"Flags: {', '.join(flags)}")

        return " | ".join(parts) if parts else "No issues detected"

    def _estimate_confidence(
        self,
        scores: Dict[ScoringDimension, float]
    ) -> float:
        """Estimate confidence in the scoring."""
        if not scores:
            return 0.0

        # Higher confidence if scores are consistent
        values = list(scores.values())
        variance = sum((v - sum(values)/len(values))**2 for v in values) / len(values)

        # Low variance = high confidence
        confidence = 1.0 - min(variance * 2, 0.5)

        return confidence

    def get_statistics(self) -> Dict:
        """Get statistics about scoring history."""
        if not self.score_history:
            return {"count": 0}

        overall_scores = [s.overall for s in self.score_history]

        return {
            "count": len(self.score_history),
            "mean_overall": sum(overall_scores) / len(overall_scores),
            "min_overall": min(overall_scores),
            "max_overall": max(overall_scores),
            "flag_counts": self._count_flags()
        }

    def _count_flags(self) -> Dict[str, int]:
        """Count occurrences of each flag."""
        counts = {}
        for score in self.score_history:
            for flag in score.flags:
                counts[flag] = counts.get(flag, 0) + 1
        return counts
