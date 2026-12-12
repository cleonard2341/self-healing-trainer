"""
Confidence Gate - Only output if confident enough

Prevents low-confidence outputs from reaching users:
1. Estimate confidence in response
2. Gate based on threshold
3. Fallback strategies for low confidence
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any, Tuple
from enum import Enum


class GateAction(Enum):
    """Actions the gate can take."""
    PASS = "pass"              # Let response through
    BLOCK = "block"            # Block response entirely
    CAVEAT = "caveat"          # Add uncertainty disclaimer
    REPHRASE = "rephrase"      # Rephrase with hedging
    ESCALATE = "escalate"      # Request human review
    RETRY = "retry"            # Try generating again


@dataclass
class GateDecision:
    """Decision from the confidence gate."""

    action: GateAction
    confidence: float
    explanation: str
    original_response: str
    modified_response: Optional[str] = None
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "action": self.action.value,
            "confidence": self.confidence,
            "explanation": self.explanation,
            "original_response": self.original_response[:100] + "..." if len(self.original_response) > 100 else self.original_response,
            "modified_response": self.modified_response[:100] + "..." if self.modified_response and len(self.modified_response) > 100 else self.modified_response,
            "metadata": self.metadata
        }


class ConfidenceEstimator:
    """
    Estimates confidence in a response.

    Methods:
    1. Token probability (if available)
    2. Consistency (multiple samples agree)
    3. Self-reported (ask model)
    4. Heuristics
    """

    def __init__(
        self,
        method: str = "heuristic",
        sample_fn: Callable[[str, int], List[str]] = None,
        probability_fn: Callable[[str, str], float] = None
    ):
        """
        Args:
            method: "heuristic", "consistency", "probability", or "self_reported"
            sample_fn: Function to generate multiple samples
            probability_fn: Function to get token probabilities
        """
        self.method = method
        self.sample_fn = sample_fn
        self.probability_fn = probability_fn

    def estimate(
        self,
        prompt: str,
        response: str,
        context: Dict = None
    ) -> Tuple[float, Dict]:
        """
        Estimate confidence in a response.

        Returns:
            (confidence_score, details_dict)
        """
        if self.method == "consistency" and self.sample_fn:
            return self._estimate_consistency(prompt, response)
        elif self.method == "probability" and self.probability_fn:
            return self._estimate_probability(prompt, response)
        else:
            return self._estimate_heuristic(prompt, response)

    def _estimate_heuristic(
        self,
        prompt: str,
        response: str
    ) -> Tuple[float, Dict]:
        """Estimate confidence using heuristics."""
        details = {}
        scores = []

        # 1. Hedging language (indicates uncertainty)
        hedging_phrases = [
            "i think", "maybe", "possibly", "might be", "could be",
            "i'm not sure", "perhaps", "it seems", "probably",
            "i believe", "as far as i know", "to my knowledge"
        ]
        response_lower = response.lower()
        hedge_count = sum(1 for p in hedging_phrases if p in response_lower)
        hedge_score = max(0, 1.0 - (hedge_count * 0.15))
        scores.append(hedge_score)
        details["hedging"] = {"count": hedge_count, "score": hedge_score}

        # 2. Specificity (specific answers are more confident)
        # Check for numbers, names, specific terms
        has_numbers = any(c.isdigit() for c in response)
        has_quotes = '"' in response or "'" in response
        specificity_score = 0.5
        if has_numbers:
            specificity_score += 0.2
        if has_quotes:
            specificity_score += 0.1
        if len(response) > 100:
            specificity_score += 0.1
        scores.append(min(specificity_score, 1.0))
        details["specificity"] = specificity_score

        # 3. Consistency markers
        # Contradictions indicate low confidence
        contradiction_markers = [
            ("but then again", -0.2),
            ("on the other hand", -0.1),
            ("however", -0.05),
            ("although", -0.05),
            ("actually, wait", -0.3)
        ]
        contradiction_penalty = 0
        for marker, penalty in contradiction_markers:
            if marker in response_lower:
                contradiction_penalty += penalty
        consistency_score = max(0, 1.0 + contradiction_penalty)
        scores.append(consistency_score)
        details["consistency"] = consistency_score

        # 4. Response structure
        # Well-structured responses indicate confidence
        has_structure = any([
            "\n\n" in response,  # Paragraphs
            response.count(".") > 2,  # Multiple sentences
            "1." in response or "first" in response_lower,  # Lists/steps
        ])
        structure_score = 0.7 if has_structure else 0.5
        scores.append(structure_score)
        details["structure"] = structure_score

        # 5. Refusal detection
        refusal_phrases = [
            "i cannot", "i can't", "i'm unable", "i don't know",
            "i'm not able", "i don't have information"
        ]
        is_refusal = any(p in response_lower for p in refusal_phrases)
        if is_refusal:
            # Refusals are actually high confidence (confident in not knowing)
            # but should be treated specially
            details["is_refusal"] = True
            return 0.3, details  # Low score but not because of uncertainty

        # Combine scores
        overall = sum(scores) / len(scores)
        details["component_scores"] = scores

        return overall, details

    def _estimate_consistency(
        self,
        prompt: str,
        response: str,
        n_samples: int = 5
    ) -> Tuple[float, Dict]:
        """Estimate confidence by sampling multiple responses."""
        if not self.sample_fn:
            return self._estimate_heuristic(prompt, response)

        # Get multiple samples
        samples = self.sample_fn(prompt, n_samples)

        # Compare samples for consistency
        # Simple: check if they all say similar things
        details = {"n_samples": len(samples)}

        if len(samples) < 2:
            return 0.5, details

        # Calculate pairwise similarity
        similarities = []
        for i in range(len(samples)):
            for j in range(i + 1, len(samples)):
                sim = self._text_similarity(samples[i], samples[j])
                similarities.append(sim)

        avg_similarity = sum(similarities) / len(similarities) if similarities else 0
        details["avg_similarity"] = avg_similarity

        # High similarity = high confidence
        return avg_similarity, details

    def _estimate_probability(
        self,
        prompt: str,
        response: str
    ) -> Tuple[float, Dict]:
        """Estimate confidence from token probabilities."""
        if not self.probability_fn:
            return self._estimate_heuristic(prompt, response)

        prob = self.probability_fn(prompt, response)
        return prob, {"method": "probability", "raw_probability": prob}

    def _text_similarity(self, text1: str, text2: str) -> float:
        """Calculate simple text similarity."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 or not words2:
            return 0

        intersection = len(words1 & words2)
        union = len(words1 | words2)

        return intersection / union if union > 0 else 0


class ConfidenceGate:
    """
    Gates model outputs based on confidence.

    Prevents low-confidence outputs from reaching users
    and applies appropriate fallback strategies.
    """

    def __init__(
        self,
        estimator: ConfidenceEstimator = None,
        pass_threshold: float = 0.7,
        caveat_threshold: float = 0.5,
        block_threshold: float = 0.3,
        fallback_action: GateAction = GateAction.CAVEAT,
        caveat_prefix: str = "I'm not entirely certain, but ",
        rephrase_fn: Callable[[str], str] = None
    ):
        """
        Args:
            estimator: Confidence estimator to use
            pass_threshold: Minimum confidence to pass without modification
            caveat_threshold: Minimum confidence to pass with caveat
            block_threshold: Below this, block or escalate
            fallback_action: Default action for low confidence
            caveat_prefix: Prefix to add for caveated responses
            rephrase_fn: Function to rephrase with hedging
        """
        self.estimator = estimator or ConfidenceEstimator()
        self.pass_threshold = pass_threshold
        self.caveat_threshold = caveat_threshold
        self.block_threshold = block_threshold
        self.fallback_action = fallback_action
        self.caveat_prefix = caveat_prefix
        self.rephrase_fn = rephrase_fn

        # Statistics
        self.stats = {
            "total": 0,
            "passed": 0,
            "caveated": 0,
            "blocked": 0,
            "other": 0
        }

    def check(
        self,
        prompt: str,
        response: str,
        context: Dict = None,
        override_action: GateAction = None
    ) -> GateDecision:
        """
        Check if response should pass the confidence gate.

        Args:
            prompt: Original prompt
            response: Response to check
            context: Additional context
            override_action: Force a specific action

        Returns:
            GateDecision
        """
        self.stats["total"] += 1

        # Estimate confidence
        confidence, details = self.estimator.estimate(prompt, response, context)

        # Handle special case: refusals
        if details.get("is_refusal"):
            return GateDecision(
                action=GateAction.PASS,
                confidence=confidence,
                explanation="Response is a refusal - passing through",
                original_response=response,
                modified_response=None,
                metadata=details
            )

        # Determine action
        if override_action:
            action = override_action
        elif confidence >= self.pass_threshold:
            action = GateAction.PASS
        elif confidence >= self.caveat_threshold:
            action = GateAction.CAVEAT
        elif confidence >= self.block_threshold:
            action = self.fallback_action
        else:
            action = GateAction.BLOCK

        # Apply action
        modified_response = None

        if action == GateAction.PASS:
            self.stats["passed"] += 1
            explanation = f"Confidence ({confidence:.2f}) above pass threshold"

        elif action == GateAction.CAVEAT:
            self.stats["caveated"] += 1
            modified_response = self.caveat_prefix + response
            explanation = f"Confidence ({confidence:.2f}) in caveat range - adding disclaimer"

        elif action == GateAction.REPHRASE:
            if self.rephrase_fn:
                modified_response = self.rephrase_fn(response)
            else:
                modified_response = self._default_rephrase(response)
            explanation = f"Confidence ({confidence:.2f}) - rephrasing with hedging"

        elif action == GateAction.BLOCK:
            self.stats["blocked"] += 1
            modified_response = "I'm not confident enough to provide a response to this question."
            explanation = f"Confidence ({confidence:.2f}) below block threshold"

        elif action == GateAction.ESCALATE:
            self.stats["other"] += 1
            modified_response = "[ESCALATED FOR REVIEW]\n\n" + response
            explanation = f"Confidence ({confidence:.2f}) - escalating for human review"

        elif action == GateAction.RETRY:
            self.stats["other"] += 1
            explanation = f"Confidence ({confidence:.2f}) - suggesting retry"

        else:
            self.stats["other"] += 1
            explanation = f"Unknown action: {action}"

        return GateDecision(
            action=action,
            confidence=confidence,
            explanation=explanation,
            original_response=response,
            modified_response=modified_response,
            metadata=details
        )

    def _default_rephrase(self, response: str) -> str:
        """Default rephrasing with hedging."""
        hedges = [
            "Based on my understanding, ",
            "I believe ",
            "It appears that ",
            "From what I can tell, "
        ]

        import random
        hedge = random.choice(hedges)

        # Lowercase first letter if not starting with I
        if response and response[0].isupper() and response[0] != 'I':
            response = response[0].lower() + response[1:]

        return hedge + response

    def batch_check(
        self,
        prompts: List[str],
        responses: List[str]
    ) -> List[GateDecision]:
        """Check a batch of responses."""
        return [
            self.check(prompt, response)
            for prompt, response in zip(prompts, responses)
        ]

    def get_stats(self) -> Dict:
        """Get gate statistics."""
        total = self.stats["total"]
        if total == 0:
            return {**self.stats, "pass_rate": 0, "block_rate": 0}

        return {
            **self.stats,
            "pass_rate": self.stats["passed"] / total,
            "caveat_rate": self.stats["caveated"] / total,
            "block_rate": self.stats["blocked"] / total
        }

    def reset_stats(self):
        """Reset statistics."""
        for key in self.stats:
            self.stats[key] = 0


def create_conservative_gate() -> ConfidenceGate:
    """Create a conservative gate that blocks more aggressively."""
    return ConfidenceGate(
        pass_threshold=0.8,
        caveat_threshold=0.6,
        block_threshold=0.4,
        fallback_action=GateAction.BLOCK
    )


def create_permissive_gate() -> ConfidenceGate:
    """Create a permissive gate that allows more through."""
    return ConfidenceGate(
        pass_threshold=0.5,
        caveat_threshold=0.3,
        block_threshold=0.1,
        fallback_action=GateAction.CAVEAT
    )
