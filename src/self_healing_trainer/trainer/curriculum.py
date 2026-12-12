"""
Curriculum - Orders training data from easy to hard

Implements curriculum learning strategies:
- Difficulty scoring
- Progressive ordering
- Competency-based progression
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Tuple
from enum import Enum
import random


class CurriculumStrategy(Enum):
    """Strategies for ordering training data."""
    RANDOM = "random"                  # No curriculum (baseline)
    EASY_TO_HARD = "easy_to_hard"      # Classic curriculum
    HARD_TO_EASY = "hard_to_easy"      # Anti-curriculum
    MIXED = "mixed"                    # Interleave easy and hard
    COMPETENCY = "competency"          # Based on model's current ability
    SELF_PACED = "self_paced"          # Model chooses what to learn


class DifficultyLevel(Enum):
    """Difficulty levels for examples."""
    TRIVIAL = 1
    EASY = 2
    MEDIUM = 3
    HARD = 4
    EXPERT = 5


@dataclass
class ScoredExample:
    """Training example with difficulty score."""

    example: Dict
    difficulty: float  # 0-1, higher = harder
    level: DifficultyLevel
    features: Dict[str, float]  # What makes it difficult
    index: int  # Original index


class Curriculum:
    """
    Orders training data according to curriculum learning principles.

    Difficulty is estimated from:
    1. Length (longer = harder)
    2. Vocabulary (rare words = harder)
    3. Complexity markers (code, math, reasoning)
    4. Model performance (if available)
    """

    def __init__(
        self,
        strategy: CurriculumStrategy = CurriculumStrategy.EASY_TO_HARD,
        difficulty_fn: Callable = None,
        warmup_fraction: float = 0.1,
        difficulty_percentiles: Dict[DifficultyLevel, float] = None
    ):
        """
        Args:
            strategy: How to order the data
            difficulty_fn: Custom function to score difficulty
            warmup_fraction: Fraction of easiest examples to start with
            difficulty_percentiles: Map difficulty levels to score percentiles
        """
        self.strategy = strategy
        self.difficulty_fn = difficulty_fn
        self.warmup_fraction = warmup_fraction

        self.difficulty_percentiles = difficulty_percentiles or {
            DifficultyLevel.TRIVIAL: 0.1,
            DifficultyLevel.EASY: 0.3,
            DifficultyLevel.MEDIUM: 0.6,
            DifficultyLevel.HARD: 0.85,
            DifficultyLevel.EXPERT: 1.0
        }

        # Complexity markers
        self.complexity_markers = {
            "code": ["```", "def ", "function ", "class ", "import ", "return "],
            "math": ["equation", "formula", "calculate", "∑", "∫", "√", "²", "³"],
            "reasoning": ["because", "therefore", "thus", "consequently", "implies",
                         "first", "second", "finally", "step 1", "step 2"],
            "technical": ["algorithm", "optimize", "implement", "architecture",
                         "performance", "complexity"]
        }

    def order_dataset(
        self,
        examples: List[Dict],
        model_scores: Dict[int, float] = None
    ) -> List[Dict]:
        """
        Order dataset according to curriculum strategy.

        Args:
            examples: Training examples
            model_scores: Optional model performance per example (for competency-based)

        Returns:
            Ordered list of examples
        """
        # Score all examples
        scored = self._score_all(examples, model_scores)

        # Order based on strategy
        if self.strategy == CurriculumStrategy.RANDOM:
            random.shuffle(scored)

        elif self.strategy == CurriculumStrategy.EASY_TO_HARD:
            scored.sort(key=lambda x: x.difficulty)

        elif self.strategy == CurriculumStrategy.HARD_TO_EASY:
            scored.sort(key=lambda x: x.difficulty, reverse=True)

        elif self.strategy == CurriculumStrategy.MIXED:
            scored = self._interleave_difficulties(scored)

        elif self.strategy == CurriculumStrategy.COMPETENCY:
            if model_scores:
                scored = self._competency_order(scored, model_scores)
            else:
                # Fallback to easy-to-hard
                scored.sort(key=lambda x: x.difficulty)

        elif self.strategy == CurriculumStrategy.SELF_PACED:
            # Return in original order - model will select
            scored.sort(key=lambda x: x.index)

        return [s.example for s in scored]

    def create_batches(
        self,
        examples: List[Dict],
        batch_size: int,
        progressive: bool = True
    ) -> List[List[Dict]]:
        """
        Create batches with curriculum ordering.

        Args:
            examples: Training examples
            batch_size: Examples per batch
            progressive: If True, later batches are harder

        Returns:
            List of batches
        """
        ordered = self.order_dataset(examples)

        batches = []
        for i in range(0, len(ordered), batch_size):
            batch = ordered[i:i + batch_size]
            if batch:
                batches.append(batch)

        return batches

    def get_warmup_set(self, examples: List[Dict]) -> List[Dict]:
        """
        Get the easiest examples for warmup.

        Args:
            examples: Full training set

        Returns:
            Easiest fraction of examples
        """
        scored = self._score_all(examples)
        scored.sort(key=lambda x: x.difficulty)

        n_warmup = max(1, int(len(scored) * self.warmup_fraction))
        return [s.example for s in scored[:n_warmup]]

    def get_by_difficulty(
        self,
        examples: List[Dict],
        level: DifficultyLevel
    ) -> List[Dict]:
        """
        Get examples at a specific difficulty level.

        Args:
            examples: Full training set
            level: Desired difficulty level

        Returns:
            Examples at that difficulty
        """
        scored = self._score_all(examples)
        return [s.example for s in scored if s.level == level]

    def _score_all(
        self,
        examples: List[Dict],
        model_scores: Dict[int, float] = None
    ) -> List[ScoredExample]:
        """Score all examples for difficulty."""
        scored = []

        for i, ex in enumerate(examples):
            difficulty, features = self._estimate_difficulty(ex, i, model_scores)
            level = self._difficulty_to_level(difficulty)

            scored.append(ScoredExample(
                example=ex,
                difficulty=difficulty,
                level=level,
                features=features,
                index=i
            ))

        return scored

    def _estimate_difficulty(
        self,
        example: Dict,
        index: int,
        model_scores: Dict[int, float] = None
    ) -> Tuple[float, Dict[str, float]]:
        """
        Estimate difficulty of a single example.

        Returns (difficulty_score, feature_dict)
        """
        if self.difficulty_fn:
            return self.difficulty_fn(example), {}

        features = {}
        prompt = example.get("prompt", "")
        response = example.get("response", "")
        combined = prompt + " " + response

        # Feature 1: Length (longer = harder)
        total_length = len(prompt) + len(response)
        length_score = min(total_length / 3000, 1.0)
        features["length"] = length_score

        # Feature 2: Vocabulary complexity (estimate by word length)
        words = combined.split()
        if words:
            avg_word_length = sum(len(w) for w in words) / len(words)
            vocab_score = min((avg_word_length - 3) / 5, 1.0)  # 3-8 char range
            vocab_score = max(0, vocab_score)
        else:
            vocab_score = 0.5
        features["vocabulary"] = vocab_score

        # Feature 3: Complexity markers
        complexity_score = 0
        for category, markers in self.complexity_markers.items():
            if any(m in combined.lower() for m in markers):
                complexity_score += 0.25
        complexity_score = min(complexity_score, 1.0)
        features["complexity"] = complexity_score

        # Feature 4: Question complexity (multi-part questions are harder)
        question_marks = prompt.count("?")
        question_score = min(question_marks / 3, 1.0)
        features["questions"] = question_score

        # Feature 5: Model performance (if available)
        if model_scores and index in model_scores:
            # Lower model score = harder for model
            perf_score = 1.0 - model_scores[index]
            features["model_performance"] = perf_score
        else:
            perf_score = 0.5
            features["model_performance"] = perf_score

        # Weighted combination
        weights = {
            "length": 0.15,
            "vocabulary": 0.15,
            "complexity": 0.3,
            "questions": 0.1,
            "model_performance": 0.3
        }

        difficulty = sum(features[k] * weights[k] for k in weights)

        return difficulty, features

    def _difficulty_to_level(self, difficulty: float) -> DifficultyLevel:
        """Convert difficulty score to level."""
        for level in [DifficultyLevel.TRIVIAL, DifficultyLevel.EASY,
                      DifficultyLevel.MEDIUM, DifficultyLevel.HARD]:
            if difficulty <= self.difficulty_percentiles[level]:
                return level
        return DifficultyLevel.EXPERT

    def _interleave_difficulties(
        self,
        scored: List[ScoredExample]
    ) -> List[ScoredExample]:
        """
        Interleave easy and hard examples.

        Pattern: easy, easy, hard, easy, easy, hard, ...
        """
        scored.sort(key=lambda x: x.difficulty)

        n = len(scored)
        third = n // 3

        easy = scored[:third]
        medium = scored[third:2*third]
        hard = scored[2*third:]

        # Interleave
        result = []
        max_len = max(len(easy), len(medium), len(hard))

        for i in range(max_len):
            if i < len(easy):
                result.append(easy[i])
            if i < len(medium):
                result.append(medium[i])
            if i < len(hard):
                result.append(hard[i])

        return result

    def _competency_order(
        self,
        scored: List[ScoredExample],
        model_scores: Dict[int, float]
    ) -> List[ScoredExample]:
        """
        Order by competency - train on what model struggles with.

        But not the hardest - the "zone of proximal development":
        things that are challenging but achievable.
        """
        # Sort by model performance
        scored_with_perf = []
        for s in scored:
            perf = model_scores.get(s.index, 0.5)
            scored_with_perf.append((s, perf))

        # Find the "learning zone" - things model gets ~50% right
        # These are challenging but not impossible
        scored_with_perf.sort(key=lambda x: abs(x[1] - 0.5))

        return [s for s, _ in scored_with_perf]

    def get_statistics(self, examples: List[Dict]) -> Dict:
        """Get difficulty statistics for dataset."""
        scored = self._score_all(examples)

        level_counts = {}
        for level in DifficultyLevel:
            level_counts[level.name] = sum(1 for s in scored if s.level == level)

        difficulties = [s.difficulty for s in scored]

        return {
            "total": len(scored),
            "by_level": level_counts,
            "mean_difficulty": sum(difficulties) / len(difficulties) if difficulties else 0,
            "min_difficulty": min(difficulties) if difficulties else 0,
            "max_difficulty": max(difficulties) if difficulties else 0,
            "strategy": self.strategy.value
        }
