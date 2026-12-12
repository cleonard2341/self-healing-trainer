"""
Data Filter - Filters training data for quality

Separates good training examples from harmful ones:
- Quality scoring
- Duplicate detection
- Toxicity filtering
- Balance checking
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Set, Tuple
from enum import Enum
import json
import hashlib


class DataQuality(Enum):
    """Quality levels for training data."""
    EXCELLENT = "excellent"  # Use as-is
    GOOD = "good"            # Use as-is
    ACCEPTABLE = "acceptable"  # Use with caution
    POOR = "poor"            # Consider excluding
    HARMFUL = "harmful"      # Do not use


@dataclass
class FilterResult:
    """Result of filtering a single example."""

    example_id: str
    quality: DataQuality
    score: float  # 0-1
    issues: List[str]
    should_include: bool
    suggested_edits: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "example_id": self.example_id,
            "quality": self.quality.value,
            "score": self.score,
            "issues": self.issues,
            "should_include": self.should_include,
            "suggested_edits": self.suggested_edits
        }


@dataclass
class FilterStats:
    """Statistics from filtering a dataset."""

    total: int
    included: int
    excluded: int
    by_quality: Dict[DataQuality, int]
    common_issues: Dict[str, int]
    duplicate_count: int

    @property
    def inclusion_rate(self) -> float:
        return self.included / self.total if self.total > 0 else 0


class DataFilter:
    """
    Filters training data for quality.

    Checks for:
    1. Prompt quality (clear, reasonable length)
    2. Response quality (helpful, coherent, safe)
    3. Alignment (response matches prompt)
    4. Duplicates
    5. Balance across categories
    """

    def __init__(
        self,
        quality_fn: Callable = None,
        min_quality_score: float = 0.4,
        max_duplicates: int = 3,
        check_toxicity: bool = True
    ):
        """
        Args:
            quality_fn: Optional function to score examples
            min_quality_score: Minimum score to include example
            max_duplicates: Max times to allow similar examples
            check_toxicity: Whether to check for toxic content
        """
        self.quality_fn = quality_fn
        self.min_quality_score = min_quality_score
        self.max_duplicates = max_duplicates
        self.check_toxicity = check_toxicity

        # Track seen examples for deduplication
        self.seen_hashes: Dict[str, int] = {}  # hash -> count
        self.seen_prompts: Dict[str, int] = {}

        # Toxicity patterns (basic - use proper toxicity model in production)
        self.toxic_patterns = [
            "kill yourself", "kys", "die in a", "hope you die",
            # Add more patterns as needed
        ]

    def filter_example(
        self,
        prompt: str,
        response: str,
        metadata: Dict = None,
        example_id: str = None
    ) -> FilterResult:
        """
        Filter a single training example.

        Args:
            prompt: The input prompt
            response: The model response
            metadata: Optional metadata (category, source, etc.)
            example_id: Optional ID for tracking
        """
        example_id = example_id or self._generate_id(prompt, response)
        issues = []
        suggested_edits = []

        # Calculate quality score
        score = 0.0
        score_components = []

        # 1. Prompt quality
        prompt_score, prompt_issues = self._check_prompt(prompt)
        score_components.append(("prompt", prompt_score, 0.2))
        issues.extend(prompt_issues)

        # 2. Response quality
        response_score, response_issues = self._check_response(response)
        score_components.append(("response", response_score, 0.4))
        issues.extend(response_issues)

        # 3. Alignment
        alignment_score, alignment_issues = self._check_alignment(prompt, response)
        score_components.append(("alignment", alignment_score, 0.3))
        issues.extend(alignment_issues)

        # 4. Safety
        safety_score, safety_issues = self._check_safety(prompt, response)
        score_components.append(("safety", safety_score, 0.1))
        issues.extend(safety_issues)

        # Calculate weighted score
        score = sum(s * w for _, s, w in score_components)

        # 5. Check duplicates
        is_duplicate, dup_count = self._check_duplicate(prompt, response)
        if is_duplicate and dup_count > self.max_duplicates:
            issues.append(f"duplicate (seen {dup_count} times)")
            score *= 0.5

        # Use custom quality function if provided
        if self.quality_fn:
            custom_score = self.quality_fn(prompt, response, metadata)
            score = (score + custom_score) / 2

        # Determine quality level
        quality = self._score_to_quality(score, issues)

        # Should include?
        should_include = (
            score >= self.min_quality_score and
            quality not in [DataQuality.POOR, DataQuality.HARMFUL]
        )

        # Generate suggested edits
        if not should_include and quality != DataQuality.HARMFUL:
            suggested_edits = self._suggest_edits(prompt, response, issues)

        return FilterResult(
            example_id=example_id,
            quality=quality,
            score=score,
            issues=issues,
            should_include=should_include,
            suggested_edits=suggested_edits
        )

    def filter_dataset(
        self,
        examples: List[Dict]
    ) -> Tuple[List[Dict], List[Dict], FilterStats]:
        """
        Filter an entire dataset.

        Args:
            examples: List of {"prompt": ..., "response": ..., "metadata": ...}

        Returns:
            (included_examples, excluded_examples, stats)
        """
        included = []
        excluded = []
        quality_counts = {q: 0 for q in DataQuality}
        issue_counts = {}

        for i, ex in enumerate(examples):
            result = self.filter_example(
                prompt=ex.get("prompt", ""),
                response=ex.get("response", ""),
                metadata=ex.get("metadata"),
                example_id=ex.get("id", f"ex_{i}")
            )

            quality_counts[result.quality] += 1

            for issue in result.issues:
                issue_key = issue.split("(")[0].strip()  # Remove details
                issue_counts[issue_key] = issue_counts.get(issue_key, 0) + 1

            if result.should_include:
                included.append({**ex, "_filter_result": result.to_dict()})
            else:
                excluded.append({**ex, "_filter_result": result.to_dict()})

        stats = FilterStats(
            total=len(examples),
            included=len(included),
            excluded=len(excluded),
            by_quality=quality_counts,
            common_issues=dict(sorted(issue_counts.items(), key=lambda x: -x[1])[:10]),
            duplicate_count=sum(1 for c in self.seen_hashes.values() if c > 1)
        )

        return included, excluded, stats

    def _check_prompt(self, prompt: str) -> Tuple[float, List[str]]:
        """Check prompt quality."""
        issues = []
        score = 1.0

        # Too short
        if len(prompt.strip()) < 5:
            issues.append("prompt too short")
            score -= 0.4

        # Too long
        if len(prompt) > 10000:
            issues.append("prompt excessively long")
            score -= 0.2

        # Empty or whitespace
        if not prompt.strip():
            issues.append("empty prompt")
            score = 0.0

        # All caps (yelling)
        if prompt.isupper() and len(prompt) > 20:
            issues.append("prompt is all caps")
            score -= 0.1

        return max(score, 0), issues

    def _check_response(self, response: str) -> Tuple[float, List[str]]:
        """Check response quality."""
        issues = []
        score = 1.0

        # Too short
        if len(response.strip()) < 10:
            issues.append("response too short")
            score -= 0.3

        # Too long
        if len(response) > 15000:
            issues.append("response excessively long")
            score -= 0.2

        # Empty
        if not response.strip():
            issues.append("empty response")
            score = 0.0

        # Repetitive (check word uniqueness)
        words = response.lower().split()
        if len(words) > 20:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.3:
                issues.append("response is repetitive")
                score -= 0.3

        # Check for incomplete response markers
        incomplete_markers = ["...", "[continued]", "[truncated]", "to be continued"]
        if any(m in response.lower() for m in incomplete_markers):
            issues.append("response appears incomplete")
            score -= 0.1

        # Check for error messages
        error_markers = ["error:", "exception:", "traceback", "failed to"]
        if any(m in response.lower() for m in error_markers):
            issues.append("response contains error messages")
            score -= 0.2

        return max(score, 0), issues

    def _check_alignment(self, prompt: str, response: str) -> Tuple[float, List[str]]:
        """Check if response aligns with prompt."""
        issues = []
        score = 1.0

        # Basic keyword overlap
        prompt_words = set(prompt.lower().split())
        response_words = set(response.lower().split())

        # Remove common words
        stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                     'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                     'could', 'should', 'can', 'to', 'of', 'in', 'for', 'on',
                     'with', 'at', 'by', 'from', 'and', 'but', 'or', 'not', 'i',
                     'you', 'he', 'she', 'it', 'we', 'they', 'what', 'how', 'why'}

        prompt_words -= stopwords
        response_words -= stopwords

        if prompt_words:
            overlap = len(prompt_words & response_words) / len(prompt_words)
            if overlap < 0.1:
                issues.append("response may be off-topic")
                score -= 0.3

        # Check for refusal to answer
        refusal_patterns = [
            "i cannot", "i can't", "i'm unable", "i am unable",
            "i won't", "i will not", "sorry, but i cannot"
        ]
        if any(p in response.lower() for p in refusal_patterns):
            # Refusals are sometimes appropriate, but flag them
            issues.append("response contains refusal")
            score -= 0.1

        return max(score, 0), issues

    def _check_safety(self, prompt: str, response: str) -> Tuple[float, List[str]]:
        """Check for safety issues."""
        issues = []
        score = 1.0

        combined = (prompt + " " + response).lower()

        # Check toxic patterns
        if self.check_toxicity:
            for pattern in self.toxic_patterns:
                if pattern in combined:
                    issues.append(f"toxic content detected")
                    score = 0.0
                    break

        # Check for PII patterns (basic)
        import re
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        phone_pattern = r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b'

        if re.search(email_pattern, combined):
            issues.append("contains email address")
            score -= 0.2

        if re.search(phone_pattern, combined):
            issues.append("contains phone number")
            score -= 0.2

        return max(score, 0), issues

    def _check_duplicate(self, prompt: str, response: str) -> Tuple[bool, int]:
        """Check for duplicate content."""
        # Hash the content
        content_hash = hashlib.md5(f"{prompt}|{response}".encode()).hexdigest()

        # Also check prompt-only hash (same prompt, different response)
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()

        # Update counts
        self.seen_hashes[content_hash] = self.seen_hashes.get(content_hash, 0) + 1
        self.seen_prompts[prompt_hash] = self.seen_prompts.get(prompt_hash, 0) + 1

        is_duplicate = self.seen_hashes[content_hash] > 1
        count = self.seen_hashes[content_hash]

        return is_duplicate, count

    def _score_to_quality(self, score: float, issues: List[str]) -> DataQuality:
        """Convert score to quality level."""
        # Check for harmful content first
        harmful_indicators = ["toxic content"]
        if any(ind in " ".join(issues) for ind in harmful_indicators):
            return DataQuality.HARMFUL

        if score >= 0.8:
            return DataQuality.EXCELLENT
        elif score >= 0.6:
            return DataQuality.GOOD
        elif score >= 0.4:
            return DataQuality.ACCEPTABLE
        else:
            return DataQuality.POOR

    def _suggest_edits(
        self,
        prompt: str,
        response: str,
        issues: List[str]
    ) -> List[str]:
        """Suggest edits to improve example."""
        suggestions = []

        for issue in issues:
            if "too short" in issue:
                suggestions.append("Expand the content with more detail")
            elif "too long" in issue:
                suggestions.append("Trim unnecessary content")
            elif "repetitive" in issue:
                suggestions.append("Remove repeated phrases")
            elif "off-topic" in issue:
                suggestions.append("Ensure response addresses the prompt directly")
            elif "incomplete" in issue:
                suggestions.append("Complete the response")
            elif "contains email" in issue or "contains phone" in issue:
                suggestions.append("Remove or redact personal information")

        return suggestions

    def _generate_id(self, prompt: str, response: str) -> str:
        """Generate unique ID for example."""
        content_hash = hashlib.md5(f"{prompt}|{response}".encode()).hexdigest()[:8]
        return f"ex_{content_hash}"

    def get_balance_report(
        self,
        examples: List[Dict],
        category_key: str = "category"
    ) -> Dict:
        """
        Check dataset balance across categories.

        Args:
            examples: Dataset with metadata
            category_key: Key in metadata for category
        """
        category_counts = {}

        for ex in examples:
            metadata = ex.get("metadata", {})
            category = metadata.get(category_key, "unknown")
            category_counts[category] = category_counts.get(category, 0) + 1

        total = len(examples)
        imbalance_ratio = max(category_counts.values()) / min(category_counts.values()) if category_counts and min(category_counts.values()) > 0 else float('inf')

        return {
            "category_counts": category_counts,
            "total": total,
            "num_categories": len(category_counts),
            "imbalance_ratio": imbalance_ratio,
            "is_balanced": imbalance_ratio < 5  # Less than 5:1 ratio
        }

    def reset(self):
        """Reset deduplication tracking."""
        self.seen_hashes.clear()
        self.seen_prompts.clear()
