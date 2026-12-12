"""
Batch Loader - Load training batches one at a time

Supports:
- Loading individual batch files
- Loading by domain/category
- Loading by difficulty level
- Iterating through batches one-by-one
- Normalizing different data formats
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Iterator, Tuple, Set
from pathlib import Path
from enum import Enum
import json


@dataclass
class TrainingExample:
    """A normalized training example."""

    prompt: str
    response: str
    category: str
    difficulty: str

    # Optional metadata
    source_file: Optional[str] = None
    original_format: Optional[str] = None  # "messages" or "prompt_response"

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "prompt": self.prompt,
            "response": self.response,
            "category": self.category,
            "difficulty": self.difficulty
        }

    def to_messages(self) -> List[Dict]:
        """Convert to OpenAI messages format."""
        return [
            {"role": "user", "content": self.prompt},
            {"role": "assistant", "content": self.response}
        ]


@dataclass
class BatchInfo:
    """Information about a batch file."""

    filename: str
    filepath: str
    num_examples: int
    categories: Set[str]
    difficulties: Set[str]
    format_type: str  # "messages" or "prompt_response" or "mixed"


class BatchLoader:
    """
    Load training batches one at a time or by domain.

    Usage:
        loader = BatchLoader("/path/to/data")

        # Iterate through batches one by one
        for batch_name, examples in loader.iter_batches():
            print(f"Training on {batch_name} ({len(examples)} examples)")
            # train on examples...

        # Load specific domain
        coding_examples = loader.load_by_domain("coding")

        # Load specific difficulty
        easy_examples = loader.load_by_difficulty("beginner")

        # Get curriculum-ordered data
        ordered = loader.get_curriculum_order("easy_to_hard")
    """

    # Difficulty ordering for curriculum learning
    DIFFICULTY_ORDER = {
        # Common variations
        "trivial": 0,
        "easy": 1,
        "beginner": 1,
        "medium": 2,
        "intermediate": 2,
        "hard": 3,
        "advanced": 3,
        "expert": 4,
    }

    def __init__(self, data_dir: str):
        """
        Initialize the batch loader.

        Args:
            data_dir: Path to directory containing JSONL files
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        self._batch_info_cache: Dict[str, BatchInfo] = {}
        self._discover_batches()

    def _discover_batches(self) -> None:
        """Find all JSONL files in the data directory."""
        self._batch_files = sorted(self.data_dir.glob("*.jsonl"))

        if not self._batch_files:
            raise FileNotFoundError(f"No .jsonl files found in {self.data_dir}")

    @property
    def batch_files(self) -> List[str]:
        """Get list of batch filenames."""
        return [f.name for f in self._batch_files]

    @property
    def num_batches(self) -> int:
        """Get number of batch files."""
        return len(self._batch_files)

    def _normalize_example(self, raw: Dict, source_file: str) -> TrainingExample:
        """
        Normalize a raw example to TrainingExample format.

        Handles both formats:
        - {"messages": [...], "category": ..., "difficulty": ...}
        - {"prompt": ..., "response": ..., "category": ..., "difficulty": ...}
        """
        category = raw.get("category", "unknown")
        difficulty = raw.get("difficulty", "unknown")

        # Check format
        if "messages" in raw:
            # OpenAI messages format
            messages = raw["messages"]
            prompt = ""
            response = ""

            for msg in messages:
                if msg.get("role") == "user":
                    prompt = msg.get("content", "")
                elif msg.get("role") == "assistant":
                    response = msg.get("content", "")

            original_format = "messages"
        else:
            # Prompt/response format
            prompt = raw.get("prompt", "")
            response = raw.get("response", "")
            original_format = "prompt_response"

        return TrainingExample(
            prompt=prompt,
            response=response,
            category=category,
            difficulty=difficulty,
            source_file=source_file,
            original_format=original_format
        )

    def _load_raw_batch(self, filepath: Path) -> List[Dict]:
        """Load raw JSON objects from a JSONL file."""
        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"Warning: Skipping invalid JSON at {filepath.name}:{line_num}: {e}")
        return data

    def load_batch(self, filename: str) -> List[TrainingExample]:
        """
        Load a single batch file.

        Args:
            filename: Name of the batch file (e.g., "batch_coding.jsonl")

        Returns:
            List of normalized TrainingExample objects
        """
        filepath = self.data_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Batch file not found: {filepath}")

        raw_data = self._load_raw_batch(filepath)
        return [self._normalize_example(raw, filename) for raw in raw_data]

    def load_all(self) -> List[TrainingExample]:
        """Load all examples from all batch files."""
        all_examples = []
        for batch_file in self._batch_files:
            examples = self.load_batch(batch_file.name)
            all_examples.extend(examples)
        return all_examples

    def load_by_domain(self, domain: str) -> List[TrainingExample]:
        """
        Load all examples from a specific domain/category.

        Args:
            domain: Category name (e.g., "coding", "ai", "reasoning")

        Returns:
            List of examples matching the domain
        """
        all_examples = self.load_all()
        return [ex for ex in all_examples if ex.category.lower() == domain.lower()]

    def load_by_difficulty(self, difficulty: str) -> List[TrainingExample]:
        """
        Load all examples of a specific difficulty level.

        Args:
            difficulty: Difficulty level (e.g., "beginner", "intermediate", "advanced")

        Returns:
            List of examples matching the difficulty
        """
        all_examples = self.load_all()
        return [ex for ex in all_examples if ex.difficulty.lower() == difficulty.lower()]

    def iter_batches(self) -> Iterator[Tuple[str, List[TrainingExample]]]:
        """
        Iterate through batches one at a time.

        Yields:
            Tuples of (batch_name, examples)

        Example:
            for batch_name, examples in loader.iter_batches():
                result = orchestrator.train_batch(examples)
                if result.quality_dropped:
                    orchestrator.rollback()
        """
        for batch_file in self._batch_files:
            batch_name = batch_file.name
            examples = self.load_batch(batch_name)
            yield batch_name, examples

    def get_batch_info(self, filename: str) -> BatchInfo:
        """Get information about a batch file without loading all data."""
        if filename in self._batch_info_cache:
            return self._batch_info_cache[filename]

        filepath = self.data_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Batch file not found: {filepath}")

        raw_data = self._load_raw_batch(filepath)

        categories = set()
        difficulties = set()
        formats = set()

        for raw in raw_data:
            categories.add(raw.get("category", "unknown"))
            difficulties.add(raw.get("difficulty", "unknown"))
            formats.add("messages" if "messages" in raw else "prompt_response")

        format_type = "mixed" if len(formats) > 1 else formats.pop() if formats else "unknown"

        info = BatchInfo(
            filename=filename,
            filepath=str(filepath),
            num_examples=len(raw_data),
            categories=categories,
            difficulties=difficulties,
            format_type=format_type
        )

        self._batch_info_cache[filename] = info
        return info

    def get_all_batch_info(self) -> List[BatchInfo]:
        """Get information about all batch files."""
        return [self.get_batch_info(f.name) for f in self._batch_files]

    def get_curriculum_order(self, strategy: str = "easy_to_hard") -> List[TrainingExample]:
        """
        Get all data ordered by difficulty for curriculum learning.

        Args:
            strategy: One of "easy_to_hard", "hard_to_easy", "random"

        Returns:
            List of examples ordered according to strategy
        """
        all_examples = self.load_all()

        if strategy == "random":
            import random
            random.shuffle(all_examples)
            return all_examples

        def get_difficulty_score(ex: TrainingExample) -> int:
            return self.DIFFICULTY_ORDER.get(ex.difficulty.lower(), 2)

        reverse = (strategy == "hard_to_easy")
        return sorted(all_examples, key=get_difficulty_score, reverse=reverse)

    def summary(self) -> str:
        """Get a summary of all available batches."""
        lines = [f"BatchLoader: {self.data_dir}", f"Batches: {self.num_batches}", ""]

        total_examples = 0
        for batch_file in self._batch_files:
            info = self.get_batch_info(batch_file.name)
            total_examples += info.num_examples
            lines.append(
                f"  {info.filename}: {info.num_examples} examples, "
                f"categories={info.categories}, difficulties={info.difficulties}"
            )

        lines.append(f"\nTotal: {total_examples} examples")
        return "\n".join(lines)
