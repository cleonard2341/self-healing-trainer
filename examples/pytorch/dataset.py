"""
Dataset - Load training data for PyTorch

Loads the packaged sample JSONL batches (or a directory you pass in)
and prepares them for training a text classifier (predict category from prompt).
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader


class TextClassificationDataset(Dataset):
    """
    Dataset for text classification.

    Task: Given a prompt, predict its category (coding, ai, agi, etc.)
    """

    def __init__(
        self,
        examples: List[Dict],
        vocab: Optional[Dict[str, int]] = None,
        label_map: Optional[Dict[str, int]] = None,
        max_length: int = 128,
        build_vocab: bool = True
    ):
        self.examples = examples
        self.max_length = max_length

        # Build or use existing vocab
        if build_vocab and vocab is None:
            self.vocab = self._build_vocab(examples)
        else:
            self.vocab = vocab or {"<PAD>": 0, "<UNK>": 1}

        # Build or use existing label map
        if build_vocab and label_map is None:
            self.label_map = self._build_label_map(examples)
        else:
            self.label_map = label_map or {}

        self.inverse_label_map = {v: k for k, v in self.label_map.items()}

    def _build_vocab(self, examples: List[Dict], min_freq: int = 1) -> Dict[str, int]:
        """Build vocabulary from examples."""
        word_counts = Counter()

        for ex in examples:
            prompt = ex.get("prompt", "")
            words = prompt.lower().split()
            word_counts.update(words)

        vocab = {"<PAD>": 0, "<UNK>": 1}
        for word, count in word_counts.items():
            if count >= min_freq:
                vocab[word] = len(vocab)

        return vocab

    def _build_label_map(self, examples: List[Dict]) -> Dict[str, int]:
        """Build label mapping from examples."""
        categories = set()
        for ex in examples:
            cat = ex.get("category", "unknown")
            categories.add(cat)

        return {cat: i for i, cat in enumerate(sorted(categories))}

    def _tokenize(self, text: str) -> List[int]:
        """Convert text to token IDs."""
        words = text.lower().split()
        tokens = [self.vocab.get(w, self.vocab["<UNK>"]) for w in words]

        # Pad or truncate
        if len(tokens) < self.max_length:
            tokens = tokens + [self.vocab["<PAD>"]] * (self.max_length - len(tokens))
        else:
            tokens = tokens[:self.max_length]

        return tokens

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ex = self.examples[idx]

        prompt = ex.get("prompt", "")
        category = ex.get("category", "unknown")

        tokens = self._tokenize(prompt)
        label = self.label_map.get(category, 0)

        return (
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )

    @property
    def num_classes(self) -> int:
        return len(self.label_map)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)


def default_data_dir() -> str:
    """Return the packaged sample JSONL directory."""
    from self_healing_trainer.data import sample_data_dir
    return str(sample_data_dir())


def load_data(
    data_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42
) -> Tuple[List[Dict], List[Dict]]:
    """
    Load all JSONL files and split into train/val.

    Returns:
        (train_examples, val_examples)
    """
    data_path = Path(data_dir)
    all_examples = []

    for jsonl_file in data_path.glob("*.jsonl"):
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        ex = json.loads(line)
                        ex["source_file"] = jsonl_file.name
                        all_examples.append(ex)
                    except json.JSONDecodeError:
                        pass

    # Shuffle and split
    random.seed(seed)
    random.shuffle(all_examples)

    split_idx = int(len(all_examples) * train_ratio)
    train_examples = all_examples[:split_idx]
    val_examples = all_examples[split_idx:]

    return train_examples, val_examples


def create_dataloaders(
    data_dir: str,
    batch_size: int = 16,
    train_ratio: float = 0.8,
    max_length: int = 128,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, TextClassificationDataset]:
    """
    Create train and validation dataloaders.

    Returns:
        (train_loader, val_loader, train_dataset)
    """
    train_examples, val_examples = load_data(data_dir, train_ratio, seed)

    # Create train dataset (builds vocab and label map)
    train_dataset = TextClassificationDataset(
        train_examples,
        max_length=max_length,
        build_vocab=True
    )

    # Create val dataset (uses train vocab and label map)
    val_dataset = TextClassificationDataset(
        val_examples,
        vocab=train_dataset.vocab,
        label_map=train_dataset.label_map,
        max_length=max_length,
        build_vocab=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, train_dataset


def get_data_stats(data_dir: str) -> Dict:
    """Get statistics about the data."""
    train_examples, val_examples = load_data(data_dir)

    all_examples = train_examples + val_examples

    categories = Counter(ex.get("category", "unknown") for ex in all_examples)
    difficulties = Counter(ex.get("difficulty", "unknown") for ex in all_examples)
    sources = Counter(ex.get("source_file", "unknown") for ex in all_examples)

    return {
        "total_examples": len(all_examples),
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "categories": dict(categories),
        "difficulties": dict(difficulties),
        "sources": dict(sources)
    }


if __name__ == "__main__":
    # Test the dataset
    data_dir = default_data_dir()

    print("Loading data...")
    stats = get_data_stats(data_dir)

    print(f"\nData Statistics:")
    print(f"  Total examples: {stats['total_examples']}")
    print(f"  Train: {stats['train_examples']}")
    print(f"  Val: {stats['val_examples']}")
    print(f"\nCategories:")
    for cat, count in sorted(stats['categories'].items()):
        print(f"    {cat}: {count}")
    print(f"\nDifficulties:")
    for diff, count in sorted(stats['difficulties'].items()):
        print(f"    {diff}: {count}")

    print("\nCreating dataloaders...")
    train_loader, val_loader, train_dataset = create_dataloaders(data_dir, batch_size=8)

    print(f"\nDataset info:")
    print(f"  Vocab size: {train_dataset.vocab_size}")
    print(f"  Num classes: {train_dataset.num_classes}")
    print(f"  Labels: {train_dataset.label_map}")

    print(f"\nSample batch:")
    for batch_x, batch_y in train_loader:
        print(f"  Input shape: {batch_x.shape}")
        print(f"  Label shape: {batch_y.shape}")
        print(f"  Labels: {batch_y.tolist()}")
        break

    print("\nDataset ready!")
