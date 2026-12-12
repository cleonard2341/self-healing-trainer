"""
Model - Simple text classifier for testing meta-trainer

A small neural network that classifies text prompts into categories.
Intentionally simple so training is fast and we can observe overfitting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextClassifier(nn.Module):
    """
    Simple text classifier using embeddings + feedforward layers.

    Architecture:
        Input tokens -> Embedding -> Mean pooling -> FC layers -> Output classes

    This is intentionally small and prone to overfitting on small datasets,
    which makes it perfect for testing the meta-trainer's detection capabilities.
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_classes)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input token IDs, shape (batch_size, seq_length)

        Returns:
            Logits, shape (batch_size, num_classes)
        """
        # Embed tokens: (batch, seq_len) -> (batch, seq_len, embed_dim)
        embedded = self.embedding(x)

        # Mean pooling over sequence: (batch, seq_len, embed_dim) -> (batch, embed_dim)
        # Mask padding tokens (id=0)
        mask = (x != 0).unsqueeze(-1).float()
        embedded = embedded * mask
        pooled = embedded.sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        # Feed forward
        h = self.dropout(F.relu(self.fc1(pooled)))
        h = self.layer_norm(h)
        h = self.dropout(F.relu(self.fc2(h)))
        logits = self.fc3(h)

        return logits

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predicted class indices."""
        logits = self.forward(x)
        return logits.argmax(dim=-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities."""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)


class OverfittingTextClassifier(nn.Module):
    """
    A model that's MORE prone to overfitting.

    Larger capacity, no dropout, no regularization.
    Use this to demonstrate the meta-trainer catching overfitting.
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        # More layers, more capacity = more overfitting
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, num_classes)

        # No dropout = will overfit faster

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)

        mask = (x != 0).unsqueeze(-1).float()
        embedded = embedded * mask
        pooled = embedded.sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        h = F.relu(self.fc1(pooled))
        h = F.relu(self.fc2(h))
        h = F.relu(self.fc3(h))
        logits = self.fc4(h)

        return logits


def get_model(
    vocab_size: int,
    num_classes: int,
    overfit_prone: bool = False
) -> nn.Module:
    """
    Factory function to create a model.

    Args:
        vocab_size: Size of vocabulary
        num_classes: Number of output classes
        overfit_prone: If True, use the model that overfits more easily

    Returns:
        A PyTorch model
    """
    if overfit_prone:
        return OverfittingTextClassifier(vocab_size, num_classes)
    else:
        return TextClassifier(vocab_size, num_classes)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    print("Testing TextClassifier...")

    vocab_size = 1000
    num_classes = 10
    batch_size = 4
    seq_length = 32

    # Create models
    model = TextClassifier(vocab_size, num_classes)
    overfit_model = OverfittingTextClassifier(vocab_size, num_classes)

    print(f"\nTextClassifier:")
    print(f"  Parameters: {count_parameters(model):,}")

    print(f"\nOverfittingTextClassifier:")
    print(f"  Parameters: {count_parameters(overfit_model):,}")

    # Test forward pass
    x = torch.randint(0, vocab_size, (batch_size, seq_length))

    logits = model(x)
    print(f"\nForward pass:")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {logits.shape}")

    preds = model.predict(x)
    print(f"  Predictions: {preds.tolist()}")

    probs = model.predict_proba(x)
    print(f"  Probabilities shape: {probs.shape}")

    print("\nModels ready!")
