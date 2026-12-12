#!/usr/bin/env python3
"""
Self-Healing Training Runner

Example usage and demonstration of the self-healing trainer framework.

Usage:
    python run_training.py --help
    python run_training.py --demo
    python run_training.py --data training_data.jsonl
"""

import argparse
import json
import sys
from pathlib import Path


def load_training_data(path: str):
    """Load training data from JSONL file."""
    data = []
    with open(path) as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def demo_training():
    """Run a demonstration of the self-healing trainer."""
    print("=" * 60)
    print("SELF-HEALING TRAINER DEMO")
    print("=" * 60)

    # Import components
    from self_healing_trainer import (
        Orchestrator, TrainingConfig, CurriculumStrategy,
        DataFilter, Curriculum, BenchmarkSuite,
        Scorer, RegressionDetector
    )

    # Create dummy training data
    print("\n1. Creating demo training data...")
    demo_data = [
        {"prompt": "What is 2+2?", "response": "2+2 equals 4."},
        {"prompt": "Say hello", "response": "Hello! How can I help you today?"},
        {"prompt": "What is Python?", "response": "Python is a programming language."},
        {"prompt": "Tell me a joke", "response": "Why did the scarecrow win an award? Because he was outstanding in his field!"},
        {"prompt": "What color is the sky?", "response": "The sky is typically blue during the day."},
    ] * 20  # Repeat for more data

    print(f"   Created {len(demo_data)} training examples")

    # Demo data filtering
    print("\n2. Filtering training data...")
    data_filter = DataFilter(min_quality_score=0.4)
    included, excluded, stats = data_filter.filter_dataset(demo_data)
    print(f"   Included: {stats.included}")
    print(f"   Excluded: {stats.excluded}")
    print(f"   Inclusion rate: {stats.inclusion_rate:.1%}")

    # Demo curriculum
    print("\n3. Applying curriculum learning...")
    curriculum = Curriculum(strategy=CurriculumStrategy.EASY_TO_HARD)
    ordered = curriculum.order_dataset(included)
    curriculum_stats = curriculum.get_statistics(included)
    print(f"   Strategy: {curriculum_stats['strategy']}")
    print(f"   Mean difficulty: {curriculum_stats['mean_difficulty']:.2f}")

    # Demo scoring
    print("\n4. Scoring sample outputs...")
    scorer = Scorer()
    sample_scores = []
    for ex in demo_data[:5]:
        score = scorer.score(ex["prompt"], ex["response"])
        sample_scores.append(score)
        print(f"   '{ex['prompt'][:30]}...' -> Score: {score.overall:.2f}")

    # Demo benchmark suite
    print("\n5. Running benchmarks...")

    def mock_generate(prompt):
        """Mock generate function for demo."""
        return "This is a mock response for testing purposes."

    benchmark_suite = BenchmarkSuite(generate_fn=mock_generate)
    benchmark_result = benchmark_suite.run(
        benchmark_names=["instruction_following", "coherence"],
        run_id="demo_run"
    )
    print(f"   Overall score: {benchmark_result.overall_score:.2%}")
    for name, result in benchmark_result.benchmark_results.items():
        print(f"   - {name}: {result.score:.2%}")

    # Demo regression detection
    print("\n6. Checking for regression...")
    regression_detector = RegressionDetector()

    before_scores = {"task_a": 0.8, "task_b": 0.7, "task_c": 0.9}
    after_scores = {"task_a": 0.75, "task_b": 0.72, "task_c": 0.85}

    regression_report = regression_detector.detect(before_scores, after_scores)
    print(f"   Has regression: {regression_report.overall_regression}")
    print(f"   Severity: {regression_report.severity.value}")
    print(f"   Summary: {regression_report.summary}")

    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)
    print("\nTo run actual training, provide your own:")
    print("  - train_fn: Function to train on batches")
    print("  - eval_fn: Function to evaluate model")
    print("  - generate_fn: Function to generate outputs")
    print("\nExample:")
    print("  orchestrator = Orchestrator(train_fn, eval_fn, generate_fn)")
    print("  result = orchestrator.train(training_data)")


def main():
    parser = argparse.ArgumentParser(
        description="Self-Healing Training Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_training.py --demo
  python run_training.py --data my_data.jsonl --batch-size 16
  python run_training.py --data data.jsonl --max-steps 500 --checkpoint-dir ./ckpts
        """
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo mode"
    )
    parser.add_argument(
        "--data",
        type=str,
        help="Path to training data (JSONL)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size (default: 32)"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Maximum training steps (default: 1000)"
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./checkpoints",
        help="Checkpoint directory (default: ./checkpoints)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./training_output",
        help="Output directory (default: ./training_output)"
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=50,
        help="Evaluate every N steps (default: 50)"
    )
    parser.add_argument(
        "--curriculum",
        type=str,
        choices=["random", "easy_to_hard", "hard_to_easy", "mixed"],
        default="easy_to_hard",
        help="Curriculum strategy (default: easy_to_hard)"
    )

    args = parser.parse_args()

    if args.demo:
        demo_training()
        return

    if not args.data:
        print("Error: --data is required (or use --demo for demonstration)")
        parser.print_help()
        sys.exit(1)

    # Load data
    print(f"Loading training data from {args.data}...")
    try:
        training_data = load_training_data(args.data)
        print(f"Loaded {len(training_data)} examples")
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)

    # Setup training (user would provide their own functions)
    print("\nNote: To run actual training, implement your own train_fn and eval_fn")
    print("See the demo for an example of how components work together.")
    print("\nTo use with your model:")
    print("""
    from self_healing_trainer import Orchestrator, TrainingConfig

    def my_train_fn(batch):
        # Train your model on batch
        # Return loss
        return loss

    def my_eval_fn():
        # Evaluate your model
        # Return {"val_loss": ..., "quality": ...}
        return {"val_loss": loss, "quality": score}

    orchestrator = Orchestrator(my_train_fn, my_eval_fn)
    result = orchestrator.train(training_data)
    """)


if __name__ == "__main__":
    main()
