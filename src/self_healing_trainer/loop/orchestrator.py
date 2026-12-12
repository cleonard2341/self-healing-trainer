"""
Orchestrator - Ties everything together

The main training loop that coordinates:
- Data filtering and curriculum
- Incremental training
- Evaluation and benchmarks
- Checkpointing and rollback
- Early stopping
- Self-correction
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any
from datetime import datetime
from pathlib import Path
import json

# Import all components
from ..critic import Scorer, Comparator, Diagnoser
from ..trainer import DataFilter, Curriculum, CurriculumStrategy, EarlyStopMonitor, StoppingCriteria
from ..checkpoint import CheckpointManager, RollbackController
from ..eval import BenchmarkSuite, RegressionDetector, DriftDetector
from ..self_correct import ConfidenceGate

from .incremental import IncrementalTrainer, StepResult
from .adaptive import AdaptiveLR, LRStrategy


@dataclass
class TrainingConfig:
    """Configuration for training run."""

    # Data
    batch_size: int = 32
    shuffle: bool = True
    curriculum_strategy: CurriculumStrategy = CurriculumStrategy.EASY_TO_HARD

    # Learning rate
    initial_lr: float = 1e-4
    lr_strategy: LRStrategy = LRStrategy.REDUCE_ON_PLATEAU

    # Stopping
    max_steps: int = 10000
    patience: int = 5
    min_quality: float = 0.3

    # Checkpointing
    checkpoint_every: int = 100
    max_checkpoints: int = 5

    # Evaluation
    eval_every: int = 50
    run_benchmarks_every: int = 500

    # Rollback
    enable_rollback: bool = True
    quality_threshold: float = 0.1

    # Self-correction
    enable_self_correction: bool = False

    def to_dict(self) -> Dict:
        return {
            "batch_size": self.batch_size,
            "shuffle": self.shuffle,
            "curriculum_strategy": self.curriculum_strategy.value,
            "initial_lr": self.initial_lr,
            "lr_strategy": self.lr_strategy.value,
            "max_steps": self.max_steps,
            "patience": self.patience,
            "min_quality": self.min_quality,
            "checkpoint_every": self.checkpoint_every,
            "eval_every": self.eval_every,
            "run_benchmarks_every": self.run_benchmarks_every,
            "enable_rollback": self.enable_rollback
        }


@dataclass
class TrainingResult:
    """Result of a training run."""

    run_id: str
    config: TrainingConfig
    started_at: str
    ended_at: str
    duration_seconds: float

    # Final metrics
    final_loss: Optional[float]
    final_quality: Optional[float]
    best_loss: Optional[float]
    best_quality: Optional[float]

    # Steps
    total_steps: int
    completed_steps: int
    rollback_count: int

    # Status
    success: bool
    stop_reason: str
    recommendations: List[str]

    # History
    step_history: List[Dict] = field(default_factory=list)
    benchmark_history: List[Dict] = field(default_factory=list)
    checkpoint_history: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "run_id": self.run_id,
            "config": self.config.to_dict(),
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_seconds": self.duration_seconds,
            "final_loss": self.final_loss,
            "final_quality": self.final_quality,
            "best_loss": self.best_loss,
            "best_quality": self.best_quality,
            "total_steps": self.total_steps,
            "completed_steps": self.completed_steps,
            "rollback_count": self.rollback_count,
            "success": self.success,
            "stop_reason": self.stop_reason,
            "recommendations": self.recommendations
        }

    def save(self, path: str):
        """Save result to file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


class Orchestrator:
    """
    Main orchestrator that coordinates all training components.

    This is the primary interface for running self-healing training.
    """

    def __init__(
        self,
        train_fn: Callable[[List[Dict]], float],
        eval_fn: Callable[[], Dict],
        generate_fn: Callable[[str], str] = None,
        checkpoint_dir: str = "./checkpoints",
        output_dir: str = "./training_output"
    ):
        """
        Args:
            train_fn: Function to train on a batch, returns loss
            eval_fn: Function to evaluate model, returns {"val_loss": ..., "quality": ...}
            generate_fn: Function to generate outputs (for benchmarks)
            checkpoint_dir: Directory for checkpoints
            output_dir: Directory for training outputs
        """
        self.train_fn = train_fn
        self.eval_fn = eval_fn
        self.generate_fn = generate_fn
        self.checkpoint_dir = Path(checkpoint_dir)
        self.output_dir = Path(output_dir)

        # Create directories
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components (will be configured per run)
        self.data_filter = None
        self.curriculum = None
        self.trainer = None
        self.lr_scheduler = None
        self.stop_monitor = None
        self.checkpoint_manager = None
        self.rollback_controller = None
        self.benchmark_suite = None
        self.regression_detector = None
        self.drift_detector = None
        self.confidence_gate = None
        self.scorer = None
        self.diagnoser = None

        # Run state
        self.current_run_id: Optional[str] = None
        self.run_history: List[TrainingResult] = []

    def train(
        self,
        training_data: List[Dict],
        validation_data: List[Dict] = None,
        config: TrainingConfig = None,
        run_id: str = None
    ) -> TrainingResult:
        """
        Run a complete training session.

        Args:
            training_data: List of {"prompt": ..., "response": ...}
            validation_data: Optional validation data
            config: Training configuration
            run_id: Optional run ID

        Returns:
            TrainingResult
        """
        config = config or TrainingConfig()
        run_id = run_id or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.current_run_id = run_id

        started_at = datetime.now()

        # Initialize all components
        self._initialize_components(config)

        # Filter and prepare data
        print(f"[{run_id}] Filtering training data...")
        filtered_data, excluded_data, filter_stats = self.data_filter.filter_dataset(training_data)
        print(f"[{run_id}] Kept {filter_stats.included}/{filter_stats.total} examples")

        # Apply curriculum ordering
        print(f"[{run_id}] Applying curriculum ({config.curriculum_strategy.value})...")
        ordered_data = self.curriculum.order_dataset(filtered_data)

        # Run initial benchmarks
        print(f"[{run_id}] Running initial benchmarks...")
        initial_benchmarks = None
        if self.benchmark_suite and self.generate_fn:
            initial_benchmarks = self.benchmark_suite.run(run_id=f"{run_id}_initial")

        # Training loop
        print(f"[{run_id}] Starting training...")
        step_history = []
        benchmark_history = []
        checkpoint_history = []
        rollback_count = 0

        best_loss = float('inf')
        best_quality = 0
        final_loss = None
        final_quality = None

        for step_result in self.trainer.train_incremental(ordered_data, max_steps=config.max_steps):
            step_history.append(step_result.to_dict())

            # Update LR scheduler
            if step_result.step.train_loss is not None:
                lr_decision = self.lr_scheduler.step(loss=step_result.step.train_loss)
                if lr_decision.should_adjust:
                    print(f"[{run_id}] LR adjusted: {lr_decision.old_lr:.2e} -> {lr_decision.new_lr:.2e}")

            # Update stop monitor
            stop_decision = self.stop_monitor.step(
                train_loss=step_result.step.train_loss,
                val_loss=step_result.step.val_loss,
                quality_score=step_result.step.quality_score
            )

            # Track best metrics
            if step_result.step.val_loss is not None:
                final_loss = step_result.step.val_loss
                if step_result.step.val_loss < best_loss:
                    best_loss = step_result.step.val_loss

            if step_result.step.quality_score is not None:
                final_quality = step_result.step.quality_score
                if step_result.step.quality_score > best_quality:
                    best_quality = step_result.step.quality_score

            # Checkpoint
            if step_result.step.step_id % config.checkpoint_every == 0:
                ckpt = self.checkpoint_manager.save(
                    model_state={"step": step_result.step.step_id},  # Placeholder
                    step=step_result.step.step_id,
                    train_loss=step_result.step.train_loss,
                    val_loss=step_result.step.val_loss,
                    quality_score=step_result.step.quality_score
                )
                checkpoint_history.append(ckpt.to_dict())
                print(f"[{run_id}] Saved checkpoint at step {step_result.step.step_id}")

            # Check for rollback
            if config.enable_rollback:
                rollback_decision = self.rollback_controller.check_rollback(
                    current_step=step_result.step.step_id,
                    current_quality=step_result.step.quality_score,
                    current_loss=step_result.step.val_loss
                )

                if rollback_decision.should_rollback:
                    print(f"[{run_id}] Rolling back: {rollback_decision.explanation}")
                    # In real implementation, would load checkpoint
                    rollback_count += 1

            # Run benchmarks periodically
            if step_result.step.step_id % config.run_benchmarks_every == 0:
                if self.benchmark_suite and self.generate_fn:
                    bench_result = self.benchmark_suite.run(run_id=f"{run_id}_step{step_result.step.step_id}")
                    benchmark_history.append(bench_result.to_dict())
                    print(f"[{run_id}] Benchmark score: {bench_result.overall_score:.2%}")

            # Check stopping
            if stop_decision.should_stop:
                print(f"[{run_id}] Stopping: {stop_decision.reason.value}")
                break

            if not step_result.should_continue:
                print(f"[{run_id}] Step indicated stop: {step_result.message}")
                break

        # Final benchmarks
        final_benchmarks = None
        if self.benchmark_suite and self.generate_fn:
            print(f"[{run_id}] Running final benchmarks...")
            final_benchmarks = self.benchmark_suite.run(run_id=f"{run_id}_final")
            benchmark_history.append(final_benchmarks.to_dict())

        # Check for regression
        if initial_benchmarks and final_benchmarks:
            regression_report = self.regression_detector.detect_from_benchmarks(
                initial_benchmarks.to_dict(),
                final_benchmarks.to_dict()
            )
            if regression_report.overall_regression:
                print(f"[{run_id}] Warning: Regression detected - {regression_report.summary}")

        ended_at = datetime.now()
        duration = (ended_at - started_at).total_seconds()

        # Create result
        result = TrainingResult(
            run_id=run_id,
            config=config,
            started_at=started_at.isoformat(),
            ended_at=ended_at.isoformat(),
            duration_seconds=duration,
            final_loss=final_loss,
            final_quality=final_quality,
            best_loss=best_loss if best_loss != float('inf') else None,
            best_quality=best_quality,
            total_steps=config.max_steps,
            completed_steps=len(step_history),
            rollback_count=rollback_count,
            success=stop_decision.reason.value in ["converged", "max_steps"],
            stop_reason=stop_decision.reason.value,
            recommendations=stop_decision.recommendation.split("\n"),
            step_history=step_history,
            benchmark_history=benchmark_history,
            checkpoint_history=checkpoint_history
        )

        # Save result
        result_path = self.output_dir / f"{run_id}_result.json"
        result.save(str(result_path))
        print(f"[{run_id}] Results saved to {result_path}")

        self.run_history.append(result)
        return result

    def _initialize_components(self, config: TrainingConfig):
        """Initialize all training components."""

        # Data filtering
        self.data_filter = DataFilter(
            min_quality_score=0.4,
            check_toxicity=True
        )

        # Curriculum
        self.curriculum = Curriculum(
            strategy=config.curriculum_strategy
        )

        # Incremental trainer
        self.trainer = IncrementalTrainer(
            train_fn=self.train_fn,
            eval_fn=self.eval_fn,
            batch_size=config.batch_size,
            eval_every=config.eval_every,
            max_loss_increase=config.quality_threshold,
            min_quality=config.min_quality
        )

        # LR scheduler
        self.lr_scheduler = AdaptiveLR(
            initial_lr=config.initial_lr,
            strategy=config.lr_strategy,
            patience=config.patience
        )

        # Early stopping
        self.stop_monitor = EarlyStopMonitor(
            criteria=StoppingCriteria(
                patience=config.patience,
                max_steps=config.max_steps,
                min_quality=config.min_quality
            )
        )

        # Checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=str(self.checkpoint_dir / self.current_run_id),
            max_checkpoints=config.max_checkpoints
        )

        # Rollback controller
        self.rollback_controller = RollbackController(
            checkpoint_manager=self.checkpoint_manager,
            quality_threshold=config.quality_threshold
        )

        # Benchmark suite
        if self.generate_fn:
            self.benchmark_suite = BenchmarkSuite(
                generate_fn=self.generate_fn
            )

        # Regression detector
        self.regression_detector = RegressionDetector()

        # Drift detector
        self.drift_detector = DriftDetector()

        # Scorer and diagnoser
        self.scorer = Scorer()
        self.diagnoser = Diagnoser()

        # Confidence gate (if self-correction enabled)
        if config.enable_self_correction:
            self.confidence_gate = ConfidenceGate()

    def get_run_history(self) -> List[Dict]:
        """Get history of all training runs."""
        return [r.to_dict() for r in self.run_history]

    def compare_runs(self, run_id_a: str, run_id_b: str) -> Dict:
        """Compare two training runs."""
        result_a = None
        result_b = None

        for result in self.run_history:
            if result.run_id == run_id_a:
                result_a = result
            if result.run_id == run_id_b:
                result_b = result

        if result_a is None or result_b is None:
            return {"error": "Run not found"}

        return {
            "runs": [run_id_a, run_id_b],
            "loss_comparison": {
                "a_final": result_a.final_loss,
                "b_final": result_b.final_loss,
                "delta": (result_b.final_loss or 0) - (result_a.final_loss or 0) if result_a.final_loss and result_b.final_loss else None
            },
            "quality_comparison": {
                "a_final": result_a.final_quality,
                "b_final": result_b.final_quality,
                "delta": (result_b.final_quality or 0) - (result_a.final_quality or 0) if result_a.final_quality and result_b.final_quality else None
            },
            "duration_comparison": {
                "a": result_a.duration_seconds,
                "b": result_b.duration_seconds
            }
        }


def quick_train(
    training_data: List[Dict],
    train_fn: Callable[[List[Dict]], float],
    eval_fn: Callable[[], Dict],
    **kwargs
) -> TrainingResult:
    """
    Quick training with sensible defaults.

    Args:
        training_data: Training examples
        train_fn: Training function
        eval_fn: Evaluation function
        **kwargs: Override config options
    """
    config = TrainingConfig(**kwargs)
    orchestrator = Orchestrator(train_fn, eval_fn)
    return orchestrator.train(training_data, config=config)
