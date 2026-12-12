#!/usr/bin/env python3
"""
Meta-Trainer Runner

Train and test the meta-trainer that learns HOW to train models.

Usage:
    python run_meta_trainer.py --generate    # Generate training trajectories
    python run_meta_trainer.py --train       # Train the meta-trainer
    python run_meta_trainer.py --test        # Test on simulated training
    python run_meta_trainer.py --all         # Do all steps
    python run_meta_trainer.py --demo        # Quick demo of everything
"""

import argparse
import json
import random
import math
from pathlib import Path


def generate_trajectories(output_dir: str, num_variations: int = 5) -> None:
    """Generate synthetic training trajectories."""
    from self_healing_trainer.meta_trainer import TrajectoryGenerator

    print("=" * 60)
    print("GENERATING TRAINING TRAJECTORIES")
    print("=" * 60)

    generator = TrajectoryGenerator(seed=42)
    trajectories = generator.generate_all_scenarios(variations_per_scenario=num_variations)

    print(f"\nGenerated {len(trajectories)} trajectories:")
    scenario_counts = {}
    total_steps = 0
    for traj in trajectories:
        for step in traj.steps:
            scenario = step.scenario.scenario_type.value
            scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1
            total_steps += 1

    for scenario, count in sorted(scenario_counts.items()):
        print(f"  {scenario}: {count} steps")

    print(f"\nTotal training steps: {total_steps}")

    # Save trajectories
    saved = generator.save_trajectories(trajectories, output_dir)
    print(f"\nSaved to:")
    for name, path in saved.items():
        print(f"  {name}: {path}")


def train_meta_trainer(data_dir: str, output_path: str) -> None:
    """Train the meta-trainer on generated trajectories."""
    from self_healing_trainer.meta_trainer import MetaTrainer, TrainingTrajectory

    print("\n" + "=" * 60)
    print("TRAINING META-TRAINER")
    print("=" * 60)

    # Load trajectories
    traj_file = Path(data_dir) / "trajectories.json"
    with open(traj_file, 'r') as f:
        traj_data = json.load(f)

    trajectories = []
    for t in traj_data:
        traj = TrainingTrajectory(
            trajectory_id=t["trajectory_id"],
            description=t["description"],
            final_outcome=t.get("final_outcome", ""),
            total_rollbacks=t.get("total_rollbacks", 0),
            total_lr_adjustments=t.get("total_lr_adjustments", 0),
            model_type=t.get("model_type", "generic"),
            difficulty=t.get("difficulty", "medium")
        )
        # Load steps
        from self_healing_trainer.meta_trainer import TrajectoryStep
        for s in t["steps"]:
            step = TrajectoryStep.from_dict(s)
            traj.steps.append(step)
        trajectories.append(traj)

    print(f"Loaded {len(trajectories)} trajectories")

    # Train meta-trainer
    meta = MetaTrainer()
    stats = meta.learn_from_trajectories(trajectories)

    print(f"\nLearning complete:")
    print(f"  Trajectories processed: {stats['trajectories_processed']}")
    print(f"  Steps processed: {stats['steps_processed']}")
    print(f"  Patterns learned: {stats['patterns_learned']}")
    print(f"\nScenarios seen:")
    for scenario, count in sorted(stats['scenarios_seen'].items()):
        print(f"    {scenario}: {count}")
    print(f"\nActions learned:")
    for action, count in sorted(stats['actions_seen'].items()):
        print(f"    {action}: {count}")

    # Save trained meta-trainer
    meta.save(output_path)
    print(f"\nSaved trained meta-trainer to: {output_path}")


def test_meta_trainer(model_path: str) -> None:
    """Test the meta-trainer on simulated training runs."""
    from self_healing_trainer.meta_trainer import MetaTrainer, TrainingState

    print("\n" + "=" * 60)
    print("TESTING META-TRAINER")
    print("=" * 60)

    # Load trained meta-trainer
    meta = MetaTrainer.load(model_path)
    print(f"Loaded meta-trainer with {len(meta.knowledge.patterns)} patterns")

    # Test scenarios
    test_cases = [
        {
            "name": "Healthy Training",
            "state": TrainingState(
                step=50, epoch=5, total_steps=100,
                train_loss=0.5, val_loss=0.55,
                train_loss_history=[0.9, 0.8, 0.7, 0.6, 0.5],
                val_loss_history=[0.95, 0.85, 0.75, 0.65, 0.55],
                learning_rate=0.001,
                gradient_norm=1.5,
                best_val_loss=0.55, best_checkpoint_step=50,
                steps_since_improvement=0
            ),
            "expected": "continue"
        },
        {
            "name": "Overfitting Detected",
            "state": TrainingState(
                step=80, epoch=8, total_steps=100,
                train_loss=0.1, val_loss=0.9,
                train_loss_history=[0.3, 0.25, 0.2, 0.15, 0.1],
                val_loss_history=[0.5, 0.6, 0.7, 0.8, 0.9],
                learning_rate=0.001,
                gradient_norm=0.8,
                best_val_loss=0.5, best_checkpoint_step=40,
                steps_since_improvement=40
            ),
            "expected": "rollback"
        },
        {
            "name": "Gradient Explosion",
            "state": TrainingState(
                step=30, epoch=3, total_steps=100,
                train_loss=5.0, val_loss=5.5,
                train_loss_history=[1.0, 1.5, 2.0, 3.0, 5.0],
                val_loss_history=[1.1, 1.6, 2.2, 3.5, 5.5],
                learning_rate=0.01,
                gradient_norm=150.0,
                gradient_norm_history=[2.0, 5.0, 20.0, 80.0, 150.0],
                best_val_loss=1.1, best_checkpoint_step=10,
                steps_since_improvement=20
            ),
            "expected": "clip_gradients or reduce_lr"
        },
        {
            "name": "Underfitting (Learning too slow)",
            "state": TrainingState(
                step=60, epoch=6, total_steps=100,
                train_loss=1.8, val_loss=1.9,
                train_loss_history=[1.85, 1.84, 1.83, 1.82, 1.8],
                val_loss_history=[1.95, 1.94, 1.93, 1.92, 1.9],
                learning_rate=0.0001,
                gradient_norm=0.005,
                gradient_norm_history=[0.005, 0.005, 0.004, 0.005, 0.005],
                best_val_loss=1.9, best_checkpoint_step=60,
                steps_since_improvement=0
            ),
            "expected": "increase_lr"
        },
        {
            "name": "Converged",
            "state": TrainingState(
                step=95, epoch=9, total_steps=100,
                train_loss=0.05, val_loss=0.08,
                train_loss_history=[0.06, 0.055, 0.052, 0.051, 0.05],
                val_loss_history=[0.09, 0.085, 0.082, 0.081, 0.08],
                learning_rate=0.001,
                gradient_norm=0.1,
                best_val_loss=0.08, best_checkpoint_step=95,
                steps_since_improvement=0
            ),
            "expected": "continue or stop"
        },
        {
            "name": "Loss Oscillating",
            "state": TrainingState(
                step=40, epoch=4, total_steps=100,
                train_loss=1.2, val_loss=1.3,
                train_loss_history=[1.0, 1.4, 0.9, 1.5, 1.2],
                val_loss_history=[1.1, 1.5, 1.0, 1.6, 1.3],
                learning_rate=0.005,
                gradient_norm=3.0,
                best_val_loss=1.0, best_checkpoint_step=20,
                steps_since_improvement=20
            ),
            "expected": "reduce_lr"
        }
    ]

    print("\nTest Results:")
    print("-" * 60)

    for test in test_cases:
        action = meta.decide(test["state"])
        status = "PASS" if test["expected"].lower() in action.action_type.value.lower() or \
                          action.action_type.value.lower() in test["expected"].lower() else "CHECK"

        print(f"\n{test['name']}:")
        print(f"  Expected: {test['expected']}")
        print(f"  Got: {action.action_type.value} (confidence: {action.confidence:.2f})")
        print(f"  Reasoning: {action.reasoning}")
        print(f"  Status: {status}")


def simulate_training_run(model_path: str) -> None:
    """Simulate a full training run supervised by the meta-trainer."""
    from self_healing_trainer.meta_trainer import MetaTrainer

    print("\n" + "=" * 60)
    print("SIMULATING SUPERVISED TRAINING RUN")
    print("=" * 60)

    # Load meta-trainer
    meta = MetaTrainer.load(model_path)
    print(f"Loaded meta-trainer")

    # Simulate a training run that will overfit
    print("\nSimulating training that will overfit...")
    print("-" * 40)

    # Fake training function that simulates overfitting
    step_counter = [0]
    def fake_train(batch):
        step_counter[0] += 1
        # Train loss keeps going down
        return max(0.05, 2.0 * math.exp(-0.05 * step_counter[0]) + random.uniform(-0.02, 0.02))

    # Fake eval that shows overfitting after step 40
    def fake_eval():
        s = step_counter[0]
        if s < 40:
            val_loss = 2.2 * math.exp(-0.04 * s) + random.uniform(-0.03, 0.03)
        else:
            # Val loss starts increasing (overfitting)
            val_loss = 0.6 + (s - 40) * 0.02 + random.uniform(-0.02, 0.02)
        return {"val_loss": val_loss, "quality": max(0.1, 1.0 - val_loss / 2.0)}

    # Fake checkpoint and rollback
    checkpoints = {}
    def fake_checkpoint(step):
        checkpoints[step] = f"checkpoint_{step}"
        print(f"    [Checkpoint saved at step {step}]")

    def fake_rollback(step):
        print(f"    [Rolling back to step {step}]")
        step_counter[0] = step

    # Run supervised training
    result = meta.supervise_training(
        train_fn=fake_train,
        eval_fn=fake_eval,
        training_data=list(range(1000)),  # Fake data
        max_steps=100,
        batch_size=32,
        initial_lr=0.001,
        checkpoint_fn=fake_checkpoint,
        rollback_fn=fake_rollback,
        verbose=True
    )

    print("\n" + "-" * 40)
    print("Training Result:")
    print(f"  Steps completed: {result['steps_completed']}")
    print(f"  Final train loss: {result['final_train_loss']:.4f}" if result['final_train_loss'] else "  Final train loss: N/A")
    print(f"  Final val loss: {result['final_val_loss']:.4f}" if result['final_val_loss'] else "  Final val loss: N/A")
    print(f"  Rollbacks: {result['rollbacks']}")
    print(f"  LR adjustments: {result['lr_adjustments']}")
    print(f"  Outcome: {result['outcome']}")


def demo():
    """Quick demo of the entire meta-trainer pipeline."""
    print("=" * 60)
    print("META-TRAINER DEMO")
    print("=" * 60)
    print("\nThis demo shows the complete meta-trainer pipeline:")
    print("1. Generate synthetic training trajectories")
    print("2. Train the meta-trainer on those trajectories")
    print("3. Test the meta-trainer on various scenarios")
    print("4. Simulate a full supervised training run")
    print()

    output_dir = "./meta_trainer_data"
    model_path = "./meta_trainer_model.json"

    # Generate (smaller for demo)
    from self_healing_trainer.meta_trainer import TrajectoryGenerator
    generator = TrajectoryGenerator(seed=42)
    trajectories = generator.generate_all_scenarios(variations_per_scenario=2)
    generator.save_trajectories(trajectories, output_dir)
    print(f"Generated {len(trajectories)} trajectories")

    # Train
    from self_healing_trainer.meta_trainer import MetaTrainer, TrainingTrajectory, TrajectoryStep

    traj_file = Path(output_dir) / "trajectories.json"
    with open(traj_file, 'r') as f:
        traj_data = json.load(f)

    loaded_trajectories = []
    for t in traj_data:
        traj = TrainingTrajectory(
            trajectory_id=t["trajectory_id"],
            description=t["description"],
            final_outcome=t.get("final_outcome", ""),
            model_type=t.get("model_type", "generic"),
            difficulty=t.get("difficulty", "medium")
        )
        for s in t["steps"]:
            step = TrajectoryStep.from_dict(s)
            traj.steps.append(step)
        loaded_trajectories.append(traj)

    meta = MetaTrainer()
    stats = meta.learn_from_trajectories(loaded_trajectories)
    meta.save(model_path)
    print(f"Trained on {stats['steps_processed']} steps, learned {stats['patterns_learned']} patterns")

    # Test
    print("\nTesting on scenarios...")
    test_meta_trainer(model_path)

    # Simulate
    simulate_training_run(model_path)

    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)
    print(f"\nFiles created:")
    print(f"  {output_dir}/trajectories.json - Training trajectories")
    print(f"  {output_dir}/training_steps.jsonl - Individual steps (JSONL)")
    print(f"  {model_path} - Trained meta-trainer")
    print("\nTo use the meta-trainer with your own model:")
    print("""
    from self_healing_trainer.meta_trainer import MetaTrainer

    # Load trained meta-trainer
    meta = MetaTrainer.load("meta_trainer_model.json")

    # Option 1: Get individual decisions
    action = meta.decide(current_training_state)

    # Option 2: Let it supervise entire training
    result = meta.supervise_training(
        train_fn=your_train_function,
        eval_fn=your_eval_function,
        training_data=your_data,
        checkpoint_fn=your_checkpoint_function,
        rollback_fn=your_rollback_function
    )
    """)


def main():
    parser = argparse.ArgumentParser(
        description="Meta-Trainer: Learn HOW to train models",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--generate", action="store_true",
                       help="Generate synthetic training trajectories")
    parser.add_argument("--train", action="store_true",
                       help="Train the meta-trainer on trajectories")
    parser.add_argument("--test", action="store_true",
                       help="Test meta-trainer on scenarios")
    parser.add_argument("--simulate", action="store_true",
                       help="Simulate a supervised training run")
    parser.add_argument("--all", action="store_true",
                       help="Run all steps (generate, train, test, simulate)")
    parser.add_argument("--demo", action="store_true",
                       help="Quick demo of everything")

    parser.add_argument("--output-dir", default="./meta_trainer_data",
                       help="Directory for trajectory data")
    parser.add_argument("--model-path", default="./meta_trainer_model.json",
                       help="Path to save/load meta-trainer model")
    parser.add_argument("--variations", type=int, default=5,
                       help="Number of variations per scenario")

    args = parser.parse_args()

    if args.demo:
        demo()
        return

    if args.all:
        args.generate = True
        args.train = True
        args.test = True
        args.simulate = True

    if not any([args.generate, args.train, args.test, args.simulate]):
        print("No action specified. Use --help for options, or --demo for a quick demo.")
        return

    if args.generate:
        generate_trajectories(args.output_dir, args.variations)

    if args.train:
        train_meta_trainer(args.output_dir, args.model_path)

    if args.test:
        test_meta_trainer(args.model_path)

    if args.simulate:
        simulate_training_run(args.model_path)


if __name__ == "__main__":
    main()
